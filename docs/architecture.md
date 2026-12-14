# Architecture

## Components and interpreters

The pipeline runs under five Python interpreters, because the tools pin incompatible versions of Python, PyTorch and
CUDA. Each script runs under exactly one of them, which is why `scripts/` is a flat folder of entry points and not
an installable package.

| Interpreter | Runs | Started by |
| --- | --- | --- |
| Isaac Sim Python 3.12 (`$ISAACLAB_PATH/_isaac_sim`) | `csv_to_npz.py`, `train.py`, `play.py`, `eval_policy.py`, `check_motion.py`, `check_train_defaults.py` | `scripts/isaaclab_run.sh` |
| GENMO venv, Python 3.10 | GVHMR, `sam3d_to_world.py`, `render_body_motion.py` | `process_clip.sh` |
| SAM 3D Body venv, Python 3.12 | `export_sam3dbody.py` | `process_clip.sh` |
| GMR venv, Python 3.10 | `gmr_retarget_headless.py`, `gmr_arms.py`, `motion_report.py`, `render_side_by_side.py` | `process_clip.sh` |
| System `python3` (stdlib) | `run_manifest.py`, `net_args.py` | `train_clip.sh`, `eval_run.sh` |
| Studio venv (FastAPI) | `studio/server.py`, `pipeline.py`, `jobs.py` | `scripts/studio.sh` |

## Data flow

```mermaid
flowchart LR
    V["Source video"] --> GV["GVHMR<br/>(GENMO venv)"]
    V --> S3["SAM 3D Body<br/>export_sam3dbody.py"]
    GV -- "person boxes" --> S3
    GV -- "gravity, foot contacts" --> MG["sam3d_to_world.py<br/>merge + clean"]
    S3 -- "SMPL-X per frame" --> MG
    MG -- "hmr4d_results.pt" --> RT["gmr_retarget_headless.py<br/>+ gmr_arms.py (GMR venv)"]
    RT -- "motion.csv, 30 fps" --> CN["csv_to_npz.py<br/>(Isaac Sim Python)"]
    CN -- "motion.npz, 50 fps" --> TR["train.py<br/>Tracking-Flat-G1-v0, PPO"]
    TR -- "model_N.pt + ONNX" --> EV["eval_policy.py<br/>play.py --full_clip"]
    EV --> EX["studio/jobs.py export"]
    MG -.-> Q1["render_body_motion.py"]
    RT -.-> Q2["motion_report.py<br/>render_side_by_side.py"]
    CN -.-> Q3["check_motion.py"]
```

| Stage | Output | Format |
| --- | --- | --- |
| GVHMR | `data/gvhmr/<clip>/` | person boxes, gravity-aligned camera, foot contacts |
| SAM 3D Body | `data/sam3dbody/<clip>/<clip>.npz` | per-frame body pose (MHR → SMPL-X) |
| Merge and clean | `data/body_motion/<clip>/hmr4d_results.pt`, `smplx_world.npz` | SMPL-X in a world frame, smoothed, feet locked and on the ground |
| Retarget | `data/g1_motion/<clip>/motion.csv` | 30 fps; root position, root quaternion (xyzw), 29 joint angles in Unitree order |
| Convert | `data/g1_motion/<clip>/motion.npz` | 50 fps; joint positions and velocities in Isaac order, body poses and velocities in the world frame, joint and body names |
| Train | `logs/rsl_rl/g1_flat/<date>_<run>/` | checkpoints, config, manifest, evaluation |

Quaternions are xyzw everywhere in this pipeline (Isaac Lab 3.0's convention, and GMR's CSV). A wxyz motion still
trains, against a rotated reference; `check_motion.py` catches it.

## A training run

```mermaid
flowchart TD
    A["train_clip.sh clip run iters envs init"] --> A1["check_motion.py on motion.npz"]
    A1 --> A2["run_manifest.py → logs/train_run.manifest.json"]
    A2 --> B["flock logs/gpu.lock"]
    B --> C["isaaclab_run.sh<br/>local.env, PYTHONPATH += tracker source, WANDB_MODE=disabled"]
    C --> D["$ISAACLAB_PATH/isaaclab.sh -p train.py"]
    D --> E["hydra_task_config: G1FlatEnvCfg + G1FlatPPORunnerCfg<br/>+ overrides env.* / agent.*"]
    E --> F["launch_simulation (Kit + PhysX)"]
    F --> G["seed, device, motion_file<br/>logs/rsl_rl/g1_flat/date_run"]
    G --> H["gym.make → ManagerBasedRLEnv → RslRlVecEnvWrapper"]
    H --> J["runner = agent.class_name<br/>MotionOnPolicyRunner or StudioRunner; git state → git/"]
    J --> K{"--checkpoint?"}
    K -- "yes" --> L["runner.load"] --> M
    K -- "no" --> M["dump params/env.yaml, agent.yaml"]
    M --> N["runner.learn: model_N.pt + ONNX every save_interval"]
    N --> N1["copy manifest into the run folder"]
    N1 --> P{"final checkpoint or early_stop.json?"}
    P -- "no, attempts left" --> Q["resume from latest checkpoint<br/>fewer envs, run_rN"] --> A2
    P -- "yes" --> R["eval_run.sh: eval_policy.py (64 envs),<br/>play.py --full_clip --video, side by side"]
```

## Environment and learner

```mermaid
flowchart LR
    subgraph ENV["ManagerBasedRLEnv (G1FlatEnvCfg), 50 Hz"]
        CMD["MotionCommand: reference frame from motion.npz<br/>adaptive start sampling on reset"]
        OBS["Observations: actor 160-dim with noise<br/>critic privileged"]
        ACT["JointPositionAction: 29 targets<br/>× G1_ACTION_SCALE + default pose"]
        SIM["PhysX dt 0.005 s × decimation 4<br/>G1 PD actuators"]
        EVT["Events: friction, CoM, joint offsets at startup<br/>pushes every 1–3 s"]
        REW["Rewards: 6 Gaussian tracking terms<br/>+ action rate, joint limits, contacts"]
        TERM["Terminations: 10 s timeout,<br/>torso height/tilt, foot/hand height"]
    end
    POL["Actor MLP 512-256-128 ELU"] -- "actions" --> ACT --> SIM --> OBS
    EVT --> SIM
    CMD --> OBS
    CMD --> REW
    SIM --> REW
    CMD --> TERM
    SIM --> TERM
    OBS -- "policy" --> POL
    OBS -- "critic" --> CRI["Critic MLP 512-256-128"]
    REW --> PPO["rsl-rl PPO, 24 steps/env per iteration"]
    CRI --> PPO
    PPO -- "update" --> POL
```

The exported ONNX policy takes the 160-dim observation and the motion time step and returns the 29 joint targets.
It embeds the whole reference motion (joint positions and velocities, body poses and velocities), so it can replay
the clip's targets without the `.npz`. This is also why a policy counts as derived data of the source video
([data_policy.md](data_policy.md)).

## Project code around the tracker

| Code | Role |
| --- | --- |
| `patches/wbt-beta2.patch` | Ports `train.py`, `play.py`, `csv_to_npz.py`, the runner, the G1 config and the task to Isaac Lab 3.0.0-beta2 APIs; local `--motion_file` (W&B only when asked for); the runner class taken from `agent.class_name`; `play.py --full_clip` with a front-view video; `utils/full_clip.py`, which `eval_policy.py` also uses |
| `scripts/studio_rl/studio_runner.py` | `StudioRunner(MotionOnPolicyRunner)`: early stop, exploration-noise reset, `network.json`, `fail_bins.json`. Selected with `agent.class_name=studio_runner.StudioRunner`; nothing changes without it |
| `scripts/studio_rl/early_stop.py` | The stop rule, shared by the runner and the studio (which shows where the rule would have stopped earlier runs) |
| `scripts/studio_rl/net_args.py` | Network overrides that rebuild a run's networks for evaluation and playback |
| `scripts/eval_policy.py` | Full-clip evaluation in 64 envs |
| `scripts/run_manifest.py` | Provenance record per run |

## G1 Dance Studio

`studio/server.py` (FastAPI, 127.0.0.1 only, session token) serves the web UI in `studio/static/` and calls
`studio/pipeline.py`, which keeps each project's state in `data/studio/<name>/project.json` and starts every job
(`process_clip.sh`, `train_clip.sh`, `studio/jobs.py`) in its own systemd user scope through `studio/scopes.py`.
Training settings and their checks are in `studio/train_options.py`. Jobs outlive the server; their logs and exit
codes are files, so the server can restart at any time. Details: [studio/README.md](../studio/README.md).
