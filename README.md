<div align="center">

# Bharatanatyam on a Unitree G1

**A dance video in, a humanoid robot dancing it in physics simulation out.**

<img src="docs/media/badges/robot.svg" alt="robot: Unitree G1, 29 DoF">
<img src="docs/media/badges/sim.svg" alt="simulator: Isaac Lab 3.0">
<img src="docs/media/badges/rl.svg" alt="RL: PPO, BeyondMimic">
<img src="docs/media/badges/capture.svg" alt="capture: SAM 3D Body and GVHMR">
<img src="docs/media/badges/ui.svg" alt="web UI: G1 Dance Studio">
<img src="docs/media/badges/scope.svg" alt="scope: simulation only">
<a href="LICENSE"><img src="docs/media/badges/licence.svg" alt="licence: MIT"></a>

<br><br>

<img src="docs/media/hero.gif" width="100%" alt="The trained G1 policy dancing part of a 75 s Bharatanatyam clip: open arms, a leg lift, a raised arm and a side bend">

<sub>The trained policy dancing 0:38–0:47 of a 75 s Bharatanatyam clip. These are the robot's poses as simulated in
Isaac Lab, re-rendered in MuJoCo.</sub>

<table>
<tr>
<td align="center" width="20%"><h3>75 s</h3><sub>of dance, one policy</sub></td>
<td align="center" width="20%"><h3>0 falls</h3><sub>in 64 simulated runs of the whole clip</sub></td>
<td align="center" width="20%"><h3>4.4 cm</h3><sub>mean body position error</sub></td>
<td align="center" width="20%"><h3>6.5°</h3><sub>mean joint error</sub></td>
<td align="center" width="20%"><h3>5 steps</h3><sub>from video to robot in the web UI</sub></td>
</tr>
</table>

</div>

The project turns a dance video into a reference motion for the 29-DoF Unitree G1 and trains an RL policy that
tracks it in Isaac Lab. SAM 3D Body and GVHMR capture the dancer's body, GMR retargets it to the robot, and a
patched BeyondMimic (`whole_body_tracking`) PPO setup learns to dance it under physics. Everything runs in
simulation; there is no hardware deployment.

**Status (2026-12-12):** Phases 0, 1, 2, 4 and 5 run end to end. Tatta adavu clips and a 75 s web clip have
trained policies with no falls over the full clip. Phase 3 (hands) has a WiLoR demo only; Phases 6 to 8
(mudras, sim-to-sim, multi-clip) have not started.

> [!IMPORTANT]
> **Licences and data.** The code in this repository is MIT-licensed. The tools and model files it downloads keep
> their own licences, and several are non-commercial ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Dance
> videos belong to their owners, and a trained policy embeds the dancer's movement. Read
> [docs/data_policy.md](docs/data_policy.md) before you share any output.

## The dance

<img src="docs/media/dance_poses.jpg" width="100%" alt="Six moments from the dance side by side: araimandi with open arms, an arm sweep, a leg lift, a side reach, muzhumandi (full sit) and a one-leg balance">

One policy holds all of these in a single 75 s take. It sits in araimandi with the knees turned out, sinks
into the full sit of muzhumandi and comes back up, and balances on one leg, while it tracks the dancer's arm lines.
In simulation it stays within 4.4 cm of the reference body positions on average. Its pelvis height in araimandi
is 61.9 cm, against 61.2 cm in the reference.

The clip is a web video used with its dancer's permission. The video, its motion and the trained policies are not
published, so these exact numbers cannot be reproduced from this repository. The smoke test and your own videos
run the same pipeline; how the images were made: [docs/media/README.md](docs/media/README.md).

| Stage | From video to dancing robot |
| --- | --- |
| **1. Video** | One dancer, a fixed camera and the whole body in view, up to 150 s |
| **2. 3D body** | SAM 3D Body gives the body pose per frame; GVHMR adds gravity and foot contacts; the two are merged and cleaned |
| **3. Robot motion** | GMR retargets the body to the G1 within its joint limits, then the motion is checked and converted for Isaac Lab |
| **4. Policy** | PPO in Isaac Lab (BeyondMimic's motion tracking) with thousands of parallel simulations, then a full-clip evaluation |
| **5. Bundle** | ONNX and TorchScript policy, motion files, videos and a report, ready to play in Isaac Sim |

## G1 Dance Studio

<img src="docs/media/studio_home.png" width="100%" alt="G1 Dance Studio home page: from a dance video to a dancing robot, in five steps">

The studio is a web page on this machine that does all of the above without typing commands. Upload a video and it
runs the pipeline scripts one step at a time. After each step it shows the result for you to check before the next
step starts. You can also switch on auto-run and let it go through on its own.

```bash
scripts/studio.sh --background     # then open http://127.0.0.1:8765 in a browser on this machine
scripts/studio.sh --stop           # stops the page; jobs it started keep running
```

<table>
<tr>
<td width="50%" valign="top"><img src="docs/media/studio_robot_motion.png" alt="Robot motion step: dancer and robot side by side, joints at their limit, stance"><br>
<b>Robot motion.</b> Dancer and robot side by side, with joint-limit, stance and foot-contact checks.</td>
<td width="50%" valign="top"><img src="docs/media/studio_training.png" alt="Training step: runs table, training curves and the evaluation of the chosen run"><br>
<b>Training.</b> Runs, live curves and the full-clip evaluation. Pick the run to keep.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/media/studio_settings.png" alt="Training settings: reward weights and tolerances next to the evaluation video of the robot"><br>
<b>Training settings.</b> Rewards, penalties, resets, network and PPO. They start at BeyondMimic's defaults, and
only the values you change are passed on.</td>
<td width="50%" valign="top"><img src="docs/media/studio_export.png" alt="Results and export step: the bundle with policy, motion, videos and report"><br>
<b>Results & export.</b> A zip with the policy, motion, videos and report, or <b>Open in Isaac Sim</b> to watch it
live.</td>
</tr>
</table>

<sub>In these screenshots the dancer's video is reduced to a few blurred colours and project names are replaced;
the robot is shown as it is.</sub>

| Step | What it does | What you check |
| --- | --- | --- |
| 1. Video | Cuts the upload to the dance (at most 150 s), 30 fps; keeps the music apart | The whole body and feet are in view |
| 2. Body capture | GVHMR + SAM 3D Body + merge (`process_clip.sh`) | The 3D body over the video, and from the front, side and top |
| 3. Robot motion | GMR retarget to the G1, checks, Isaac Sim motion file | Dancer and robot side by side; joints at their limits, stance, foot contact |
| 4. Training | BeyondMimic PPO (`train_clip.sh`), then evaluation | Live curves, where in the clip it falls, the evaluation videos; pick the best run |
| 5. Results & export | A zip with the policy (ONNX, TorchScript, checkpoint), motion, videos and report; or **Open in Isaac Sim** | The robot dancing the clip |

- **Change settings and rerun.** Camera focal length, smoothing and foot clean-up for the capture; scaling and
  arm mode for the retarget. Only the parts a change affects are rerun, and the previous result is kept to compare
  with or swap back to.
- **Tune training.** Iterations, number of simulations, and starting from scratch, from another policy or from an
  earlier run. **More settings** holds the seed, rewards, penalties, reset limits, adaptive sampling, the policy
  network and PPO.
- **Stop early.** Training ends once it stops improving. The page also shows where earlier runs would have stopped.
- **Auto-run.** Runs every step to the export, after showing the time estimate. If a step fails, the page shows
  the end of its log, with a hint for known causes (GPU memory, disk full, clip too long).
- **Import a processed clip.** Brings in clips made with `process_clip.sh`, with their earlier training runs.

Jobs run in their own systemd scopes and queue for the GPU on `logs/gpu.lock`, so closing the page, the studio or
VS Code doesn't stop them. The studio listens on 127.0.0.1 only and needs a session token, because the dance
footage must stay on this machine. From another computer, tunnel the port: `ssh -L 8765:127.0.0.1:8765 <this
machine>`. Full guide: [studio/README.md](studio/README.md).

## Quick start

Setting up a new machine from scratch, step by step: [docs/setup.md](docs/setup.md). In short, once Isaac Sim
6.0.1 and Isaac Lab 3.0.0-beta2 are installed:

```bash
cp local.env.example local.env          # set ISAACLAB_PATH; set OMNI_KIT_ACCEPT_EULA=YES once you accept the EULA
scripts/setup/fetch_third_party.sh      # tracker (+ patch, G1 assets), ViMoS, SAM 3D Body at the pinned commits
scripts/setup/check_env.sh              # what is missing, without running anything heavy
scripts/smoke_test.sh                   # ~5 min on the GPU: convert, train, evaluate and export a generated motion
scripts/studio.sh --background          # the web UI: open http://127.0.0.1:8765 and start a project from a video
```

Body capture needs its Python environments and model files too ([docs/setup.md, step 4](docs/setup.md#4-capture-and-retargeting-only-for-new-videos)).

The same pipeline from the command line, for a video of your own (one dancer, fixed camera, whole body in view;
where to get dance videos: [setup step 5](docs/setup.md#5-dance-videos)):

```bash
scripts/process_clip.sh my_dance ~/videos/my_dance.mp4      # video → data/g1_motion/my_dance/motion.npz (~25 min for a 37 s clip)
scripts/train_clip.sh my_dance dance_A 10000 4096          # clip, run name, iterations, parallel envs
```

The run lands in `logs/rsl_rl/g1_flat/<date>_dance_A/`: checkpoints, `params/`, `run_manifest.json`, and
`eval/` (report, rollout video, ONNX export). Details, overrides, resuming and GUI playback:
[docs/training.md](docs/training.md).

## Supported setup

Tested only on the project workstation; no other machine has been tried.

| Item | Version |
| --- | --- |
| OS | Ubuntu 24.04, NVIDIA driver 595.99, RTX 4070 12 GB, 32 GB RAM |
| Isaac Sim / Isaac Lab | 6.0.1 / 3.0.0-beta2 (`af1bab4dc173`), at the path in `local.env` |
| Tracker | Wenkai-Dong `whole_body_tracking` Isaac Lab 3.0 port @ `88b4d74e64d7` + [patches/wbt-beta2.patch](patches/wbt-beta2.patch) |
| RL | rsl-rl-lib 5.0.1 (PPO), task `Tracking-Flat-G1-v0`, 50 Hz policy |
| Capture / retarget | Python 3.12 (SAM 3D Body) and 3.10 (GVHMR/GENMO, GMR) uv venvs |

Every pinned version and checksum: [versions.md](versions.md). Docker is not used.

## Pipeline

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

How a training run executes and how the environment and PPO fit together: [docs/architecture.md](docs/architecture.md).

## Repository layout

| Path | What |
| --- | --- |
| `scripts/` | Pipeline entry points: `process_clip.sh` (video → motion), `train_clip.sh` and `eval_run.sh` (train, evaluate), `isaaclab_run.sh` (runs a script in the Isaac Sim Python), checks and renders (`render_showcase.py` makes the images on this page) |
| `scripts/studio_rl/` | `StudioRunner` (early stop, noise reset, network and failure logs), shared stop rule |
| `scripts/setup/` | `fetch_third_party.sh`, `check_env.sh` |
| `studio/` | G1 Dance Studio web UI: FastAPI server (`server.py`), pipeline steps and project state (`pipeline.py`), export bundles (`jobs.py`), the page (`static/`); started by `scripts/studio.sh` |
| `patches/` | The changes applied to the tracker on top of its pinned commit |
| `versions/`, `versions.md` | Package freezes, asset checksums, pinned commits |
| `metadata/` | `clips.csv`: the Hugging Face adavu clips with their source, licence and fitness for the pipeline |
| `tests/` | CPU unit tests (`scripts/run_tests.sh`) |
| `docs/` | Setup, training, architecture, troubleshooting, data policy; `media/` holds the images on this page |
| `third_party/`, `envs/`, `data/`, `logs/` | Not in git: checkouts, venvs, videos and motions, runs |
| `LICENSE`, `THIRD_PARTY_NOTICES.md` | MIT licence for this repository; licences of everything it downloads |
| `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`, `CITATION.cff` | How to contribute, report a vulnerability and cite the project |

## Checks

| Check | Needs | Command |
| --- | --- | --- |
| Unit tests, ruff, shellcheck | `envs/dev` (`requirements-dev.txt`) | `scripts/run_tests.sh` |
| Machine readiness | nothing | `scripts/setup/check_env.sh` |
| End to end on the GPU | Isaac Lab, ~5 min | `scripts/smoke_test.sh` |
| A motion before training | Isaac Sim Python or any numpy | `scripts/isaaclab_run.sh scripts/check_motion.py <motion.npz>` |
| Studio defaults = tracker defaults | a run trained without overrides | `scripts/isaaclab_run.sh scripts/check_train_defaults.py <run folder>` |

## Limits

- Simulation only, one physics engine (PhysX). Sim-to-sim (MuJoCo) and hardware checks have not been run.
- One dancer, fixed camera, whole body in view; clips up to 150 s. A full-length saree hides the knees.
- Isaac Lab 3.0.0-beta2 is a beta. Its stale-pose-after-reset bug (isaac-sim/IsaacLab#8662) is worked around in
  evaluation; moving to the GA release is an open decision ([versions.md](versions.md)).
- One policy per clip. Hands and mudras are not in the policy yet.
- W&B is off by default (`WANDB_MODE=disabled`); training logs go to TensorBoard.
- Much of this code was written with an AI assistant. Have it reviewed before you rely on it.

## Contributing and licence

Bug reports and pull requests are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md), and report security issues as
[SECURITY.md](SECURITY.md) describes. The code in this repository is released under the [MIT licence](LICENSE).
That covers this repository only: Isaac Sim, the tracker, the capture models, the body models and the dance data
keep their own terms, listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). If you use this work, please
cite it ([CITATION.cff](CITATION.cff)).

<div align="center">

[CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) · [docs/troubleshooting.md](docs/troubleshooting.md)

</div>
