# Training and evaluating a tracking policy

One policy per clip. The policy learns to make the simulated G1 follow the clip's reference motion
(`motion.npz`, 50 frames per second) with PPO, in the Isaac Lab task `Tracking-Flat-G1-v0`. Set up the machine
first ([setup.md](setup.md), parts 1 to 3).

## Train

```bash
scripts/train_clip.sh <clip> <run name> <iterations> [envs] [init checkpoint|none] [train.py options and overrides...]

scripts/train_clip.sh my_dance dance_A 10000                   # 12288 envs, from scratch
scripts/train_clip.sh my_dance dance_A 10000 4096              # fewer envs (less GPU memory, slower)
scripts/train_clip.sh my_dance dance_B 10000 4096 none --seed 7
```

- The motion is `data/g1_motion/<clip>/motion.npz` (set `MOTION_FILE` for another one). It is checked with
  `scripts/check_motion.py` first: frame rate, joint order, tracked bodies, upright pelvis, quaternion order.
- `<iterations>` is the final count: the last checkpoint is `model_<iterations - 1>.pt`. One iteration is 24
  policy steps (0.48 s of simulated time) in every environment.
- Time on an RTX 4070: about 1.5 s per iteration at 4096 envs. A first usable policy takes about 3 h; full quality
  about 12 h.
- Training runs under `flock logs/gpu.lock`, so jobs queue instead of competing for GPU memory.
- If training stops before its final checkpoint (out of memory, crash), it restarts from its latest checkpoint
  with fewer envs (8192, then 4096), up to 3 attempts. Each restart is a new run folder named `<run>_r1`, `_r2`...
- When training ends, `scripts/eval_run.sh` evaluates the checkpoints at 1/4, 1/2 and 3/4 of the run and the
  final one (and the init checkpoint, if any).

### Changing settings

Arguments after the fifth go to the tracker's `train.py` unchanged: its options (`--seed 7`) and Hydra overrides
of the environment (`env.*`, class `G1FlatEnvCfg`) and the PPO runner (`agent.*`, class `G1FlatPPORunnerCfg`):

```bash
scripts/train_clip.sh my_dance dance_w2 10000 4096 none \
    env.rewards.motion_body_pos.weight=2.0 agent.algorithm.learning_rate=5e-4 'agent.actor.hidden_dims=[256,256]'
```

A run records what it used in `params/env.yaml` and `params/agent.yaml`. The studio's training form is a front end
for the same overrides; its list of settings, limits and config paths is `TRAIN_OPTS` in
[studio/train_options.py](../studio/train_options.py).

The studio's additions to the runner (stop early, reset the exploration noise, `network.json` and the failure
timeline) need `agent.class_name=studio_runner.StudioRunner`; see
[scripts/studio_rl/studio_runner.py](../scripts/studio_rl/studio_runner.py). For example, stop once the body error
stops improving:

```bash
STUDIO_EARLY_STOP='{"min_it": 2000, "eplen_pct": 90, "body_cm": 6, "window": 1000, "gain_pct": 2}' \
  scripts/train_clip.sh my_dance dance_es 20000 4096 none agent.class_name=studio_runner.StudioRunner
```

### Warm start and resume

- **Warm start** from another clip's policy: pass its checkpoint as the init checkpoint. This worked between Tatta
  adavus (`logs/rsl_rl/init/Thattadavu1_final_iter0.pt`, 3333 iterations per clip). It failed on a faster 75 s web
  clip, where the policy's exploration noise had shrunk too far; train such clips from scratch, or reset the noise
  (`STUDIO_RESET_STD=0.4` with the studio runner and an init checkpoint; 0.3 to 0.5 lets a trained policy
  explore again, untested on that clip so far).
- **Resume** a run: give its last checkpoint as the init checkpoint, the same run name, and
  `START_ITER=<n>` (the iteration stored in that checkpoint). The resumed part is a new run folder.

### Device

The default is the GPU Isaac Lab picks (`cuda:0`). `DEVICE=cuda:1 scripts/train_clip.sh ...` passes `--device` to
training and evaluation; `CUDA_VISIBLE_DEVICES=1` works for every step. Only one GPU has been tested.

## Outputs

```
logs/rsl_rl/g1_flat/<YYYY-MM-DD_HH-MM-SS>_<run>/
  model_<N>.pt                      checkpoints (every 500 iterations, and the last one)
  <run folder name>.onnx            ONNX export written at every save (overwritten)
  params/env.yaml, params/agent.yaml  the full configuration the run used
  run_manifest.json                 repository commit and local changes, tracker commit and patch check, Isaac Lab
                                    commit, motion checksum, GPU, train.py arguments (scripts/run_manifest.py)
  git/humanoid_rl.diff              uncommitted changes of this repository at launch (if any)
  git/                              the tracker's own git state (written by the runner)
  network.json, fail_bins.json, early_stop.json   with the studio runner
  events.out.tfevents.*             TensorBoard: tensorboard --logdir logs/rsl_rl/g1_flat
  eval/report.md                    metrics per checkpoint (below)
  eval/rollout.mp4                  the last checkpoint dancing the whole clip once
  eval/rollout_vs_source.mp4        next to the source video, if the video is found
  exported_model_<N>/policy.onnx    policy of that checkpoint, with the reference motion embedded
logs/train_<run>.log                train.py console output
logs/train_clip_<run>.log           what train_clip.sh did, and the evaluation output
```

`run_manifest.json` is written before training starts, so even a run that crashes records what it ran with.
Reproducing a run means the same repository commit (plus `git/humanoid_rl.diff`), tracker commit and patch,
Isaac Lab commit, motion checksum and arguments. GPU physics is not bit-for-bit deterministic, so expect the same
quality, not the same numbers.

## Evaluate

`train_clip.sh` runs this itself. To evaluate other checkpoints:

```bash
scripts/eval_run.sh <clip> <out dir> <checkpoint> [<checkpoint> ...]
```

`scripts/eval_policy.py` plays the whole clip once from frame 0 in 64 environments: startup randomisation
(friction, centre of mass, joint offsets) as in training, but no pushes and no start noise. It reports completion
(environments that reach the end without falling), the time of the first fall, joint, body position and rotation
errors, pelvis height, knee bend and foot-contact agreement with the reference. The first 3 steps after the reset
are ignored for falls: on Isaac Lab 3.0.0-beta2, body poses can read stale for a step after a reset
(isaac-sim/IsaacLab#8662).

## Watch a policy in the Isaac Sim window

Isaac Lab 3.0 runs headless unless a visualizer is requested (`--viz kit`):

```bash
scripts/isaaclab_run.sh third_party/whole_body_tracking/scripts/play.py --task=Tracking-Flat-G1-v0 --viz kit \
    --num_envs 1 --full_clip --real-time --motion_file data/g1_motion/<clip>/motion.npz \
    --checkpoint logs/rsl_rl/g1_flat/<run folder>/model_<N>.pt \
    $(python3 scripts/studio_rl/net_args.py logs/rsl_rl/g1_flat/<run folder>)   # only for non-default networks
```

`play.py` also writes `exported/policy.onnx` and `policy.pt` next to the checkpoint.

## The task

Defined in the tracker (`third_party/whole_body_tracking/source/whole_body_tracking/whole_body_tracking/`):

| File | What |
| --- | --- |
| `tasks/tracking/tracking_env_cfg.py` | Scene, observations, actions, rewards, terminations, events, simulation (dt 0.005 s, decimation 4 → 50 Hz) |
| `tasks/tracking/config/g1/flat_env_cfg.py` | G1 specifics: robot, tracked bodies, end effectors |
| `tasks/tracking/config/g1/agents/rsl_rl_ppo_cfg.py` | PPO and network settings (actor and critic 512-256-128 ELU) |
| `tasks/tracking/mdp/` | Motion command (reads `motion.npz`, adaptive start sampling), reward and termination terms |
| `robots/g1.py`, `robots/actuator.py` | G1 articulation, PD gains, action scale |
| `rl/rsl_rl/` | `MotionOnPolicyRunner` (ONNX export on save) and the MLP model |
| `utils/exporter.py`, `utils/full_clip.py` | ONNX export with motion and metadata; one full pass of the clip (added by the patch) |
| `scripts/train.py`, `play.py`, `csv_to_npz.py` | Entry points used here |

Not used by this project: the `Tracking-Flat-G1-Wo-State-Estimation-v0` and `Tracking-Flat-G1-Low-Freq-v0`
variants, the SMPL `humanoid` task (`config/humanoid/`, `robots/smpl.py`), `utils/my_on_policy_runner.py`,
`rl/entrypoints/dispatch.py` and its train/play back ends, and the scripts `upload_npz.py` (W&B), `replay_npz.py`,
`list_envs.py`, `random_agent.py` and `zero_agent.py`.

## Another robot or task

The scripts assume the G1 and this task in a few places: `TASK` (default `Tracking-Flat-G1-v0`) in
`train_clip.sh` and `eval_run.sh`; the G1 joint order, tracked bodies and policy rate in `check_motion.py`; the
G1 body and joint names in `eval_policy.py` and `motion_report.py`; GMR's `unitree_g1` target in
`process_clip.sh`. A new robot needs, in the tracker, a robot config (`robots/`), a `config/<robot>/` package that
registers its task, and its description assets; and here, those names. A new variant of the G1 task only needs a
new `gym.register` in `config/g1/__init__.py` and `TASK=<id>`. Change the tracker through the patch workflow
below.

## Changing the tracker

The tracker is a pinned third-party commit plus `patches/wbt-beta2.patch`. After editing files in
`third_party/whole_body_tracking`:

```bash
git -C third_party/whole_body_tracking diff > patches/wbt-beta2.patch
scripts/setup/check_env.sh train          # "tracker working tree is exactly patches/wbt-beta2.patch"
```

and commit the patch here. Every run records whether the tracker matched the patch (`run_manifest.json`,
`tracker.working_tree_is_patch`).

If the tracker's defaults change (after an upgrade), check that the studio's stated defaults still match: train a
short run without overrides, then

```bash
scripts/isaaclab_run.sh scripts/check_train_defaults.py logs/rsl_rl/g1_flat/<that run>
scripts/isaaclab_run.sh scripts/check_train_defaults.py --write-fixture tests/fixtures/train_defaults.json <run>
```

`scripts/smoke_test.sh` does the first step on every run.
