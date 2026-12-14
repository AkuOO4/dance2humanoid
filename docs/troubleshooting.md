# Troubleshooting

Problems seen on the project workstation, and what fixed them. First run `scripts/setup/check_env.sh`: it names
most setup problems directly.

## Setup and launch

| Symptom | Cause and fix |
| --- | --- |
| `ISAACLAB_PATH is not set to an Isaac Lab checkout` | Copy `local.env.example` to `local.env` and set `ISAACLAB_PATH` ([setup.md](setup.md)). |
| `OMNI_KIT_ACCEPT_EULA is not YES` | Headless runs cannot answer Isaac Sim's licence prompt. Read the NVIDIA licence; if you accept it, set `OMNI_KIT_ACCEPT_EULA=YES` in `local.env`. |
| `[WARNING] _isaac_sim is present but _isaac_sim/setup_conda_env.sh is missing` | Printed by `isaaclab.sh` for a binary Isaac Sim install. Harmless. |
| `tracker working tree differs from patches/wbt-beta2.patch` (`check_env.sh`) | Someone edited the tracker without regenerating the patch, or the patch was updated without re-applying it. Compare with `git -C third_party/whole_body_tracking diff`; see "Changing the tracker" in [training.md](training.md). |
| pytest fails with `Error while loading plugin "pytest11"` ... `No module named 'lark'` | A sourced ROS setup puts its pytest plugins on `PYTHONPATH`. Run the tests through `scripts/run_tests.sh`, which clears it. |
| GMR's viewer does not open, or crashes on a locked or remote session | It needs a display with a monitor. Use `scripts/gmr_retarget_headless.py` (EGL offscreen), as `process_clip.sh` does. |
| WiLoR fails to unpickle `detector.pt` | It needs `dill`, which is not in WiLoR's `requirements.txt` (`versions/wilor-freeze.txt` has it). |

## Capture and retargeting

| Symptom | Cause and fix |
| --- | --- |
| `has N frames; split it into clips of at most 4500 frames` | GVHMR holds every frame in RAM (about 1.7 GB per 1000 frames at 1080p). A 405 s video used 21 GB and the out-of-memory killer took VS Code down with it. Split the video. |
| The robot's feet float or sink, or the ankles sit at their limits | Check that the clip was processed with leg scaling (`GMR_SCALE=leg`, the default) and with toe levelling and grounding in `sam3d_to_world.py` switched on (`LEVEL_FEET=1 GROUND=1`). Check `data/g1_motion/<clip>/report.md`. |
| The robot faces away from the camera | `GMR_FLIP=1 scripts/process_clip.sh <clip>` (turns the dancer by 180°). Delete `data/g1_motion/<clip>/` first, since finished steps are skipped. |
| A saree hides the knees and the legs come out wrong | Not fixable in the capture; choose clips where the knees are visible. |

## Training

| Symptom | Cause and fix |
| --- | --- |
| `motion check failed` before training | Read `logs/train_clip_<run>.log`. `frame rate` means the npz was not written at 50 fps (`csv_to_npz.py --output_fps 50`). `joint order` means it was made with another robot config: re-run `csv_to_npz.py`. `pelvis upright` with a low value means the quaternions are wxyz instead of xyzw. |
| CUDA out of memory | Fewer environments (the 4th argument). `train_clip.sh` already retries with 8192, then 4096. Another program on the GPU (another Isaac Sim, a capture job) also counts; GPU jobs from these scripts queue on `logs/gpu.lock`, other programs do not. |
| Hydra error `mismatched input '<EOF>'` | An empty override reached `train.py` or `eval_policy.py`. Quote overrides with brackets (`'agent.actor.hidden_dims=[256,256]'`). `eval_run.sh` used to pass an empty override for default-network runs; fixed 2026-12-12. |
| A warm-started run stays at very short episodes | The starting policy explores too little for the new clip (a fast 75 s web clip started from a Tatta policy: action std 0.17). Train from scratch, or use the studio runner with `STUDIO_RESET_STD` ([training.md](training.md)). |
| Training metrics look worse than the evaluation | Expected: training includes exploration noise and pushes; the evaluation has neither. |
| A run folder is missing `run_manifest.json` | The run started before 2026-12-12, or `run_manifest.py` failed: see `logs/train_clip_<run>.log`. |

## Evaluation and playback

| Symptom | Cause and fix |
| --- | --- |
| No window opens for `play.py` | Isaac Lab 3.0 runs headless unless asked: add `--viz kit`. |
| A checkpoint fails to load with size mismatches | The run used other network sizes. Add the overrides from `python3 scripts/studio_rl/net_args.py <run folder>`. |
| A fall reported right at the start of a clip | Isaac Lab 3.0.0-beta2 can report stale body poses for a step after a reset (isaac-sim/IsaacLab#8662). `eval_policy.py` ignores fall checks for the first 3 steps; other tools may not. |
| The first frame of `rollout.mp4` is black | Renderer warm-up. Cosmetic. |
| No `rollout_vs_source.mp4` | The source video was not found: set `SOURCE_VIDEO=<mp4>`. |

## G1 Dance Studio

| Symptom | Cause and fix |
| --- | --- |
| Changes to `studio/*.py` have no effect | Restart the server: `scripts/studio.sh --stop`, then `scripts/studio.sh --background`. Running jobs keep going. |
| A GPU step is refused, naming other programs | They hold too much GPU memory. Close them or wait. |
| A step failed | The step shows the end of its log with the error lines marked; the full log is `data/studio/<name>/jobs/<step>.log`. |
