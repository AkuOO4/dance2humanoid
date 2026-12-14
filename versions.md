# Toolchain versions (Phase 0)

Recorded 2026-10-28 on the project workstation, updated 2026-12-12. Full package lists for each environment are
in [`versions/`](versions/). Third-party repos live in `third_party/` (gitignored) at the commits below;
`scripts/setup/fetch_third_party.sh` clones them at these commits and `scripts/setup/check_env.sh` checks them.
Setup steps: [docs/setup.md](docs/setup.md).

## Host

| Item | Version |
| --- | --- |
| OS | Ubuntu 24.04.5 LTS, kernel 7.0.0-42-generic |
| GPU | NVIDIA GeForce RTX 4070, 12 GB |
| NVIDIA driver | 595.99.02 (open kernel module) |
| CPU / RAM | Intel i9-12900K / 32 GB |
| uv | 0.11.32 (Python 3.10.20 via `uv python install`) |
| ffmpeg | 6.1.1 |

On 2026-10-28 an apt run outside this project moved the machine from driver 590.48.01 / kernel 6.17 to the
versions above. Training was smoke-tested on the old driver. Policy playback with video recording was rechecked on
2026-10-30 on the new kernel and driver, and it renders correctly.

## Simulation and training

| Component | Version | Location |
| --- | --- | --- |
| Isaac Sim | 6.0.1 (`6.0.1-rc.7+release.42383.32955d8d`), binary install | linked from the Isaac Lab checkout (`_isaac_sim`) |
| Isaac Lab | 3.0.0-beta2 (`release/3.0.0-beta2` @ `af1bab4dc173`) | `ISAACLAB_PATH` in `local.env` |
| Isaac Sim Python | 3.12.13; torch 2.10.0+cu128, rsl-rl-lib 5.0.1, wandb 0.28.1, mujoco 3.8.1, mujoco-warp 3.8.1, newton 1.2.1 | `versions/isaacsim-python-freeze.txt` |
| BeyondMimic tracker | Wenkai-Dong Isaac Lab 3.0 port, `compat/isaaclab-3.0.0-rsl-rl-5.4.2` @ `88b4d74e64d7` + `patches/wbt-beta2.patch` | `third_party/whole_body_tracking` |
| G1 robot description | `unitree_description.tar.gz` from the BeyondMimic GCS bucket (README link); sha256 of the 69 G1 files in `versions/g1-assets.sha256` | port `assets/` |

On the development machine this Isaac Sim / Isaac Lab install is shared with another project, so this project installs nothing into it. Run all
Isaac scripts through `scripts/isaaclab_run.sh`. It reads `ISAACLAB_PATH` and `OMNI_KIT_ACCEPT_EULA` from
`local.env` (machine-specific, gitignored; template `local.env.example`), adds the tracker to `PYTHONPATH` and sets
`WANDB_MODE=disabled`.

**Supported version: Isaac Lab 3.0.0-beta2.** All results in this repository were produced on it. Known issue:
body poses can read stale for a step after a reset (isaac-sim/IsaacLab#8662); `scripts/eval_policy.py` ignores
fall checks for the first 3 steps after a reset. Moving to Isaac Lab 3.0.0 GA and Isaac Sim 6.2 (with the fix
from PR #8780) is an open decision: it means a separate Isaac Lab checkout (the current one
is shared), re-checking the tracker patch, and retraining or re-evaluating the baseline clips to compare.

## Video and retargeting environments (uv venvs)

| Environment | Repo @ commit | Python / key packages | Freeze |
| --- | --- | --- | --- |
| GENMO (video → SMPL-X) | AKCIT-RL/GENMO @ `46ab3c3062e6` (ViMoS submodule), GVHMR @ `088caff492aa` | 3.10.20; torch 2.3.0+cu121, pytorch3d 0.7.6, numpy 1.23.5, ultralytics 8.2.42 | `versions/genmo-freeze.txt` |
| GMR (SMPL-X → G1) | AKCIT-RL/GMR @ `82240fc26e3d` (ViMoS submodule) | 3.10.20; torch 2.3.0+cu121, mujoco 3.17.0 | `versions/gmr-freeze.txt` |
| WiLoR (hand pose) | rolpotamias/WiLoR @ `fcb911312a38` | 3.10.20; torch 2.3.0+cu121, numpy 1.23.5, ultralytics 8.1.34, dill 0.4.1 (`detector.pt` unpickles with it; not in `requirements.txt`) | `versions/wilor-freeze.txt` |
| dex-retargeting (hand retargeting) | PyPI `dex-retargeting`; dexsuite/dex-urdf @ `f5e7132f2210` | 3.12.3; torch CPU, pinocchio 4.1.0, numpy 2.x | `versions/dexretarget-freeze.txt` |
| SAM 3D Body (video → body pose, Phase 2) | facebookresearch/sam-3d-body @ `b5c765a0d89d`; facebookresearch/MHR @ `85fc2cbaf77f` | 3.12.9; torch 2.8.0+cu128 | `versions/sam3dbody-freeze.txt` |
| Dev tools (tests, lint) | – | 3.12; pytest, ruff, shellcheck | `requirements-dev.txt` (`envs/dev`) |

ViMoS itself is at `AKCIT-RL/ViMoS` `dev` @ `4e48860f8915`. Only the `retarget/GENMO` and `retarget/GMR` submodules
are initialised.

## Model files and checkpoints

| File | Source | Check |
| --- | --- | --- |
| `s050000.ckpt` (GENMO, 5.5 GB) | Google Drive link in the ViMoS README | sha256 `3c78abf4f708a35038a93b2379b812576763aea3f3b8c3299abf2510975c4b0c`; zip CRC OK |
| `models_smplx_v1_1.zip` (SMPL-X v1.1, 870 MB) | smpl-x.is.tue.mpg.de | zip CRC OK; NPZ files installed for GENMO and GMR |
| ViTPose-H, GVHMR, HMR2, YOLOv8x | `huggingface.co/camenduru/GVHMR` | sha256 matches Hugging Face |
| `t5-3b` text encoder (11 GB) | Hugging Face `t5-3b`, cached in `retarget/GENMO/hf_cache` | loads (1.24B encoder parameters) |
| WiLoR `detector.pt`, `wilor_final.ckpt` | `huggingface.co/spaces/rolpotamias/WiLoR` | sha256 matches Hugging Face |
| `SMPL_python_v.1.1.0.zip` (SMPL v1.1.0, 331 MB) | smpl.is.tue.mpg.de | sha256 `87c9e6cb1dddad79cf3b8b01760e240a9cd0c29d7ff14eda30fb07e3bd430c27`; zip CRC OK; neutral model installed as GENMO `body_models/smpl/SMPL_NEUTRAL.pkl` by `download_assets.py --smpl-zip` |
| `mano_v1_2.zip` (MANO v1.2, 175 MB) | mano.is.tue.mpg.de | sha256 `50976831790ea9657d8110e0c94e50e90eaf35cd76169f0b27e5d32f3fcd951f`; zip CRC OK; `MANO_RIGHT.pkl` installed in WiLoR `mano_data/` |
| SAM 3D Body `model.ckpt`, `assets/mhr_model.pt` | `huggingface.co/facebook/sam-3d-body-dinov3` (gated) | in `third_party/sam3dbody/checkpoints/`; checksums not recorded |
| MoGe-2 `model.pt` (focal length for SAM 3D Body) | `huggingface.co/microsoft/moge-2-vitl-normal` (moved from `Ruicheng/moge-2-vitl-normal`) | in `third_party/sam3dbody/checkpoints/moge-2-vitl-normal/`; sha256 `280741fd09bc3f403ccff9967784c2a391b52d2c0742ae3efdb21d9f90cc1a01` (matches Hugging Face, 2026-12-14) |

WiLoR (Phase 3 demo only) is checked out at the pinned commit on the development machine, but its weights, venv and
MANO file are not installed at the moment (`docs/setup.md`, Hands).

The licence-gated archives are kept in `data/downloads/` (gitignored).

GENMO writes `hmr4d_results.pt` (the SMPL-X motion) before its SMPL-based overlay render, and `video_to_robot.py`
skips GENMO when that file exists. To re-render only the overlay, run `scripts/demo/demo_text.py` from the GENMO
folder with the same arguments `video_to_robot.py` passes; it reuses the cached results. GMR's on-screen viewer
needs a display with a monitor; on a locked or headless session, run `scripts/gmr_retarget_headless.py` with the GMR
venv instead. It does the same retargeting with an offscreen EGL preview. GMR's `batch_gmr_pkl_to_csv.py` then
writes the CSV.

## Licences

| Item | Terms |
| --- | --- |
| SMPL-X, SMPL, MANO body models | Non-commercial scientific research only; no redistribution |
| GENMO code and `s050000.ckpt` | NVIDIA License, non-commercial use only |
| GVHMR | Educational, research and non-profit use only; modifications must be open source |
| WiLoR | CC BY-NC-ND 4.0 |
| ultralytics (YOLO, used by GENMO and WiLoR) | AGPL-3.0 |
| GMR, whole_body_tracking, dex-retargeting, dex-urdf | MIT |
| SAM 3D Body code and weights | SAM License |
| MHR | Apache-2.0 |
| DINOv3 code (fetched by SAM 3D Body) | DINOv3 License |
| Isaac Lab, rsl-rl-lib | BSD-3-Clause |
| Isaac Sim | NVIDIA Isaac Sim licence |
| Hugging Face adavu dataset (`vibhuti16/bharatnatyam_adavus`) | CC BY-NC-ND 4.0 |

Several components are non-commercial. Check their terms before any commercial use of the
pipeline or its outputs. Full list: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md);
handling of data and outputs: [docs/data_policy.md](docs/data_policy.md).

## Deviations from the original plan

- **No Ubuntu 22.04, no Docker.** Everything runs natively on Ubuntu 24.04: one uv venv per tool, plus the
  existing Isaac Sim install.
- **Isaac Lab 3.0.0-beta2 / Isaac Sim 6.0.1 instead of Isaac Lab 2.1 / Isaac Sim 4.5.** BeyondMimic's upstream repo is
  archived. We use a community Isaac Lab 3.0 port, patched for beta2 (`patches/wbt-beta2.patch`).
- **Isaac Lab 3.0 uses xyzw quaternions.** The GMR CSV is already xyzw, and the patched `csv_to_npz.py` passes it
  through. Check every motion with `scripts/check_motion.py`.
- **W&B is disabled** pending approval of the external service. Motions are local `.npz` files and training logs to TensorBoard.
- **Isaac Lab 3.0.0-beta2 stayed for Phase 5.** The plan was to move to Isaac Lab 3.0.0 GA + Isaac Sim 6.2 (past
  PR #8780) before Phase 5. All Phase 5 training ran on beta2 instead, with the stale-pose issue handled in
  evaluation; the upgrade is now an open decision (above).
- **Phase 2 uses SAM 3D Body + GVHMR**, with GENMO as the fallback, instead of GENMO / GVHMR.

## Phase 0 results (2026-11-03)

Sample clip: GVHMR's `tennis.mp4`, re-encoded to 30 fps (313 frames). GENMO → `hmr4d_results.pt`; GMR (headless) →
312-frame G1 CSV; `csv_to_npz.py` → 519-frame npz at 50 fps. `scripts/check_motion.py` passes on both the CSV and the npz.

| Step | Result |
| --- | --- |
| Training | `Tracking-Flat-G1-v0`, 4096 envs, 30,000 iterations in 12 h 11 min (about 1.46 s per iteration) |
| Final iteration | mean reward 36.5; episode length 500 (the maximum); 98.9% of episodes end on the time limit |
| Tracking error (final iteration) | body position 7.6 cm (anchor-relative, mean over bodies); body rotation 0.14 rad; anchor position drift 0.19 m; joint position 0.58 rad (L2 norm over 29 joints) |
| Playback | `model_29999.pt`, 1 env, headless; exit 0; 519-frame 1280×720 video at 50 fps. The robot stays upright and follows the clip. Frame 0 is black (renderer warm-up). |
| Export | `exported/policy.onnx` and `policy.pt`. The ONNX passes `onnx.checker`: inputs `obs` [1, 160] and `time_step` [1, 1]; outputs `actions` [1, 29] plus the reference motion. Metadata includes joint names, default pose, stiffness, damping and action scale. |
| Shared Isaac install | Isaac Lab working tree clean; Isaac Sim Python package list identical to `versions/isaacsim-python-freeze.txt` |
| GENMO overlay (2026-11-04) | `2_global.mp4` and `3_incam_global_horiz.mp4` (1624×720, 313 frames) rendered from the cached results; `hmr4d_results.pt` unchanged (sha256 checked). The global-frame body follows the player. |
| WiLoR demo (2026-11-04) | `demo.py --save_mesh` on the 8 bundled images, EGL offscreen; exit 0; 8 overlays and 45 hand meshes, aligned with the hands |

The run is `logs/rsl_rl/g1_flat/2026-11-02_18-14-38_phase0_sample` (gitignored).

**Still open:** the play camera crops the robot's upper torso. This is cosmetic; adjust `viewer.eye` / `lookat` in
`tracking_env_cfg.py` if needed.
