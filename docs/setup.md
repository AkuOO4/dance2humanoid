# Setting up a machine

This is how the project workstation was set up. No second machine has been set up from these steps yet, so expect
to fix things along the way, and please note what you had to change. Exact versions are in
[versions.md](../versions.md); `scripts/setup/check_env.sh` checks each item below without running anything heavy.

Which parts you need:

| To... | You need |
| --- | --- |
| train and evaluate on existing motions (`data/g1_motion/<clip>/motion.npz`) | 0–3 |
| process new videos (`scripts/process_clip.sh`) | 0–5 |
| use the web UI, the G1 Dance Studio (`scripts/studio.sh`) | 0–6 |
| run the unit tests only | 0, 7 |

From scratch, in order (each step's check is at its end):

```bash
sudo apt install git curl ffmpeg util-linux libegl1           # 1. host packages; plus the NVIDIA driver and uv
#                                                              2. Isaac Sim 6.0.1 + Isaac Lab 3.0.0-beta2, local.env
scripts/setup/fetch_third_party.sh                            # 3. tracker, ViMoS, SAM 3D Body
scripts/setup/check_env.sh host train && scripts/smoke_test.sh
#                                                              4. capture venvs and model files
scripts/setup/check_env.sh capture
#                                                              5. dance videos into data/raw/
scripts/studio.sh --background                                # 6. web UI at http://127.0.0.1:8765
```

## 0. Get the code

The repository has no shared remote yet. Clone it from wherever your team keeps it, or copy the folder (without
`third_party/`, `envs/`, `data/` and `logs/`, which are machine-specific and rebuilt by the steps below). Run every
command in this guide from the repository root.

## 1. Host

- Ubuntu 24.04 (22.04 should work for Isaac Sim but has not been tried), NVIDIA driver 595.x, an RTX GPU with at
  least 12 GB. Training with 4096+ environments and the capture models each use most of 12 GB, so one GPU job runs
  at a time (they queue on `logs/gpu.lock`).
- 32 GB RAM. Clips are limited to 4500 frames (150 s at 30 fps) because GVHMR holds every frame in memory.
- Disk: about 30 GB for `third_party/` (checkouts, venvs, model weights), plus Isaac Sim, plus 0.1–1 GB per
  training run.
- System packages: `git curl ffmpeg util-linux` (`flock`), `libegl1` (offscreen rendering for GMR and the QA
  renders), and [uv](https://docs.astral.sh/uv/) for the Python environments:

  ```bash
  sudo apt install git curl ffmpeg util-linux libegl1
  # uv: follow https://docs.astral.sh/uv/getting-started/installation/ , then check with: uv --version
  ```

- For the web UI: a systemd user session (`systemctl --user` works), which every normal desktop or SSH login has.

Check: `scripts/setup/check_env.sh host`.

## 2. Isaac Sim 6.0.1 and Isaac Lab 3.0.0-beta2

Install Isaac Sim 6.0.1 (the binary download, unpacked into a folder such as `~/isaacsim`) following NVIDIA's Isaac
Sim and Isaac Lab installation guides. Then check out Isaac Lab at branch `release/3.0.0-beta2`, commit
`af1bab4dc173`, link Isaac Sim into it and install:

```bash
git clone https://github.com/isaac-sim/IsaacLab.git ~/IsaacLab
cd ~/IsaacLab
git checkout af1bab4dc173                       # release/3.0.0-beta2
ln -s ~/isaacsim _isaac_sim                     # your Isaac Sim 6.0.1 folder
./isaaclab.sh --install
./isaaclab.sh -p -m pip show rsl-rl-lib         # must be 5.0.1; otherwise:
./isaaclab.sh -p -m pip install rsl-rl-lib==5.0.1
cd -
```

The rsl-rl version matters: `scripts/studio_rl/studio_runner.py` uses rsl-rl internals that change between
releases. The full package list of the working install is `versions/isaacsim-python-freeze.txt`.

Use a checkout of your own for this project. On the workstation the checkout is shared with another project,
which is why `ISAACLAB_PATH` is a setting and nothing here installs into the Isaac Sim Python.

Then tell the scripts where it is:

```bash
cp local.env.example local.env
# edit local.env:
#   ISAACLAB_PATH=~/IsaacLab
#   OMNI_KIT_ACCEPT_EULA=YES     only after you have read and accepted the NVIDIA Isaac Sim licence
```

`local.env` is read by `scripts/isaaclab_run.sh`, `train_clip.sh` and `check_env.sh`. A variable already set in the
environment wins. `local.env` is machine-specific and must not be committed.

## 3. Tracker and robot description

```bash
scripts/setup/fetch_third_party.sh            # tracker, ViMoS (GENMO, GVHMR, GMR), SAM 3D Body + MHR
scripts/setup/fetch_third_party.sh --dry-run  # what it would do
scripts/setup/fetch_third_party.sh tracker    # only the tracker
```

For the tracker it:

1. clones `Wenkai-Dong/whole_body_tracking` at `88b4d74e64d7` (a community Isaac Lab 3.0 port; the upstream
   BeyondMimic repository is archived);
2. creates the local branch `humanoid-rl/beta2` and applies `patches/wbt-beta2.patch` (the beta2 fixes and this
   project's evaluation changes);
3. downloads the G1 robot description (`unitree_description.tar.gz`, BeyondMimic's GCS bucket) and checks it
   against `versions/g1-assets.sha256`.

It never changes an existing checkout: a folder that is already there is only reported. Training loads the
tracker from source through `PYTHONPATH` (`scripts/isaaclab_run.sh`); it is not pip-installed.

The fork is a third-party repository that could disappear. If you need to rebuild without it, keep a mirror of
commit `88b4d74e64d7`; the patch applies to that commit only.

Check: `scripts/setup/check_env.sh host train`, then `scripts/smoke_test.sh` (about 5 minutes).

## 4. Capture and retargeting (only for new videos)

`fetch_third_party.sh` clones the code at the pinned commits. The environments and model files are separate steps,
because several model files need an account and a licence agreement.

### Python environments

Each tool has its own uv venv inside its checkout. The package lists in `versions/*-freeze.txt` were written with
`uv pip freeze` and leave out the editable installs, which are listed below.

```bash
V=third_party/ViMoS/retarget

# GENMO + GVHMR (Python 3.10, CUDA 12.1 wheels)
uv venv $V/GENMO/.venv --python 3.10
uv pip install --python $V/GENMO/.venv/bin/python -r versions/genmo-freeze.txt \
    --extra-index-url https://download.pytorch.org/whl/cu121
uv pip install --python $V/GENMO/.venv/bin/python --no-deps -e $V/GENMO -e $V/GENMO/third_party/GVHMR

# GMR (Python 3.10)
uv venv $V/GMR/.venv --python 3.10
uv pip install --python $V/GMR/.venv/bin/python -r versions/gmr-freeze.txt \
    --extra-index-url https://download.pytorch.org/whl/cu121
uv pip install --python $V/GMR/.venv/bin/python --no-deps -e $V/GMR

# SAM 3D Body (Python 3.12, CUDA 12.8 wheels)
S=third_party/sam3dbody
uv venv $S/.venv --python 3.12.9
grep -v -e '@ file://' -e '^-e ' versions/sam3dbody-freeze.txt > /tmp/sam3dbody-reqs.txt
uv pip install --python $S/.venv/bin/python -r /tmp/sam3dbody-reqs.txt \
    torch==2.8.0+cu128 torchvision==0.23.0+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
uv pip install --python $S/.venv/bin/python --no-deps -e $S/MHR
```

The SAM 3D Body freeze names local wheel files (`@ file://<repo>/...`). On the workstation they were downloaded by
hand; the lines above install the same versions from the PyTorch index instead. The SAM 3D Body code itself
(`$S/repo`) is not installed: `scripts/export_sam3dbody.py` adds it to `sys.path`.

These recipes reconstruct what was installed; they have not been replayed on a clean machine. If a pin no longer
resolves, `check_env.sh capture` tells you which environment fails to import.

### Model files

| File | Where it goes | Source |
| --- | --- | --- |
| SMPL-X v1.1 (`SMPLX_{NEUTRAL,MALE,FEMALE}.npz`) | `$V/GENMO/inputs/checkpoints/body_models/smplx/` and `$V/GMR/assets/body_models/smplx/` | smpl-x.is.tue.mpg.de (account, non-commercial licence) |
| SMPL v1.1.0 neutral (`SMPL_NEUTRAL.pkl`) | `$V/GENMO/inputs/checkpoints/body_models/smpl/` (GENMO's `download_assets.py --smpl-zip`) | smpl.is.tue.mpg.de (account, non-commercial licence) |
| GVHMR, ViTPose-H, HMR2, YOLOv8x | `$V/GENMO/inputs/checkpoints/{gvhmr,vitpose,hmr2,yolo}/` | huggingface.co/camenduru/GVHMR |
| GENMO `s050000.ckpt` (only for the GENMO fallback) | `$V/GENMO/inputs/checkpoints/` | Google Drive link in the ViMoS README (NVIDIA non-commercial licence) |
| SAM 3D Body (`model.ckpt`, `assets/mhr_model.pt`) | `$S/checkpoints/sam-3d-body-dinov3/` | huggingface.co/facebook/sam-3d-body-dinov3 (gated: request access, then `hf auth login`) |
| MoGe-2 (`model.pt`) | `$S/checkpoints/moge-2-vitl-normal/` | huggingface.co/microsoft/moge-2-vitl-normal |

SAM 3D Body's SMPL-X converter reads `$S/body_models/smplx/`. Link the GENMO copy there with relative links, so
the folder can move:

```bash
mkdir -p $S/body_models/smplx
for g in NEUTRAL MALE FEMALE; do
  ln -sfn ../../../ViMoS/retarget/GENMO/inputs/checkpoints/body_models/smplx/SMPLX_$g.npz $S/body_models/smplx/
done
```

(The links on the workstation are absolute; replacing them with the relative ones above does the same.)

The first SAM 3D Body run fetches the DINOv3 code through `torch.hub` into `$S/torch_home` (no weights).

Keep the licence-gated archives in `data/downloads/` (gitignored), never in git. Several of these files and tools
are non-commercial: see [data_policy.md](data_policy.md).

Check: `scripts/setup/check_env.sh capture`.

### Hands (Phase 3, optional)

`fetch_third_party.sh wilor dexurdf` clones WiLoR and dex-urdf. WiLoR also needs its venv
(`versions/wilor-freeze.txt`), its weights (`detector.pt`, `wilor_final.ckpt` from
huggingface.co/spaces/rolpotamias/WiLoR) and `MANO_RIGHT.pkl` in `third_party/WiLoR/mano_data/` (from
`mano_v1_2.zip`, mano.is.tue.mpg.de). Nothing in the pipeline uses them yet.

## 5. Dance videos

The Tatta adavu clips come from the Hugging Face dataset `vibhuti16/bharatnatyam_adavus` (CC BY-NC-ND 4.0;
non-commercial, no derivatives shared). Download it at the revision this project used. `process_clip.sh <clip>`
looks for `data/raw/hf_bharatnatyam_adavus/videos/<clip>.mp4`.

```bash
uv tool install huggingface_hub                 # provides the hf command, if you don't have it
hf download vibhuti16/bharatnatyam_adavus --repo-type dataset \
    --revision 2c4f81e260114f9015215c0f13188225c8533ca9 --local-dir data/raw/hf_bharatnatyam_adavus
```

Your own videos need no download step: upload them in the studio, or pass the path to `process_clip.sh`. Before
using anyone else's footage, read [data_policy.md](data_policy.md). It covers consent, licences and where outputs
may go, and every new clip gets a line in `metadata/clips.csv`. A usable video has one dancer, a fixed camera
and the whole body, feet included, in view, and is at most 150 s long.

## 6. G1 Dance Studio (web UI)

The studio is a local web page that runs the whole pipeline from a video, with a review after each step: video
cut, body capture, robot motion, training, and export. It calls the same scripts as steps 2–4, so those must
work first.

```bash
scripts/studio.sh --background      # first start creates envs/studio (FastAPI, uvicorn from studio/requirements.txt)
scripts/setup/check_env.sh studio   # systemd user session and the venv
```

Open http://127.0.0.1:8765 in a browser on the same machine. It listens on 127.0.0.1 only. From another computer,
use an SSH tunnel: `ssh -L 8765:127.0.0.1:8765 <this machine>`, then open the same address there. Stop it with
`scripts/studio.sh --stop`; jobs it started keep running. Its log is `logs/studio.log`.

A first dance: **New project**, upload a video, choose the start and end, and either approve each step yourself
or turn on **Auto-run**. On the RTX 4070 a 75 s clip takes about 45 min of body capture and 3 h of training to a
first usable policy. Clips made earlier with `process_clip.sh` can be brought in with **Import a processed clip**.
Full guide: [studio/README.md](../studio/README.md).

## 7. Development checks

```bash
uv venv envs/dev --python 3.12
uv pip install --python envs/dev/bin/python -r requirements-dev.txt
scripts/run_tests.sh        # unit tests, ruff, shellcheck: seconds, no GPU
```

`pre-commit install` adds ruff and shellcheck as commit hooks (`.pre-commit-config.yaml`).
