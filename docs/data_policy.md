# Data, licences and sharing

This page describes how this project handles dance videos and everything made from them, and what to watch for
when you run the pipeline on your own data. It is not legal advice. Check the terms of each source yourself before
you share anything made from it, and before any commercial use.

## What the data is

| Data | Source | Terms | In this repository? |
| --- | --- | --- | --- |
| Adavu clips (24) | Hugging Face dataset `vibhuti16/bharatnatyam_adavus` | CC BY-NC-ND 4.0; the dataset does not say where its videos come from | No. [setup.md](setup.md) step 5 downloads them to `data/raw/hf_bharatnatyam_adavus/` |
| Clip list | this project | MIT, like the rest of the repository | `metadata/clips.csv`: source, licence and notes per clip, no video |
| The web dance video behind the README results | YouTube | used with the permission of its dancer and channel; not redistributed | No |
| Body models (SMPL-X, SMPL, MANO) | MPI (registration) | non-commercial research; no redistribution | No. Each user registers and downloads them |

The videos show identifiable people, so treat them, and anything that shows or reproduces their movement, as
personal data. Some clips in the adavu dataset show children (marked in `metadata/clips.csv`); this project keeps
everything made from those clips private.

## What counts as derived data

Everything downstream of a video is derived from it, and from the body models:

```
video → SMPL-X motion (data/body_motion) → G1 motion (data/g1_motion: csv, npz) → policy checkpoints
      → exported ONNX policy (embeds the whole reference motion) → rollout videos, export zips
```

An exported policy is not "just weights": its ONNX file contains the clip's joint and body trajectories. Share a
policy only where you could share the motion.

The Hugging Face clips are under CC BY-NC-ND: no commercial use, and adapted material (which includes motions,
policies and videos made from them) may not be distributed. Keep everything made from them to yourself. For a video
used with permission, the permission covers what was asked for; check its scope before you show results.

## Rules for this repository

- **Nothing from `data/`, `logs/` or `third_party/` goes into git.** `.gitignore` excludes them, along with
  `*.npz`, `*.pkl`, `*.pt`, `*.ckpt`, `*.onnx` and `*.zip`. Check `git status` before each commit.
- The one exception is `docs/media/`, the images on the README: robot-only renders of a policy trained on the web
  clip above, and studio screenshots in which the dancer's video is reduced to a few blurred colours and project
  names are replaced. No image is made from the Hugging Face clips. How they were made:
  [media/README.md](media/README.md).
- Consent records and contact details of dancers or channels never go into git; keep them where your organisation
  keeps personal data. `.gitignore` already excludes `metadata/web_candidates.csv`, the file this project used.
- `local.env` holds machine paths and the licence acceptance of that machine; it is gitignored.
- No external services for data or runs by default. W&B is disabled (`WANDB_MODE=disabled` in
  `scripts/isaaclab_run.sh`), and the tracker's W&B upload paths (`csv_to_npz.py --output_name`, `upload_npz.py`)
  are not used. Do not upload other people's clips, motions or policies to Hugging Face, cloud drives or AI
  services without their permission.
- The studio's export zip carries a README with the source, the licence notes and these rules. Keep it with the
  zip.
- New clips: record source, licence and consent before processing them. Prefer your own recordings of consenting
  dancers, which avoid most of these questions.
- Deleting a source: remove the clip and its derived folders (`data/{gvhmr,sam3dbody,body_motion,g1_motion}/<clip>/`,
  `data/studio/<clip>/`) and any runs trained on it (`logs/rsl_rl/g1_flat/*_<run>/`, found from each run's
  `params/env.yaml`).

## Tool licences

Several tools and models in the pipeline are non-commercial or copyleft (GENMO, GVHMR, WiLoR, MoGe-2 weights,
SMPL-X, ultralytics AGPL). See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md). They allow research use;
check their terms before any commercial use of the pipeline or its outputs.
