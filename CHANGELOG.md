# Changelog

Versions follow [Semantic Versioning](https://semver.org/) once the first release is tagged: the major version
changes when a run folder, motion file or command-line interface stops being compatible, the minor version for new
features, the patch version for fixes. Each release records the Isaac Lab, tracker and rsl-rl versions it was
tested with ([versions.md](versions.md)). Until then, everything is under "Unreleased".

## Unreleased

Planned as 0.1.0; not tagged yet.

### Added
- Phases 4–5 (2026-11-20 to 2026-12-12): training and evaluation scripts
  (`train_clip.sh`, `eval_run.sh`, `eval_policy.py`), arm retargeting (`gmr_arms.py`), the G1 Dance Studio web UI
  (`studio/`, `scripts/studio.sh`) with training settings, stop early and the failure timeline
  (`scripts/studio_rl/`).
- Root README and `docs/` (setup, training, architecture, troubleshooting, data policy); `THIRD_PARTY_NOTICES.md`.
- `local.env` / `local.env.example`: `ISAACLAB_PATH` and the Isaac Sim licence acceptance are settings, no longer
  hardcoded (`scripts/lib/common.sh`).
- `scripts/setup/fetch_third_party.sh` (pinned checkouts, patch, G1 assets with checksums) and
  `scripts/setup/check_env.sh`.
- `scripts/run_manifest.py`: every training run records code, tracker, Isaac Lab, motion checksum, GPU and
  arguments in `run_manifest.json` (plus `git/humanoid_rl.diff` for uncommitted changes).
- `check_motion.py` checks the npz frame rate against the 50 Hz policy, the joint order and the tracked bodies;
  `train_clip.sh` runs it before training.
- `train_clip.sh` and `eval_run.sh`: `TASK` and `DEVICE` settings, usage messages, argument checks.
- Tests: CPU unit tests (`tests/`, `scripts/run_tests.sh`, ruff, shellcheck, GitHub Actions workflow) and a GPU
  smoke test (`scripts/smoke_test.sh`); `scripts/check_train_defaults.py` with a recorded fixture.
- `versions/sam3dbody-freeze.txt`, `versions/g1-assets.sha256`.
- Open-source release files: MIT `LICENSE`, `CONTRIBUTING.md`, `SECURITY.md`, `CODE_OF_CONDUCT.md`,
  `CITATION.cff`, GitHub issue and pull request templates, and a licence badge on the README.

### Changed
- `studio/pipeline.py` split: training options in `studio/train_options.py`, job scopes in `studio/scopes.py`.
- `scripts/train_set_a.sh` moved to `scripts/archive/` (the Set A queue of 2026-11-20).
- Freeze files and scripts no longer contain absolute home-directory paths.
- `versions.md`: Isaac Lab 3.0.0-beta2 is the supported version; the GA upgrade is an open decision.
- README: a G1 Dance Studio section (what it does, how to start it, its five steps), and a quick start that works
  on a new machine. A visual front page: an animated render of a trained policy dancing, a six-pose lineup, the
  headline results and studio screenshots (`docs/media/`, provenance in `docs/media/README.md`).
- `scripts/render_showcase.py`: studio-lit MuJoCo renders of a policy rollout or a reference motion (video, or a
  lineup of poses in one scene). `eval_policy.py --save_states` records the rollout it plays back. `docs/setup.md`: an in-order overview, getting the code, host package and Isaac Lab commands,
  downloading the dance videos, and a fuller studio section.

- README images anonymised further: the dancer's side of the studio screenshots is reduced to an 8×6 pixel
  average, thumbnails are blurred more, and the clip's name is no longer shown or mentioned.
- Internal records stay out of git: `metadata/web_candidates.csv` (consent records), `docs/internal/` and the
  requirements document are gitignored. Examples use a placeholder clip (`my_dance`) instead of dataset clips.
- `docs/data_policy.md`, `THIRD_PARTY_NOTICES.md` and the export bundle's README are written for public use.
  The notices now list the MoGe-2 weights (CC BY-NC-SA 4.0) and the G1 descriptions (Unitree, BSD-3-Clause),
  correct the tracker's licence file (`LICENCE`, MIT) and carry the notices for the code in the tracker patch.
- MoGe-2 is downloaded from `microsoft/moge-2-vitl-normal` (the old `Ruicheng/` repository no longer holds the
  weights); its checksum is recorded in `versions.md`.
- `fetch_third_party.sh` no longer offers `extras` (NLF and CameraHMR, used only in a one-off model comparison).
- `versions.md` no longer lists paths of the development machine.

### Fixed
- `eval_run.sh` passed an empty Hydra override for runs with the default network, so their evaluation failed
  (found by the smoke test).

## Phase history (before the changelog)

| Date | Change |
| --- | --- |
| 2026-11-20 | Phase 4: fix G1 ankle saturation, add per-clip pipeline and reports |
| 2026-11-20 | Phase 2: merge SAM 3D Body with GVHMR gravity and foot contacts |
| 2026-11-20 | Phase 1: record clip metadata for the Hugging Face adavu dataset |
| 2026-11-04 | Phase 0: install SMPL and MANO, render GENMO overlay, run WiLoR demo |
| 2026-11-03 | Phase 0: record full training and playback results on the sample clip |
| 2026-11-02 | Phase 0: retarget the sample clip without a display; record model files |
| 2026-10-30 | versions: record kernel 7.0 / driver 595 after reboot |
| 2026-10-28 | Phase 0: native toolchain setup and BeyondMimic port for Isaac Lab 3.0 beta2 |
