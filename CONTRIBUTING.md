# Contributing

Thanks for helping. Bug reports, fixes, documentation and support for setups other than the one tested
([README](README.md#supported-setup)) are all welcome.

## Before you start

- For anything larger than a small fix, open an issue first so we can agree on the approach.
- Setting up: [docs/setup.md](docs/setup.md). Code and docs changes that don't touch Isaac Lab can be checked on a
  machine without a GPU: create `envs/dev` from `requirements-dev.txt` and run `scripts/run_tests.sh`.

## Pull requests

1. Keep each pull request to one change, with tests where the code can be tested on the CPU (`tests/`).
2. Run `scripts/run_tests.sh` (pytest, ruff, shellcheck). It must pass.
3. If you changed the tracker patch, the training or evaluation scripts, or anything run in the Isaac Sim Python,
   also run `scripts/smoke_test.sh` on a GPU (about 5 minutes) and say in the pull request that it passed, on which
   GPU and driver.
4. Add a line to `CHANGELOG.md` under "Unreleased", and update the docs that describe what you changed.

Style: ruff settings are in `pyproject.toml` (line length 120). Scripts that run in the GMR or GENMO venvs must work
on Python 3.10. Shell scripts start with `set -euo pipefail` and pass shellcheck.

## Data and privacy

The pipeline works on videos of real people, so contributions follow [docs/data_policy.md](docs/data_policy.md):

- Never commit or attach dance videos, motions, checkpoints, exported policies, body models or consent records.
  `.gitignore` excludes most of them; check `git status` before you commit.
- Don't post footage, screenshots or renders of a person in issues or pull requests unless you have their
  permission, and never of children. Robot-only renders and logs are usually enough to show a problem.
- Model files under non-commercial or no-redistribution licences (SMPL-X, GENMO, GVHMR, MoGe-2 weights and others in
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)) must not be added to the repository.

## Licence of contributions

By contributing, you agree that your contribution is released under the repository's [MIT licence](LICENSE).

Much of the existing code was written with an AI assistant. Contributions made with AI tools are welcome too, as
long as you have reviewed and tested them yourself.

## Conduct

Everyone taking part is expected to follow the [code of conduct](CODE_OF_CONDUCT.md).
