#!/usr/bin/env bash
# CPU-only checks (Tier 1): unit tests, Python lint, shell lint. Needs no GPU, Isaac Sim or third-party checkouts
# (the tracker tests are skipped without third_party/whole_body_tracking). Takes a few seconds.
#
# Usage: scripts/run_tests.sh [pytest args]
# Setup once: uv venv envs/dev --python 3.12 && uv pip install --python envs/dev/bin/python -r requirements-dev.txt
#
# PYTHONPATH is cleared: a sourced ROS setup puts its own pytest plugins on it, which fail to load here.
# The GPU end-to-end check is scripts/smoke_test.sh.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
cd "$R"
PY=${DEV_PYTHON:-$R/envs/dev/bin/python}
if [ ! -x "$PY" ]; then
  echo "No dev environment at $PY. Create it with:" >&2
  echo "  uv venv envs/dev --python 3.12 && uv pip install --python envs/dev/bin/python -r requirements-dev.txt" >&2
  exit 2
fi
BIN=$(dirname "$PY")
unset PYTHONPATH

echo "== pytest"
"$PY" -m pytest "$@"
echo "== ruff"
"$BIN/ruff" check .
echo "== shellcheck"
"$BIN/shellcheck" -S warning -x scripts/*.sh scripts/lib/*.sh scripts/setup/*.sh
echo "All checks passed."
