#!/usr/bin/env bash
# Run a Python script with Isaac Lab 3.0.0-beta2 / Isaac Sim 6.0.1 (versions.md), with the BeyondMimic tracking
# port on PYTHONPATH. Nothing is installed into the Isaac Sim Python, so an Isaac Lab install shared with other
# projects is left untouched.
#
# Settings, from the environment or from local.env at the repository root (copy local.env.example):
#   ISAACLAB_PATH          Isaac Lab checkout (the folder with isaaclab.sh). Required.
#   OMNI_KIT_ACCEPT_EULA   YES, once you have read and accepted the NVIDIA Isaac Sim licence. Required.
#   WANDB_MODE             default disabled (W&B needs approval as an external service; versions.md).
#
# Usage: scripts/isaaclab_run.sh <script.py | -c "code"> [args...]
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=lib/common.sh
. "$PROJECT_ROOT/scripts/lib/common.sh"
load_local_env "$PROJECT_ROOT/local.env"
require_isaaclab
WBT_SOURCE="$PROJECT_ROOT/third_party/whole_body_tracking/source/whole_body_tracking"

export PYTHONPATH="$WBT_SOURCE${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE="${WANDB_MODE:-disabled}"

exec "$ISAACLAB_PATH/isaaclab.sh" -p "$@"
