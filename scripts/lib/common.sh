# shellcheck shell=bash
# Shared helpers for the shell scripts in scripts/. Source it; it defines functions only.

# load_local_env <file>: read KEY=VALUE lines (machine-specific settings, see local.env.example) into the
# environment. The file is parsed, not executed. A variable already set in the environment wins over the file,
# blank lines and lines starting with # are skipped, surrounding double quotes are removed and a leading ~ becomes
# $HOME.
load_local_env() {
  local file=$1 key val
  [ -f "$file" ] || return 0
  while IFS='=' read -r key val || [ -n "$key" ]; do
    [[ $key =~ ^[A-Z_][A-Z0-9_]*$ ]] || continue
    [ -n "${!key+x}" ] && continue
    val=${val%$'\r'}
    val=${val%\"}
    val=${val#\"}
    val=${val/#\~/$HOME}
    export "$key=$val"
  done < "$file"
}

# require_isaaclab: check ISAACLAB_PATH and OMNI_KIT_ACCEPT_EULA (after load_local_env), or exit with a hint.
require_isaaclab() {
  if [ -z "${ISAACLAB_PATH:-}" ] || [ ! -x "$ISAACLAB_PATH/isaaclab.sh" ]; then
    echo "ISAACLAB_PATH is not set to an Isaac Lab checkout (a folder with isaaclab.sh): '${ISAACLAB_PATH:-}'." >&2
    echo "Set it in local.env (copy local.env.example) or in the environment; see docs/setup.md." >&2
    exit 2
  fi
  if [ "${OMNI_KIT_ACCEPT_EULA:-}" != YES ]; then
    echo "OMNI_KIT_ACCEPT_EULA is not YES. Read the NVIDIA Isaac Sim licence agreement; if you accept it, set" >&2
    echo "OMNI_KIT_ACCEPT_EULA=YES in local.env (headless runs cannot answer the licence prompt). See docs/setup.md." >&2
    exit 2
  fi
}
