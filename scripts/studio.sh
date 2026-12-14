#!/usr/bin/env bash
# Start the G1 Dance Studio (studio/server.py): a web UI that takes a dance video through body capture, G1
# retargeting, policy training and export, with a review step between each. Open http://127.0.0.1:8765 on this
# machine (it listens on 127.0.0.1 only; for another computer use an SSH tunnel: ssh -L 8765:127.0.0.1:8765 <host>).
#
# The first start creates its venv (envs/studio: FastAPI + uvicorn, pinned in studio/requirements.txt).
# Jobs started from the studio run in their own systemd scopes, so stopping or restarting the studio does not stop them.
#
#   scripts/studio.sh               run in this terminal (Ctrl+C stops the studio, not its jobs)
#   scripts/studio.sh --background  run detached in the systemd user scope g1-studio (log: logs/studio.log)
#   scripts/studio.sh --stop        stop the detached studio
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
PY=$R/envs/studio/bin/python
PORT=${STUDIO_PORT:-8765}
if [ ! -x "$PY" ]; then
  uv venv "$R/envs/studio" --python 3.12 -q
  uv pip install -q --python "$PY" -r "$R/studio/requirements.txt"
fi
case "${1:-}" in
  --background)
    if systemctl --user is-active --quiet g1-studio.scope; then echo "already running: http://127.0.0.1:$PORT"; exit 0; fi
    setsid nohup systemd-run --user --scope --unit=g1-studio -p MemoryMax=4G "$PY" "$R/studio/server.py" \
      >> "$R/logs/studio.log" 2>&1 < /dev/null &
    sleep 3
    systemctl --user is-active --quiet g1-studio.scope || { echo "did not start; see logs/studio.log" >&2; exit 1; }
    echo "G1 Dance Studio: http://127.0.0.1:$PORT  (log: logs/studio.log; stop: scripts/studio.sh --stop)" ;;
  --stop)
    systemctl --user stop g1-studio.scope && echo "stopped (its jobs keep running)" ;;
  "")
    exec "$PY" "$R/studio/server.py" ;;
  *)
    echo "usage: scripts/studio.sh [--background | --stop]" >&2; exit 2 ;;
esac
