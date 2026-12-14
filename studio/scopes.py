"""Background jobs of the G1 Dance Studio, each in its own systemd user scope.

A scope outlives the studio server and VS Code, and its MemoryMax keeps an out-of-memory job from taking them down.
The job's output goes to a log file and its exit code to a file, so the server can be restarted at any time and
still find out how a job ended.
"""

from __future__ import annotations

import subprocess
import threading
import time
from pathlib import Path

# Runs "$@" with output appended to $log, and writes the exit code to $ex.
WRAPPER = ('log=$1; ex=$2; shift 2; echo "== $(date -Is) studio job: $*" >> "$log"; "$@" >> "$log" 2>&1; rc=$?; '
           'echo "== $(date -Is) studio job exit $rc" >> "$log"; echo $rc > "$ex"')

_unit_cache: dict[str, tuple[float, bool]] = {}


def unit_active(unit: str) -> bool:
    """Whether the scope <unit>.scope still runs (cached for 2 s)."""
    c = _unit_cache.get(unit)
    if c and time.time() - c[0] < 2:
        return c[1]
    r = subprocess.run(["systemctl", "--user", "is-active", f"{unit}.scope"], capture_output=True, text=True,
                       timeout=10)
    active = r.stdout.strip() in ("active", "activating", "deactivating", "reloading")
    _unit_cache[unit] = (time.time(), active)
    return active


def start(unit: str, argv: list[str], log: Path, exit_file: Path, *, cwd: Path, env: dict[str, str],
          memory_max: str) -> None:
    """Start argv in the new scope <unit>.scope, in a new session; output goes to log, the exit code to exit_file."""
    cmd = ["systemd-run", "--user", "--scope", "--quiet", f"--unit={unit}", "-p", f"MemoryMax={memory_max}",
           "bash", "-c", WRAPPER, "studio-job", str(log), str(exit_file), *argv]
    with open(log, "ab") as lf:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=lf, stderr=lf,
                             start_new_session=True)
    threading.Thread(target=p.wait, daemon=True).start()  # reap systemd-run when the job ends


def stop(unit: str) -> None:
    """Stop the scope and everything in it."""
    subprocess.run(["systemctl", "--user", "stop", f"{unit}.scope"], capture_output=True, timeout=60)
    _unit_cache.pop(unit, None)
