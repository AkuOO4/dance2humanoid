#!/usr/bin/env python3
"""Write the provenance of a training run: what train.py's own logs (params/*.yaml, git/ for Isaac Lab and the
tracker) leave out. Stdlib only; scripts/train_clip.sh calls it before each training attempt.

Writes <out>.json and, if this repository has uncommitted changes, <out>.diff (``git diff HEAD``):

- this repository: commit, uncommitted and untracked files (sha256 of each untracked file under scripts/ and studio/,
  where the training code lives);
- the tracker: commit, and whether its working tree is exactly patches/wbt-beta2.patch;
- Isaac Lab: commit of $ISAACLAB_PATH;
- the reference motion: path, size and sha256;
- the GPU and driver, the command line and the environment variables that change training.

Usage: run_manifest.py --out <path without extension> --motion <npz> [--] [train.py arguments ...]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKER = ROOT / "third_party/whole_body_tracking"
PATCH = ROOT / "patches/wbt-beta2.patch"
ENV_KEYS = ("TASK", "DEVICE", "CUDA_VISIBLE_DEVICES", "MOTION_FILE", "START_ITER", "SAVE_EVERY", "STUDIO_RESET_STD",
            "STUDIO_EARLY_STOP", "SOURCE_VIDEO", "ISAACLAB_PATH", "WANDB_MODE")
CODE_DIRS = ("scripts/", "studio/")
MAX_HASH_BYTES = 50 * 1024 * 1024


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(repo: Path, *args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout if r.returncode == 0 else None


def without_index_lines(diff: str) -> str:
    """A diff without its "index <hash>..<hash>" lines, which depend on how the patch was made."""
    return "\n".join(line for line in diff.splitlines() if not line.startswith("index "))


def repo_state() -> tuple[dict, str]:
    head = git(ROOT, "rev-parse", "HEAD")
    status = git(ROOT, "status", "--porcelain") or ""
    modified = [line[3:] for line in status.splitlines() if not line.startswith("??")]
    untracked = (git(ROOT, "ls-files", "--others", "--exclude-standard") or "").split()
    code = {}
    for rel in untracked:
        p = ROOT / rel
        if rel.startswith(CODE_DIRS) and p.is_file() and p.stat().st_size <= MAX_HASH_BYTES:
            code[rel] = sha256(p)
    diff = git(ROOT, "diff", "HEAD") or ""
    return {"commit": head.strip() if head else None, "dirty": bool(status.strip()), "modified": modified,
            "untracked_count": len(untracked), "untracked_code_sha256": code}, diff


def tracker_state() -> dict:
    if not TRACKER.is_dir():
        return {"present": False}
    head = git(TRACKER, "rev-parse", "HEAD")
    live = git(TRACKER, "diff") or ""
    patch = PATCH.read_text() if PATCH.exists() else ""
    return {"present": True, "commit": head.strip() if head else None,
            "patch_sha256": sha256(PATCH) if PATCH.exists() else None,
            "working_tree_is_patch": bool(patch) and without_index_lines(live) == without_index_lines(patch)}


def isaaclab_state() -> dict:
    path = os.environ.get("ISAACLAB_PATH")
    if not path:
        return {"path": None}
    head = git(Path(path), "rev-parse", "HEAD")
    return {"path": path, "commit": head.strip() if head else None}


def gpu_state() -> list[dict]:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return []
    out = []
    for line in r.stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 4:
            out.append(dict(zip(("index", "name", "driver", "memory"), parts)))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output path without extension (.json and .diff are added).")
    parser.add_argument("--motion", required=True, help="Reference motion .npz the run trains on.")
    parser.add_argument("train_args", nargs=argparse.REMAINDER, help="train.py arguments, recorded as given.")
    args = parser.parse_args()

    motion = Path(args.motion).resolve()
    repo, diff = repo_state()
    manifest = {
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "repository": repo,
        "tracker": tracker_state(),
        "isaaclab": isaaclab_state(),
        "motion": {"path": str(motion), "bytes": motion.stat().st_size if motion.exists() else None,
                   "sha256": sha256(motion) if motion.exists() else None},
        "gpu": gpu_state(),
        "os": platform.platform(),
        "train_args": [a for a in args.train_args if a != "--"],
        "env": {k: os.environ[k] for k in ENV_KEYS if k in os.environ},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # append the extensions: --out logs/train_<run>.manifest must give train_<run>.manifest.json, and run names
    # may contain dots
    json_file, diff_file = out.with_name(out.name + ".json"), out.with_name(out.name + ".diff")
    json_file.write_text(json.dumps(manifest, indent=2) + "\n")
    if diff:
        diff_file.write_text(diff)
    print(f"[manifest] {json_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
