"""run_manifest.py: the provenance record train_clip.sh copies into each run folder."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

from conftest import ROOT


def test_manifest_records_motion_and_arguments(tmp_path):
    motion = tmp_path / "motion.npz"
    motion.write_bytes(b"not really an npz")
    out = tmp_path / "train_run.v2.manifest"  # train_clip.sh passes logs/train_<run>.manifest; names may have dots
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/run_manifest.py"), "--out", str(out), "--motion", str(motion), "--",
         "--task=Tracking-Flat-G1-v0", "--num_envs", "64"],
        capture_output=True, text=True, check=True,
    )
    manifest_file = tmp_path / "train_run.v2.manifest.json"
    assert manifest_file.exists(), r.stdout
    m = json.loads(manifest_file.read_text())
    assert m["motion"]["sha256"] == hashlib.sha256(b"not really an npz").hexdigest()
    assert m["train_args"] == ["--task=Tracking-Flat-G1-v0", "--num_envs", "64"]
    assert {"repository", "tracker", "isaaclab", "gpu", "os", "env"} <= set(m)
