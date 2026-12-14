"""check_motion.py on synthetic motions: the CSV from make_test_motion.py and hand-built npz files."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from check_motion import ISAAC_JOINT_ORDER, NUM_G1_JOINTS, POLICY_FPS, TRACKED_BODIES, check_csv, check_npz
from conftest import ROOT


@pytest.fixture(scope="module")
def test_csv(tmp_path_factory):
    out = tmp_path_factory.mktemp("motion") / "test_motion.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts/make_test_motion.py"), str(out), "--duration", "2"],
                   check=True, capture_output=True)
    return out


def test_synthetic_csv_passes(test_csv):
    assert all(check_csv(str(test_csv)))


def test_wxyz_csv_fails(test_csv, tmp_path):
    m = np.loadtxt(test_csv, delimiter=",")
    m[:, 3:7] = m[:, [6, 3, 4, 5]]  # xyzw -> wxyz, the mistake the check exists for
    bad = tmp_path / "wxyz.csv"
    np.savetxt(bad, m, delimiter=",", fmt="%.6f")
    assert not all(check_csv(str(bad)))


def test_wrong_column_count_fails(test_csv, tmp_path):
    m = np.loadtxt(test_csv, delimiter=",")[:, :-1]
    bad = tmp_path / "28.csv"
    np.savetxt(bad, m, delimiter=",", fmt="%.6f")
    assert not all(check_csv(str(bad)))


def make_npz(path, *, fps=POLICY_FPS, joint_names=ISAAC_JOINT_ORDER, body_names=None, frames=60, yaw_deg=90.0,
             quat_order="xyzw"):
    """A standing robot: pelvis at 0.76 m, torso above it, ankles near the ground; every body has the root's yaw."""
    body_names = list(TRACKED_BODIES if body_names is None else body_names)
    nb = len(body_names)
    z = {"pelvis": 0.76, "torso_link": 1.0, "left_ankle_roll_link": 0.05, "right_ankle_roll_link": 0.05}
    body_pos = np.zeros((frames, nb, 3))
    for i, name in enumerate(body_names):
        body_pos[:, i, 2] = z.get(name, 0.5)
    h = np.deg2rad(yaw_deg) / 2
    q = [0.0, 0.0, np.sin(h), np.cos(h)] if quat_order == "xyzw" else [np.cos(h), 0.0, 0.0, np.sin(h)]
    np.savez(
        path,
        fps=[fps],
        joint_pos=np.zeros((frames, NUM_G1_JOINTS)),
        joint_vel=np.zeros((frames, NUM_G1_JOINTS)),
        body_pos_w=body_pos,
        body_quat_w=np.tile(q, (frames, nb, 1)),
        joint_names=np.array(joint_names),
        body_names=np.array(body_names),
    )
    return str(path)


def test_good_npz_passes(tmp_path):
    assert all(check_npz(make_npz(tmp_path / "ok.npz")))


def test_wrong_fps_fails(tmp_path, capsys):
    assert not all(check_npz(make_npz(tmp_path / "30fps.npz", fps=30)))
    assert "[FAIL] frame rate" in capsys.readouterr().out


def test_policy_fps_argument(tmp_path):
    assert all(check_npz(make_npz(tmp_path / "30fps.npz", fps=30), policy_fps=30))


def test_wrong_joint_order_fails(tmp_path, capsys):
    lafan_order = sorted(ISAAC_JOINT_ORDER)
    assert not all(check_npz(make_npz(tmp_path / "order.npz", joint_names=lafan_order)))
    assert "[FAIL] joint order" in capsys.readouterr().out


def test_missing_tracked_body_fails(tmp_path, capsys):
    bodies = [b for b in TRACKED_BODIES if b != "left_wrist_yaw_link"]
    assert not all(check_npz(make_npz(tmp_path / "bodies.npz", body_names=bodies)))
    assert "left_wrist_yaw_link" in capsys.readouterr().out


def test_wxyz_npz_fails(tmp_path):
    assert not all(check_npz(make_npz(tmp_path / "wxyz.npz", quat_order="wxyz")))


def test_cli_exit_codes(tmp_path):
    script = str(ROOT / "scripts/check_motion.py")
    ok = subprocess.run([sys.executable, script, make_npz(tmp_path / "ok.npz")], capture_output=True, text=True)
    bad = subprocess.run([sys.executable, script, make_npz(tmp_path / "bad.npz", fps=30)], capture_output=True, text=True)
    assert (ok.returncode, bad.returncode) == (0, 1)
    assert ok.stdout.rstrip().endswith("OK")
