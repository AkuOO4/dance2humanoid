"""Evaluation helpers in the patched tracker (utils/full_clip.py); skipped without the tracker checkout."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from conftest import TRACKER_UTILS

FULL_CLIP = TRACKER_UTILS / "full_clip.py"
pytestmark = pytest.mark.skipif(not FULL_CLIP.exists(), reason="tracker not fetched (scripts/setup/fetch_third_party.sh)")


@pytest.fixture(scope="module")
def full_clip():
    spec = importlib.util.spec_from_file_location("full_clip", FULL_CLIP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def motion(path, yaw_deg, frames=40):
    h = np.deg2rad(yaw_deg) / 2
    q = np.tile([0.0, 0.0, np.sin(h), np.cos(h)], (frames, 3, 1))  # xyzw
    np.savez(path, joint_pos=np.zeros((frames, 29)), body_quat_w=q)
    return str(path)


def test_clip_frames(full_clip, tmp_path):
    assert full_clip.clip_frames(motion(tmp_path / "m.npz", 0, frames=37)) == 37


@pytest.mark.parametrize(("yaw", "eye"), [(0, (3.0, 0.0)), (90, (0.0, 3.0)), (180, (-3.0, 0.0))])
def test_front_view_eye_faces_the_robot(full_clip, tmp_path, yaw, eye):
    x, y, z = full_clip.front_view_eye(motion(tmp_path / "m.npz", yaw))
    assert (x, y) == pytest.approx(eye, abs=1e-6)
    assert z == pytest.approx(0.35)
