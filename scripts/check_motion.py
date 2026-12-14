#!/usr/bin/env python3
"""Sanity-check a G1 reference motion before training.

Accepts either the GMR/Unitree CSV (one row per frame: base pos xyz, base quat xyzw, 29 joint angles) or the
.npz written by whole_body_tracking's csv_to_npz.py. Isaac Lab 3.0 uses xyzw quaternions; a motion in the wrong
order still trains without error, just against a rotated reference, so this check looks for a robot that stays
upright.

For an .npz it also checks what the tracker's MotionLoader takes on trust: the frame rate must equal the policy
rate (the reference advances one frame per policy step), and the joints must be in the order of the robot the
tracker trains (the order is fixed when csv_to_npz.py runs, from the robot config at that time).

Usage:
    python3 scripts/check_motion.py <motion.csv | motion.npz> [--policy_fps 50]
"""

import argparse
import sys

import numpy as np

NUM_G1_JOINTS = 29
UPRIGHT_FRACTION = 0.95
# Tracking-Flat-G1-v0 steps the policy at 1 / (sim.dt * decimation) = 1 / (0.005 s * 4) = 50 Hz (tracking_env_cfg.py)
POLICY_FPS = 50
# Joint order of G1_CYLINDER_CFG in Isaac Lab 3.0.0-beta2 (breadth-first over the URDF tree), as csv_to_npz.py
# writes it into joint_names. A different order means the npz was made with another robot config.
ISAAC_JOINT_ORDER = [
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint", "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint", "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_yaw_joint",
]  # fmt: skip
# Bodies the tracking command follows (G1FlatEnvCfg.commands.motion.body_names)
TRACKED_BODIES = [
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
    "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
    "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
]  # fmt: skip


def rotate_z_axis(quat_xyzw: np.ndarray) -> np.ndarray:
    """Return the body z axis in world coordinates for each xyzw quaternion."""
    x, y, z, w = quat_xyzw.T
    return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=1)


def check(name: str, ok: bool, detail: str) -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


def check_quaternions(quat_xyzw: np.ndarray) -> list[bool]:
    norms = np.linalg.norm(quat_xyzw, axis=1)
    up_z = rotate_z_axis(quat_xyzw)[:, 2]
    # the same values read as wxyz, to show how far off the other convention would be
    up_z_wxyz = rotate_z_axis(quat_xyzw[:, [1, 2, 3, 0]])[:, 2]
    return [
        check("unit quaternions", bool(np.all(np.abs(norms - 1) < 1e-2)), f"norm range {norms.min():.4f}-{norms.max():.4f}"),
        check(
            "pelvis upright (xyzw)",
            float(np.mean(up_z > 0.5)) >= UPRIGHT_FRACTION,
            f"{np.mean(up_z > 0.5):.0%} of frames, mean up-z {up_z.mean():.2f} (read as wxyz: {up_z_wxyz.mean():.2f})",
        ),
    ]


def check_csv(path: str) -> list[bool]:
    motion = np.loadtxt(path, delimiter=",", ndmin=2)
    results = [
        check("columns", motion.shape[1] == 7 + NUM_G1_JOINTS, f"{motion.shape[1]} (expected {7 + NUM_G1_JOINTS})"),
        check("frames", motion.shape[0] > 1, f"{motion.shape[0]}"),
    ]
    root_z = motion[:, 2]
    results.append(check("root height", 0.3 < root_z.mean() < 1.2, f"mean {root_z.mean():.3f} m"))
    return results + check_quaternions(motion[:, 3:7])


def check_npz(path: str, policy_fps: int = POLICY_FPS) -> list[bool]:
    data = np.load(path)
    joint_pos, body_pos, body_quat = data["joint_pos"], data["body_pos_w"], data["body_quat_w"]
    fps = int(np.asarray(data["fps"]).reshape(-1)[0])
    results = [
        check("joints", joint_pos.shape[1] == NUM_G1_JOINTS, f"{joint_pos.shape[1]} (expected {NUM_G1_JOINTS})"),
        check("frames", joint_pos.shape[0] > 1, f"{joint_pos.shape[0]} at {fps} fps"),
        check("frame rate", fps == policy_fps, f"{fps} fps (policy steps at {policy_fps} Hz; csv_to_npz.py --output_fps)"),
    ]
    if "joint_names" in data:
        names = data["joint_names"].tolist()
        first_diff = next((i for i, (a, b) in enumerate(zip(names, ISAAC_JOINT_ORDER)) if a != b), None)
        results.append(check(
            "joint order", names == ISAAC_JOINT_ORDER,
            "matches the tracker's G1" if names == ISAAC_JOINT_ORDER else
            f"differs from the tracker's G1 at index {first_diff}: re-run csv_to_npz.py with the current robot config",
        ))
    else:
        print("[SKIP] joint order: npz has no joint_names (written by an older csv_to_npz.py)")
    if "body_names" not in data:
        print("[SKIP] body checks: npz has no body_names (written by an older csv_to_npz.py)")
        return results + check_quaternions(body_quat[:, 0])

    body = {name: i for i, name in enumerate(data["body_names"].tolist())}
    missing = [b for b in TRACKED_BODIES if b not in body]
    results.append(check("tracked bodies", not missing, f"missing {missing}" if missing else f"all {len(TRACKED_BODIES)} present"))
    if missing:
        return results
    pelvis_z = body_pos[:, body["pelvis"], 2]
    torso_z = body_pos[:, body["torso_link"], 2]
    ankle_z = np.minimum(body_pos[:, body["left_ankle_roll_link"], 2], body_pos[:, body["right_ankle_roll_link"], 2])
    results += [
        check("pelvis height", 0.3 < pelvis_z.mean() < 1.2, f"mean {pelvis_z.mean():.3f} m"),
        check("torso above pelvis", float(np.mean(torso_z > pelvis_z)) >= UPRIGHT_FRACTION, f"{np.mean(torso_z > pelvis_z):.0%} of frames"),
        check("feet below pelvis", float(np.mean(ankle_z < pelvis_z)) >= UPRIGHT_FRACTION, f"{np.mean(ankle_z < pelvis_z):.0%} of frames"),
        check("feet near ground", float(np.percentile(ankle_z, 5)) < 0.15, f"5th percentile ankle height {np.percentile(ankle_z, 5):.3f} m"),
    ]
    return results + check_quaternions(body_quat[:, body["pelvis"]])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("motion", help="Motion .csv (GMR / Unitree format) or .npz (csv_to_npz.py output).")
    parser.add_argument("--policy_fps", type=int, default=POLICY_FPS, help="Policy rate of the task (npz only).")
    args = parser.parse_args()
    results = check_npz(args.motion, args.policy_fps) if args.motion.endswith(".npz") else check_csv(args.motion)
    print("OK" if all(results) else "MOTION CHECK FAILED")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
