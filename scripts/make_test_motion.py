#!/usr/bin/env python3
"""Write a synthetic G1 reference motion for toolchain smoke tests.

The robot stands in BeyondMimic's default pose, sways its arms and bends its knees. The motion is generated,
not captured, so it carries no licence restrictions; use it only to check that csv_to_npz, training and playback
run, never as a tracking-quality baseline.

Usage:
    python3 scripts/make_test_motion.py data/sample/test_motion.csv
"""

import argparse

import numpy as np

# CSV joint order expected by whole_body_tracking's csv_to_npz.py (Unitree LAFAN1 order)
JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]  # fmt: skip

# BeyondMimic G1 default pose (whole_body_tracking/robots/g1.py init_state)
DEFAULT_POSE = {
    "left_hip_pitch_joint": -0.312, "right_hip_pitch_joint": -0.312,
    "left_knee_joint": 0.669, "right_knee_joint": 0.669,
    "left_ankle_pitch_joint": -0.363, "right_ankle_pitch_joint": -0.363,
    "left_elbow_joint": 0.6, "right_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2, "right_shoulder_roll_joint": -0.2,
    "left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2,
}  # fmt: skip
DEFAULT_ROOT_HEIGHT = 0.76


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", help="Output CSV path.")
    parser.add_argument("--duration", type=float, default=10.0, help="Motion length in seconds.")
    parser.add_argument("--fps", type=int, default=30, help="Frame rate.")
    parser.add_argument(
        "--yaw_deg",
        type=float,
        default=90.0,
        help="Constant heading. Non-zero so a wxyz/xyzw mix-up tips the robot over and check_motion.py catches it.",
    )
    args = parser.parse_args()

    t = np.arange(int(args.duration * args.fps)) / args.fps
    joints = np.tile([DEFAULT_POSE.get(name, 0.0) for name in JOINT_NAMES], (t.size, 1))
    idx = {name: i for i, name in enumerate(JOINT_NAMES)}

    # arm swing, opposite phase left and right
    swing = 0.4 * np.sin(2 * np.pi * 0.5 * t)
    joints[:, idx["left_shoulder_pitch_joint"]] += swing
    joints[:, idx["right_shoulder_pitch_joint"]] -= swing
    joints[:, idx["left_elbow_joint"]] += 0.3 * np.sin(2 * np.pi * 0.5 * t + np.pi / 2)
    joints[:, idx["right_elbow_joint"]] += 0.3 * np.sin(2 * np.pi * 0.5 * t - np.pi / 2)

    # slow knee bend; hip and ankle pitch compensate so the feet stay flat and the torso upright
    bend = 0.15 * (1 - np.cos(2 * np.pi * 0.25 * t)) / 2
    for side in ("left", "right"):
        joints[:, idx[f"{side}_knee_joint"]] += 2 * bend
        joints[:, idx[f"{side}_hip_pitch_joint"]] -= bend
        joints[:, idx[f"{side}_ankle_pitch_joint"]] -= bend
    # thigh and shin are both about 0.3 m long; lower the root to keep the feet on the ground
    thigh, shin = 0.3, 0.3
    knee0 = DEFAULT_POSE["left_knee_joint"]
    leg_len = lambda knee: np.sqrt(thigh**2 + shin**2 + 2 * thigh * shin * np.cos(knee))  # noqa: E731
    root_z = DEFAULT_ROOT_HEIGHT - (leg_len(knee0) - leg_len(knee0 + 2 * bend))

    root_pos = np.stack([np.zeros_like(t), np.zeros_like(t), root_z], axis=1)
    half_yaw = np.deg2rad(args.yaw_deg) / 2
    root_quat_xyzw = np.tile([0.0, 0.0, np.sin(half_yaw), np.cos(half_yaw)], (t.size, 1))
    np.savetxt(args.output, np.hstack([root_pos, root_quat_xyzw, joints]), delimiter=",", fmt="%.6f")
    print(f"Wrote {t.size} frames ({args.duration} s at {args.fps} fps) to {args.output}")


if __name__ == "__main__":
    main()
