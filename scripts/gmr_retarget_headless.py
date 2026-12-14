#!/usr/bin/env python3
"""Retarget a GENMO/GVHMR result to a robot with GMR, without an on-screen viewer.

Same retargeting as GMR's ``scripts/gvhmr_to_robot.py``, minus its ``RobotMotionViewer``, which needs a display
with a monitor (no xvfb on this machine). Writes the same .pkl, and optionally renders a robot-only preview video
offscreen through MuJoCo's EGL backend.

Run it with the GMR venv's Python:
    third_party/ViMoS/retarget/GMR/.venv/bin/python scripts/gmr_retarget_headless.py \\
        --gvhmr_pred_file <hmr4d_results.pt> --robot unitree_g1 --save_path <out.pkl> [--video_save_path <out.mp4>] \\
        [--scale leg] [--arms limbdir]
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")  # must be set before mujoco is imported

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from smplx.joint_names import JOINT_NAMES

import general_motion_retargeting
from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting.params import IK_CONFIG_DICT, ROBOT_XML_DICT
from general_motion_retargeting.utils.smpl import get_gvhmr_data_offline_fast, load_gvhmr_pred_file


def leg_matched_height(robot: str, body_model, betas: np.ndarray) -> tuple[float, float]:
    """Human height to give GMR so it scales the human's standing pelvis-to-foot height to the robot's.

    GMR scales human positions by table * height / human_height_assumption, with the height guessed from the first
    shape coefficient. For the Thattadavu1 child that gave 0.76 while the robot's legs are 0.92 of hers, so the pelvis
    target sat ~10 cm too low and the robot squatted deeper than the dancer, pinning its ankle pitch. Matching the
    pelvis-to-foot drop instead keeps the stance depth (pelvis height over leg length) and so the knee and ankle angles.
    Uses the bodies GMR's own IK config maps (root and left foot). Returns (height, robot/human ratio).
    """
    import mujoco

    with open(IK_CONFIG_DICT["smplx"][robot]) as f:
        cfg = json.load(f)
    robot_foot = next(body for body, entry in cfg["ik_match_table1"].items() if entry[0] == "left_foot")
    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT[robot]))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)  # zero pose: straight legs
    z = lambda name: data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)][2]
    robot_drop = z(cfg["robot_root_name"]) - z(robot_foot)
    joints = body_model(betas=torch.tensor(betas).float().view(1, -1)).joints[0].detach().numpy()  # rest pose, y up
    human_drop = joints[JOINT_NAMES.index(cfg["human_root_name"]), 1] - joints[JOINT_NAMES.index("left_foot"), 1]
    ratio = robot_drop / human_drop
    return ratio * cfg["human_height_assumption"] / cfg["human_scale_table"][cfg["human_root_name"]], ratio


def render_video(robot: str, qpos_list: list[np.ndarray], fps: float, path: str) -> None:
    """Render the retargeted robot motion offscreen with a camera that follows the root."""
    import imageio
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT[robot]))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=720, width=960)
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 3.0, 135.0, -15.0

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with imageio.get_writer(path, fps=fps) as writer:
        for qpos in qpos_list:
            data.qpos[:] = qpos
            mujoco.mj_forward(model, data)
            camera.lookat[:] = qpos[:3]
            renderer.update_scene(data, camera=camera)
            writer.append_data(renderer.render())
    print(f"Saved video to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gvhmr_pred_file", required=True, help="GENMO/GVHMR hmr4d_results.pt")
    parser.add_argument("--robot", default="unitree_g1", help="GMR robot name.")
    parser.add_argument("--save_path", required=True, help="Output .pkl (GMR format).")
    parser.add_argument("--video_save_path", default=None, help="Optional robot-only preview .mp4.")
    parser.add_argument("--flip_facing", action="store_true", help="Flip the character 180 degrees about z.")
    parser.add_argument("--scale", choices=["height", "leg"], default="height",
                        help="height: GMR's own scale from the body-shape height guess (1.66 + 0.1 * beta0). "
                             "leg: scale the human's pelvis-to-foot height to the robot's (keeps stance depth; "
                             "use for deep stances such as araimandi).")
    parser.add_argument("--arms", choices=["gmr", "limbdir"], default="limbdir",
                        help="limbdir (default since 2026-12-10): keep the dancer's arm directions and hand orientation "
                             "(scripts/gmr_arms.py; unitree_g1 only; the IK config used is saved next to --save_path). "
                             "gmr: GMR's own arm targets, as used for the Thattadavu1-8 motions.")
    args = parser.parse_args()

    # same body-model location gvhmr_to_robot.py uses (GMR/assets/body_models)
    smplx_folder = Path(general_motion_retargeting.__file__).resolve().parent.parent / "assets" / "body_models"
    smplx_data, body_model, smplx_output, actual_human_height = load_gvhmr_pred_file(
        args.gvhmr_pred_file, smplx_folder
    )
    smplx_data_frames, aligned_fps = get_gvhmr_data_offline_fast(
        smplx_data, body_model, smplx_output, tgt_fps=30, flip_facing=args.flip_facing
    )

    if args.scale == "leg":
        guess = actual_human_height
        actual_human_height, ratio = leg_matched_height(args.robot, body_model, smplx_data["betas"])
        print(f"scale leg: robot/human pelvis-to-foot {ratio:.3f}; human height {guess:.2f} -> {actual_human_height:.2f} m")

    if args.arms == "limbdir":
        if args.robot != "unitree_g1":
            parser.error("--arms limbdir is written for unitree_g1")
        from gmr_arms import LimbDirGMR, write_limbdir_ik_config

        os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
        cfg_path = os.path.join(os.path.dirname(os.path.abspath(args.save_path)), "ik_config_limbdir.json")
        # GMR reads its config from this table in __init__; point it at the derived config for this run
        IK_CONFIG_DICT["smplx"][args.robot] = Path(write_limbdir_ik_config(str(IK_CONFIG_DICT["smplx"][args.robot]),
                                                                           cfg_path))
        retarget = LimbDirGMR(actual_human_height=actual_human_height, src_human="smplx", tgt_robot=args.robot)
    else:
        retarget = GMR(actual_human_height=actual_human_height, src_human="smplx", tgt_robot=args.robot)
    # gvhmr_to_robot.py starts its loop at frame 1; keep that so the outputs match frame for frame
    qpos_list = [retarget.retarget(frame) for frame in smplx_data_frames[1:]]

    motion_data = {
        "fps": aligned_fps,
        "root_pos": np.array([qpos[:3] for qpos in qpos_list]),
        # save from wxyz to xyzw, as gvhmr_to_robot.py does
        "root_rot": np.array([qpos[3:7][[1, 2, 3, 0]] for qpos in qpos_list]),
        "dof_pos": np.array([qpos[7:] for qpos in qpos_list]),
        "local_body_pos": None,
        "link_body_list": None,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.save_path)), exist_ok=True)
    with open(args.save_path, "wb") as f:
        pickle.dump(motion_data, f)
    print(f"Saved {len(qpos_list)} frames at {aligned_fps} fps to {args.save_path}")

    if args.video_save_path:
        render_video(args.robot, qpos_list, aligned_fps, args.video_save_path)


if __name__ == "__main__":
    main()
