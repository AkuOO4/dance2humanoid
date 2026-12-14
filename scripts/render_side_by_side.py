#!/usr/bin/env python3
"""Source video next to the retargeted G1 motion, for the Phase 4 kinematic QA (no physics).

Left: the source clip. Middle: G1 seen from its front (matches a dancer facing the camera). Right: G1 from above,
to judge turnout. Rendered offscreen with MuJoCo (EGL) from GMR's G1 model, which has a floor, so foot contact is
visible. The robot motion starts at source frame 1 (gmr_retarget_headless.py skips frame 0).

Run with the GMR venv:
    third_party/ViMoS/retarget/GMR/.venv/bin/python scripts/render_side_by_side.py --csv data/g1_motion/<clip>/motion.csv \\
        --video <clip.mp4> --out data/g1_motion/<clip>/side_by_side.mp4
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")  # before importing mujoco

import argparse

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ROBOT_XML = os.path.join(ROOT, "third_party/ViMoS/retarget/GMR/assets/unitree_g1/g1_mocap_29dof.xml")
H = 720  # output height
GMR_FRAME_OFFSET = 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--robot_xml", default=ROBOT_XML)
    a = ap.parse_args()

    motion = np.loadtxt(a.csv, delimiter=",", ndmin=2)
    model = mujoco.MjModel.from_xml_path(a.robot_xml)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=H, width=H)
    # robot faces its pelvis +x; put the front camera opposite the median heading
    fwd = R.from_quat(motion[:, 3:7]).apply([1, 0, 0])
    heading = np.degrees(np.arctan2(np.median(fwd[:, 1]), np.median(fwd[:, 0])))
    front, top = mujoco.MjvCamera(), mujoco.MjvCamera()
    front.distance, front.azimuth, front.elevation = 2.6, heading + 180, -8
    top.distance, top.azimuth, top.elevation = 2.2, heading + 180, -89

    reader = imageio.get_reader(a.video)
    fps = reader.get_meta_data()["fps"]
    writer = imageio.get_writer(a.out, fps=fps, macro_block_size=1)
    for i, frame in enumerate(reader):
        t = i - GMR_FRAME_OFFSET
        if t < 0:
            continue
        if t >= len(motion):
            break
        row = motion[t]
        data.qpos[:3], data.qpos[3:7], data.qpos[7:] = row[:3], row[[6, 3, 4, 5]], row[7:]
        mujoco.mj_forward(model, data)
        views = []
        for cam, z in ((front, 0.55), (top, 0.0)):
            cam.lookat[:] = [row[0], row[1], z]
            renderer.update_scene(data, camera=cam)
            views.append(renderer.render())
        src = Image.fromarray(frame).resize((round(frame.shape[1] * H / frame.shape[0]) // 2 * 2, H))
        writer.append_data(np.concatenate([np.asarray(src)] + views, axis=1))
    writer.close()
    print(f"wrote {a.out} ({min(len(motion), i)} frames at {fps} fps)")


if __name__ == "__main__":
    main()
