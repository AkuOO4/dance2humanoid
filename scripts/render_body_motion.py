#!/usr/bin/env python3
"""QA videos for a cleaned body motion written by scripts/sam3d_to_world.py.

Writes into the motion folder:
  overlay.mp4   cleaned SMPL mesh over the source video (GVHMR's render_incam)
  global.mp4    the world-frame motion on a ground plane (GVHMR's render_global)
  views.mp4     stick figure seen from the side and from above, plus foot contact, to judge knee direction

Run from the GVHMR folder with the GENMO venv, under the GPU lock:
    cd third_party/ViMoS/retarget/GENMO/third_party/GVHMR
    PYTHONPATH=$PWD ../../.venv/bin/python <repo>/scripts/render_body_motion.py \
        --motion_dir data/body_motion/<clip> --video <clip.mp4> --bbx <gvhmr run>/preprocess/bbx.pt
"""

import argparse
import os
from types import SimpleNamespace

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from hmr4d.model.gvhmr.utils.endecoder import EnDecoder  # noqa: E402
from hmr4d.utils.video_io_utils import get_writer  # noqa: E402
from tools.demo.demo import render_global, render_incam  # noqa: E402

BONES = [(0, 1), (1, 4), (4, 7), (7, 10), (0, 2), (2, 5), (5, 8), (8, 11), (0, 3), (3, 6), (6, 9), (9, 12), (12, 15),
         (9, 13), (13, 16), (16, 18), (18, 20), (9, 14), (14, 17), (17, 19), (19, 21)]
LEFT = {1, 4, 7, 10, 13, 16, 18, 20}


def stick_views(motion_dir: str) -> None:
    d = np.load(os.path.join(motion_dir, "smplx_world.npz"))
    params = {k: torch.tensor(d[k])[None] for k in ("body_pose", "betas", "global_orient", "transl")}
    with torch.no_grad():
        j = EnDecoder().fk_v2(**params)[0].numpy()
    j = j - j[:, :1] * np.array([1, 0, 1])  # follow the pelvis horizontally, keep height
    # body frame from the mean facing direction, so "side" and "top" stay fixed for a dancer facing the camera
    lr = (j[:, 1] - j[:, 2]).mean(0)
    lr[1] = 0
    lr /= np.linalg.norm(lr)
    fwd = np.cross(lr, [0, 1, 0])
    contact = d["contact"]
    writer = get_writer(os.path.join(motion_dir, "views.mp4"), fps=30)  # GVHMR's pyav writer
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4.6), dpi=100)
    for t in range(len(j)):
        a1.cla()
        a2.cla()
        for b in BONES:
            col = "tab:blue" if b[1] in LEFT else ("tab:red" if b[1] in {2, 5, 8, 11, 14, 17, 19, 21} else "k")
            p = j[t, list(b)]
            a1.plot(p @ fwd, p[:, 1], color=col, lw=2)  # side view: forward vs up
            a2.plot(p @ lr, p @ fwd, color=col, lw=2)  # top view: left-right vs forward
        for jid, ci in [(10, 1), (11, 3)]:
            if contact[t, ci]:
                a1.plot(j[t, jid] @ fwd, j[t, jid, 1], "o", color="green", ms=8)
                a2.plot(j[t, jid] @ lr, j[t, jid] @ fwd, "o", color="green", ms=8)
        a1.set(xlim=(-0.7, 0.7), ylim=(-0.05, 1.6), aspect="equal", title="side (right = forward)")
        a2.set(xlim=(-0.6, 0.6), ylim=(-0.5, 0.7), aspect="equal", title="top (up = forward, right = dancer's left)")
        a1.axhline(0, color="0.7", lw=0.8)
        fig.suptitle(f"frame {t}   blue = left, red = right, green dot = foot contact")
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        writer.write_frame(np.ascontiguousarray(img[: img.shape[0] // 2 * 2, : img.shape[1] // 2 * 2]))  # x264 needs even sizes
    writer.close()
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--motion_dir", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--bbx", required=True, help="GVHMR preprocess/bbx.pt (render_incam loads it)")
    a = ap.parse_args()
    md = os.path.abspath(a.motion_dir)
    cfg = SimpleNamespace(video_path=a.video, paths=SimpleNamespace(
        hmr4d_results=os.path.join(md, "hmr4d_results.pt"), bbx=a.bbx,
        incam_video=os.path.join(md, "overlay.mp4"), global_video=os.path.join(md, "global.mp4")))
    render_incam(cfg)  # uses K of frame 0 for every frame (SAM 3D Body's per-frame K varies ~2%)
    render_global(cfg)
    stick_views(md)
    print("wrote", ", ".join(f for f in ("overlay.mp4", "global.mp4", "views.mp4")))


if __name__ == "__main__":
    main()
