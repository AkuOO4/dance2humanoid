#!/usr/bin/env python3
"""Phase 4 report for a retargeted G1 motion: joint limits, foot contact and stance (Phase 4).

- Joint limits come from the URDF the tracker trains with. Isaac Lab's ``joint_pos_limits`` penalty uses soft limits
  (the range shrunk about its middle by ``soft_joint_pos_limit_factor``, 0.9 in whole_body_tracking's g1.py), so both
  are reported.
- Foot contact: while the human's ball of the foot is planted (labels in ``smplx_world.npz``), the lowest point of
  the robot's sole should sit on the ground (z = 0) and not slide. The sole is the contact spheres on
  ``*_ankle_roll_link``.
- Stance: knee bend and turnout (knee direction from forward, as in the Phase 2 tests) over araimandi frames.

Run with the GMR venv (needs mujoco):
    third_party/ViMoS/retarget/GMR/.venv/bin/python scripts/motion_report.py --csv <g1 motion.csv> \\
        --contacts data/body_motion/<clip>/smplx_world.npz --out data/body_motion/<clip>/g1_report.md
"""

import argparse
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ROBOT_XML = os.path.join(ROOT, "third_party/ViMoS/retarget/GMR/assets/unitree_g1/g1_mocap_29dof.xml")
URDF = os.path.join(ROOT, "third_party/whole_body_tracking/source/whole_body_tracking/whole_body_tracking/assets/"
                          "unitree_description/urdf/g1/main.urdf")
SOFT_FACTOR = 0.9  # whole_body_tracking robots/g1.py soft_joint_pos_limit_factor
NEAR = 0.02  # rad; "at the limit"
DEEP_KNEE_BEND = 60  # deg; both knees bent more than this = araimandi frame
GMR_FRAME_OFFSET = 1  # gmr_retarget_headless.py starts at human frame 1


def urdf_limits(path: str) -> dict[str, tuple[float, float]]:
    out = {}
    for j in ET.parse(path).getroot().iter("joint"):
        lim = j.find("limit")
        if j.get("type") == "revolute" and lim is not None:
            out[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
    return out


def forward(model: mujoco.MjModel, motion: np.ndarray, bodies: list[str]):
    """Body positions and, per foot, the lowest sole point and the sole centre, for each frame of a GMR CSV."""
    data = mujoco.MjData(model)
    bid = {b: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies}
    soles = {}
    for side in ("left", "right"):
        foot = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link")
        soles[side] = [g for g in range(model.ngeom)
                       if model.geom_bodyid[g] == foot and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    pos = {b: np.zeros((len(motion), 3)) for b in bodies}
    sole = {s: np.zeros((len(motion), 3)) for s in soles}
    centre = {s: np.zeros((len(motion), 3)) for s in soles}
    for t, row in enumerate(motion):
        data.qpos[:3] = row[:3]
        data.qpos[3:7] = row[[6, 3, 4, 5]]  # xyzw -> wxyz
        data.qpos[7:] = row[7:]
        mujoco.mj_kinematics(model, data)
        for b, i in bid.items():
            pos[b][t] = data.xpos[i]
        for s, geoms in soles.items():
            pts = data.geom_xpos[geoms] - np.array([0, 0, 1.0]) * model.geom_size[geoms, :1]
            sole[s][t] = pts[np.argmin(pts[:, 2])]
            centre[s][t] = pts.mean(0)
    return pos, sole, centre


def stance(pos: dict) -> dict:
    """Knee bend and turnout per side, from hip-pitch, knee and ankle-pitch link positions."""
    up = np.array([0, 0, 1.0])
    lr = pos["left_hip_pitch_link"] - pos["right_hip_pitch_link"]
    lr -= (lr @ up)[:, None] * up
    lr /= np.linalg.norm(lr, axis=1, keepdims=True)
    fwd = np.cross(lr, up)
    res = {}
    for side, sign in (("left", 1), ("right", -1)):
        h, k, a = (pos[f"{side}_{b}_link"] for b in ("hip_pitch", "knee", "ankle_pitch"))
        th, sh = h - k, a - k
        cos = (th * sh).sum(1) / np.linalg.norm(th, axis=1) / np.linalg.norm(sh, axis=1)
        v = k - (h + a) / 2
        res[side] = (180 - np.degrees(np.arccos(np.clip(cos, -1, 1))),
                     np.degrees(np.arctan2(sign * (v * lr).sum(1), (v * fwd).sum(1))))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="G1 motion CSV (GMR batch_gmr_pkl_to_csv.py output)")
    ap.add_argument("--contacts", help="smplx_world.npz from sam3d_to_world.py (human foot-contact labels)")
    ap.add_argument("--out", help="write the report as markdown here (also printed)")
    ap.add_argument("--robot_xml", default=ROBOT_XML)
    ap.add_argument("--urdf", default=URDF)
    a = ap.parse_args()

    motion = np.loadtxt(a.csv, delimiter=",", ndmin=2)
    model = mujoco.MjModel.from_xml_path(a.robot_xml)
    names = [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    assert len(names) == motion.shape[1] - 7, "CSV joint count does not match the robot XML"
    limits = urdf_limits(a.urdf)
    n = len(motion)
    lines = [f"# G1 motion report: {os.path.basename(a.csv)}", "",
             f"{n} frames. Limits from `{os.path.relpath(a.urdf, ROOT)}`; soft limits = range x {SOFT_FACTOR} about "
             f"its middle (the tracker's `joint_pos_limits` penalty). \"At limit\" = within {NEAR} rad.", "",
             "## Joint limits", "",
             "| joint | URDF range | soft range | motion min..max | at URDF limit | outside soft limit |",
             "| --- | --- | --- | --- | --- | --- |"]
    flagged = []
    for i, name in enumerate(names):
        lo, hi = limits[name]
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * SOFT_FACTOR
        q = motion[:, 7 + i]
        at = np.mean((q < lo + NEAR) | (q > hi - NEAR))
        soft = np.mean((q < mid - half) | (q > mid + half))
        if at > 0 or soft > 0:
            flagged.append((name, at, soft))
        lines.append(f"| {name} | {lo:.2f}..{hi:.2f} | {mid - half:.2f}..{mid + half:.2f} | {q.min():.2f}..{q.max():.2f} "
                     f"| {at:.0%} | {soft:.0%} |")
    lines += ["", "Saturated or soft-limited joints: " + (", ".join(
        f"{nm} ({at:.0%} at limit, {soft:.0%} outside soft)" for nm, at, soft in flagged) or "none"), ""]

    bodies = [f"{s}_{b}_link" for s in ("left", "right") for b in ("hip_pitch", "knee", "ankle_pitch")]
    pos, sole, centre = forward(model, motion, bodies)
    st = stance(pos)
    deep = (st["left"][0] > DEEP_KNEE_BEND) & (st["right"][0] > DEEP_KNEE_BEND)
    lines += ["## Stance", "", f"Araimandi frames (both knees bent > {DEEP_KNEE_BEND} deg): {deep.sum()} of {n}.", ""]
    if deep.any():
        lines += [f"- knee bend median L/R: {np.median(st['left'][0][deep]):.0f} / {np.median(st['right'][0][deep]):.0f} deg",
                  f"- turnout median L/R: {np.median(st['left'][1][deep]):.0f} / {np.median(st['right'][1][deep]):.0f} deg", ""]

    if a.contacts:
        c = np.load(a.contacts)
        names_c = list(c["contact_names"])
        contact = c["contact"][GMR_FRAME_OFFSET:GMR_FRAME_OFFSET + n]
        lines += ["## Foot contact", "",
                  "While the human's ball of the foot is planted: robot sole height (lowest contact sphere; "
                  "+ floating, - below ground) and horizontal slide of the sole centre.", "",
                  "| foot | planted frames | sole z median | sole z p5..p95 | slide median | slide p95 |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for side, key in (("left", "L_foot"), ("right", "R_foot")):
            m = contact[:, names_c.index(key)]
            z = sole[side][:, 2] * 1000
            slide = np.r_[0, np.linalg.norm(np.diff(centre[side][:, :2], axis=0), axis=1)] * 1000
            both = m & np.r_[False, m[:-1]]
            lines.append(f"| {side} | {m.sum()} | {np.median(z[m]):.0f} mm | {np.percentile(z[m], 5):.0f}..{np.percentile(z[m], 95):.0f} mm "
                         f"| {np.median(slide[both]):.1f} mm/frame | {np.percentile(slide[both], 95):.1f} mm/frame |")
        lines.append("")

    report = "\n".join(lines)
    print(report)
    if a.out:
        with open(a.out, "w") as f:
            f.write(report + "\n")


if __name__ == "__main__":
    main()
