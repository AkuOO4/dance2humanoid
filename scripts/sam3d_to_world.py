#!/usr/bin/env python3
"""Turn a SAM 3D Body result (camera frame, per frame) into a cleaned, gravity-aligned SMPL-X motion for GMR.

SAM 3D Body gives the body pose; GVHMR, run on the same clip, gives the gravity direction of the static camera and
per-frame foot-contact labels. The steps (Phase 2):

1. rotate the SAM 3D Body body from the camera frame into GVHMR's gravity frame (y up), one rotation for the clip;
2. light temporal smoothing of joint rotations and root position (Savitzky-Golay);
3. GVHMR's own foot-contact post-processing: ``pp_static_joint`` (root drift removal while a foot is planted,
   sequence put on the ground) and ``process_ik`` (leg IK so planted feet stay put). Wrist labels are ignored,
   so only the feet are locked;
4. grounded feet: one constant drop for the clip, then per-foot leg IK, so planted soles rest on y = 0
   (GVHMR's grounding uses the lowest joint over the whole clip, which left planted soles 1-5 cm up);
5. flat feet: while the ball of a foot is planted, the SMPL-X toe joint is levelled (heading kept). GMR uses that
   joint's orientation as the robot's sole orientation. The SAM 3D Body fit bends the toes up 12-18 deg on
   Thattadavu1, which tipped the rigid G1 foot toes-up and pinned its ankle pitch at the dorsiflexion limit.

Writes ``hmr4d_results.pt`` in the GVHMR/GENMO format, so ``scripts/gmr_retarget_headless.py`` and GVHMR's renderer
take it unchanged, plus ``smplx_world.npz`` with the cleaned parameters and contact labels.

Run with the GENMO venv (it has GVHMR's ``hmr4d`` package and pytorch3d), from the GENMO folder:
    .venv/bin/python <repo>/scripts/sam3d_to_world.py \
        --sam3d data/eval/sam3dbody/thattadavu1.npz --gvhmr <gvhmr hmr4d_results.pt> --out_dir data/body_motion/<clip>
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as R

GVHMR_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "ViMoS", "retarget", "GENMO",
                         "third_party", "GVHMR")
sys.path.insert(0, os.path.abspath(GVHMR_DIR))

import hmr4d.utils.matrix as matrix  # noqa: E402
from hmr4d.model.gvhmr.utils.endecoder import EnDecoder  # noqa: E402
from hmr4d.model.gvhmr.utils.postprocess import pp_static_joint, process_ik  # noqa: E402
from hmr4d.utils.ik.ccd_ik import CCD_IK  # noqa: E402
from hmr4d.utils.smplx_utils import make_smplx  # noqa: E402
from pytorch3d.transforms import matrix_to_axis_angle  # noqa: E402

FPS = 30
CONTACT_NAMES = ["L_ankle", "L_foot", "R_ankle", "R_foot"]  # first four of GVHMR's static joints [7, 10, 8, 11]
CONTACT_THRESHOLD = 0.8  # GVHMR's own threshold for a static joint (pp_static_joint_cam)
# SMPL-X chains (body_pose index = joint id - 1): hip, knee, ankle, then the toe joint that gets levelled
FOOT_CHAINS = {"L": ([0, 3, 6], 9, 1), "R": ([1, 4, 7], 10, 3)}  # (parent joints, toe joint, CONTACT_NAMES index)
LEVEL_RAMP = 9  # frames over which levelling fades in and out around a contact


def smooth_rotvec(aa: np.ndarray, window: int, order: int) -> np.ndarray:
    """Savitzky-Golay over time on unit quaternions (sign-continuous), for (N, J, 3) axis-angle."""
    if window <= 1:
        return aa
    n, j, _ = aa.shape
    q = R.from_rotvec(aa.reshape(-1, 3)).as_quat().reshape(n, j, 4)
    flips = np.cumprod(np.sign(np.sum(q[1:] * q[:-1], axis=-1) + 1e-12), axis=0)
    q[1:] *= flips[..., None]
    q = savgol_filter(q, window, order, axis=0)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return R.from_quat(q.reshape(-1, 4)).as_rotvec().reshape(n, j, 3)


def level_toes(global_orient: np.ndarray, body_pose: np.ndarray, contact: np.ndarray) -> tuple[np.ndarray, dict]:
    """Rotate each SMPL-X toe joint so its frame is level (y-up world, heading kept) while that foot's ball is planted.

    Only the toe joint's local rotation changes, so no joint position moves; only GMR's sole-orientation target does.
    Levelling fades in and out over LEVEL_RAMP frames so the robot foot does not snap at touchdown and lift-off.
    """
    body_pose = body_pose.reshape(len(body_pose), 21, 3).copy()
    stats = {}
    for side, (chain, toe, ci) in FOOT_CHAINS.items():
        parent = R.from_rotvec(global_orient)
        for j in chain:
            parent = parent * R.from_rotvec(body_pose[:, j])
        toe_local = R.from_rotvec(body_pose[:, toe])
        fwd = (parent * toe_local).apply([0, 0, 1])
        level = R.from_euler("y", np.arctan2(fwd[:, 0], fwd[:, 2]))
        target = parent.inv() * level
        w = np.convolve(contact[:, ci].astype(float), np.ones(LEVEL_RAMP) / LEVEL_RAMP, mode="same")
        body_pose[:, toe] = (toe_local * R.from_rotvec((toe_local.inv() * target).as_rotvec() * w[:, None])).as_rotvec()
        pitch = np.degrees(np.arcsin(np.clip(fwd[:, 1], -1, 1)))
        stats[side] = {"toe_pitch_before_deg_median": float(np.median(pitch[contact[:, ci]])) if contact[:, ci].any() else None,
                       "levelled_frames": int((w > 0).sum())}
    return body_pose.reshape(len(body_pose), 63), stats


SMPLX_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
LEG_CHAINS = {"L": ([0, 1, 4, 7, 10], (7, 10), (0, 1)), "R": ([0, 2, 5, 8, 11], (8, 11), (2, 3))}  # chain, (ankle, ball), contact idx


def sole_heights(joints: np.ndarray, offsets: dict) -> dict:
    """Per foot, height of the lower of heel and ball above y = 0, from the ankle and ball joints minus their
    rest-pose height above the sole (feet flat at rest)."""
    return {s: np.minimum(joints[:, a, 1] - offsets[s][0], joints[:, b, 1] - offsets[s][1])
            for s, (_, (a, b), _) in LEG_CHAINS.items()}


def ground_feet(params: dict, endecoder: EnDecoder, contact: np.ndarray) -> tuple[dict, dict]:
    """Put planted feet on the ground (y = 0).

    GVHMR's pp_static_joint grounds the clip by the lowest joint over all frames and process_ik holds a planted foot
    where it landed, so planted soles float (Thattadavu1: ball joints 28 / 46 mm up, p95 82 mm). Two steps:
    1. one constant vertical shift for the clip (median sole height of the lower planted foot), so no bounce;
    2. per-foot leg IK (GVHMR's CCD IK on hip-knee-ankle-ball) moving each planted foot's remaining height to zero,
       faded in and out over LEVEL_RAMP frames. Foot orientation is kept.
    """
    betas = params["betas"][0, :1]
    rest = make_smplx("supermotion")(betas=betas)
    v, j = rest.vertices[0].detach().numpy(), rest.joints[0].detach().numpy()
    offsets = {}
    for s, (_, (a, b), _) in LEG_CHAINS.items():
        sole = v[v[:, 0] > 0, 1].min() if s == "L" else v[v[:, 0] < 0, 1].min()  # SMPL-X: +x is the body's left
        offsets[s] = (j[a, 1] - sole, j[b, 1] - sole)
    planted = {s: contact[:, c0] | contact[:, c1] for s, (_, _, (c0, c1)) in LEG_CHAINS.items()}

    with torch.no_grad():
        h = sole_heights(endecoder.fk_v2(**params)[0].numpy(), offsets)
    lower = np.where(planted["L"] & planted["R"], np.minimum(h["L"], h["R"]), np.where(planted["L"], h["L"], h["R"]))
    any_planted = planted["L"] | planted["R"]
    shift = float(np.median(lower[any_planted]))
    params["transl"][..., 1] -= shift
    before = {s: (np.median(h[s][planted[s]]) * 1000, np.percentile(h[s][planted[s]], 95) * 1000) for s in h}

    with torch.no_grad():
        jts, local_mat, global_mat = endecoder.fk_v2(**params, get_intermediate=True)
    h = sole_heights(jts[0].numpy(), offsets)
    target = jts.clone()
    global_rot = matrix.get_rotation(global_mat)
    for s, (chain, (a, b), _) in LEG_CHAINS.items():
        w = np.convolve(planted[s].astype(float), np.ones(LEVEL_RAMP) / LEVEL_RAMP, mode="same")
        drop = torch.tensor(h[s] * w, dtype=torch.float32)
        target[0, :, [a, b], 1] -= drop[:, None]
        for _ in range(3):  # same call as GVHMR's process_ik (2 CCD iterations); repeated to converge
            chain_local = CCD_IK(local_mat.clone(), SMPLX_PARENTS, [3, 4], target[:, :, [a, b]],
                                 global_rot[:, :, [a, b]], kinematic_chain=chain, max_iter=2).solve()
            local_mat = local_mat.clone()
            local_mat[:, :, chain[1:], :-1, :-1] = matrix.get_rotation(chain_local)[:, :, 1:]
    params["body_pose"] = matrix_to_axis_angle(matrix.get_rotation(local_mat[:, :, 1:22])).flatten(2).float()

    with torch.no_grad():
        h = sole_heights(endecoder.fk_v2(**params)[0].numpy(), offsets)
    after = {s: (np.median(h[s][planted[s]]) * 1000, np.percentile(h[s][planted[s]], 95) * 1000) for s in h}
    stats = {"constant_shift_mm": round(-shift * 1000, 1),
             "planted_sole_mm_median_p95_before": {s: [round(x, 1) for x in before[s]] for s in before},
             "planted_sole_mm_median_p95_after": {s: [round(x, 1) for x in after[s]] for s in after}}
    return params, stats


def pelvis_rest(endecoder: EnDecoder, betas: torch.Tensor) -> torch.Tensor:
    """Rest-pose pelvis position for these betas; SMPL-X rotates the root about it, then adds transl."""
    return endecoder.smplx_model.get_skeleton(betas[None, None])[0, 0, 0]


def camera_to_world(gvhmr: dict) -> R:
    """Static camera: mean over frames of GVHMR's world-from-camera rotation (global orient vs in-camera orient)."""
    r = R.from_rotvec(gvhmr["smpl_params_global"]["global_orient"].numpy()) * \
        R.from_rotvec(gvhmr["smpl_params_incam"]["global_orient"].numpy()).inv()
    return r.mean(), np.degrees((r * r.mean().inv()).magnitude())


def convert(sam3d_path: str, gvhmr_path: str, window: int, order: int, foot_lock: bool, level_feet: bool,
            ground: bool) -> dict:
    sam = np.load(sam3d_path, allow_pickle=True)
    gv = torch.load(gvhmr_path, map_location="cpu")
    n = len(sam["frame_idx"])
    assert np.array_equal(sam["frame_idx"], np.arange(n)), "SAM 3D Body result must cover every frame"
    assert gv["smpl_params_incam"]["global_orient"].shape[0] == n, "GVHMR result has a different frame count"
    endecoder = EnDecoder()

    r_c2w, spread = camera_to_world(gv)
    betas = torch.tensor(np.asarray(sam["betas"], dtype=np.float32).reshape(-1)[:10])
    j0 = pelvis_rest(endecoder, betas).numpy()

    # camera frame, smoothed (also used for the overlay render)
    go_cam = smooth_rotvec(sam["global_orient"].reshape(n, 1, 3), window, order)[:, 0]
    body_pose = smooth_rotvec(sam["body_pose"].reshape(n, 21, 3), window, order).reshape(n, 63)
    transl_cam = savgol_filter(sam["transl"], window, order, axis=0) if window > 1 else sam["transl"].copy()

    # world frame (GVHMR gravity frame, y up): rotate the root orientation and the pelvis position
    go_w = (r_c2w * R.from_rotvec(go_cam)).as_rotvec()
    transl_w = r_c2w.apply(transl_cam + j0) - j0

    logits = gv["net_outputs"]["static_conf_logits"].float().clone()  # (1, N, 6)
    logits[..., 4:] = -20.0  # ignore wrist labels: hands rest on the waist, which moves; only lock the feet
    params = {
        "body_pose": torch.tensor(body_pose, dtype=torch.float32)[None],
        "betas": betas[None, None].repeat(1, n, 1),
        "global_orient": torch.tensor(go_w, dtype=torch.float32)[None],
        "transl": torch.tensor(transl_w, dtype=torch.float32)[None],
    }
    if foot_lock:
        outputs = {"pred_smpl_params_global": params, "static_conf_logits": logits}
        params["transl"] = pp_static_joint(outputs, endecoder)
        params["body_pose"] = process_ik(outputs, endecoder)
    else:  # still put the sequence on the ground the way pp_static_joint does (lowest joint at y = 0)
        params["transl"][..., 1] -= endecoder.fk_v2(**params)[..., 1].min()
    contact_prob = torch.sigmoid(logits[0, :, :4]).numpy()
    ground_stats = None
    if ground:
        params, ground_stats = ground_feet(params, endecoder, contact_prob > CONTACT_THRESHOLD)

    glob = {k: v[0].detach().float().contiguous() for k, v in params.items()}
    level_stats = None
    if level_feet:
        bp, level_stats = level_toes(glob["global_orient"].numpy(), glob["body_pose"].numpy(),
                                     contact_prob > CONTACT_THRESHOLD)
        glob["body_pose"] = torch.tensor(bp, dtype=torch.float32)
    # in-camera copy of the cleaned pose for overlay rendering: cleaned body pose, camera-frame root
    incam = {
        "body_pose": glob["body_pose"].clone(),
        "betas": glob["betas"].clone(),
        "global_orient": torch.tensor((r_c2w.inv() * R.from_rotvec(glob["global_orient"].numpy())).as_rotvec(),
                                      dtype=torch.float32),
        "transl": torch.tensor(transl_cam, dtype=torch.float32),
    }
    meta = {
        "source_pose": os.path.abspath(sam3d_path),
        "source_gravity_contacts": os.path.abspath(gvhmr_path),
        "camera_to_world_rotvec": r_c2w.as_rotvec().tolist(),
        "camera_to_world_spread_deg": {"median": float(np.median(spread)), "max": float(spread.max())},
        "camera_pitch_down_deg": float(np.degrees(np.arcsin(-r_c2w.apply([0, 0, 1])[1]))),
        "smoothing": {"method": "savgol on quaternions / root", "window": window, "order": order},
        "foot_lock": foot_lock,
        "ground_feet": ground_stats if ground else False,
        "level_feet": level_stats if level_feet else False,
        "contact_threshold": CONTACT_THRESHOLD,
        "fps": FPS,
        "up_axis": "+y",
    }
    return {"global": glob, "incam": incam, "K": torch.tensor(sam["K"], dtype=torch.float32),
            "contact_prob": contact_prob, "meta": meta}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sam3d", required=True, help="SAM 3D Body export (data/eval/sam3dbody/<clip>.npz)")
    ap.add_argument("--gvhmr", required=True, help="GVHMR hmr4d_results.pt for the same clip")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--window", type=int, default=9, help="Savitzky-Golay window in frames (odd; 1 = off)")
    ap.add_argument("--order", type=int, default=4, help="polynomial order; 9/4 keeps ~97%% of stamp lift (Thattadavu1 tuning)")
    ap.add_argument("--no_foot_lock", action="store_true")
    ap.add_argument("--no_level_feet", action="store_true", help="keep the fitted toe angles during foot contact")
    ap.add_argument("--no_ground", action="store_true", help="leave planted feet at GVHMR's height")
    a = ap.parse_args()

    res = convert(a.sam3d, a.gvhmr, a.window, a.order, not a.no_foot_lock, not a.no_level_feet, not a.no_ground)
    os.makedirs(a.out_dir, exist_ok=True)
    torch.save({"smpl_params_global": res["global"], "smpl_params_incam": res["incam"], "K_fullimg": res["K"],
                "meta": res["meta"]}, os.path.join(a.out_dir, "hmr4d_results.pt"))
    contact = res["contact_prob"] > CONTACT_THRESHOLD
    np.savez(os.path.join(a.out_dir, "smplx_world.npz"),
             **{k: v.numpy() for k, v in res["global"].items()},
             contact=contact, contact_prob=res["contact_prob"], contact_names=np.array(CONTACT_NAMES),
             fps=FPS, up_axis="+y", body_model="smplx_neutral")
    with open(os.path.join(a.out_dir, "meta.json"), "w") as f:
        json.dump(res["meta"], f, indent=2)
    print(json.dumps(res["meta"], indent=2))
    print(f"saved {contact.shape[0]} frames to {a.out_dir}; foot contact frames: "
          + ", ".join(f"{n} {c.mean():.0%}" for n, c in zip(CONTACT_NAMES, contact.T)))


if __name__ == "__main__":
    main()
