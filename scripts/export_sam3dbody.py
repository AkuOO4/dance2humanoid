#!/usr/bin/env python
"""SAM 3D Body -> SMPL-X npz for one clip (input to scripts/sam3d_to_world.py).

Run with the SAM 3D Body venv (third_party/sam3dbody/.venv); scripts/process_clip.sh chains the stages.
Outputs in --out-dir are named after the video: <clip>.npz (lower case), <clip>_mesh_overlay.mp4.

Stages (run each in its own process):

  infer    SAM 3D Body on every video frame, one person per frame, using the
           given person boxes (no detector). Camera intrinsics come from the
           repo's own MoGe-2 FOV estimator (per frame, same call as the demo),
           or the model's default (diagonal focal) with --fov none.
           Writes a raw npz with the native MHR outputs.
  convert  MHR -> SMPL-X with the official MHR converter
           (MHR/tools/mhr_smpl_conversion, PyTorch backend), then joints_cam via
           the smplx package, the eval npz, check_650.png and summary.json.
  render   Optional mesh-overlay video with the repo's own
           tools.vis_utils.visualize_sample_together (pyrender, EGL).
  selftest Converter checks that need no SAM 3D Body weights.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time

import numpy as np

# Repository root, from this file's location (scripts/..), so the defaults work wherever the repo is cloned.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = f"{ROOT}/third_party/sam3dbody"
DEF = dict(
    video=f"{ROOT}/data/raw/hf_bharatnatyam_adavus/videos/Thattadavu1.mp4",
    boxes=f"{ROOT}/third_party/ViMoS/retarget/GENMO/outputs/demo/tatta_A1/preprocess/bbx1.pt",
    repo=f"{T}/repo",
    mhr_repo=f"{T}/MHR",
    ckpt_dir=f"{T}/checkpoints/sam-3d-body-dinov3",
    moge=f"{T}/checkpoints/moge-2-vitl-normal/model.pt",
    smplx=f"{T}/body_models/smplx/SMPLX_NEUTRAL.npz",
    out_dir=f"{ROOT}/data/eval/sam3dbody",
)

# SMPL-X body joints 0..21 kinematic tree (parent of each joint)
SMPL_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
# SMPL-X joint index -> MHR70 keypoint index (same anatomical label, same side)
SMPLX_TO_MHR70 = {1: 9, 2: 10, 4: 11, 5: 12, 7: 13, 8: 14, 16: 5, 17: 6, 18: 7, 19: 8, 20: 62, 21: 41}
NAMES = {1: "L_hip", 2: "R_hip", 4: "L_knee", 5: "R_knee", 7: "L_ankle", 8: "R_ankle",
         16: "L_shoulder", 17: "R_shoulder", 18: "L_elbow", 19: "R_elbow", 20: "L_wrist", 21: "R_wrist"}


def clip_name(video):
    return os.path.splitext(os.path.basename(video))[0].lower()


def parse_frames(spec, n):
    if not spec:
        return list(range(n))
    out = []
    for part in spec.split(","):
        if ":" in part:
            a, b = part.split(":")
            out += list(range(int(a or 0), int(b or n)))
        else:
            out.append(int(part))
    return [f for f in out if 0 <= f < n]


def read_frames(video, wanted):
    import cv2
    wanted = sorted(set(wanted))
    cap = cv2.VideoCapture(video)
    i, k = 0, 0
    while k < len(wanted):
        ok, bgr = cap.read()
        if not ok:
            break
        if i == wanted[k]:
            yield i, bgr
            k += 1
        i += 1
    cap.release()


# --------------------------------------------------------------------------- infer
def stage_infer(a):
    if a.mhr_backend == "jit":
        # mhr_head.py: MOMENTUM_ENABLED unset -> `from mhr.mhr import MHR` (pymomentum);
        # set to anything -> TorchScript assets/mhr_model.pt shipped with the checkpoint
        # (the INSTALL.md default, since INSTALL.md does not install `mhr`).
        os.environ["MOMENTUM_ENABLED"] = "0"
    sys.path.insert(0, a.repo)
    import cv2
    import torch
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body

    dev = torch.device("cuda")
    ckpt = os.path.join(a.ckpt_dir, "model.ckpt")
    mhr_pt = os.path.join(a.ckpt_dir, "assets", "mhr_model.pt")
    # load_sam_3d_body() loads with strict=False and only logs mismatched keys; capture that
    # warning so a silent mismatch (e.g. DINOv3 torch.hub code newer than the checkpoint) is loud.
    import logging
    mism = []
    class _Grab(logging.Handler):
        def emit(self, r):
            mism.append(r.getMessage())
    logging.getLogger("sam_3d_body.utils.checkpoint").addHandler(_Grab(level=logging.WARNING))
    t0 = time.time()
    model, cfg = load_sam_3d_body(ckpt, device=dev, mhr_path=mhr_pt)
    for m in mism:
        miss = m.split("missing keys in source state_dict:")[-1] if "missing keys" in m else ""
        unexp = m.split("unexpected key in source state_dict:")[-1].split("\n")[0] if "unexpected key" in m else ""
        nm = len([k for k in miss.split(",") if k.strip()]); nu = len([k for k in unexp.split(",") if k.strip()])
        print(f"[infer] WARNING checkpoint/model key mismatch: {nm} missing, {nu} unexpected "
              f"(backbone missing: {'backbone.' in miss}). First 300 chars: {m[:300]!r}", flush=True)
    fov = None
    if a.fov == "moge2":
        from tools.build_fov_estimator import FOVEstimator
        fov = FOVEstimator(name="moge2", device=dev, path=a.moge)
    est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg,
                             human_detector=None, human_segmentor=None, fov_estimator=fov)
    t_load = time.time() - t0

    bx = torch.load(a.boxes, map_location="cpu")
    boxes = np.asarray(bx["bbx_xyxy"], dtype=np.float32)
    cap = cv2.VideoCapture(a.video)
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    frames = parse_frames(a.frames, min(n_vid, len(boxes)))
    print(f"[infer] {len(frames)} frames, boxes {boxes.shape}, fov={a.fov}, mhr={a.mhr_backend}, "
          f"inference_type={a.inference_type}, load {t_load:.1f}s", flush=True)

    rec, Ks, fidx, t_fov, t_net, dropped = {}, [], [], 0.0, 0.0, []
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    for n, (i, bgr) in enumerate(read_frames(a.video, frames)):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        torch.cuda.synchronize(); t1 = time.time()
        if fov is not None:
            K = fov.get_cam_intrinsics(rgb)          # (1,3,3) same call the estimator makes
        else:
            d = float(np.hypot(H, W))                # prepare_batch default
            K = torch.tensor([[[d, 0, W / 2.0], [0, d, H / 2.0], [0, 0, 1]]])
        torch.cuda.synchronize(); t2 = time.time()
        try:
            with contextlib.redirect_stdout(io.StringIO()):   # silence per-frame prints
                outs = est.process_one_image(rgb, bboxes=boxes[i][None], cam_int=K.clone(),
                                             inference_type=a.inference_type)
        except torch.OutOfMemoryError:
            raise
        except Exception as e:  # keep going, but record the frame as dropped
            print(f"[infer] frame {i} FAILED: {type(e).__name__}: {e}", flush=True)
            dropped.append(i); outs = []
        torch.cuda.synchronize(); t3 = time.time()
        t_fov += t2 - t1; t_net += t3 - t2
        if not outs:
            if i not in dropped:
                dropped.append(i)
            continue
        o = outs[0]
        for k, v in o.items():
            if v is None or k == "mask":
                continue
            rec.setdefault(k, []).append(np.asarray(v, dtype=np.float32))
        Ks.append(K[0].cpu().numpy().astype(np.float32)); fidx.append(i)
        if n % 50 == 0:
            print(f"[infer] frame {i}  fov {t2-t1:.3f}s  net {t3-t2:.3f}s  "
                  f"f={float(K[0,0,0]):.0f}px", flush=True)
    wall = time.time() - t_start
    out = {k: np.stack(v) for k, v in rec.items()}
    out["K"] = np.stack(Ks); out["frame_idx"] = np.asarray(fidx, np.int64)
    out["faces"] = est.faces.astype(np.int64)
    if dropped:
        print(f"[infer] WARNING: {len(dropped)} frames dropped: {dropped[:20]}", flush=True)
    stats = dict(n_frames=len(fidx), dropped=dropped, ckpt_key_mismatch=[m[:2000] for m in mism], wall_s=wall, fov_s=t_fov, net_s=t_net, load_s=t_load,
                 torch_max_alloc_MiB=torch.cuda.max_memory_allocated() / 2**20,
                 torch_max_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
                 fov=a.fov, mhr_backend=a.mhr_backend, inference_type=a.inference_type,
                 torch=torch.__version__, cuda=torch.version.cuda)
    out["stats_json"] = np.array(json.dumps(stats))
    os.makedirs(os.path.dirname(a.raw), exist_ok=True)
    np.savez(a.raw, **out)
    print("[infer] done", json.dumps(stats), "->", a.raw, flush=True)


# --------------------------------------------------------------------------- convert
def _import_converter(mhr_repo):
    conv_dir = os.path.join(mhr_repo, "tools", "mhr_smpl_conversion")
    sys.path.insert(0, conv_dir)
    os.chdir(conv_dir)  # the converter opens ./assets/* relative to CWD
    from conversion import Conversion
    from mhr.mhr import MHR
    return Conversion, MHR


def _smplx_model(path, dev):
    import smplx
    # same settings as MHR/tools/mhr_smpl_conversion/example.py
    return smplx.SMPLX(model_path=path, gender="neutral", use_pca=False,
                       flat_hand_mean=True).to(dev)


def smplx_joints(model, P, dev, bs=256):
    import torch
    N = P["global_orient"].shape[0]
    J = []
    for s in range(0, N, bs):
        e = min(N, s + bs)
        kw = {k: torch.as_tensor(np.broadcast_to(P[k], (N,) + P[k].shape[-1:])[s:e].copy(),
                                 dtype=torch.float32, device=dev)
              for k in ("global_orient", "body_pose", "betas", "transl",
                        "left_hand_pose", "right_hand_pose", "expression")}
        for k in ("jaw_pose", "leye_pose", "reye_pose"):
            kw[k] = torch.zeros(e - s, 3, device=dev)
        with torch.no_grad():
            J.append(model(**kw).joints[:, :22].cpu().numpy())
    return np.concatenate(J).astype(np.float32)


def project(X, K):
    uvw = np.einsum("...ij,...nj->...ni", K, X)
    return uvw[..., :2] / uvw[..., 2:3]


def stage_convert(a):
    import torch
    raw = dict(np.load(a.raw))
    stats = json.loads(str(raw.get("stats_json", "{}")))
    Conversion, MHR = _import_converter(a.mhr_repo)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mhr = MHR.from_files(lod=1, device=torch.device(dev))
    smx = _smplx_model(a.smplx, dev)
    conv = Conversion(mhr_model=mhr, smpl_model=smx, method="pytorch", batch_size=a.batch_size)
    N = raw["pred_vertices"].shape[0]
    t0 = time.time()
    if a.mode == "per_frame":
        # official one-liner: per-frame identity, no tracking
        outs = [{k: raw[k][i] for k in ("mhr_model_params", "shape_params", "expr_params",
                                         "pred_vertices", "pred_cam_t")} for i in range(N)]
        res = conv.convert_sam3d_output_to_smpl(outs, return_smpl_parameters=True,
                                                return_fitting_errors=True, batch_size=a.batch_size)
    else:
        # same target as convert_sam3d_output_to_smpl (MHR verts + cam_t, in cm),
        # but with the converter's temporal options: one shared identity + is_tracking.
        mhr_v = torch.from_numpy(100.0 * (raw["pred_vertices"] + raw["pred_cam_t"][:, None, :])).float()
        res = conv.convert_mhr2smpl(mhr_vertices=mhr_v, single_identity=True, is_tracking=True,
                                    return_smpl_parameters=True, return_fitting_errors=True,
                                    batch_size=a.batch_size)
    t_conv = time.time() - t0
    P = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in res.result_parameters.items()}
    err = np.asarray(res.result_errors, dtype=np.float32).reshape(-1)   # mean vertex dist, metres
    print(f"[convert] {N} frames in {t_conv:.1f}s; fit error mean {err.mean()*1000:.1f} mm, "
          f"median {np.median(err)*1000:.1f} mm, max {err.max()*1000:.1f} mm "
          f"(frame {int(raw['frame_idx'][err.argmax()])})", flush=True)

    joints = smplx_joints(smx, P, dev)
    K = raw["K"].astype(np.float32)
    fidx = raw["frame_idx"].astype(np.int64)
    betas = P["betas"]
    if a.mode != "per_frame":
        assert np.allclose(betas, betas[:1]); betas = betas[0]
    out = dict(joints_cam=joints, K=K, frame_idx=fidx, body_model=np.array("smplx"),
               global_orient=P["global_orient"], body_pose=P["body_pose"], betas=betas,
               transl=P["transl"],
               # extras (not required by the brief)
               left_hand_pose=P["left_hand_pose"], right_hand_pose=P["right_hand_pose"],
               expression=P["expression"], fitting_error_m=err,
               bbox_xyxy=raw["bbox"].astype(np.float32))
    os.makedirs(a.out_dir, exist_ok=True)
    npz = os.path.join(a.out_dir, clip_name(a.video) + ".npz")
    np.savez(npz, **out)

    # ---- consistency: SMPL-X joints vs SAM 3D Body's own 2D keypoints (MHR70)
    uv = project(joints, K)
    kp2d = raw["pred_keypoints_2d"]
    dist = {NAMES[j]: np.linalg.norm(uv[:, j] - kp2d[:, m], axis=-1) for j, m in SMPLX_TO_MHR70.items()}
    rep = {k: dict(median_px=float(np.median(v)), p95_px=float(np.percentile(v, 95)),
                   max_px=float(v.max())) for k, v in dist.items()}
    for k, v in rep.items():
        print(f"[check] {k:11s} SMPL-X vs MHR70 2D: median {v['median_px']:.1f}px "
              f"p95 {v['p95_px']:.1f}px max {v['max_px']:.1f}px")
    check = draw_check(a, joints, K, fidx, kp2d)
    summary = dict(infer=stats, convert=dict(mode=a.mode, seconds=t_conv, batch_size=a.batch_size,
                                             fit_err_mm=dict(mean=float(err.mean()*1000),
                                                             median=float(np.median(err)*1000),
                                                             p95=float(np.percentile(err, 95)*1000),
                                                             max=float(err.max()*1000))),
                   reproj_vs_mhr70=rep, npz=npz, check=check, N=int(len(fidx)),
                   focal_px=dict(min=float(K[:, 0, 0].min()), median=float(np.median(K[:, 0, 0])),
                                 max=float(K[:, 0, 0].max())))
    with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("[convert] wrote", npz, "and summary.json", flush=True)


def draw_check(a, joints, K, fidx, kp2d=None):
    import cv2
    f = a.check_frame
    if f not in set(fidx.tolist()):
        print(f"[check] frame {f} not exported; skipping check image"); return None
    r = int(np.where(fidx == f)[0][0])
    img = next(read_frames(a.video, [f]))[1]
    uv = project(joints[r:r + 1], K[r] if K.ndim == 3 else K)[0]
    for j, p in enumerate(SMPL_PARENTS):
        if p >= 0:
            cv2.line(img, tuple(np.int32(uv[j])), tuple(np.int32(uv[p])), (255, 255, 255), 2, cv2.LINE_AA)
    for j in range(22):
        col = (0, 0, 255) if j in (4, 5, 7, 8) else (0, 255, 255)   # knees/ankles red
        cv2.circle(img, tuple(np.int32(uv[j])), 7 if j in (4, 5, 7, 8) else 5, col, -1, cv2.LINE_AA)
    if kp2d is not None:  # SAM 3D Body's own knees/ankles (MHR70 11-14), green rings
        for m in (11, 12, 13, 14):
            cv2.circle(img, tuple(np.int32(kp2d[r, m])), 11, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(img, f"SAM3DBody->SMPL-X joints_cam projected with K, frame {f}  "
                f"(red=knee/ankle, green ring=SAM3DB MHR70 knee/ankle)", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    os.makedirs(a.out_dir, exist_ok=True)
    p = os.path.join(a.out_dir, f"check_{f}.png")
    cv2.imwrite(p, img)
    print("[check] wrote", p)
    return p


# --------------------------------------------------------------------------- render
def stage_render(a):
    sys.path.insert(0, a.repo)
    import subprocess
    import cv2
    from tools.vis_utils import visualize_sample_together
    raw = np.load(a.raw)
    fidx = raw["frame_idx"]; faces = raw["faces"]
    W, H = 1920, 1080
    s = a.render_scale
    ow, oh = int(2 * W * s) // 2 * 2, int(H * s) // 2 * 2
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{ow}x{oh}", "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt",
                           "yuv420p", "-crf", "23", a.render_out], stdin=subprocess.PIPE)
    row = {int(f): r for r, f in enumerate(fidx)}
    for i, bgr in read_frames(a.video, list(row)):
        r = row[i]
        o = {k: raw[k][r] for k in ("pred_keypoints_2d", "pred_vertices", "pred_cam_t",
                                    "focal_length", "bbox")}
        img = visualize_sample_together(bgr, [o], faces)        # [orig | kp | mesh | side]
        img = np.ascontiguousarray(img[:, 2 * W:].clip(0, 255).astype(np.uint8))
        ff.stdin.write(cv2.resize(img, (ow, oh)).tobytes())
    ff.stdin.close(); ff.wait()
    print("[render] wrote", a.render_out)


# --------------------------------------------------------------------------- selftest
def stage_selftest(a):
    """No SAM 3D Body weights needed: MHR model load, TorchScript vs python MHR,
    zero-pose MHR -> SMPL-X, and the converter's bundled real SAM3D outputs."""
    import glob
    import torch
    Conversion, MHR = _import_converter(a.mhr_repo)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mhr = MHR.from_files(lod=1, device=torch.device(dev))
    print("[selftest] MHR.from_files ok:", mhr.character.mesh.vertices.shape[0], "verts,",
          len(mhr.character.mesh.faces), "faces, device", dev)
    ts_path = os.path.join(a.mhr_repo, "assets", "mhr_model.pt")
    if os.path.exists(ts_path):
        ts = torch.jit.load(ts_path, map_location=dev)
        g = torch.Generator().manual_seed(0)
        idc = 0.8 * torch.randn(8, 45, generator=g); mp = 0.2 * (torch.rand(8, 204, generator=g) - 0.5)
        fe = 0.3 * torch.randn(8, 72, generator=g)
        with torch.no_grad():
            v1, _ = mhr(idc.to(dev), mp.to(dev), fe.to(dev))
            v2, _ = ts(idc.to(dev), mp.to(dev), fe.to(dev))
        print(f"[selftest] python MHR vs TorchScript mhr_model.pt: mean |dv| "
              f"{(v1 - v2).abs().mean().item():.2e} cm, max {(v1 - v2).abs().max().item():.2e} cm")
    smx = _smplx_model(a.smplx, dev)
    conv = Conversion(mhr_model=mhr, smpl_model=smx, method="pytorch", batch_size=a.batch_size)
    # 1) zero pose (identity/pose/expression all zero), placed 3 m in front of the camera
    #    in SAM3D's camera convention (verts y,z flipped, metres) -> SMPL-X
    with torch.no_grad():
        v0, _ = mhr(torch.zeros(1, 45, device=dev), torch.zeros(1, 204, device=dev),
                    torch.zeros(1, 72, device=dev))
    v0 = v0.cpu().numpy()[0] / 100.0
    v0[:, [1, 2]] *= -1
    v0 -= v0.mean(0)
    # (the official function np.stack()s all five keys, so all must be present)
    dummy = [dict(pred_vertices=v0.astype(np.float32), pred_cam_t=np.array([0, 0, 3.0], np.float32),
                  mhr_model_params=np.zeros(204, np.float32), shape_params=np.zeros(45, np.float32),
                  expr_params=np.zeros(72, np.float32))]
    r = conv.convert_sam3d_output_to_smpl(dummy, return_smpl_parameters=True, return_fitting_errors=True)
    P = {k: v.detach().cpu().numpy() for k, v in r.result_parameters.items()}
    J = smplx_joints(smx, P, dev)
    print(f"[selftest] zero-pose MHR -> SMPL-X: fit error {np.asarray(r.result_errors).ravel()[0]*1000:.1f} mm,"
          f" |body_pose| max {np.abs(P['body_pose']).max():.3f} rad, pelvis {J[0,0].round(3)},"
          f" L_knee {J[0,4].round(3)}, R_knee {J[0,5].round(3)}, head {J[0,15].round(3)}")
    # 2) the converter's bundled real SAM 3D Body outputs (4 people, one image)
    files = sorted(glob.glob("./data/sam3d_body_outputs/*.npz"))
    outs = [dict(np.load(f)) for f in files]
    print("[selftest] bundled SAM3D output keys:", sorted(outs[0].keys()))
    for mode in ("per_frame", "tracking"):
        t0 = time.time()
        if mode == "per_frame":
            r = conv.convert_sam3d_output_to_smpl(outs, return_smpl_parameters=True, return_fitting_errors=True)
        else:
            mv = torch.from_numpy(np.stack([100.0 * (o["pred_vertices"] + o["pred_cam_t"][None]) for o in outs])).float()
            r = conv.convert_mhr2smpl(mhr_vertices=mv, single_identity=True, is_tracking=True,
                                      return_smpl_parameters=True, return_fitting_errors=True)
        P = {k: v.detach().cpu().numpy() for k, v in r.result_parameters.items()}
        J = smplx_joints(smx, P, dev)
        e = np.asarray(r.result_errors).ravel() * 1000
        print(f"[selftest] bundled outputs, mode={mode}: {len(outs)} people in {time.time()-t0:.1f}s, "
              f"fit error mm {np.round(e, 1).tolist()}, param shapes "
              f"{ {k: v.shape for k, v in P.items()} }")
        if "focal_length" in outs[0]:
            for o, j in zip(outs, J):
                f = float(o["focal_length"])
                kp = o.get("pred_keypoints_2d")
                if kp is None:
                    continue
                # principal point unknown here; compare after removing the mean offset
                uv = f * j[:, :2] / j[:, 2:3]
                d = [np.linalg.norm((uv[jj] - uv[[4, 5, 7, 8]].mean(0)) - (kp[m] - kp[[11, 12, 13, 14]].mean(0)))
                     for jj, m in ((4, 11), (5, 12), (7, 13), (8, 14))]
                print(f"[selftest]   knee/ankle 2D (centred) SMPL-X vs MHR70: {np.round(d, 1).tolist()} px")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["infer", "convert", "render", "selftest"])
    for k, v in DEF.items():
        p.add_argument("--" + k.replace("_", "-"), dest=k, default=v)
    p.add_argument("--raw", default=None, help="raw SAM3D npz (default <out_dir>/sam3dbody_raw.npz)")
    p.add_argument("--frames", default="", help="e.g. '650' or '600:700'; default all")
    p.add_argument("--fov", choices=["moge2", "none"], default="moge2")
    p.add_argument("--mhr-backend", dest="mhr_backend", choices=["jit", "momentum"], default="jit")
    p.add_argument("--inference-type", dest="inference_type", choices=["full", "body"], default="full")
    p.add_argument("--mode", choices=["tracking", "per_frame"], default="tracking")
    p.add_argument("--batch-size", dest="batch_size", type=int, default=256)
    p.add_argument("--check-frame", dest="check_frame", type=int, default=650)
    p.add_argument("--render-out", dest="render_out", default=None)
    p.add_argument("--render-scale", dest="render_scale", type=float, default=0.5)
    a = p.parse_args()
    a.raw = a.raw or os.path.join(a.out_dir, "sam3dbody_raw.npz")
    a.render_out = a.render_out or os.path.join(a.out_dir, clip_name(a.video) + "_mesh_overlay.mp4")
    for k in ("raw", "out_dir", "video", "boxes", "smplx", "ckpt_dir", "moge", "repo", "mhr_repo", "render_out"):
        setattr(a, k, os.path.abspath(getattr(a, k)))
    dict(infer=stage_infer, convert=stage_convert, render=stage_render, selftest=stage_selftest)[a.stage](a)


if __name__ == "__main__":
    main()
