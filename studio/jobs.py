"""Job steps of the G1 Dance Studio that are not existing scripts. They run inside the studio's job scopes
(studio/pipeline.py launches them with the studio venv's Python).

  jobs.py preview --upload <video> --out <preview.mp4>
      A small H.264 copy of the upload (short side 480 px, with sound) that any browser can play, for choosing
      where to cut. Uploads are often VP9/AV1 (YouTube) or HEVC (phones), which some browsers cannot play.
  jobs.py source --upload <video> --start <s> --end <s> --out <clip.mp4> [--audio <audio.m4a>]
      Cut the dance out of the upload: 30 fps, long side at most 1920 px, H.264, no audio (GVHMR and SAM 3D Body
      read this file). The audio of the same range is kept on its own for the final video.
  jobs.py export --spec <spec.json>
      Bundle one policy checkpoint with its motion, videos and reports, plus a README, and zip it. A checkpoint
      without an exported ONNX policy is evaluated first with scripts/eval_run.sh (which also records its video).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/studio_rl"))
import net_args  # noqa: E402  (network overrides of runs with non-default network sizes)

FPS = 30
MAX_FRAMES = 4500


def run(cmd: list, **kw) -> None:
    cmd = [str(c) for c in cmd]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def count_frames(video: Path) -> int:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=nb_read_packets", "-of", "csv=p=0", str(video)],
                       capture_output=True, text=True, check=True)
    return int(r.stdout.strip())


def source(a: argparse.Namespace) -> None:
    dur = a.end - a.start
    out = Path(a.out)
    tmp = out.with_name(out.stem + ".part.mp4")
    vf = ("fps=30,scale=w='if(gte(iw,ih),min(1920,iw),-2)':h='if(gte(iw,ih),-2,min(1920,ih))',"
          "scale=trunc(iw/2)*2:trunc(ih/2)*2")
    run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a.start:.3f}", "-i", a.upload, "-t", f"{dur:.3f}", "-map", "0:v:0",
         "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-an",
         "-movflags", "+faststart", tmp])
    n = count_frames(tmp)
    if n > MAX_FRAMES:
        tmp.unlink()
        sys.exit(f"the clip has {n} frames; at most {MAX_FRAMES} ({MAX_FRAMES // FPS} s) fit in memory for GVHMR")
    tmp.replace(out)
    print(f"clip: {out} ({n} frames, {n / FPS:.1f} s)", flush=True)
    if a.audio:
        atmp = Path(a.audio).with_name("audio.part.m4a")
        run(["ffmpeg", "-v", "error", "-y", "-ss", f"{a.start:.3f}", "-i", a.upload, "-t", f"{dur:.3f}",
             "-map", "0:a:0", "-vn", "-c:a", "aac", "-b:a", "192k", atmp])
        atmp.replace(a.audio)
        print(f"audio: {a.audio}", flush=True)


def preview(a: argparse.Namespace) -> None:
    out = Path(a.out)
    tmp = out.with_name("preview.part.mp4")
    run(["ffmpeg", "-v", "error", "-y", "-i", a.upload, "-map", "0:v:0", "-map", "0:a:0?",
         "-vf", "fps=30,scale=w='if(gte(iw,ih),-2,480)':h='if(gte(iw,ih),480,-2)'", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k",
         "-movflags", "+faststart", tmp])
    tmp.replace(out)
    print(f"preview: {out}", flush=True)


def played(eval_dir: Path) -> str | None:
    f = eval_dir / "play.log"
    if not f.exists():
        return None
    with open(f, "rb") as fh:
        head = fh.read(4 << 20).decode("utf-8", "replace")
    m = re.search(r"Loading model checkpoint from: (\S+)", head)
    return Path(m.group(1)).stem if m else None


README = """# G1 dance policy: {clip}

Run `{run}`, checkpoint `{stem}`. Bundled by the G1 Dance Studio on {date}.

Source notes: {notes}

## Evaluation (simulation, {envs} runs of the full {clip_s:.0f} s clip)

| completion | falls | joint error | body position error | body rotation error | torso position error |
| --- | --- | --- | --- | --- | --- |
| {completion:.0%} | {falls} | {joint_err_deg:.1f}° | {body_pos_err_cm:.1f} cm | {body_rot_err_deg:.1f}° | {anchor_pos_err_cm:.1f} cm |

## Training settings

{settings}

## Contents

| path | what it is |
| --- | --- |
| `policy/policy.onnx` (+ `policy.onnx.data`) | the policy as ONNX, with BeyondMimic's tracking metadata (joint names and order, default joint positions, action scale, stiffness and damping); for sim-to-sim and deployment |
| `policy/policy.pt` | the same policy as TorchScript |
| `policy/checkpoint/{stem}.pt` | the RSL-RL checkpoint, for Isaac Lab's play.py or more training |
| `policy/params/` | `env.yaml` and `agent.yaml` the run was trained with (plus the studio's `network.json`, `early_stop.json` if it stopped early, and `run_manifest.json`: code version, motion checksum, GPU) |
| `motion/motion.npz` | the reference motion for Isaac Lab (50 fps; joint angles and body poses) |
| `motion/motion.csv` | the same motion at 30 fps, one row per frame: root x y z (m), root qx qy qz qw, then the 29 joint angles (rad) in the MuJoCo model order listed below (motion.npz uses Isaac Lab's order, stored in its `joint_names`) |
| `motion/motion.pkl` | the same motion in GMR's format |
| `motion/retarget_report.md` | joint limits, stance and foot contact of the reference motion |
| `video/rollout.mp4` | the policy in simulation over the whole clip |
| `video/rollout_vs_source.mp4` | the dancer and the robot side by side |
{audio_row}| `eval/report.md`, `eval/{stem}.json` | the evaluation behind the table above |

CSV joint order (Unitree G1 29-DoF MuJoCo model): left hip pitch, roll, yaw, knee, ankle pitch, ankle roll; the
same six for the right leg; waist yaw, roll, pitch; left shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw;
the same seven for the right arm.

## Play it in Isaac Sim

From the Humanoid_RL repository (Isaac Lab 3.0 beta2 install), with `$BUNDLE` set to this folder:

```bash
scripts/isaaclab_run.sh third_party/whole_body_tracking/scripts/play.py --task=Tracking-Flat-G1-v0 --viz kit \\
  --num_envs 1 --full_clip --real-time --motion_file "$BUNDLE/motion/motion.npz" \\
  --checkpoint "$BUNDLE/policy/checkpoint/{stem}.pt"{net_args}
```

Isaac Lab 3.0 runs headless unless `--viz kit` asks for the window. The window plays the clip once and closes.
Replace `--viz kit --real-time` with `--headless --video` to record a video instead. play.py also re-exports the
ONNX policy into `policy/checkpoint/exported/`.

## Notes

- Simulation only: this policy has not been tested in MuJoCo (sim-to-sim) or on a real G1. Do both before any
  hardware run, with the robot on a gantry.

## Provenance and licences

Everything in this bundle is derived from the source video `{source_name}`. The ONNX policy also embeds the whole
reference motion (its joint angles and body poses), so sharing the policy shares the dancer's movement.

- The source video, the dancer's movement and the music belong to their owners. Their licence, or the consent given
  for this project, sets what you may do with this bundle (see `docs/data_policy.md` in the Humanoid_RL
  repository). Several sources are non-commercial or no-derivatives, or consented for this project only.
- The motion was made with tools and models under their own terms, among them the SMPL-X body model and GVHMR
  (non-commercial research use only), SAM 3D Body (SAM License), GMR and BeyondMimic (MIT) and NVIDIA Isaac Sim
  (NVIDIA licence). See `THIRD_PARTY_NOTICES.md` in the repository.
- Keep this bundle private. Before sharing it, check `docs/data_policy.md` and the terms of its source video.
"""


def export(a: argparse.Namespace) -> None:
    spec = json.loads(Path(a.spec).read_text())
    ckpt = Path(spec["checkpoint"])
    stem, run_dir = ckpt.stem, ckpt.parent
    run_dirs = [Path(x) for x in spec["run_dirs"]]
    exported = run_dir / f"exported_{stem}"
    evals = sorted((e for d in run_dirs for e in d.glob("eval*") if (e / "report.md").exists() and played(e) == stem),
                   key=lambda e: (e / "play.log").stat().st_mtime)
    legacy = run_dir / "exported" / "policy.onnx"
    if not exported.exists() and evals and legacy.exists():
        # play.py rewrites exported/ for whichever checkpoint it loads; it belongs to this checkpoint only if
        # it was written during the evaluation that played it (before the end of its play.log)
        end = (evals[-1] / "play.log").stat().st_mtime
        if end - 3600 <= legacy.stat().st_mtime <= end:
            shutil.copytree(run_dir / "exported", exported)
    if not exported.exists() or not evals:
        ev = run_dir / f"eval_{stem}"
        env = dict(os.environ, MOTION_FILE=spec["motion"])
        if spec.get("source"):
            env["SOURCE_VIDEO"] = spec["source"]
        print(f"{stem} has no evaluation with an exported policy yet: evaluating it (about 10 min)", flush=True)
        run([ROOT / "scripts/eval_run.sh", spec["clip"], ev, ckpt], env=env)
        evals.append(ev)
    ev = evals[-1]

    out = Path(spec["out_dir"])
    if out.exists():
        shutil.rmtree(out)
    for sub in ("policy/checkpoint", "policy/params", "motion", "video", "eval"):
        (out / sub).mkdir(parents=True)
    for f in exported.iterdir():
        shutil.copy2(f, out / "policy" / f.name)
    shutil.copy2(ckpt, out / "policy/checkpoint" / ckpt.name)
    for f in (run_dir / "params").glob("*.yaml"):
        shutil.copy2(f, out / "policy/params" / f.name)
    for f in ("network.json", "early_stop.json", "run_manifest.json"):
        if (run_dir / f).exists():
            shutil.copy2(run_dir / f, out / "policy/params" / f)
    net = net_args.overrides(run_dir)
    motion = Path(spec["motion"])
    for f, dest in (("motion.npz", "motion.npz"), ("motion.csv", "motion.csv"), ("motion.pkl", "motion.pkl"),
                    ("report.md", "retarget_report.md")):
        if (motion.parent / f).exists():
            shutil.copy2(motion.parent / f, out / "motion" / dest)
    for f in ("rollout.mp4", "rollout_vs_source.mp4"):
        if (ev / f).exists():
            shutil.copy2(ev / f, out / "video" / f)
    for f in ("report.md", f"{stem}.json"):
        if (ev / f).exists():
            shutil.copy2(ev / f, out / "eval" / f)
    audio_row = ""
    if spec.get("audio") and (out / "video/rollout.mp4").exists():
        # the motion starts at source frame 1 (gmr_retarget_headless.py skips frame 0)
        run(["ffmpeg", "-v", "error", "-y", "-i", out / "video/rollout.mp4", "-ss", f"{1 / FPS:.4f}", "-i",
             spec["audio"], "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
             out / "video/rollout_with_audio.mp4"])
        audio_row = "| `video/rollout_with_audio.mp4` | the rollout with the music of the source video (private use) |\n"

    summary = {"envs": 0, "clip_s": 0, "completion": 0, "falls": "?", "joint_err_deg": float("nan"),
               "body_pos_err_cm": float("nan"), "body_rot_err_deg": float("nan"), "anchor_pos_err_cm": float("nan")}
    if (ev / f"{stem}.json").exists():
        j = json.loads((ev / f"{stem}.json").read_text())
        summary.update({k: j[k] for k in summary if k in j})
    (out / "README.md").write_text(README.format(
        clip=spec["clip"], run=spec["run"], stem=stem, date=dt.date.today().isoformat(),
        source_name=Path(spec["source"]).name if spec.get("source") else "(not recorded)",
        notes=spec.get("notes") or "(none recorded)", audio_row=audio_row,
        net_args="".join(f" \\\n  {x}" for x in net),
        settings="\n".join(f"- {x}" for x in spec.get("settings") or []) or "BeyondMimic's defaults.", **summary))

    zpath = Path(spec["zip"])
    ztmp = zpath.with_name(zpath.stem + ".part.zip")
    with zipfile.ZipFile(ztmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, Path(out.name) / f.relative_to(out))
    ztmp.replace(zpath)
    print(f"bundle: {out}\nzip: {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("source")
    s.add_argument("--upload", required=True)
    s.add_argument("--start", type=float, required=True)
    s.add_argument("--end", type=float, required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--audio")
    v = sub.add_parser("preview")
    v.add_argument("--upload", required=True)
    v.add_argument("--out", required=True)
    e = sub.add_parser("export")
    e.add_argument("--spec", required=True)
    a = ap.parse_args()
    {"source": source, "preview": preview, "export": export}[a.cmd](a)


if __name__ == "__main__":
    main()
