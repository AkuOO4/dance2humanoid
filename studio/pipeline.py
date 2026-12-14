"""G1 Dance Studio back end: projects, pipeline stages and background jobs.

A project takes one dance video through the existing scripts, one reviewable stage at a time:

  source    cut the upload to the dance (<= 150 s), 30 fps, long side <= 1920 px  -> data/studio/<name>/<name>.mp4
  capture   GVHMR + SAM 3D Body + merge + QA renders     scripts/process_clip.sh (STOP_AFTER=capture)
  retarget  GMR retarget, report, side by side, npz      scripts/process_clip.sh
  train     BeyondMimic tracking policy + evaluation     scripts/train_clip.sh (motion snapshot per run)
  export    policy (ONNX, TorchScript, checkpoint), motion, videos, reports and a README, zipped
                                                         studio/jobs.py export -> data/studio/<name>/export/

Each stage is reviewed and approved before the next one can start (or, with auto-run on, approved as soon as it
succeeds). Re-running a stage moves its old outputs to data/studio/<name>/prev/<stage>/ (one previous version is
kept) and resets the later stages. Training runs are never overwritten: every run trains on its own copy of the
motion, so older runs stay valid after the motion is redone.

Each job runs in its own systemd user scope (MemoryMax=20G) in a new session, so it outlives this server and VS Code
and cannot take them down when it runs out of memory. Its log and exit code are files under
data/studio/<name>/jobs/, so the server can be restarted at any time. GPU steps queue on logs/gpu.lock.

Clips processed before the studio existed (data/g1_motion/<clip>) can be imported: their first three stages are
read-only, and their training runs are found from each run's params/env.yaml.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
STUDIO = DATA / "studio"
LOGS = ROOT / "logs"
RUNS = LOGS / "rsl_rl" / "g1_flat"
GPU_LOCK = LOGS / "gpu.lock"
TASK = "Tracking-Flat-G1-v0"
PLAY = ROOT / "third_party/whole_body_tracking/scripts/play.py"
THATTADAVU1_INIT = LOGS / "rsl_rl/init/Thattadavu1_final_iter0.pt"
JOBS_PY = Path(__file__).resolve().parent / "jobs.py"

FPS = 30
MAX_FRAMES = 4500            # GVHMR holds every frame in RAM; longer clips crashed VS Code (scripts/process_clip.sh)
MEMORY_MAX = "20G"
MIN_FREE_GB = 5
# measured on a 75 s web clip (2250 frames, 12288 envs) and studio_test (720 frames), 2026-12-10/11
SEC_PER_FRAME = {"GVHMR": 0.22, "SAM 3D Body": 0.79, "QA renders": 0.19}
SEC_PER_ITER_12288 = 4.4
# Body capture reruns only what a settings change needs (see capture_plan):
#   merge   smoothing / feet settings: sam3d_to_world.py and the QA renders
#   camera  focal length: GVHMR's fit and renders (its tracking and features are cached), then as "merge"
#   full    everything, including the person tracking and SAM 3D Body
CAPTURE_SCOPES = {
    "full": {"per_frame": sum(SEC_PER_FRAME.values()), "fixed": 60,
             "parts": ["GVHMR (tracking and camera fit)", "SAM 3D Body", "merge and clean", "QA videos"]},
    "camera": {"per_frame": 0.17 + SEC_PER_FRAME["QA renders"], "fixed": 60,
               "parts": ["GVHMR camera fit (tracking reused)", "merge and clean", "QA videos"]},
    "merge": {"per_frame": SEC_PER_FRAME["QA renders"], "fixed": 30, "parts": ["merge and clean", "QA videos"]},
}
CAPTURE_MERGE_KEYS = ("smooth", "foot_lock", "level_feet", "ground")
GVHMR_KEEP = ("preprocess", "0_input_video.mp4")  # f_mm-independent GVHMR outputs (tools/demo/demo.py caches them)

NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,39}$")
RUN_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_([A-Za-z0-9_-]+)$")
CKPT_RE = re.compile(r"^model_(\d+)\.pt$")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
STAGES = ("source", "capture", "retarget", "train", "export")
TITLES = {"source": "Video", "capture": "Body capture", "retarget": "Robot motion", "train": "Training",
          "export": "Results & export"}
READONLY_ON_IMPORT = ("source", "capture", "retarget")
sys.path.insert(0, str(ROOT / "scripts/studio_rl"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import early_stop  # noqa: E402  (the trainer's stop-early rule, checked here against earlier runs)
import net_args  # noqa: E402
import scopes  # noqa: E402  (jobs in systemd user scopes)
from errors import StudioError  # noqa: E402
from train_options import (  # noqa: E402  (training option schema and its checks)
    NETWORK_KEYS, TRAIN_GROUPS, TRAIN_OPT, TRAIN_OPTS, as_bool, changed_settings, check_train_opts, num,
    settings_line, stop_rule, train_args,
)

DEFAULTS = {
    "source": {"start": 0.0, "end": None},
    "capture": {"f_mm": 29.0, "smooth": 9, "foot_lock": True, "level_feet": True, "ground": True},
    "retarget": {"scale": "leg", "arms": "limbdir", "flip": False},
    "train": {"iterations": 10000, "envs": 12288, "init": "scratch", **{o["key"]: o["default"] for o in TRAIN_OPTS}},
    "export": {"run": None, "checkpoint": None, "audio": False},
}
SOURCE_DIRS = (DATA / "raw/web", DATA / "raw/hf_bharatnatyam_adavus/videos", DATA / "raw/web_trial")
STATE_LOCK = threading.RLock()


# ---------------------------------------------------------------------------------------------------------------
# helpers

def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def check_name(name: str) -> str:
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise StudioError("Names start with a letter and use only letters, digits, - and _ (at most 40 characters).")
    return name


def clip_dirs(name: str) -> dict[str, Path]:
    return {k: DATA / k / name for k in ("gvhmr", "sam3dbody", "body_motion", "g1_motion")}


def free_gb() -> float:
    return shutil.disk_usage(ROOT).free / 1e9


def mtime(p: Path) -> float | None:
    try:
        return p.stat().st_mtime
    except OSError:
        return None


def tail(path: Path, nbytes: int = 65536) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - nbytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def tail_lines(path: Path, lines: int = 80) -> str:
    """Last lines of a log, with tqdm carriage-return updates collapsed to their latest state."""
    text = ANSI_RE.sub("", tail(path, 262144))
    out = [ln.split("\r")[-1] if "\r" in ln else ln for ln in text.split("\n")]
    out = [ln for ln in out if ln.strip()]
    return "\n".join(out[-lines:])


def probe(video: Path) -> dict:
    """Duration, frame rate, size and audio of a video (ffprobe)."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "format=duration:stream=codec_type,width,height,avg_frame_rate", "-of", "json", str(video)],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise StudioError(f"Not a readable video: {r.stderr.strip()[:300]}")
    j = json.loads(r.stdout or "{}")
    streams = j.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v is None:
        raise StudioError("The file has no video stream.")
    num, _, den = (v.get("avg_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den) if den and float(den) else 0.0
    return {"duration": round(float(j.get("format", {}).get("duration") or 0), 3), "fps": round(fps, 3),
            "width": v.get("width"), "height": v.get("height"),
            "has_audio": any(s.get("codec_type") == "audio" for s in streams)}


def gpu_check(stage: str, envs: int = 12288) -> None:
    """Refuse to start a GPU step when other programs leave too little GPU memory for it. logs/gpu.lock only
    queues this project's own jobs; other GPU users (Isaac Sim demos, ROS nodes) would make it run out of memory."""
    need = {"capture": 8.0, "retarget": 3.0, "play": 4.0}.get(stage)
    if stage == "train":
        need = 11.0 if envs > 8192 else 8.0 if envs > 4096 else 6.0 if envs > 1024 else 4.0
    if not need or gpu_lock_held():  # a studio/pipeline job holds the GPU: this one queues behind it
        return
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        total, used = (float(x) for x in r.stdout.strip().splitlines()[0].split(","))
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return
    free = (total - used) / 1024
    if free >= need:
        return
    r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                       capture_output=True, text=True, timeout=10)
    users = []
    for line in r.stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3:
            users.append(f"{Path(parts[1]).name} (pid {parts[0]}, {parts[2]})")
    raise StudioError(f"The GPU has {free:.1f} GB free and this step needs about {need:g} GB. In use by: "
                      f"{', '.join(users) or 'other programs'}. Close them or wait, then run it again.")


def gpu_lock_held() -> bool:
    if not GPU_LOCK.exists():
        return False
    r = subprocess.run(["flock", "-n", str(GPU_LOCK), "true"], capture_output=True, timeout=10)
    return r.returncode != 0


def system_info() -> dict:
    gpu = None
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0 and r.stdout.strip():
            n, u, mu, mt, t = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
            gpu = {"name": n, "util": int(u), "mem_used": int(mu), "mem_total": int(mt), "temp": int(t)}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    running = []
    for f in sorted(STUDIO.glob("*/project.json")):
        try:
            st = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for slot, job in jobs_of(st):
            if job_state(st["name"], slot, job) == "running":
                title = TITLES.get(slot) or {"play": "Isaac Sim viewer", "preview": "Browser copy of the upload"}.get(slot, slot)
                running.append({"project": st["name"], "slot": slot, "title": title})
    return {"gpu": gpu, "gpu_lock": gpu_lock_held(), "free_gb": round(free_gb(), 1), "running": running}


# ---------------------------------------------------------------------------------------------------------------
# project state

def pdir(name: str) -> Path:
    return STUDIO / check_name(name)


def load(name: str) -> dict:
    f = pdir(name) / "project.json"
    if not f.exists():
        raise StudioError(f"There is no project called {name}.")
    st = json.loads(f.read_text())
    # Projects from before 2026-12-11 kept no copy of the settings a job used: then the stage settings were only
    # ever changed by running it, so they are the ones used.
    changed = False
    for s in STAGES:
        job = st["stages"][s].get("job")
        if job and "params" not in job:
            job["params"] = {**DEFAULTS[s], **st["stages"][s]["params"]}
            changed = True
    if changed:
        with STATE_LOCK:
            save(st)
    return st


def stage_params(st: dict, stage: str) -> dict:
    """Current (draft) settings of a stage, with defaults for settings added after the project was made."""
    return {**DEFAULTS[stage], **st["stages"][stage]["params"]}


def used_params(st: dict, stage: str) -> dict | None:
    """Settings of the stage's last job (its current result), or None."""
    job = st["stages"][stage].get("job")
    return {**DEFAULTS[stage], **job["params"]} if job and job.get("params") is not None else None


def save(st: dict) -> None:
    f = pdir(st["name"]) / "project.json"
    tmp = f.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, indent=2))
    tmp.replace(f)


def new_state(name: str, kind: str, notes: str) -> dict:
    return {"name": name, "kind": kind, "created": now(), "notes": notes, "auto": False, "message": "",
            "upload": None, "upload_info": None, "source_video": None, "source_info": None,
            "stages": {s: {"params": dict(DEFAULTS[s]), "approved": False, "job": None} for s in STAGES},
            "play": None, "runs": [], "approved_run": None, "exports": []}


def name_free(name: str) -> None:
    check_name(name)
    if (STUDIO / name).exists():
        raise StudioError(f"A project called {name} already exists.")
    used = [k for k, d in clip_dirs(name).items() if d.exists()]
    if used:
        raise StudioError(f"{name} is already used by a processed clip (data/{used[0]}/{name}); pick another name, "
                          "or import that clip instead.")


def create_from_upload(name: str, notes: str, upload: Path) -> dict:
    with STATE_LOCK:
        name_free(name)
        info = probe(upload)
        d = STUDIO / name
        (d / "jobs").mkdir(parents=True)
        dest = d / ("upload" + upload.suffix.lower())
        shutil.move(str(upload), dest)
        st = new_state(name, "upload", notes)
        st["upload"], st["upload_info"] = dest.name, info
        st["stages"]["source"]["params"]["end"] = round(min(info["duration"], MAX_FRAMES / FPS), 2)
        st["source_video"] = str(d / f"{name}.mp4")
        st["preview"] = launch(st, "preview", [sys.executable, JOBS_PY, "preview", "--upload", dest,
                                               "--out", d / "preview.mp4"])
        save(st)
        return st


def importable() -> list[dict]:
    out = []
    for d in sorted((DATA / "g1_motion").glob("*/motion.npz")):
        clip = d.parent.name
        if not NAME_RE.match(clip) or (STUDIO / clip).exists():
            continue
        src = next((p / f"{clip}.mp4" for p in SOURCE_DIRS if (p / f"{clip}.mp4").exists()), None)
        out.append({"clip": clip, "source": str(src.relative_to(ROOT)) if src else None})
    return out


def create_import(clip: str, notes: str) -> dict:
    with STATE_LOCK:
        check_name(clip)
        if (STUDIO / clip).exists():
            raise StudioError(f"A project called {clip} already exists.")
        if not (DATA / "g1_motion" / clip / "motion.npz").exists():
            raise StudioError(f"data/g1_motion/{clip}/motion.npz does not exist.")
        (STUDIO / clip / "jobs").mkdir(parents=True)
        st = new_state(clip, "import", notes)
        src = next((p / f"{clip}.mp4" for p in SOURCE_DIRS if (p / f"{clip}.mp4").exists()), None)
        if src:
            st["source_video"], st["source_info"] = str(src), probe(src)
        for s in READONLY_ON_IMPORT:
            st["stages"][s]["approved"] = True
        save(st)
        return st


# ---------------------------------------------------------------------------------------------------------------
# jobs (each in a systemd user scope: studio/scopes.py)

def job_files(name: str, slot: str) -> tuple[Path, Path]:
    d = pdir(name) / "jobs"
    return d / f"{slot}.log", d / f"{slot}.exit"


def jobs_of(st: dict):
    for s in STAGES:
        if st["stages"][s].get("job"):
            yield s, st["stages"][s]["job"]
    if st.get("play"):
        yield "play", st["play"]
    if st.get("preview"):
        yield "preview", st["preview"]


def job_state(name: str, slot: str, job: dict | None) -> str:
    """idle | running | done | failed | stopped"""
    if not job:
        return "idle"
    _, ex = job_files(name, slot)
    if ex.exists():
        try:
            return "done" if int(ex.read_text().strip()) == 0 else "failed"
        except ValueError:
            return "failed"
    if time.time() - job.get("ts", 0) < 30:
        return "running"
    return "running" if scopes.unit_active(job["unit"]) else "stopped"


def busy(st: dict) -> str | None:
    for slot, job in jobs_of(st):
        if slot != "preview" and job_state(st["name"], slot, job) == "running":
            return TITLES.get(slot, "Isaac Sim viewer")
    return None


def launch(st: dict, slot: str, argv: list, env: dict | None = None, **record) -> dict:
    """Start argv in a new systemd user scope; stdout/stderr go to jobs/<slot>.log, the exit code to <slot>.exit."""
    name = st["name"]
    log, ex = job_files(name, slot)
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists():
        log.replace(log.with_name(f"{slot}.prev.log"))
    ex.unlink(missing_ok=True)
    unit = f"studio-{name}-{slot}-{int(time.time())}"
    argv = [str(a) for a in argv]
    full_env = dict(os.environ, GPU_LOCK=str(GPU_LOCK), PYTHONUNBUFFERED="1", **(env or {}))
    scopes.start(unit, argv, log, ex, cwd=ROOT, env=full_env, memory_max=MEMORY_MAX)
    return {"unit": unit, "ts": time.time(), "started": now(), "argv": argv, "env": env or {}, **record}


def stop(name: str, slot: str) -> None:
    with STATE_LOCK:
        st = load(name)
        job = st["play"] if slot == "play" else st["stages"].get(slot, {}).get("job")
        if not job or job_state(name, slot, job) != "running":
            raise StudioError("Nothing is running there.")
        scopes.stop(job["unit"])
        log, _ = job_files(name, slot)
        with open(log, "a") as f:
            f.write(f"== {now()} stopped from the studio\n")
        if st.get("auto"):
            st["auto"], st["message"] = False, "Auto-run was switched off because a step was stopped."
            save(st)


def exit_code(name: str, slot: str) -> str | None:
    _, ex = job_files(name, slot)
    try:
        return ex.read_text().strip()
    except OSError:
        return None


def snapshot(st: dict, stage: str) -> dict:
    """What identifies a stage's current result: its job record, settings used and exit code."""
    rec = st["stages"][stage]
    return {"job": rec.get("job"), "params": used_params(st, stage), "exit": exit_code(st["name"], stage),
            "approved": bool(rec.get("approved"))}


def apply_snapshot(st: dict, stage: str, snap: dict) -> None:
    rec = st["stages"][stage]
    rec["job"] = snap.get("job")
    if rec["job"] is not None and snap.get("params") is not None:
        rec["job"]["params"] = dict(snap["params"])
    if snap.get("params") is not None:
        rec["params"] = dict(snap["params"])
    _, ex = job_files(st["name"], stage)
    if snap.get("exit") is not None:
        ex.write_text(str(snap["exit"]) + "\n")
    else:
        ex.unlink(missing_ok=True)
    rec["approved"] = False


def move_aside(st: dict, stage: str, manifest: dict) -> None:
    """Move the stage's current outputs to prev/<stage>/<kind>/ before it runs again, replacing the version kept
    from before. manifest maps data/<kind>/<name>/ to "*" (everything in it) or a list of entry names. The job
    record, settings and log of that result go with it, so restore() can swap the two versions back and forth."""
    name = st["name"]
    moves = []
    for kind, what in manifest.items():
        src = DATA / kind / name
        if not src.is_dir():
            continue
        names = sorted(c.name for c in src.iterdir()) if what == "*" else [n for n in what if (src / n).exists()]
        if names:
            moves.append((kind, names))
    if not moves:
        return  # nothing to keep: the version kept from before stays
    base = pdir(name) / "prev" / stage
    if base.exists():
        shutil.rmtree(base)
    base.mkdir(parents=True)
    for kind, names in moves:
        (base / kind).mkdir()
        for n in names:
            shutil.move(str(DATA / kind / name / n), str(base / kind / n))
    prev = {"saved": now(), "manifest": {k: manifest[k] for k, _ in moves}, **snapshot(st, stage)}
    log, _ = job_files(name, stage)
    if log.exists():
        shutil.move(str(log), str(base / "job.log"))
    if stage == "capture":
        # The robot motion belongs to the body motion it was made from: it travels with it (even when there is
        # none yet), and the robot motion's own previous version, made from older body motion, is dropped.
        drop_prev(st, "retarget")
        prev["manifest"]["g1_motion"] = "*"
        prev["downstream"] = snapshot(st, "retarget")
        rlog, _ = job_files(name, "retarget")
        if rlog.exists():
            shutil.move(str(rlog), str(base / "retarget.log"))
    st["stages"][stage]["prev"] = prev


def drop_prev(st: dict, stage: str) -> None:
    shutil.rmtree(pdir(st["name"]) / "prev" / stage, ignore_errors=True)
    st["stages"][stage].pop("prev", None)


def _swap_file(a: Path, b: Path) -> None:
    tmp = a.with_name(a.name + ".swap")
    if a.exists():
        shutil.move(str(a), str(tmp))
    if b.exists():
        shutil.move(str(b), str(a))
    if tmp.exists():
        shutil.move(str(tmp), str(b))


def restore(name: str, stage: str) -> dict:
    """Swap a stage's current result with the previous version (and back again). Later steps need approving."""
    with STATE_LOCK:
        st = load(name)
        if stage not in ("capture", "retarget"):
            raise StudioError("Only body capture and robot motion keep a previous version.")
        b = busy(st)
        if b:
            raise StudioError(f"{b} is running; wait for it or stop it first.")
        prev = st["stages"][stage].get("prev")
        base = pdir(name) / "prev" / stage
        if not prev or not base.is_dir():
            raise StudioError("There is no previous version to go back to.")
        tmp = pdir(name) / "prev" / f".swap-{stage}"
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        for kind, what in prev["manifest"].items():
            cur, old = DATA / kind / name, base / kind
            cur.mkdir(parents=True, exist_ok=True)
            names_old = sorted(c.name for c in old.iterdir()) if old.is_dir() else []
            names_cur = sorted(c.name for c in cur.iterdir()) if what == "*" else [n for n in what if (cur / n).exists()]
            (tmp / kind).mkdir()
            for n in names_cur:
                shutil.move(str(cur / n), str(tmp / kind / n))
            for n in names_old:
                shutil.move(str(old / n), str(cur / n))
            if old.exists():
                shutil.rmtree(old)
            shutil.move(str(tmp / kind), str(old))
        shutil.rmtree(tmp, ignore_errors=True)
        _swap_file(job_files(name, stage)[0], base / "job.log")
        cur_snap = snapshot(st, stage)
        apply_snapshot(st, stage, prev)
        new_prev = {"saved": now(), "manifest": prev["manifest"], **cur_snap}
        if "downstream" in prev:
            _swap_file(job_files(name, "retarget")[0], base / "retarget.log")
            new_prev["downstream"] = snapshot(st, "retarget")
            apply_snapshot(st, "retarget", prev["downstream"])
        if stage == "capture":
            drop_prev(st, "retarget")
        st["stages"][stage]["prev"] = new_prev
        for s in STAGES[STAGES.index(stage):]:
            if not (st["kind"] == "import" and s in READONLY_ON_IMPORT):
                st["stages"][s]["approved"] = False
        st["auto"], st["message"] = False, ""
        save(st)
        return st


# ---------------------------------------------------------------------------------------------------------------
# stages

def stage_state(st: dict, stage: str) -> str:
    if st["kind"] == "import" and stage in READONLY_ON_IMPORT:
        return "done"
    return job_state(st["name"], stage, st["stages"][stage].get("job"))


def stage_done_and_approved(st: dict, stage: str) -> bool:
    if stage == "train":  # approval picks a finished run, which may predate the studio (imported clips)
        return bool(st["stages"]["train"]["approved"] and st.get("approved_run"))
    return st["stages"][stage]["approved"] and stage_state(st, stage) == "done"


def unapproved_before(st: dict, stage: str) -> str | None:
    """The first earlier step that is not done and approved (steps are approved in order), or None."""
    for s in STAGES[:STAGES.index(stage)]:
        if st["kind"] == "import" and s in READONLY_ON_IMPORT:
            continue
        if not stage_done_and_approved(st, s):
            return s
    return None


def clean_params(stage: str, params: dict) -> dict:
    """Known settings of a stage only, as plain values (drafts are stored as typed; they are checked on run)."""
    out = {}
    for k, v in (params or {}).items():
        if k not in DEFAULTS.get(stage, {}):
            continue
        if v is None or isinstance(v, (bool, int, float)):
            out[k] = v
        elif isinstance(v, str) and len(v) <= 120:
            out[k] = v
    return out



def check_capture(p: dict) -> dict:
    p["f_mm"] = num(p["f_mm"], 10, 200, "Focal length (mm)")
    w = num(p["smooth"], 1, 61, "Smoothing window", integer=True)
    if w != 1 and (w < 5 or w % 2 == 0):
        raise StudioError("The smoothing window must be 1 (off) or an odd number of frames from 5 to 61.")
    p["smooth"] = w
    for k in ("foot_lock", "level_feet", "ground"):
        p[k] = as_bool(p[k])
    return p


def check_retarget(p: dict) -> dict:
    if p["scale"] not in ("leg", "height") or p["arms"] not in ("limbdir", "gmr"):
        raise StudioError("Unknown retarget option.")
    p["flip"] = as_bool(p["flip"])
    return p


def check_train(p: dict) -> dict:
    p["envs"] = num(p["envs"], 64, 16384, "Parallel simulations", integer=True)
    p["iterations"] = num(p["iterations"], 10, 100000, "Iterations", integer=True)
    return check_train_opts(p)


def run_network(run: str) -> dict:
    """Network of a run's latest folder that recorded one (network.json), else BeyondMimic's default."""
    for d in reversed(run_dirs(run)):
        f = d / "network.json"
        if f.exists():
            try:
                net = json.loads(f.read_text())
                return {"actor_dims": ", ".join(map(str, net["actor"]["hidden_dims"])),
                        "critic_dims": ", ".join(map(str, net["critic"]["hidden_dims"])),
                        "activation": str(net["actor"]["activation"])}
            except (OSError, ValueError, KeyError, TypeError):
                break
    return {k: TRAIN_OPT[k]["default"] for k in NETWORK_KEYS}


def capture_env(p: dict) -> dict:
    p = {**DEFAULTS["capture"], **p}
    return {"F_MM": f"{float(p['f_mm']):g}", "SMOOTH_WINDOW": str(int(p["smooth"])),
            **{k.upper(): "1" if as_bool(p[k]) else "0" for k in CAPTURE_MERGE_KEYS if k != "smooth"}}


def capture_plan(st: dict, p: dict, mode: str = "fresh") -> dict:
    """Which parts of body capture a run with settings p redoes, what moves aside, and roughly how long it takes.
    Only settings that differ from the current result's are redone; with nothing changed (or mode "full"),
    everything is. The cached parts must exist for a partial run."""
    name = st["name"]
    cd = clip_dirs(name)
    used = used_params(st, "capture") if stage_state(st, "capture") == "done" else None
    stem = Path(st["source_video"]).stem if st.get("source_video") else name
    gv_pre = cd["gvhmr"] / "preprocess"
    has_pre = all((gv_pre / f).exists() for f in ("bbx.pt", "vitpose.pt", "vit_features.pt"))
    has_sam = (cd["sam3dbody"] / f"{stem.lower()}.npz").exists()
    has_gv = (cd["gvhmr"] / "hmr4d_results.pt").exists()
    scope = "full"
    if mode != "full" and used:
        try:
            f_changed = abs(float(p["f_mm"]) - float(used["f_mm"])) > 1e-6
        except (TypeError, ValueError):
            f_changed = True
        merge_changed = any(str(p.get(k)) != str(used.get(k)) for k in CAPTURE_MERGE_KEYS)
        if f_changed and has_pre and has_sam:
            scope = "camera"
        elif not f_changed and merge_changed and has_gv and has_sam:
            scope = "merge"
    if scope == "full":
        manifest = {k: "*" for k in cd}
    elif scope == "camera":
        gv = cd["gvhmr"]
        manifest = {"gvhmr": sorted(c.name for c in gv.iterdir() if c.name not in GVHMR_KEEP) if gv.is_dir() else [],
                    "body_motion": "*", "g1_motion": "*"}
    else:
        manifest = {"body_motion": "*", "g1_motion": "*"}
    frames = (st.get("source_info") or {}).get("frames") or 0
    sc = CAPTURE_SCOPES[scope]
    return {"scope": scope, "parts": sc["parts"], "manifest": manifest,
            "estimate_s": int(sc["per_frame"] * frames + sc["fixed"]) if frames else None}


def prerequisite(st: dict, stage: str) -> str | None:
    """Why the stage cannot run now, or None."""
    if st["kind"] == "import" and stage in READONLY_ON_IMPORT:
        return "Imported clip: this step was done before the studio. Make a new project from the video to redo it."
    b = busy(st)
    if b:
        return f"{b} is running."
    i = STAGES.index(stage)
    if stage == "export":
        return None if any(r["final"] is not None for r in runs_info(st)) else "Train a policy first."
    if i > 0 and not stage_done_and_approved(st, STAGES[i - 1]):
        return f"Approve “{TITLES[STAGES[i - 1]]}” first."
    return None


def reset_after(st: dict, stage: str) -> None:
    for s in STAGES[STAGES.index(stage) + 1:]:
        if st["kind"] == "import" and s in READONLY_ON_IMPORT:
            continue
        if s in ("capture", "retarget"):
            st["stages"][s]["job"] = None
        st["stages"][s]["approved"] = False
    st["stages"][stage]["approved"] = False


def run_stage(name: str, stage: str, params: dict | None, mode: str = "fresh") -> dict:
    with STATE_LOCK:
        st = load(name)
        _run(st, stage, params or {}, mode)
        save(st)
        return st


def _run(st: dict, stage: str, params: dict, mode: str) -> None:
    if stage not in STAGES:
        raise StudioError("Unknown step.")
    why = prerequisite(st, stage)
    if why:
        raise StudioError(why)
    name, d = st["name"], pdir(st["name"])
    p = {**stage_params(st, stage), **clean_params(stage, params)}
    src = Path(st["source_video"]) if st.get("source_video") else None

    if stage == "source":
        info = st["upload_info"]
        start = num(p["start"], 0, info["duration"], "Start (s)")
        end = num(p["end"] if p["end"] is not None else info["duration"], 0, info["duration"] + 0.5, "End (s)")
        if end - start < 1:
            raise StudioError("The clip must be at least 1 s long.")
        if round((end - start) * FPS) > MAX_FRAMES:
            raise StudioError(f"The clip is {end - start:.1f} s; at most {MAX_FRAMES // FPS} s fit in memory. "
                              "Split longer dances into several projects.")
        p.update(start=round(start, 3), end=round(end, 3))
        argv = [sys.executable, JOBS_PY, "source", "--upload", d / st["upload"], "--start", p["start"],
                "--end", p["end"], "--out", src]
        if info.get("has_audio"):
            argv += ["--audio", d / "audio.m4a"]
        job = launch(st, stage, argv, params=dict(p))
        (d / "thumb.jpg").unlink(missing_ok=True)

    elif stage == "capture":
        if free_gb() < MIN_FREE_GB:
            raise StudioError(f"Only {free_gb():.1f} GB free; body capture needs at least {MIN_FREE_GB} GB.")
        p = check_capture(p)
        gpu_check("capture")
        plan = capture_plan(st, p, mode)
        if mode != "resume":
            move_aside(st, stage, plan["manifest"])
        record = {"scope": plan["scope"], "estimate_s": plan["estimate_s"]}
        job = launch(st, stage, [ROOT / "scripts/process_clip.sh", name, src],
                     {"STOP_AFTER": "capture", **capture_env(p)}, params=dict(p), **record)

    elif stage == "retarget":
        p = check_retarget(p)
        gpu_check("retarget")
        if mode != "resume":
            move_aside(st, stage, {"g1_motion": "*"})
        cap = used_params(st, "capture") or stage_params(st, "capture")
        job = launch(st, stage, [ROOT / "scripts/process_clip.sh", name, src],
                     {**capture_env(cap), "GMR_SCALE": p["scale"], "GMR_ARMS": p["arms"],
                      "GMR_FLIP": "1" if p["flip"] else "0"}, params=dict(p))

    elif stage == "train":
        job = _train(st, p, mode)

    else:  # export
        job = _export(st, p)

    st["stages"][stage]["params"] = p
    st["stages"][stage]["job"] = job
    reset_after(st, stage)
    st["message"] = ""


def _train(st: dict, p: dict, mode: str) -> dict:
    name, d = st["name"], pdir(st["name"])
    if free_gb() < 2:
        raise StudioError(f"Only {free_gb():.1f} GB free; training needs about 1 GB per run.")
    env = {}
    if mode.startswith("resume:"):  # same run, from its latest checkpoint, with the settings it started with
        run = mode.split(":", 1)[1]
        rec = next((r for r in st["runs"] if r["run"] == run), None)
        if rec is None:
            raise StudioError("Only runs started in the studio can be resumed here.")
        ck = checkpoints(run)
        if not ck:
            raise StudioError(f"{run} has no checkpoint yet; start a new run instead.")
        last = max(ck)
        if last >= rec["iterations"] - 1:
            raise StudioError(f"{run} already reached its last iteration.")
        if any((x / "early_stop.json").exists() for x in run_dirs(run)):
            raise StudioError(f"{run} stopped early on purpose; continue it as a new run instead.")
        gpu_check("train", rec["envs"])
        argv = [ROOT / "scripts/train_clip.sh", name, run, rec["iterations"], rec["envs"], ck[last],
                *rec.get("args", [])]
        env = {**{k: v for k, v in rec.get("env", {}).items() if k != "STUDIO_RESET_STD"},
               "MOTION_FILE": rec["motion"], "START_ITER": str(last)}
        if rec.get("source"):
            env["SOURCE_VIDEO"] = rec["source"]
        return launch(st, "train", argv, env, run=run, params=dict(rec.get("settings") or p))

    p = check_train(p)
    envs, iters = p["envs"], p["iterations"]
    motion = clip_dirs(name)["g1_motion"] / "motion.npz"
    if not motion.exists():
        raise StudioError("There is no robot motion yet (data/g1_motion/<name>/motion.npz).")
    gpu_check("train", envs)
    k = 1 + max([int(m.group(1)) for r in st["runs"] if (m := re.search(r"_t(\d+)$", r["run"]))] or [0])
    run = f"{name}_t{k:02d}"
    init, start, total = "none", 0, iters
    if p["init"] == "thattadavu1":
        if not THATTADAVU1_INIT.exists():
            raise StudioError("The Thattadavu1 warm-start checkpoint is missing.")
        init = THATTADAVU1_INIT
        p.update({k: TRAIN_OPT[k]["default"] for k in NETWORK_KEYS})  # it was trained with the default networks
    elif str(p["init"]).startswith("continue:"):
        base = p["init"].split(":", 1)[1]
        if base not in {r["run"] for r in runs_info(st)}:
            raise StudioError("Unknown run to continue from.")
        ck = checkpoints(base)
        if not ck:
            raise StudioError(f"{base} has no checkpoint.")
        start = max(ck)
        init, total = ck[start], start + iters
        p.update(run_network(base))  # a checkpoint only loads into networks of its own shape
    elif p["init"] != "scratch":
        raise StudioError("Unknown starting point.")
    # record only what applies: a loaded policy brings its own noise; the noise reset needs a policy to load
    p["reset_std" if init == "none" else "init_std"] = TRAIN_OPT["reset_std" if init == "none" else "init_std"]["default"]
    args, extra_env = train_args(p, start, warm=init != "none")
    snap = d / "train" / run
    snap.mkdir(parents=True, exist_ok=True)
    for f in ("motion.npz", "motion.csv", "motion.pkl", "report.md"):
        if (motion.parent / f).exists():
            shutil.copy2(motion.parent / f, snap / f)
    rec = {"run": run, "created": now(), "iterations": total, "envs": envs, "init": str(p["init"]), "start": start,
           "motion": str(snap / "motion.npz"), "source": st.get("source_video"),
           "motion_settings": {s: used_params(st, s) for s in ("capture", "retarget")},
           "settings": dict(p), "args": args, "env": extra_env}
    st["runs"].append(rec)
    env = {**extra_env, "MOTION_FILE": rec["motion"], "START_ITER": str(start)}
    if rec["source"]:
        env["SOURCE_VIDEO"] = rec["source"]
    return launch(st, "train", [ROOT / "scripts/train_clip.sh", name, run, total, envs, init, *args], env, run=run,
                  params=dict(p))


def _export(st: dict, p: dict) -> dict:
    name, d = st["name"], pdir(st["name"])
    runs = {r["run"]: r for r in runs_info(st)}
    run = p.get("run") or st.get("approved_run") or next((r for r in runs if runs[r]["final"] is not None), None)
    if run not in runs:
        raise StudioError("Pick a training run.")
    ck = checkpoints(run)
    stem = p.get("checkpoint") or (f"model_{max(ck)}" if ck else None)
    m = re.match(r"^model_(\d+)$", str(stem or ""))
    if not m or int(m.group(1)) not in ck:
        raise StudioError("Pick a checkpoint of that run.")
    ckpt = ck[int(m.group(1))]
    info = runs[run]
    motion = Path(info["motion"]) if info.get("motion") else None
    if not motion or not motion.exists():
        raise StudioError(f"The motion {run} was trained on is missing ({motion}).")
    audio = d / "audio.m4a"
    p.update(run=run, checkpoint=stem, audio=bool(p.get("audio")) and audio.exists())
    xid = f"{run}_{stem}"
    out = d / "export" / f"{name}_{xid}"
    spec = {"clip": name, "run": run, "checkpoint": str(ckpt), "run_dir": str(ckpt.parent),
            "run_dirs": [str(x) for x in run_dirs(run)], "motion": str(motion),
            "source": st.get("source_video") if st.get("source_video") and Path(st["source_video"]).exists() else None,
            "audio": str(audio) if p["audio"] else None, "out_dir": str(out), "zip": str(out) + ".zip",
            "notes": st.get("notes", ""), "kind": st["kind"],
            "settings": [settings_line(c) for c in changed_settings(info.get("settings"))]}
    (d / "export").mkdir(exist_ok=True)
    spec_file = d / "export" / f"{xid}.spec.json"
    spec_file.write_text(json.dumps(spec, indent=2))
    st["exports"] = [e for e in st["exports"] if e["id"] != xid] + [
        {"id": xid, "run": run, "checkpoint": stem, "created": now(), "dir": str(out), "zip": str(out) + ".zip"}]
    return launch(st, "export", [sys.executable, JOBS_PY, "export", "--spec", spec_file], export_id=xid,
                  params=dict(p))


def approve(name: str, stage: str, run: str | None = None) -> dict:
    with STATE_LOCK:
        st = load(name)
        _approve(st, stage, run)
        save(st)
        return st


def _approve(st: dict, stage: str, run: str | None = None) -> None:
    if stage not in STAGES or stage == "export":
        raise StudioError("Unknown step.")
    first = unapproved_before(st, stage)
    if first:
        raise StudioError(f"Approve “{TITLES[first]}” first.")
    if stage == "train":
        runs = {r["run"]: r for r in runs_info(st)}
        job = st["stages"]["train"].get("job")
        run = run or (job or {}).get("run")
        if run not in runs or not runs[run]["evals"]:
            raise StudioError("Pick a run that has finished and been evaluated.")
        if job and job.get("run") == run and stage_state(st, "train") == "running":
            raise StudioError("That run is still going.")
        st["approved_run"] = run
        st["stages"]["export"]["params"]["run"] = run
        st["stages"]["export"]["params"]["checkpoint"] = None
    elif stage_state(st, stage) != "done":
        raise StudioError("This step has not finished successfully yet.")
    st["stages"][stage]["approved"] = True


def set_auto(name: str, auto: bool, params: dict | None) -> dict:
    with STATE_LOCK:
        st = load(name)
        for s, sp in (params or {}).items():
            if s in DEFAULTS and isinstance(sp, dict):
                st["stages"][s]["params"].update(clean_params(s, sp))
        st["auto"], st["message"] = bool(auto), ""
        save(st)
    if auto:
        tick_project(name)
    return load(name)


def save_params(name: str, stage: str, params: dict) -> None:
    """Save a stage's draft settings (the form as typed); they are checked when the stage runs."""
    with STATE_LOCK:
        st = load(name)
        if stage not in DEFAULTS:
            raise StudioError("Unknown step.")
        if st["kind"] == "import" and stage in READONLY_ON_IMPORT:
            raise StudioError("This step of an imported clip is read-only.")
        st["stages"][stage]["params"].update(clean_params(stage, params))
        save(st)


def tick_project(name: str) -> None:
    """Auto-run: approve each finished step and start the next one, until the export is built."""
    with STATE_LOCK:
        st = load(name)
        if not st.get("auto"):
            return
        try:
            for stage in STAGES:
                if st["kind"] == "import" and stage in READONLY_ON_IMPORT:
                    continue
                rec, state = st["stages"][stage], stage_state(st, stage)
                if stage != "export" and stage_done_and_approved(st, stage):
                    continue
                if stage == "export":
                    exp = (rec.get("job") or {}).get("export_id")
                    if state == "done" and exp and exp.startswith(f"{st.get('approved_run')}_"):
                        st["auto"], st["message"] = False, "Auto-run finished: the export is ready."
                    elif state in ("failed", "stopped") and exp:
                        st["auto"], st["message"] = False, "Auto-run stopped: the export failed (see its log)."
                    elif state != "running":
                        _run(st, "export", {"run": st.get("approved_run"), "checkpoint": None}, "fresh")
                    break
                if state == "running":
                    break
                if state == "done":
                    _approve(st, stage)
                    continue
                if state in ("failed", "stopped"):
                    st["auto"] = False
                    st["message"] = f"Auto-run stopped: “{TITLES[stage]}” {state}. Check its log, then run it again."
                    break
                _run(st, stage, {}, "fresh")  # idle
                break
        except StudioError as e:
            st["auto"], st["message"] = False, f"Auto-run stopped: {e}"
        save(st)


def auto_loop(stop_event: threading.Event, period: float = 10.0) -> None:
    while not stop_event.wait(period):
        for f in STUDIO.glob("*/project.json"):
            try:
                if json.loads(f.read_text()).get("auto"):
                    tick_project(f.parent.name)
            except (OSError, json.JSONDecodeError, StudioError):
                continue


def play(name: str, run: str, stem: str) -> dict:
    """Open the policy in the Isaac Sim window (play.py, one pass of the clip in real time)."""
    with STATE_LOCK:
        st = load(name)
        b = busy(st)
        if b:
            raise StudioError(f"{b} is running.")
        runs = {r["run"]: r for r in runs_info(st)}
        if run not in runs:
            raise StudioError("Unknown run.")
        m = re.match(r"^model_(\d+)$", str(stem))
        ck = checkpoints(run)
        if not m or int(m.group(1)) not in ck:
            raise StudioError("Unknown checkpoint.")
        motion = runs[run]["motion"]
        if not motion or not Path(motion).exists():
            raise StudioError("The motion of that run is missing.")
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            raise StudioError("The studio server has no display, so it cannot open an Isaac Sim window.")
        gpu_check("play")
        # Isaac Lab 3.0 runs headless unless a visualizer is asked for: "--viz kit" opens the Isaac Sim window
        st["play"] = launch(st, "play", ["flock", GPU_LOCK, ROOT / "scripts/isaaclab_run.sh", PLAY, f"--task={TASK}",
                                         "--viz", "kit", "--num_envs", "1", "--full_clip", "--real-time",
                                         "--motion_file", motion, "--checkpoint", ck[int(m.group(1))],
                                         *net_args.overrides(ck[int(m.group(1))])],
                            run=run, checkpoint=stem)
        save(st)
        return st


# ---------------------------------------------------------------------------------------------------------------
# training runs

def run_dirs(run: str) -> list[Path]:
    if not NAME_RE.match(run):
        return []
    out = []
    for suffix in ("", "_r1", "_r2", "_r3"):
        out += [p for p in RUNS.glob(f"????-??-??_??-??-??_{run}{suffix}") if p.is_dir()]
    return sorted(out, key=lambda p: p.name)


def checkpoints(run: str) -> dict[int, Path]:
    ck: dict[int, Path] = {}
    for d in run_dirs(run):
        for f in d.glob("model_*.pt"):
            m = CKPT_RE.match(f.name)
            if m:
                ck[int(m.group(1))] = f
    return ck


_text_cache: dict[str, tuple[float, object]] = {}


def _cached(path: Path, fn):
    m = mtime(path)
    if m is None:
        return None
    c = _text_cache.get(str(path))
    if c and c[0] == m:
        return c[1]
    val = fn(path)
    _text_cache[str(path)] = (m, val)
    return val


def run_motion_file(d: Path) -> str | None:
    def read(f: Path):
        with open(f, errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if s.startswith("motion_file:"):
                    return s.split(":", 1)[1].strip().strip("'\"")
        return None
    return _cached(d / "params" / "env.yaml", read)


def played_checkpoint(eval_dir: Path) -> str | None:
    """Checkpoint whose rollout video is in this eval folder (the line is near the top of play.log)."""
    def read(f: Path):
        with open(f, "rb") as fh:
            head = fh.read(4 << 20).decode("utf-8", "replace")
        m = re.search(r"Loading model checkpoint from: (\S+)", head)
        return Path(m.group(1)).stem if m else None
    return _cached(eval_dir / "play.log", read)


def legacy_runs(clip: str) -> list[str]:
    target = str(DATA / "g1_motion" / clip / "motion.npz")
    names = set()
    if RUNS.exists():
        for d in RUNS.iterdir():
            m = RUN_DIR_RE.match(d.name)
            if m and d.is_dir() and run_motion_file(d) == target:
                names.add(m.group(1))
    return sorted(n for n in names if not (re.search(r"_r[123]$", n) and n[:-3] in names))


class TrainLog:
    """Incremental parser of RSL-RL console logs (logs/train_<run>.log)."""

    KEYS = {"Mean episode length": "eplen", "Mean action std": "std", "Mean reward": "reward",
            "Episode_Termination/ee_body_pos": "ee_term", "Episode_Termination/anchor_pos": "anchor_term",
            "Metrics/motion/error_body_pos": "body_err", "Metrics/motion/error_anchor_pos": "anchor_err",
            "Steps per second": "sps", "Time elapsed": "elapsed", "ETA": "eta"}
    ITER = re.compile(r"Learning iteration (\d+)/(\d+)")

    def __init__(self):
        self.offset, self.partial, self.cur, self.rows, self.total, self.inode = 0, "", None, {}, None, None

    def update(self, path: Path) -> None:
        try:
            stt = path.stat()
        except OSError:
            return
        if stt.st_ino != self.inode or stt.st_size < self.offset:
            self.__init__()
            self.inode = stt.st_ino
        if stt.st_size == self.offset:
            return
        with open(path, "rb") as f:
            f.seek(self.offset)
            chunk = f.read()
        self.offset += len(chunk)
        lines = (self.partial + chunk.decode("utf-8", "replace")).split("\n")
        self.partial = lines.pop()
        for raw in lines:
            line = ANSI_RE.sub("", raw).strip()
            m = self.ITER.search(line)
            if m:
                self.cur = {"it": int(m.group(1))}
                self.total = int(m.group(2))
                self.rows[self.cur["it"]] = self.cur
                continue
            if self.cur is None or ":" not in line:
                continue
            k, _, v = line.partition(":")
            key = self.KEYS.get(k.strip())
            if key:
                v = v.strip()
                try:
                    self.cur[key] = v if key in ("elapsed", "eta") else float(v.split()[0])
                except (ValueError, IndexError):
                    pass


_train_logs: dict[str, TrainLog] = {}


def train_progress(run: str) -> dict | None:
    rows, total = {}, None
    for suffix in ("", "_r1", "_r2", "_r3"):
        path = LOGS / f"train_{run}{suffix}.log"
        if not path.exists():
            continue
        tl = _train_logs.setdefault(str(path), TrainLog())
        tl.update(path)
        rows.update(tl.rows)
        total = tl.total or total
    if not rows:
        return None
    its = sorted(rows)
    last = rows[its[-1]]
    step = max(1, len(its) // 300)
    hist = [rows[i] for i in its[::step]] + ([last] if its[-1] % step else [])
    return {"it": last["it"], "total": total, "last": last,
            "history": [{k: r.get(k) for k in ("it", "eplen", "body_err", "ee_term")} for r in hist]}


def eval_summary(e: Path, stem: str | None) -> dict | None:
    if not stem:
        return None
    f = e / f"{stem}.json"
    def read(p: Path):
        try:
            j = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        return {k: j.get(k) for k in ("completion", "falls", "envs", "clip_s", "joint_err_deg", "body_pos_err_cm",
                                      "body_rot_err_deg", "anchor_pos_err_cm", "pelvis_z_cm", "ref_pelvis_z_cm")}
    return _cached(f, read)


def runs_info(st: dict) -> list[dict]:
    recs = {r["run"]: r for r in st["runs"]}
    names = list(recs)
    if st["kind"] == "import":
        legacy = legacy_runs(st["name"])
        names = legacy + [n for n in names if n not in legacy]
    job = st["stages"]["train"].get("job") or {}
    jstate = job_state(st["name"], "train", job) if job else "idle"
    try:
        rule = stop_rule(check_train(dict(stage_params(st, "train"))))
    except StudioError:  # a draft being typed
        rule = None
    out = []
    for run in names:
        dirs = run_dirs(run)
        ck = checkpoints(run)
        rec = recs.get(run)
        motion = rec["motion"] if rec else next((run_motion_file(x) for x in dirs if run_motion_file(x)), None)
        evals = []
        for x in dirs:
            for e in sorted(x.glob("eval*")):
                if (e / "report.md").exists():
                    stem = played_checkpoint(e)
                    evals.append({"label": e.name, "dir": x.name, "played": stem, "updated": mtime(e / "report.md"),
                                  "summary": eval_summary(e, stem),
                                  "videos": [v for v in ("rollout.mp4", "rollout_vs_source.mp4") if (e / v).exists()]})
        if job.get("run") == run and jstate == "running":
            status = "evaluating" if "evaluating" in tail(job_files(st["name"], "train")[0], 4096) else "training"
        elif evals:
            status = "finished"
        elif ck:
            status = "stopped" if rec else "no evaluation"
        else:
            status = "starting" if (job.get("run") == run and jstate == "running") else "empty"
        stopped = next((j for x in reversed(dirs) if (j := _cached(x / "early_stop.json", _read_json))), None)
        progress = train_progress(run)
        settings = (rec or {}).get("settings")
        would = None
        if rule and progress and status in ("finished", "no evaluation", "stopped") and not stopped:
            would = would_stop(run, rule, (rec or {}).get("start", 0))
        out.append({"run": run, "studio": rec is not None, "status": status, "created": (rec or {}).get("created"),
                    "iterations": (rec or {}).get("iterations"), "envs": (rec or {}).get("envs"),
                    "init": (rec or {}).get("init"), "motion": motion, "dirs": [x.name for x in dirs],
                    "checkpoints": sorted(ck), "final": max(ck) if ck else None, "evals": evals,
                    "exported": sorted({x.name[len("exported_"):] for dd in dirs for x in dd.glob("exported_model_*")}),
                    "progress": progress, "settings": settings, "changed": changed_settings(settings),
                    "network": run_network(run), "early_stop": stopped, "fail": fail_timeline(dirs),
                    "would_stop": would})
    return out


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


_would_cache: dict[str, tuple] = {}


def would_stop(run: str, rule: dict, start: int) -> dict | None:
    """Where the stop-early rule (the training form's current draft) would have ended this run, from its log."""
    tl_rows = {}
    for suffix in ("", "_r1", "_r2", "_r3"):
        tl = _train_logs.get(str(LOGS / f"train_{run}{suffix}.log"))
        if tl:
            tl_rows.update(tl.rows)
    if not tl_rows:
        return None
    key = json.dumps([rule, start, len(tl_rows), max(tl_rows)])
    c = _would_cache.get(run)
    if c and c[0] == key:
        return c[1]
    rows = [(i, tl_rows[i].get("eplen"), tl_rows[i].get("body_err")) for i in sorted(tl_rows)]
    hit = early_stop.first_stop(rows, **{**rule, "start_it": start})
    res = {"it": hit[0], "reason": hit[1], "of": max(tl_rows) + 1} if hit else {"it": None, "of": max(tl_rows) + 1}
    _would_cache[run] = (key, res)
    return res


FAIL_TERMS = {"ee_body_pos": "foot or hand height", "anchor_pos": "torso height", "anchor_ori": "torso tilt"}
FAIL_RECENT = 500  # iterations in the "recent" view of the failure timeline
FAIL_ROWS = 24     # rows of the heat map over the whole run


def _fail_summary(path: Path) -> dict | None:
    j = _read_json(path)
    if not j or not j.get("blocks"):
        return None
    n, steps, terms, step_s = int(j["bins"]), int(j["steps"]), list(j["terms"]), float(j["step_s"])
    bin_s = steps / n * step_s

    def rates(blocks):
        """Per second of the clip: the chance of a reset while dancing through it once, split by reason. From the
        reset rate per second of robot time spent there, so short episodes that start mid-second count fairly."""
        time_s = [sum(b["visits"][i] for b in blocks) * step_s for i in range(n)]
        fails = {t: [sum(b["fails"][t][i] for b in blocks) for i in range(n)] for t in terms}
        out = {t: [0.0] * n for t in terms}
        for i in range(n):
            total = sum(fails[t][i] for t in terms)
            if time_s[i] < 1 or not total:
                continue
            p = 1 - math.exp(-total / time_s[i] * bin_s)
            for t in terms:
                out[t][i] = round(p * fails[t][i] / total, 5)
        return {"time_s": [round(x, 1) for x in time_s], "fails": out}

    blocks = sorted(j["blocks"], key=lambda b: b["from"])
    last = blocks[-1]["to"]
    recent = [b for b in blocks if b["to"] > last - FAIL_RECENT]
    groups = [blocks[i * len(blocks) // FAIL_ROWS:(i + 1) * len(blocks) // FAIL_ROWS] for i in range(FAIL_ROWS)]
    heat = []
    for g in (x for x in groups if x):
        r = rates(g)
        heat.append({"from": g[0]["from"], "to": g[-1]["to"],
                     "rate": [round(sum(r["fails"][t][i] for t in terms), 5) for i in range(n)]})
    return {"bins": n, "bin_s": bin_s, "clip_s": float(j["clip_s"]),
            "terms": [{"key": t, "label": FAIL_TERMS.get(t, t.replace("_", " "))} for t in terms],
            "recent": {"from": recent[0]["from"], "to": last, **rates(recent)}, "heat": heat}


def fail_timeline(dirs: list[Path]) -> dict | None:
    """Where in the clip training episodes fail (fail_bins.json of the run's latest folder that has one)."""
    for d in reversed(dirs):
        if (d / "fail_bins.json").exists():
            return _cached(d / "fail_bins.json", _fail_summary)
    return None


# ---------------------------------------------------------------------------------------------------------------
# view for the UI

def media(key: str, path: Path | None, label: str, **extra) -> dict | None:
    m = mtime(path) if path else None
    return {"key": key, "label": label, "v": int(m), **extra} if m else None


CAPTURE_MEDIA = (("overlay.mp4", "Body on video"), ("global.mp4", "World view"), ("views.mp4", "Front / side / top"))
PREV_MEDIA = {  # file key -> (stage, data kind, file, label); files of the previous version in prev/<stage>/<kind>/
    "prev_capture_overlay": ("capture", "body_motion", "overlay.mp4", "Body on video"),
    "prev_capture_global": ("capture", "body_motion", "global.mp4", "World view"),
    "prev_capture_views": ("capture", "body_motion", "views.mp4", "Front / side / top"),
    "prev_retarget_side": ("retarget", "g1_motion", "side_by_side.mp4", "Dancer and robot"),
}


def resolve_file(name: str, key: str, run: str | None = None, ev: str | None = None, xid: str | None = None) -> Path:
    """Map a media key from the UI to a file; nothing outside these paths is ever served."""
    st = load(name)
    d = pdir(name)
    bm, g1 = clip_dirs(name)["body_motion"], clip_dirs(name)["g1_motion"]
    if key == "thumb":
        return thumbnail(st)
    if key in PREV_MEDIA:
        stage, kind, f, _ = PREV_MEDIA[key]
        return d / "prev" / stage / kind / f
    fixed = {"upload": upload_for_browser(st),
             "source": Path(st["source_video"]) if st.get("source_video") else None,
             "capture_overlay": bm / "overlay.mp4", "capture_global": bm / "global.mp4",
             "capture_views": bm / "views.mp4", "retarget_side": g1 / "side_by_side.mp4"}
    if key in fixed and fixed[key]:
        return fixed[key]
    if key in ("eval_rollout", "eval_vs_source") and run and ev and re.match(r"^eval[A-Za-z0-9_]*$", ev):
        if run in {r["run"] for r in runs_info(st)}:
            fname = "rollout.mp4" if key == "eval_rollout" else "rollout_vs_source.mp4"
            for x in reversed(run_dirs(run)):
                if (x / ev / fname).exists():
                    return x / ev / fname
    if key in ("export_zip", "export_audio") and xid:
        e = next((e for e in st["exports"] if e["id"] == xid), None)
        if e:
            return Path(e["zip"]) if key == "export_zip" else Path(e["dir"]) / "video/rollout_with_audio.mp4"
    raise StudioError("No such file.")


def upload_for_browser(st: dict) -> Path | None:
    """The browser-friendly preview of the upload once it exists, else the upload itself."""
    if not st.get("upload"):
        return None
    prev = pdir(st["name"]) / "preview.mp4"
    return prev if prev.exists() else pdir(st["name"]) / st["upload"]


def thumb_source(st: dict) -> Path | None:
    src = Path(st["source_video"]) if st.get("source_video") else None
    if src and src.exists():
        return src
    up = upload_for_browser(st)
    return up if up and up.exists() else None


_thumb_lock = threading.Lock()


def thumbnail(st: dict) -> Path:
    """A small still of the clip for the project list (data/studio/<name>/thumb.jpg, remade when the clip changes)."""
    src = thumb_source(st)
    if not src:
        raise StudioError("There is no video yet.")
    out = pdir(st["name"]) / "thumb.jpg"
    with _thumb_lock:
        if out.exists() and (mtime(out) or 0) >= (mtime(src) or 0):
            return out
        info = (st.get("source_info") if src.name == f"{st['name']}.mp4" or st["kind"] == "import" else None) \
            or st.get("upload_info") or {}
        t = min(3.0, max(0.0, float(info.get("duration") or 0) / 3))
        tmp = out.with_name("thumb.tmp.jpg")
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.2f}", "-i", str(src), "-frames:v", "1",
                            "-vf", "scale=480:-2", "-q:v", "4", str(tmp)], capture_output=True, timeout=60)
        if r.returncode != 0 or not tmp.exists():
            raise StudioError("Could not make a thumbnail.")
        tmp.replace(out)
    return out


def job_progress(name: str, slot: str, n_frames: int | None, job: dict | None) -> dict:
    """Sub-steps logged so far (process_clip.sh's "== <time> <clip>: <step>" lines), the latest output line and
    an estimate of the whole job's length."""
    log, _ = job_files(name, slot)
    text = ANSI_RE.sub("", tail(log, 1 << 20))
    steps = re.findall(r"^== (\S+) \S+: (.+)$", text, flags=re.M)
    last = ""
    for seg in reversed(re.split(r"[\r\n]", text)):
        if seg.strip():
            last = seg.strip()[:200]
            break
    est = (job or {}).get("estimate_s")
    if est is None and n_frames and slot == "capture":
        sc = CAPTURE_SCOPES[(job or {}).get("scope") or "full"]
        est = int(sc["per_frame"] * n_frames + sc["fixed"])
    elif est is None and n_frames and slot == "retarget":
        est = int(30 + 0.06 * n_frames)  # 45 s for 720 frames, 2-3 min for 2250
    return {"steps": [{"time": t, "step": s} for t, s in steps], "current": last, "estimate_s": est,
            "scope": (job or {}).get("scope") or "full"}


def check_lines(name: str) -> list[str]:
    log, _ = job_files(name, "retarget")
    return [ln for ln in tail(log, 1 << 16).splitlines() if ln.startswith(("[PASS]", "[FAIL]", "[WARN]", "OK", "FAIL"))]


ERROR_LINE = re.compile(r"Traceback|\w*Error\b|error:|FAILED|\bFAIL\b|Killed|Exception|refus|^no video", re.I)
ERROR_HINTS = (
    (re.compile(r"CUDA out of memory|OutOfMemoryError|out of memory|cudaErrorMemoryAllocation", re.I),
     "The GPU ran out of memory. Close other programs that use the GPU (the top bar shows its memory); for "
     "training, choose fewer parallel simulations."),
    (re.compile(r"No space left on device", re.I),
     "The disk is full. Free some space (the top bar shows free disk space), then run it again."),
    (re.compile(r"split it into clips of at most", re.I),
     "The clip is too long for GVHMR. Cut a shorter clip in step 1 (at most 150 s)."),
    (re.compile(r"^no video:", re.I | re.M), "The clip is missing. Run step 1 again."),
    (re.compile(r"\bKilled\b|MemoryError|oom-kill", re.I),
     "The job ran out of RAM (each studio job may use at most 20 GB) and was stopped. A shorter clip uses less."),
)


def error_info(name: str, slot: str, state: str) -> dict:
    """End of a failed or stopped job's log, the error lines in it, and a hint for causes we know."""
    code = exit_code(name, slot)
    log, _ = job_files(name, slot)
    lines = tail_lines(log, 400).splitlines()
    text = "\n".join(lines)
    hint = next((h for rx, h in ERROR_HINTS if rx.search(text)), None)
    if hint is None and code == "137":
        hint = ERROR_HINTS[-1][1]
    if state == "stopped" or "stopped from the studio" in text[-400:]:
        hint = "Stopped before it finished. Resume continues from the last finished part; Run again starts over."
    shown = [ln[:300] for ln in lines[-30:]]
    return {"code": code, "lines": shown, "marks": [i for i, ln in enumerate(shown) if ERROR_LINE.search(ln)],
            "hint": hint}


def report_summary(text: str | None) -> dict | None:
    """Numbers from the robot-motion report (scripts/motion_report.py) for the summary cards."""
    if not text:
        return None
    joints = [{"joint": m[1], "min": float(m[2]), "max": float(m[3]), "at_limit": int(m[4]), "outside_soft": int(m[5])}
              for m in re.finditer(r"^\|\s*([a-z_]+_joint)\s*\|[^|\n]*\|[^|\n]*\|\s*(-?\d+\.\d+)\.\.(-?\d+\.\d+)\s*\|"
                                   r"\s*(\d+)%\s*\|\s*(\d+)%\s*\|", text, re.M)]
    feet = [{"foot": m[1], "planted": int(m[2]), "z_median_mm": float(m[3]), "z_p5_mm": int(m[4]),
             "z_p95_mm": int(m[5]), "slide_median": float(m[6]), "slide_p95": float(m[7])}
            for m in re.finditer(r"^\|\s*(left|right)\s*\|\s*(\d+)\s*\|\s*(-?\d+(?:\.\d+)?) mm\s*\|\s*(-?\d+)\.\.(-?\d+) mm"
                                 r"\s*\|\s*(\d+(?:\.\d+)?) mm/frame\s*\|\s*(\d+(?:\.\d+)?) mm/frame\s*\|", text, re.M)]
    frames = re.search(r"^(\d+) frames\.", text, re.M)
    ara = re.search(r"Araimandi frames[^:]*:\s*(\d+) of (\d+)", text)
    knee = re.search(r"knee bend median L/R:\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", text)
    turn = re.search(r"turnout median L/R:\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", text)
    return {"frames": int(frames[1]) if frames else None, "joints": joints, "feet": feet,
            "araimandi": [int(ara[1]), int(ara[2])] if ara else None,
            "knee_bend": [float(knee[1]), float(knee[2])] if knee else None,
            "turnout": [float(turn[1]), float(turn[2])] if turn else None}


def prev_info(st: dict, stage: str) -> dict | None:
    prev = st["stages"][stage].get("prev")
    base = pdir(st["name"]) / "prev" / stage
    if not prev or not base.is_dir():
        return None
    out = {"saved": prev.get("saved"), "params": prev.get("params"), "ok": prev.get("exit") == "0",
           "started": (prev.get("job") or {}).get("started"), "media": []}
    for key, (s, kind, f, label) in PREV_MEDIA.items():
        if s == stage:
            m = media(key, base / kind / f, label)
            if m:
                out["media"].append(m)
    if stage == "retarget":
        rep = base / "g1_motion" / "report.md"
        out["summary"] = report_summary(rep.read_text()) if rep.exists() else None
    if stage == "capture":
        down = prev.get("downstream") or {}
        out["robot_motion"] = {"params": down.get("params"), "ok": down.get("exit") == "0"}
    return out


def step_states(st: dict) -> list[str]:
    """One word per stage for the project list: imported, running, failed, done, review or todo."""
    out = []
    for s in STAGES:
        if st["kind"] == "import" and s in READONLY_ON_IMPORT:
            out.append("imported")
            continue
        state = stage_state(st, s)
        if state == "running":
            out.append("running")
        elif state in ("failed", "stopped"):
            out.append("failed")
        elif s == "export":
            out.append("done" if any(Path(e["zip"]).exists() for e in st["exports"]) else "todo")
        elif stage_done_and_approved(st, s):
            out.append("done")
        elif state == "done" or (s == "train" and any(r["evals"] for r in runs_info(st))):
            out.append("review")
        else:
            out.append("todo")
    return out


def focus_of(steps: list[str]) -> dict:
    """The step that needs attention, and why: running, failed, review, todo or finished."""
    for want in ("running", "failed"):
        if want in steps:
            return {"stage": STAGES[steps.index(want)], "kind": want}
    for s, w in zip(STAGES, steps):
        if w in ("review", "todo"):
            return {"stage": s, "kind": w}
    return {"stage": "export", "kind": "finished"}


def list_projects() -> list[dict]:
    out = []
    for f in sorted(STUDIO.glob("*/project.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            st = json.loads(f.read_text())
            steps = step_states(st)
        except (OSError, json.JSONDecodeError, KeyError, StudioError):
            continue
        focus = focus_of(steps)
        src = thumb_source(st)
        out.append({"name": st["name"], "kind": st["kind"], "auto": st.get("auto", False), "steps": steps,
                    "focus": focus, "stage": focus["stage"], "stage_title": TITLES[focus["stage"]],
                    "state": focus["kind"], "notes": (st.get("notes") or "")[:200],
                    "updated": dt.datetime.fromtimestamp(f.stat().st_mtime).isoformat(timespec="seconds"),
                    "created": st.get("created"), "thumb": int(mtime(src) or 0) if src else None,
                    "duration": (st.get("source_info") or {}).get("duration")})
    return out


def view(name: str) -> dict:
    st = load(name)
    bm, g1 = clip_dirs(name)["body_motion"], clip_dirs(name)["g1_motion"]
    src = Path(st["source_video"]) if st.get("source_video") else None
    src_ok = bool(src and src.exists())
    if src_ok and st["kind"] == "upload" and stage_state(st, "source") == "done":
        m = mtime(src)
        if not st.get("source_info") or st["source_info"].get("_m") != m:
            try:
                info = probe(src)
            except StudioError:  # damaged clip: keep the page usable, the source step shows the problem
                info = None
            if info:
                info["frames"], info["_m"] = round(info["duration"] * FPS), m
                st["source_info"] = info
                with STATE_LOCK:
                    cur = load(name)
                    cur["source_info"] = info
                    save(cur)
    n_frames = (st.get("source_info") or {}).get("frames") or (
        round(st["source_info"]["duration"] * FPS) if st.get("source_info") else None)
    runs = runs_info(st)
    stages = {}
    for s in STAGES:
        rec = st["stages"][s]
        state = stage_state(st, s)
        job = rec.get("job") or {}
        _, ex = job_files(name, s)
        v = {"title": TITLES[s], "state": state, "approved": rec["approved"], "params": stage_params(st, s),
             "used": used_params(st, s), "defaults": DEFAULTS[s],
             "readonly": st["kind"] == "import" and s in READONLY_ON_IMPORT, "started": job.get("started"),
             "ended": dt.datetime.fromtimestamp(mtime(ex)).isoformat(timespec="seconds") if mtime(ex) else None,
             "blocked": prerequisite(st, s), "approve_first": TITLES.get(unapproved_before(st, s)), "media": [], "has_log": job_files(name, s)[0].exists(),
             "prev": prev_info(st, s) if s in ("capture", "retarget") else None,
             "error": error_info(name, s, state) if state in ("failed", "stopped") else None}
        if s == "source":
            v["preview_state"] = job_state(name, "preview", st.get("preview")) if st.get("preview") else "idle"
            v["media"] = [m for m in (media("upload", upload_for_browser(st), "Uploaded video"),
                                      media("source", src if src_ok and state == "done" else None, "Clip to process"))
                          if m]
            v["upload_info"], v["source_info"] = st.get("upload_info"), st.get("source_info")
            v["max_s"] = MAX_FRAMES / FPS
        elif s == "capture":
            if state == "done":
                v["media"] = [m for m in (media(f"capture_{f.split('.')[0]}", bm / f, label)
                                          for f, label in CAPTURE_MEDIA) if m]
            if not v["readonly"]:
                v["progress"] = job_progress(name, "capture", n_frames, job)
                try:
                    plan = capture_plan(st, check_capture(dict(v["params"])))
                    v["plan"] = {k: plan[k] for k in ("scope", "parts", "estimate_s")}
                except StudioError as e:
                    v["plan"] = {"error": str(e)}
        elif s == "retarget":
            if not v["readonly"]:
                v["progress"] = job_progress(name, "retarget", n_frames, job)
            if state == "done":
                v["media"] = [m for m in (media("retarget_side", g1 / "side_by_side.mp4", "Dancer and robot"),) if m]
                rep = g1 / "report.md"
                v["report"] = rep.read_text() if rep.exists() else None
                v["summary"] = report_summary(v["report"])
                v["checks"] = check_lines(name)
        elif s == "train":
            v["sec_per_iter_12288"] = SEC_PER_ITER_12288
            v["run"] = job.get("run")
            v["options"], v["groups"] = TRAIN_OPTS, [{"id": g, "title": t, "desc": d} for g, t, d in TRAIN_GROUPS]
            try:
                check_train(dict(v["params"]))
                v["draft_error"] = None
            except StudioError as e:
                v["draft_error"] = str(e)
        elif s == "export":
            v["export_id"] = job.get("export_id")
        stages[s] = v
    exports = []
    for e in st["exports"]:
        z = Path(e["zip"])
        files = []
        if Path(e["dir"]).exists():
            files = sorted(str(p.relative_to(e["dir"])) for p in Path(e["dir"]).rglob("*") if p.is_file())
        exports.append({**e, "ready": z.exists(), "size_mb": round(z.stat().st_size / 1e6, 1) if z.exists() else None,
                        "files": files, "has_audio_video": (Path(e["dir"]) / "video/rollout_with_audio.mp4").exists()})
    play_state = job_state(name, "play", st.get("play")) if st.get("play") else "idle"
    steps = step_states(st)
    tsrc = thumb_source(st)
    return {"name": name, "kind": st["kind"], "created": st["created"], "notes": st.get("notes", ""),
            "auto": st.get("auto", False), "message": st.get("message", ""), "stages": stages, "runs": runs,
            "approved_run": st.get("approved_run"), "exports": exports, "has_audio": (pdir(name) / "audio.m4a").exists(),
            "play": {"state": play_state, **{k: (st.get("play") or {}).get(k) for k in ("run", "checkpoint", "started")}},
            "dir": str(pdir(name).relative_to(ROOT)), "steps": steps, "focus": focus_of(steps),
            "thumb": int(mtime(tsrc) or 0) if tsrc else None, "frames": n_frames,
            "capture_scopes": {k: {"parts": v["parts"], "estimate_s": int(v["per_frame"] * n_frames + v["fixed"])
                                   if n_frames else None} for k, v in CAPTURE_SCOPES.items()}}


def set_notes(name: str, notes: str) -> None:
    with STATE_LOCK:
        st = load(name)
        st["notes"] = str(notes or "").strip()[:2000]
        save(st)


def _size(p: Path) -> int:
    if p.is_symlink() or not p.exists():
        return 0
    if p.is_file():
        return p.stat().st_size
    total = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def _deletable(st: dict, with_runs: bool) -> dict[str, list[Path]]:
    """What deleting a project removes. Imported clips keep their processed data (it predates the studio), and
    only runs started in the studio can be removed with it."""
    name = st["name"]
    out = {"project": [pdir(name)], "data": [], "runs": []}
    if st["kind"] == "upload":
        out["data"] = [d for d in clip_dirs(name).values() if d.exists()]
    if with_runs:
        for rec in st["runs"]:
            out["runs"] += run_dirs(rec["run"])
            out["runs"] += [p for sfx in ("", "_r1", "_r2", "_r3")
                            if (p := LOGS / f"train_{rec['run']}{sfx}.log").exists()]
            if (p := LOGS / f"train_clip_{rec['run']}.log").exists():
                out["runs"].append(p)
    return out


def disk_usage(name: str) -> dict:
    st = load(name)
    parts = _deletable(st, True)
    gb = {k: round(sum(_size(p) for p in v) / 1e9, 2) for k, v in parts.items()}
    return {"kind": st["kind"], "gb": gb, "runs": [r["run"] for r in st["runs"]],
            "legacy_runs": [r for r in legacy_runs(name)] if st["kind"] == "import" else []}


def delete_project(name: str, confirm: str, with_runs: bool) -> None:
    with STATE_LOCK:
        st = load(name)
        if confirm != name:
            raise StudioError("Type the project's name exactly to delete it.")
        for slot, job in jobs_of(st):
            if job_state(name, slot, job) == "running":
                raise StudioError(f"{TITLES.get(slot, 'A job')} is running; stop it first.")
        roots = [STUDIO, RUNS, LOGS] + [DATA / k for k in clip_dirs(name)]
        for p in [x for v in _deletable(st, with_runs).values() for x in v]:
            rp = p.parent.resolve() / p.name
            if not any(rp.parent == r.resolve() or rp.parent.is_relative_to(r.resolve()) for r in roots) \
                    or any(rp == r.resolve() for r in roots):
                raise StudioError(f"Refusing to delete {p}.")
            if p.is_symlink() or p.is_file():
                p.unlink()
            elif p.is_dir():
                shutil.rmtree(p)


def log_tail(name: str, slot: str, lines: int = 80) -> str:
    if slot not in STAGES and slot not in ("play", "preview") and not slot.startswith("run:"):
        raise StudioError("Unknown log.")
    if slot.startswith("run:"):
        run = slot[4:]
        st = load(name)
        if run not in {r["run"] for r in runs_info(st)}:
            raise StudioError("Unknown run.")
        logs = [LOGS / f"train_{run}{sfx}.log" for sfx in ("", "_r1", "_r2", "_r3")]
        logs = [p for p in logs if p.exists()]
        return tail_lines(logs[-1], lines) if logs else ""
    return tail_lines(job_files(name, slot)[0], lines)
