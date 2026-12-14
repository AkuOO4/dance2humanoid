"""G1 Dance Studio: web UI for the video -> robot dance pipeline (studio/pipeline.py).

Start it with scripts/studio.sh, then open http://127.0.0.1:8765 on this machine.

Security: the server listens on 127.0.0.1 only and accepts only Host headers for that address (against DNS
rebinding). Every API call must carry the session token embedded in the page (X-Studio-Token), and media URLs
carry it as ?t=, so other web pages open in the same browser cannot drive or read the studio. Uploads are streamed
to disk with a size cap; files are only ever served from paths the pipeline maps from fixed keys.
"""

from __future__ import annotations

import hmac
import os
import re
import secrets
import shutil
import sys
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as pl  # noqa: E402

HERE = Path(__file__).resolve().parent
STATIC = HERE / os.environ.get("STUDIO_STATIC", "static")  # a second copy of the UI can be tried on another port
AUTO = os.environ.get("STUDIO_AUTO", "1") != "0"           # ...with auto-run off, so only one server drives jobs
PORT = int(os.environ.get("STUDIO_PORT", "8765"))
HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
TOKEN = secrets.token_urlsafe(32)
MAX_UPLOAD = 8 * 1024 ** 3
INCOMING = pl.STUDIO / ".incoming"
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def ok_token(value: str | None) -> bool:
    return bool(value) and hmac.compare_digest(value, TOKEN)


@app.middleware("http")
async def guard(request: Request, call_next):
    if request.headers.get("host") not in HOSTS:
        return PlainTextResponse("unknown host", status_code=400)
    path = request.url.path
    if path.startswith("/api/") and not ok_token(request.headers.get("x-studio-token")):
        return JSONResponse({"error": "The studio was restarted; reload the page."}, status_code=403)
    if path.startswith("/files/") and not ok_token(request.query_params.get("t")):
        return PlainTextResponse("forbidden", status_code=403)
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["X-Frame-Options"] = "DENY"
    resp.headers["Referrer-Policy"] = "no-referrer"
    resp.headers["Content-Security-Policy"] = ("default-src 'self'; img-src 'self' data:; media-src 'self' blob:; "
                                               "style-src 'self'; script-src 'self'; frame-ancestors 'none'")
    return resp


@app.exception_handler(pl.StudioError)
async def studio_error(_: Request, exc: pl.StudioError):
    return JSONResponse({"error": str(exc)}, status_code=400)


@app.get("/", response_class=HTMLResponse)
def index():
    version = str(int(max((STATIC / f).stat().st_mtime for f in ("app.js", "style.css"))))
    return (STATIC / "index.html").read_text().replace("__TOKEN__", TOKEN).replace("__V__", version)


@app.get("/api/system")
def system():
    return pl.system_info()


@app.get("/api/projects")
def projects():
    return {"projects": pl.list_projects(), "importable": pl.importable()}


@app.get("/api/check-name")
def check_name(name: str = ""):
    pl.name_free(name)
    return {"ok": True}


@app.post("/api/uploads")
async def upload(request: Request):
    """Raw request body = the video file; ?filename= gives its name (only the extension is used)."""
    ext = Path(request.query_params.get("filename", "")).suffix.lower()
    if ext not in VIDEO_EXT:
        raise pl.StudioError(f"Upload a video file ({', '.join(sorted(VIDEO_EXT))}).")
    size = int(request.headers.get("content-length") or 0)
    if size <= 0 or size > MAX_UPLOAD:
        raise pl.StudioError(f"Uploads must be between 1 byte and {MAX_UPLOAD // 1024 ** 3} GB.")
    if shutil.disk_usage(pl.ROOT).free < size + pl.MIN_FREE_GB * 1e9:
        raise pl.StudioError("Not enough free disk space for this upload.")
    uid = secrets.token_hex(8)
    d = INCOMING / uid
    d.mkdir(parents=True)
    dest, written = d / f"upload{ext}", 0
    try:
        with open(dest, "wb") as f:
            async for chunk in request.stream():
                written += len(chunk)
                if written > MAX_UPLOAD:
                    raise pl.StudioError("Upload too large.")
                f.write(chunk)
    except BaseException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    return {"upload_id": uid, "bytes": written}


@app.post("/api/projects")
async def create(request: Request):
    body = await request.json()
    kind = body.get("kind")
    notes = str(body.get("notes") or "").strip()[:2000]
    if kind == "import":
        st = pl.create_import(str(body.get("clip") or ""), notes)
        return {"name": st["name"]}
    if not body.get("rights"):
        raise pl.StudioError("Confirm that you may use this video (the dancer's or owner's permission).")
    uid = str(body.get("upload_id") or "")
    if not re.fullmatch(r"[0-9a-f]{16}", uid):
        raise pl.StudioError("Upload the video first.")
    files = list((INCOMING / uid).glob("upload.*"))
    if len(files) != 1:
        raise pl.StudioError("The upload was not found; upload it again.")
    try:
        st = pl.create_from_upload(str(body.get("name") or ""), notes, files[0])
    finally:
        shutil.rmtree(INCOMING / uid, ignore_errors=True)
    return {"name": st["name"]}


@app.get("/api/projects/{name}")
def project(name: str):
    return pl.view(name)


@app.post("/api/projects/{name}/stages/{stage}/run")
async def run(name: str, stage: str, request: Request):
    body = await request.json()
    pl.run_stage(name, stage, body.get("params") or {}, str(body.get("mode") or "fresh"))
    return {"ok": True}


@app.post("/api/projects/{name}/stages/{stage}/params")
async def params(name: str, stage: str, request: Request):
    pl.save_params(name, stage, (await request.json()).get("params") or {})
    return {"ok": True}


@app.post("/api/projects/{name}/stages/{stage}/stop")
def stop(name: str, stage: str):
    pl.stop(name, stage)
    return {"ok": True}


@app.post("/api/projects/{name}/stages/{stage}/approve")
async def approve(name: str, stage: str, request: Request):
    body = await request.json()
    pl.approve(name, stage, body.get("run"))
    return {"ok": True}


@app.post("/api/projects/{name}/auto")
async def auto(name: str, request: Request):
    body = await request.json()
    pl.set_auto(name, bool(body.get("auto")), body.get("params"))
    return {"ok": True}


@app.post("/api/projects/{name}/stages/{stage}/restore")
def restore(name: str, stage: str):
    pl.restore(name, stage)
    return {"ok": True}


@app.post("/api/projects/{name}/notes")
async def notes(name: str, request: Request):
    pl.set_notes(name, str((await request.json()).get("notes") or ""))
    return {"ok": True}


@app.get("/api/projects/{name}/disk")
def disk(name: str):
    return pl.disk_usage(name)


@app.post("/api/projects/{name}/delete")
async def delete(name: str, request: Request):
    body = await request.json()
    pl.delete_project(name, str(body.get("confirm") or ""), bool(body.get("runs")))
    return {"ok": True}


@app.post("/api/projects/{name}/play")
async def play(name: str, request: Request):
    body = await request.json()
    pl.play(name, str(body.get("run") or ""), str(body.get("checkpoint") or ""))
    return {"ok": True}


@app.get("/api/projects/{name}/log/{slot}")
def log(name: str, slot: str, lines: int = 80):
    return {"text": pl.log_tail(name, slot, max(10, min(lines, 2000)))}


@app.get("/files/{name}/{key}")
def files(name: str, key: str, run: str | None = None, ev: str | None = None, x: str | None = None):
    path = pl.resolve_file(name, key, run, ev, x)
    if not path.exists():
        raise pl.StudioError("That file does not exist (yet).")
    if key == "export_zip":
        return FileResponse(path, filename=path.name, media_type="application/zip")
    return FileResponse(path)


def clean_incoming(max_age_s: float = 86400) -> None:
    for d in INCOMING.glob("*"):
        if d.is_dir() and time.time() - d.stat().st_mtime > max_age_s:
            shutil.rmtree(d, ignore_errors=True)


def main() -> None:
    pl.STUDIO.mkdir(parents=True, exist_ok=True)
    INCOMING.mkdir(exist_ok=True)
    clean_incoming()
    stop_event = threading.Event()
    if AUTO:
        threading.Thread(target=pl.auto_loop, args=(stop_event,), daemon=True).start()
    print(f"G1 Dance Studio: http://127.0.0.1:{PORT}" + ("" if AUTO else " (auto-run off)") + f", UI {STATIC.name}/",
          flush=True)
    try:
        uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning", proxy_headers=False,
                    server_header=False)
    finally:
        stop_event.set()


if __name__ == "__main__":
    main()
