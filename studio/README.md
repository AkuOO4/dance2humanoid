# G1 Dance Studio

A web UI on this machine that takes a dance video to a Unitree G1 dance policy in five steps, with a review
between each step. It drives the existing pipeline scripts; nothing new is installed into the Isaac Sim Python.

## Start and stop

```bash
scripts/studio.sh --background   # then open http://127.0.0.1:8765 in a browser on this machine
scripts/studio.sh --stop         # stops the UI only; jobs it started keep running
scripts/studio.sh                # or run it in the foreground (Ctrl+C to stop)
```

From another computer: `ssh -L 8765:127.0.0.1:8765 <this machine>`, then open http://127.0.0.1:8765 there.

The studio runs the pipeline scripts, so the machine needs what they need ([docs/setup.md](../docs/setup.md),
including `local.env` with `ISAACLAB_PATH`); `scripts/setup/check_env.sh` lists what is missing. After changing
code in `studio/`, restart it (`--stop`, then `--background`); jobs keep running.

## The five steps

| step | what runs | time for a 75 s clip | what you can change | what to review |
| --- | --- | --- | --- | --- |
| 1. Video | `studio/jobs.py source`: cut, 30 fps, long side at most 1920 px; the music is kept apart | under 1 min | start and end (at most 150 s) | the clip; the whole body and feet in view |
| 2. Body capture | `scripts/process_clip.sh` up to its QA renders (GVHMR, SAM 3D Body, merge) | about 45 min (a rerun after changing only the focal length or the merge settings: minutes) | camera focal length; under **More settings**: smoothing window, foot lock, toe levelling, grounding | body on the video, world view, front/side/top views |
| 3. Robot motion | `scripts/process_clip.sh`: GMR retarget, report, side by side, Isaac npz, checks | 2 to 4 min | scaling (leg or height), arm mode; under **More settings**: turn the dancer around | dancer and robot side by side; summary cards for joints at their limit, stance and foot contact; the full report |
| 4. Training | `scripts/train_clip.sh`: BeyondMimic PPO, then `scripts/eval_run.sh` | about 3 h to a first usable policy, about 12 h for full quality | iterations, parallel simulations, start from (scratch, Thattadavu1, or continue a run), stop early; under **More settings**: seed, rewards, penalties, resets, practising the hard parts, policy network, PPO | live curves and where in the clip it falls; then the evaluation and videos; pick a run with **Use this run** |
| 5. Results & export | `studio/jobs.py export`: bundle and zip; or **Open in Isaac Sim** | under 1 min (plus about 10 min when the checkpoint has not been evaluated) | run, checkpoint, music copy | the zip: policy (ONNX, TorchScript, checkpoint), motion files, videos, evaluation, README |

One step is shown at a time. Opening a project goes to the step that needs you, the banner says what to do,
and **Approve & continue** moves on. Steps are approved in order. The address (`#p=<project>&s=<step>`) works
with Back, Forward and bookmarks.

Settings are saved as you type. A field that differs from the settings the current result was made with is
highlighted, with a link back to those settings. Changing only the focal length reruns GVHMR's camera fit
(its tracking is reused) and the merge; changing only smoothing or the feet options reruns the merge. Tick
**Redo everything** to rerun all of it. The button says which parts will run and about how long.

Re-running body capture or robot motion keeps the old result as the previous version (in `prev/<step>/`, one
kept). **Compare with previous** plays the two side by side in sync with the settings that differ; **Swap back**
makes the previous version current again, and the robot motion made from a body capture comes back with it.
Later steps need approving again; training runs are always kept.

### Training settings

The training form shows BeyondMimic's defaults; a value you change is highlighted with its default under it, and
**Back to defaults** resets one group or all of them. Only changed values are passed to `train.py` (as Hydra
overrides such as `env.rewards.motion_body_pos.weight=2.0`), so a run with the defaults trains exactly as before.
The list of settings, their limits and their config paths is `TRAIN_OPTS` in `studio/train_options.py`.
`scripts/check_train_defaults.py` checks that the defaults it states are still the tracker's (run after a tracker or
Isaac Lab upgrade; `scripts/smoke_test.sh` runs it). Each run keeps
its settings: the runs table lists those that differ from the defaults, the export README lists them too, and
**Resume** reuses them. The form stays editable while a run trains, for the next run.

- **Stop early** ends training once the body error stops improving (averaged over 100 iterations, compared with
  a set number of iterations earlier), after a minimum number of iterations and once episodes last long enough.
  The stop checkpoint is saved and evaluated like a final one. The form shows where the rule would have stopped
  each finished run of the clip; with the defaults, the 75 s web-clip run (B0) would have stopped at iteration 7989 of 10000
  (its 7500 checkpoint scored 4.6 cm body error against 4.4 cm at 10000).
- **Policy network**: layer sizes and activation of the policy and value networks, and the starting exploration
  noise. Starting from another policy keeps its networks; **Reset the starting policy's noise** sets its
  exploration noise again (a trained policy explores little, which can stop it learning a new dance).
- Evaluation, the Isaac Sim viewer and the export rebuild a run's own networks from its `network.json`
  (`scripts/studio_rl/net_args.py`).

Training runs with `scripts/studio_rl/studio_runner.py` (BeyondMimic's runner plus the early stop, the noise
reset, `network.json` and `fail_bins.json`). **Where it falls** under the training curves uses `fail_bins.json`:
for each second of the clip, the chance that an episode is reset while dancing through it, by reason (torso
height, torso tilt, foot or hand height), over the last 500 iterations and as a heat map over the whole run.
Click a second to jump the evaluation video there.

**Auto-run** approves each step as soon as it succeeds and continues to the export with the settings on the page;
it shows the plan and the total time first, and stops at the first failure.

When a step fails, the end of its log is shown with the error lines marked, with a hint for known causes (GPU or
RAM out of memory, disk full, clip too long, missing video).

The tab title shows the state of the open project. The bell in the top bar turns on desktop notifications when
a step finishes or fails. Press `?` for the keyboard shortcuts: `1`–`5` and `[` `]` switch steps; in a player,
`K` plays or pauses, `,` and `.` step one frame, and `I` and `O` set the start and end of the clip.

The project menu (`⋯`) edits the notes, copies the project path, or deletes the project: you type its name to
confirm. Deleting removes the project folder and, for an uploaded video, its `data/{gvhmr,sam3dbody,body_motion,
g1_motion}/<name>/` folders. Its training runs are removed only if you tick that box. An imported clip's
processed data is never removed. Deleting is refused while one of its jobs runs.

**Import a processed clip** brings in clips made with `scripts/process_clip.sh` before the studio. Their first
three steps are read-only, and their earlier training runs are listed (found from each run's `params/env.yaml`).

## Where files go

- `data/studio/<name>/`: `project.json`, the upload, `preview.mp4` (browser copy), `<name>.mp4` (the clip),
  `audio.m4a`, `jobs/<step>.log` and `.exit`, `train/<run>/` (the motion each run trained on), `export/`, `prev/`.
- Per-clip outputs as before: `data/{gvhmr,sam3dbody,body_motion,g1_motion}/<name>/`.
- Runs: `logs/rsl_rl/g1_flat/<date>_<name>_tNN/` (with `network.json`, `fail_bins.json`, `run_manifest.json`
  and, after an early stop, `early_stop.json`), console logs `logs/train_<name>_tNN.log`.

## How jobs run

- Each job runs in its own systemd user scope with `MemoryMax=20G`, in a new session. It keeps running if the
  studio or VS Code stops, and running out of memory cannot take them down with it. Its log and exit code are
  files, so the studio picks up where it was after a restart.
- GPU steps queue on `logs/gpu.lock`, like the command-line scripts. Before starting one, the studio checks
  free GPU memory. Other programs (for example another Isaac Sim session) don't use that lock, so a step is
  refused, naming those programs, when they leave too little memory.
- A clip may be at most 150 s (4500 frames): GVHMR holds every frame in memory. Split longer dances into
  several projects.

## Security

- It listens on 127.0.0.1 only and rejects other Host headers.
- Every API call needs the session token in the page, so other web pages in the same browser cannot use it.
- Uploads are streamed to disk with an 8 GB cap.
- Files are served only from paths the server maps from fixed keys.
- The page loads nothing from the internet. The content security policy allows only the page's own scripts and
  styles; `blob:` media is allowed so the new-project dialog can read a video's length before uploading it.
- Project names are checked against a fixed pattern, and deleting checks that every path is inside the data folders.
- Training settings are checked against fixed limits and choice lists on the server, and passed to the training
  script as separate arguments (no shell), so a setting cannot add other options.

## Limits

- One dancer, fixed camera, whole body in view. A full-length saree hides the knees.
- Policies are tested in simulation only (Isaac Lab). Run sim-to-sim and hardware checks before a real robot.
- This code was written with an AI assistant. Have it reviewed before you rely on it.
