#!/usr/bin/env bash
# Phases 2 and 4 for one clip: video -> cleaned SMPL-X motion -> G1 reference motion (CSV + npz), with QA outputs.
#
#   GVHMR (static camera, f_mm 29)        data/gvhmr/<clip>/                person boxes, gravity, foot contacts
#   SAM 3D Body (MoGe-2 focal, full)      data/sam3dbody/<clip>/<clip>.npz  body pose
#   sam3d_to_world.py                     data/body_motion/<clip>/          cleaned SMPL-X, hmr4d_results.pt
#   render_body_motion.py                 data/body_motion/<clip>/{overlay,global,views}.mp4
#   gmr_retarget_headless.py --scale leg  data/g1_motion/<clip>/motion.pkl, then GMR's batch_gmr_pkl_to_csv.py -> motion.csv
#     --arms limbdir                      arm lines and hand orientation kept (scripts/gmr_arms.py; since 2026-12-10)
#   motion_report.py                      data/g1_motion/<clip>/report.md   joint limits, foot contact, stance
#   render_side_by_side.py                data/g1_motion/<clip>/side_by_side.mp4
#   csv_to_npz.py (Isaac Lab)             data/g1_motion/<clip>/motion.npz, checked with check_motion.py
#
# Settings are the ones tuned on Thattadavu1 (2026-11-20). Steps whose output exists are skipped, so a failed run
# resumes where it stopped. GPU steps run one at a time under flock "$GPU_LOCK".
#
# Usage: scripts/process_clip.sh <clip> [video]
#        scripts/process_clip.sh my_dance ~/videos/my_dance.mp4
#        (without a video: data/raw/hf_bharatnatyam_adavus/videos/<clip>.mp4)
# Optional environment (used by the G1 Dance Studio, studio/):
#   F_MM=29          GVHMR focal length in mm (35 mm equivalent)
#   GMR_SCALE=leg    gmr_retarget_headless.py --scale (leg | height)
#   GMR_ARMS=limbdir gmr_retarget_headless.py --arms (limbdir | gmr)
#   STOP_AFTER=capture  stop after the SMPL-X motion and its QA renders (before the G1 retarget)
#   SMOOTH_WINDOW=9  sam3d_to_world.py --window (Savitzky-Golay window in frames, odd, order 4; 1 = off)
#   FOOT_LOCK=1 LEVEL_FEET=1 GROUND=1   0 = sam3d_to_world.py --no_foot_lock / --no_level_feet / --no_ground
#   GMR_FLIP=1       gmr_retarget_headless.py --flip_facing (turn the dancer around by 180 degrees)
set -euo pipefail

CLIP=$1
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VIDEO=$(realpath "${2:-$R/data/raw/hf_bharatnatyam_adavus/videos/$CLIP.mp4}")
LOCK=${GPU_LOCK:-$R/logs/gpu.lock}
GENMO=$R/third_party/ViMoS/retarget/GENMO
GVHMR=$GENMO/third_party/GVHMR
GMR=$R/third_party/ViMoS/retarget/GMR
SAM=$R/third_party/sam3dbody
STEM=$(basename "$VIDEO" .mp4)
LOW=$(echo "$STEM" | tr '[:upper:]' '[:lower:]')
GV=$R/data/gvhmr/$STEM
S3=$R/data/sam3dbody/$CLIP
BM=$R/data/body_motion/$CLIP
G1=$R/data/g1_motion/$CLIP
step() { echo "== $(date -Is) $CLIP: $*"; }

[ -f "$VIDEO" ] || { echo "no video: $VIDEO" >&2; exit 1; }
mkdir -p "$(dirname "$LOCK")" "$S3" "$G1"

if [ ! -s "$GV/hmr4d_results.pt" ]; then
  # GVHMR's preprocessing holds every frame in RAM (~1.7 GB per 1000 frames at 1080p) and puts all person crops on
  # the GPU at once (~0.75 GB per 1000). A full 405 s web video (12k frames) took 21 GB of RAM and the OOM
  # killer took VS Code down with it (2026-12-10). Split longer videos into clips.
  N=$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$VIDEO")
  [ "$N" -le "${MAX_FRAMES:-4500}" ] || { echo "$VIDEO has $N frames; split it into clips of at most" \
    "${MAX_FRAMES:-4500} frames for GVHMR (or set MAX_FRAMES)" >&2; exit 1; }
  step "GVHMR"
  (cd "$GVHMR" && PYTHONPATH=$PWD flock "$LOCK" ../../.venv/bin/python tools/demo/demo.py --video="$VIDEO" -s \
    --f_mm "${F_MM:-29}" --output_root "$R/data/gvhmr")
fi

if [ ! -s "$S3/$LOW.npz" ]; then
  step "SAM 3D Body"
  export TORCH_HOME=$SAM/torch_home PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
  flock "$LOCK" "$SAM/.venv/bin/python" "$R/scripts/export_sam3dbody.py" infer --video "$VIDEO" \
    --boxes "$GV/preprocess/bbx.pt" --out-dir "$S3" --fov moge2
  flock "$LOCK" "$SAM/.venv/bin/python" "$R/scripts/export_sam3dbody.py" convert --video "$VIDEO" --out-dir "$S3" \
    --mode tracking
fi

if [ ! -s "$BM/hmr4d_results.pt" ]; then
  step "merge and clean"
  MERGE_OPTS=(--window "${SMOOTH_WINDOW:-9}")
  if [ "${FOOT_LOCK:-1}" = 0 ]; then MERGE_OPTS+=(--no_foot_lock); fi
  if [ "${LEVEL_FEET:-1}" = 0 ]; then MERGE_OPTS+=(--no_level_feet); fi
  if [ "${GROUND:-1}" = 0 ]; then MERGE_OPTS+=(--no_ground); fi
  (cd "$GENMO" && .venv/bin/python "$R/scripts/sam3d_to_world.py" --sam3d "$S3/$LOW.npz" \
    --gvhmr "$GV/hmr4d_results.pt" --out_dir "$BM" "${MERGE_OPTS[@]}")
fi

if [ ! -s "$BM/views.mp4" ]; then
  step "QA renders"
  (cd "$GVHMR" && PYTHONPATH=$PWD flock "$LOCK" ../../.venv/bin/python "$R/scripts/render_body_motion.py" \
    --motion_dir "$BM" --video "$VIDEO" --bbx "$GV/preprocess/bbx.pt")
fi

if [ "${STOP_AFTER:-}" = capture ]; then step "done (capture)"; exit 0; fi

if [ ! -s "$G1/motion.csv" ]; then
  step "GMR retarget"
  FLIP=()
  if [ "${GMR_FLIP:-0}" = 1 ]; then FLIP=(--flip_facing); fi
  (cd "$GMR" && .venv/bin/python "$R/scripts/gmr_retarget_headless.py" --gvhmr_pred_file "$BM/hmr4d_results.pt" \
    --robot unitree_g1 --scale "${GMR_SCALE:-leg}" --arms "${GMR_ARMS:-limbdir}" "${FLIP[@]}" \
    --save_path "$G1/motion.pkl" \
    && .venv/bin/python scripts/batch_gmr_pkl_to_csv.py --folder "$G1" \
    && mv "$G1/csv/motion.csv" "$G1/motion.csv" && rmdir "$G1/csv")
fi

step "report"
"$GMR/.venv/bin/python" "$R/scripts/motion_report.py" --csv "$G1/motion.csv" --contacts "$BM/smplx_world.npz" \
  --out "$G1/report.md" > /dev/null
[ -s "$G1/side_by_side.mp4" ] || "$GMR/.venv/bin/python" "$R/scripts/render_side_by_side.py" --csv "$G1/motion.csv" \
  --video "$VIDEO" --out "$G1/side_by_side.mp4"

if [ ! -s "$G1/motion.npz" ]; then
  step "csv_to_npz"
  flock "$LOCK" "$R/scripts/isaaclab_run.sh" "$R/third_party/whole_body_tracking/scripts/csv_to_npz.py" \
    --input_file "$G1/motion.csv" --input_fps 30 --output_file "$G1/motion.npz" --headless > "$G1/csv_to_npz.log" 2>&1
fi
"$GMR/.venv/bin/python" "$R/scripts/check_motion.py" "$G1/motion.npz"  # numpy from the GMR venv, not the system Python
step "done"
