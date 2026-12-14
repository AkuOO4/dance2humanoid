#!/usr/bin/env bash
# Evaluate a trained tracking run on its clip (Phase 5 review):
#   1. eval_policy.py: full-clip metrics for each checkpoint given (64 envs) -> <out>/report.md + JSON
#   2. play.py --full_clip --video on the last checkpoint given -> <out>/rollout.mp4 (also exports ONNX
#      next to that checkpoint, in exported/)
#   3. source video and rollout side by side -> <out>/rollout_vs_source.mp4
#   4. keep the exported policy of that checkpoint as exported_<checkpoint>/ next to it (play.py overwrites exported/)
#
# Usage: scripts/eval_run.sh <clip> <out_dir> <checkpoint> [<checkpoint> ...]
#        GPU jobs run under flock $GPU_LOCK (default logs/gpu.lock).
#        MOTION_FILE (default data/g1_motion/<clip>/motion.npz) and SOURCE_VIDEO override the inputs.
#        A run trained with other network sizes is rebuilt from its network.json (scripts/studio_rl/net_args.py);
#        all checkpoints given must have the network of the last one.
#        TASK (default Tracking-Flat-G1-v0) and DEVICE (e.g. cuda:1; default Isaac Lab's cuda:0) as in train_clip.sh.
set -euo pipefail

R=$(cd "$(dirname "$0")/.." && pwd)
if [ $# -lt 3 ]; then
  echo "usage: scripts/eval_run.sh <clip> <out_dir> <checkpoint> [<checkpoint> ...]" >&2
  exit 2
fi
CLIP=$1
OUT=$(realpath -m "$2")
shift 2
CKPTS=("$@")
LAST=${CKPTS[-1]}
for c in "${CKPTS[@]}"; do [ -f "$c" ] || { echo "no checkpoint $c" >&2; exit 1; }; done
LOCK=${GPU_LOCK:-$R/logs/gpu.lock}
MOTION=${MOTION_FILE:-$R/data/g1_motion/$CLIP/motion.npz}
SOURCE=${SOURCE_VIDEO:-$R/data/raw/hf_bharatnatyam_adavus/videos/$CLIP.mp4}
[ -f "$SOURCE" ] || SOURCE=$R/data/raw/web/$CLIP.mp4  # consented web clips (metadata/web_candidates.csv)
[ -f "$MOTION" ] || { echo "no motion $MOTION (set MOTION_FILE)" >&2; exit 1; }
TASK=${TASK:-Tracking-Flat-G1-v0}
DEVICE_ARGS=()
[ -z "${DEVICE:-}" ] || DEVICE_ARGS=(--device "$DEVICE")
mkdir -p "$OUT"
cd "$R"
mapfile -t NET < <(python3 "$R/scripts/studio_rl/net_args.py" "$LAST" | sed '/^$/d')  # no empty Hydra overrides
[ ${#NET[@]} -eq 0 ] || echo "[eval_run] network: ${NET[*]}"

echo "[eval_run] $CLIP: metrics for ${#CKPTS[@]} checkpoints"
flock "$LOCK" scripts/isaaclab_run.sh scripts/eval_policy.py --task="$TASK" --headless --num_envs 64 \
  --motion_file "$MOTION" --checkpoints "${CKPTS[@]}" --out_dir "$OUT" "${DEVICE_ARGS[@]}" "${NET[@]}" > "$OUT/eval_policy.log" 2>&1
grep "^\[EVAL\]" "$OUT/eval_policy.log" || true

echo "[eval_run] $CLIP: full-clip video of $(basename "$LAST")"
VIDEO_DIR=$(dirname "$(realpath "$LAST")")/videos/play
rm -f "$VIDEO_DIR"/rl-video-step-0.mp4
flock "$LOCK" scripts/isaaclab_run.sh third_party/whole_body_tracking/scripts/play.py --task="$TASK" --headless \
  --num_envs 1 --full_clip --video --motion_file "$MOTION" --checkpoint "$LAST" "${DEVICE_ARGS[@]}" "${NET[@]}" > "$OUT/play.log" 2>&1
cp "$VIDEO_DIR/rl-video-step-0.mp4" "$OUT/rollout.mp4"
EXPORTED=$(dirname "$(realpath "$LAST")")/exported
rm -rf "${EXPORTED}_$(basename "$LAST" .pt)"
cp -r "$EXPORTED" "${EXPORTED}_$(basename "$LAST" .pt)"

# the motion starts at source frame 1 (gmr_retarget_headless.py skips frame 0)
if [ -f "$SOURCE" ]; then
  ffmpeg -v error -y -ss 0.0333 -i "$SOURCE" -i "$OUT/rollout.mp4" -filter_complex \
    "[0:v]fps=50,scale=-2:720[a];[1:v]scale=-2:720[b];[a][b]hstack=inputs=2:shortest=1" \
    -c:v libx264 -crf 20 -pix_fmt yuv420p "$OUT/rollout_vs_source.mp4"
fi
echo "[eval_run] $CLIP: done -> $OUT"
