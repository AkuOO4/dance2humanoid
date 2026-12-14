#!/usr/bin/env bash
# Train one tracking policy on one retargeted clip, then evaluate it (scripts/eval_run.sh).
#
# By default the policy is trained from scratch. An init checkpoint warm-starts it instead; use
# logs/rsl_rl/init/Thattadavu1_final_iter0.pt only for clips like the Tatta adavus (Set A clips 2-8). On the faster
# 75 s web dance clip that warm start stayed at ~12-step episodes (its action std had shrunk to 0.17), while
# from scratch reached 100% completion in 10000 iterations (run B0, 2026-12-10).
# A training that stops before its final checkpoint is resumed from its last checkpoint with fewer envs, up to 3
# attempts. Evaluated: the init policy if any (zero-shot), the checkpoints at 1/4, 1/2 and 3/4 of the budget, and
# the final one.
#
# Usage:  GPU_LOCK=<lock file> scripts/train_clip.sh <clip> <run name> <iterations> [envs] [init checkpoint|none]
#                                                   [train.py options and Hydra overrides ...]
#         envs defaults to 12288 (the Set A rate test); GPU jobs run under flock $GPU_LOCK.
#         <iterations> is the final iteration count: the last checkpoint is model_<iterations - 1>.pt.
#         Arguments after the fifth go to train.py unchanged, e.g. --seed 7 env.rewards.action_rate_l2.weight=-0.2
#         agent.class_name=studio_runner.StudioRunner (scripts/studio_rl/, which is on PYTHONPATH).
# Optional environment (used by the G1 Dance Studio, studio/):
#   MOTION_FILE=<npz>   motion to train on (default data/g1_motion/<clip>/motion.npz); also used for the evaluation
#   SOURCE_VIDEO=<mp4>  source video for rollout_vs_source.mp4 (see scripts/eval_run.sh)
#   START_ITER=<n>      iteration stored in the init checkpoint, to resume a run (same run name) from model_<n>.pt
#   SAVE_EVERY=<n>      checkpoint interval when agent.save_interval is overridden (default 500)
#   STUDIO_RESET_STD, STUDIO_EARLY_STOP   see scripts/studio_rl/studio_runner.py; STUDIO_RESET_STD applies to the
#                       first attempt only, not to a restart from the run's own checkpoint
#   TASK=<gym id>       task to train and evaluate (default Tracking-Flat-G1-v0)
#   DEVICE=<cuda:N>     simulation and training device for train.py and the evaluation (default: Isaac Lab's, cuda:0);
#                       CUDA_VISIBLE_DEVICES=N works too, for every step
# A run that stops early (studio_runner.py writes early_stop.json) is evaluated like a finished one.
# The motion is checked (scripts/check_motion.py) before training starts.
# Output: logs/train_<run name>*.log, logs/rsl_rl/g1_flat/<date>_<run name>/ (checkpoints every 500
#         iterations; run_manifest.json and git/humanoid_rl.diff: code, motion and machine the run used
#         (scripts/run_manifest.py); eval/ holds report.md, rollout.mp4 and rollout_vs_source.mp4),
#         logs/train_clip_<run name>.log
set -uo pipefail
if [ $# -lt 3 ]; then
  sed -n '2,/^set -uo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//' >&2
  exit 2
fi

R=$(cd "$(dirname "$0")/.." && pwd)
cd "$R" || exit 1
# shellcheck source=lib/common.sh
. "$R/scripts/lib/common.sh"
load_local_env "$R/local.env"  # ISAACLAB_PATH, for the run manifest (isaaclab_run.sh reads it too)
CLIP=$1 NAME=$2 ITERS=$3 ENVS=${4:-12288} INIT=${5:-none}
shift $(( $# < 5 ? $# : 5 ))
EXTRA=("$@")
[ "$INIT" = none ] && INIT=""
LOCK=${GPU_LOCK:-$R/logs/gpu.lock}
SAVE_EVERY=${SAVE_EVERY:-500}
export GPU_LOCK=$LOCK
export PYTHONPATH="$R/scripts/studio_rl${PYTHONPATH:+:$PYTHONPATH}"
export TASK=${TASK:-Tracking-Flat-G1-v0}
DEVICE_ARGS=()
[ -z "${DEVICE:-}" ] || DEVICE_ARGS=(--device "$DEVICE")
RUNS=$R/logs/rsl_rl/g1_flat
MOTION=${MOTION_FILE:-$R/data/g1_motion/$CLIP/motion.npz}
export MOTION_FILE=$MOTION
[ -f "$MOTION" ] || { echo "no $MOTION (run scripts/process_clip.sh first)" >&2; exit 1; }
[ -z "$INIT" ] || [ -f "$INIT" ] || { echo "no init checkpoint $INIT" >&2; exit 1; }
mkdir -p "$R/logs"
scripts/isaaclab_run.sh scripts/check_motion.py "$MOTION" >> "$R/logs/train_clip_$NAME.log" 2>&1 \
  || { echo "motion check failed for $MOTION; see logs/train_clip_$NAME.log" >&2; exit 1; }

log() { echo "$(date '+%F %T') $*" | tee -a "$R/logs/train_clip_$NAME.log"; }
# run folders are <YYYY-MM-DD_HH-MM-SS>_<run name>; the date pattern keeps one run name from matching another
run_dir_of() { ls -d "$RUNS"/????-??-??_??-??-??_"$1" 2>/dev/null | sort | tail -1; }
find_ckpt() { ls "$RUNS"/????-??-??_??-??-??_"$NAME"{,_r1,_r2,_r3}/model_"$1".pt 2>/dev/null | sort | tail -1; }
latest_ckpt() { ls "$1"/model_*.pt 2>/dev/null | sed -E 's/.*model_([0-9]+)\.pt$/\1 &/' | sort -n | tail -1 | cut -d' ' -f2; }
ckpt_iter() { basename "$1" .pt | sed 's/^model_//'; }

FINAL_ITER=$((ITERS - 1))
start=${START_ITER:-0} init=$INIT envs=$ENVS run=$NAME attempt=0 FINAL=""
while [ $attempt -lt 3 ]; do
  log "train $run ($CLIP): $envs envs, $((FINAL_ITER - start + 1)) iterations from $start, init ${init:-none}${EXTRA[*]:+, options: ${EXTRA[*]}}"
  TRAIN_ARGS=(--task="$TASK" --headless --num_envs "$envs" --motion_file "$MOTION" --logger tensorboard
              --max_iterations $((FINAL_ITER - start + 1)) --run_name "$run" ${init:+--checkpoint "$init"}
              "${DEVICE_ARGS[@]}" "${EXTRA[@]}")
  MANIFEST=$R/logs/train_$run.manifest
  python3 scripts/run_manifest.py --out "$MANIFEST" --motion "$MOTION" -- "${TRAIN_ARGS[@]}" > /dev/null \
    || log "could not write $MANIFEST.json"
  flock "$LOCK" scripts/isaaclab_run.sh third_party/whole_body_tracking/scripts/train.py "${TRAIN_ARGS[@]}" \
    >> "$R/logs/train_$run.log" 2>&1
  log "train $run exited with $?"
  unset STUDIO_RESET_STD  # a restart continues the run's own checkpoint, whose noise must stay as trained
  dir=$(run_dir_of "$run")
  if [ -n "$dir" ] && [ -f "$MANIFEST.json" ]; then  # keep the provenance with the checkpoints
    cp "$MANIFEST.json" "$dir/run_manifest.json"
    if [ -f "$MANIFEST.diff" ]; then mkdir -p "$dir/git" && cp "$MANIFEST.diff" "$dir/git/humanoid_rl.diff"; fi
  fi
  if [ -n "$dir" ] && [ -f "$dir/model_$FINAL_ITER.pt" ]; then FINAL=$dir/model_$FINAL_ITER.pt; break; fi
  if [ -n "$dir" ] && [ -f "$dir/early_stop.json" ]; then
    ck=$(sed -n 's/.*"checkpoint": *"\(model_[0-9]*\.pt\)".*/\1/p' "$dir/early_stop.json")
    if [ -n "$ck" ] && [ -f "$dir/$ck" ]; then FINAL=$dir/$ck; log "train $run stopped early: $dir/early_stop.json"; break; fi
  fi
  latest=$( [ -n "$dir" ] && latest_ckpt "$dir" )
  if [ -n "$latest" ]; then init=$latest; start=$(ckpt_iter "$latest"); fi
  if [ "$envs" -gt 8192 ]; then envs=8192; elif [ "$envs" -gt 4096 ]; then envs=4096; fi
  attempt=$((attempt + 1)); run=${NAME}_r$attempt
done
[ -n "$FINAL" ] || { log "train $NAME: FAILED after 3 attempts"; exit 1; }

CKPTS=()
[ -n "$INIT" ] && CKPTS+=("$INIT")
add_ckpt() {  # skip missing checkpoints, untrained ones (model_0, short budgets) and duplicates
  local c; [ "$1" -gt 0 ] || return 0
  c=$(find_ckpt "$1"); [ -n "$c" ] || return 0
  [[ " ${CKPTS[*]} " == *" $c "* ]] || CKPTS+=("$c")
}
DONE=$(( $(ckpt_iter "$FINAL") + 1 ))  # = ITERS unless the run stopped early
for q in 1 2 3; do add_ckpt $(( DONE * q / 4 / SAVE_EVERY * SAVE_EVERY )); done  # 1/4, 1/2 and 3/4 of the run
[[ " ${CKPTS[*]} " == *" $FINAL "* ]] || CKPTS+=("$FINAL")
log "evaluating ${#CKPTS[@]} checkpoints"
scripts/eval_run.sh "$CLIP" "$(dirname "$FINAL")/eval" "${CKPTS[@]}" >> "$R/logs/train_clip_$NAME.log" 2>&1 \
  && log "done: $(dirname "$FINAL")/eval" || { log "evaluation FAILED"; exit 1; }
