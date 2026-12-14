#!/usr/bin/env bash
# ARCHIVED (2026-12-12): the one-off queue that trained Set A on 2026-11-20/21. Kept as the record of how those runs
# were made; the run folders below are that machine's. For new runs use scripts/train_clip.sh.
#
# Phase 5 queue for Set A, set up 2026-11-20 to run unattended after the Thattadavu1 training (run tatta_A1_8k).
#
#   1. Wait for the Thattadavu1 run to end. If it ended before its final checkpoint (model_17249.pt), resume it.
#   2. Evaluate Thattadavu1 along its training curve (scripts/eval_run.sh: metrics, full-clip video,
#      side by side with the source).
#   3. Measure training throughput at 12288 envs on Thattadavu2. Use 12288 if it runs and is at least 5% faster
#      than the 8192-env rate (80.7k steps/s); otherwise use 8192.
#   4. Thattadavu2..8, one after another:
#      a. warm-start from the final Thattadavu1 policy (iteration counter reset to 0);
#      b. train a budget of BUDGET iterations at 8192 envs (fewer at more envs, same samples);
#      c. evaluate the Thattadavu1 policy as-is (zero-shot), the middle and the final checkpoint;
#      d. if any evaluation env falls, train the same budget again from the final checkpoint and re-evaluate
#         (once).
#   A failed training is resumed from its last checkpoint with fewer envs, up to 3 attempts. A clip that still
#   fails is skipped, and the queue moves on.
#
# Output: logs/set_a_queue/queue.log (timeline), logs/set_a_queue/summary.md (results), per-run eval/ folders.
# Usage:  GPU_LOCK=<lock file> scripts/archive/train_set_a.sh     (GPU jobs run under flock $GPU_LOCK)
set -uo pipefail

R=$(cd "$(dirname "$0")/../.." && pwd)
cd "$R"
# shellcheck source=../lib/common.sh
. "$R/scripts/lib/common.sh"
load_local_env "$R/local.env"
require_isaaclab
Q=$R/logs/set_a_queue
mkdir -p "$Q" "$R/logs/rsl_rl/init"
export GPU_LOCK=${GPU_LOCK:-$R/logs/gpu.lock}
LOCK=$GPU_LOCK
ISAAC_PY=$ISAACLAB_PATH/_isaac_sim/python.sh
TASK=Tracking-Flat-G1-v0
RUNS=$R/logs/rsl_rl/g1_flat
T1_RUN1=$RUNS/2026-11-20_19-39-26_tatta_A1          # 4096 envs, iterations 0-4500
T1_NAME=tatta_A1_8k                                 # 8192 envs, resumed at 4500, final 17249
T1_FINAL_ITER=17249
BUDGET=5000              # iterations at 8192 envs per clip
RATE_8192=80700          # measured steps/s at 8192 envs
CLIPS=(Thattadavu2 Thattadavu3 Thattadavu4 Thattadavu5 Thattadavu6 Thattadavu7 Thattadavu8)

log() { echo "$(date '+%F %T') $*" | tee -a "$Q/queue.log"; }
run_dir_of() { ls -d "$RUNS"/*_"$1" 2>/dev/null | sort | tail -1; }
latest_ckpt() { ls "$1"/model_*.pt 2>/dev/null | sed -E 's/.*model_([0-9]+)\.pt$/\1 &/' | sort -n | tail -1 | cut -d' ' -f2; }
ckpt_iter() { basename "$1" .pt | sed 's/^model_//'; }
find_ckpt() { ls "$RUNS"/*_"$1"*/model_"$2".pt 2>/dev/null | head -1; }  # run-name prefix, iteration

# train <clip> <run name> <envs> <iterations> <init checkpoint or empty>
train() {
  local clip=$1 name=$2 envs=$3 iters=$4 init=$5
  log "train $name ($clip): $envs envs, $iters iterations, init ${init:-none}"
  flock "$LOCK" scripts/isaaclab_run.sh third_party/whole_body_tracking/scripts/train.py --task=$TASK --headless \
    --num_envs "$envs" --motion_file "data/g1_motion/$clip/motion.npz" --logger tensorboard \
    --max_iterations "$iters" --run_name "$name" ${init:+--checkpoint "$init"} > "$R/logs/train_$name.log" 2>&1
  local rc=$?
  log "train $name exited with $rc"
  return $rc
}

# train_to <clip> <run name> <envs> <start iteration> <final iteration> <init checkpoint>
# Trains until model_<final>.pt exists, resuming with fewer envs after a failure. Sets FINAL_CKPT.
train_to() {
  local clip=$1 name=$2 envs=$3 start=$4 final=$5 init=$6 attempt=0 run=$2 dir latest
  FINAL_CKPT=""
  while [ $attempt -lt 3 ]; do
    train "$clip" "$run" "$envs" $((final - start + 1)) "$init"
    dir=$(run_dir_of "$run")
    if [ -n "$dir" ] && [ -f "$dir/model_$final.pt" ]; then
      FINAL_CKPT=$dir/model_$final.pt
      return 0
    fi
    latest=$( [ -n "$dir" ] && latest_ckpt "$dir" )
    if [ -n "$latest" ]; then init=$latest; start=$(ckpt_iter "$latest"); fi
    if [ "$envs" -gt 8192 ]; then envs=8192; elif [ "$envs" -gt 4096 ]; then envs=4096; fi
    attempt=$((attempt + 1))
    run=${name}_r$attempt
    log "train $name: no model_$final.pt; retry $attempt from ${init:-scratch} with $envs envs"
  done
  log "train $name: FAILED after 3 attempts"
  return 1
}

completion() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['completion'])" "$1" 2>/dev/null || echo 0; }

summarise() {  # <clip> <eval dir> <note>
  {
    echo "## $1"
    echo
    echo "$3"
    echo
    echo "- Report: \`${2#$R/}/report.md\`"
    echo "- Video: \`${2#$R/}/rollout.mp4\`, side by side with the source: \`${2#$R/}/rollout_vs_source.mp4\`"
    echo
    sed -n '/^| checkpoint/,$p' "$2/report.md" 2>/dev/null || echo "(no report: evaluation failed, see ${2#$R/}/eval_policy.log)"
    echo
  } >> "$Q/summary.md"
}

[ -f "$Q/summary.md" ] || printf '# Set A Phase 5 queue results\n\nStarted %s. Timeline: `logs/set_a_queue/queue.log`.\n\n' "$(date '+%F %T')" > "$Q/summary.md"

# ---- 1. Thattadavu1 training --------------------------------------------------------------------------------
log "waiting for the $T1_NAME training to end"
while pgrep -f -- "--run_name $T1_NAME" > /dev/null; do sleep 60; done
T1_DIR=$(run_dir_of $T1_NAME)
if [ -f "$T1_DIR/model_$T1_FINAL_ITER.pt" ]; then
  T1_FINAL=$T1_DIR/model_$T1_FINAL_ITER.pt
else
  latest=$(latest_ckpt "$T1_DIR")
  log "$T1_NAME ended at $(basename "$latest"); resuming to $T1_FINAL_ITER"
  train_to Thattadavu1 ${T1_NAME}_resume 8192 "$(ckpt_iter "$latest")" $T1_FINAL_ITER "$latest" || exit 1
  T1_FINAL=$FINAL_CKPT
fi
log "Thattadavu1 final policy: $T1_FINAL"

# ---- 2. Evaluate Thattadavu1 -----------------------------------------------------------------------------------
C1=()
for c in "$T1_RUN1/model_1000.pt" "$T1_RUN1/model_2500.pt" "$T1_RUN1/model_4500.pt"; do [ -f "$c" ] && C1+=("$c"); done
for i in 7500 10000 12500 15000; do c=$(find_ckpt "$T1_NAME" $i); [ -n "$c" ] && C1+=("$c"); done
C1+=("$T1_FINAL")
T1_EVAL=$(dirname "$T1_FINAL")/eval
log "evaluating Thattadavu1 (${#C1[@]} checkpoints)"
scripts/eval_run.sh Thattadavu1 "$T1_EVAL" "${C1[@]}" >> "$Q/queue.log" 2>&1 || log "Thattadavu1 evaluation FAILED"
summarise Thattadavu1 "$T1_EVAL" "Trained from scratch: iterations 0-4500 at 4096 envs, then 4500-$T1_FINAL_ITER at 8192 envs."

# ---- 3. Warm-start checkpoint and env count ---------------------------------------------------------------------
INIT=$R/logs/rsl_rl/init/Thattadavu1_final_iter0.pt
"$ISAAC_PY" -c "import sys, torch; d = torch.load(sys.argv[1], weights_only=False, map_location='cpu'); d['iter'] = 0; torch.save(d, sys.argv[2])" \
  "$T1_FINAL" "$INIT" || { log "could not write $INIT"; exit 1; }

ENVS=8192
if train Thattadavu2 bench_12288 12288 30 "$INIT"; then
  rate=$(grep "Steps per second" "$R/logs/train_bench_12288.log" | tail -1 | awk '{print $4}')
  log "12288 envs: ${rate:-?} steps/s (8192 envs: $RATE_8192)"
  if [ -n "$rate" ] && [ "$rate" -gt $((RATE_8192 * 105 / 100)) ]; then ENVS=12288; fi
else
  log "12288 envs failed; staying at 8192"
fi
ITERS=$((BUDGET * 8192 / ENVS))
log "clips 2-8: $ENVS envs, $ITERS iterations each"

# ---- 4. Thattadavu2..8 -----------------------------------------------------------------------------------------
for clip in "${CLIPS[@]}"; do
  name=tatta_A${clip#Thattadavu}
  if ! train_to "$clip" "$name" "$ENVS" 0 $((ITERS - 1)) "$INIT"; then
    summarise "$clip" "/nonexistent" "Training FAILED; see logs/train_${name}*.log."
    continue
  fi
  final=$FINAL_CKPT
  mid=$(find_ckpt "$name" $(( ITERS / 2 / 500 * 500 )))
  ev=$(dirname "$final")/eval
  log "evaluating $clip"
  scripts/eval_run.sh "$clip" "$ev" "$INIT" ${mid:+"$mid"} "$final" >> "$Q/queue.log" 2>&1 || log "$clip evaluation FAILED"
  done_rate=$(completion "$ev/$(basename "$final" .pt).json")
  note="Warm-started from the Thattadavu1 policy (row \`init/...\` = that policy before any training on this clip); $ITERS iterations at $ENVS envs. Completion of the final checkpoint: $done_rate."
  summarise "$clip" "$ev" "$note"

  if python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) < 1.0 else 1)" "$done_rate"; then
    log "$clip: completion $done_rate < 1; training $ITERS more iterations"
    start=$(ckpt_iter "$final")
    if train_to "$clip" "${name}_more" "$ENVS" "$start" $((start + ITERS)) "$final"; then
      ev2=$(dirname "$FINAL_CKPT")/eval
      scripts/eval_run.sh "$clip" "$ev2" "$final" "$FINAL_CKPT" >> "$Q/queue.log" 2>&1 || log "$clip second evaluation FAILED"
      summarise "$clip (extra training)" "$ev2" "Continued from $(basename "$final") for $ITERS more iterations; completion $(completion "$ev2/$(basename "$FINAL_CKPT" .pt).json")."
    fi
  fi
done
log "queue finished"
