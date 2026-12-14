#!/usr/bin/env bash
# End-to-end GPU smoke test (Tier 2): checks that this machine can convert, train, evaluate and export with the
# repository's own scripts. Uses a generated motion (scripts/make_test_motion.py, no licensed data) and tiny runs,
# so it says nothing about tracking quality. Took 5 minutes on an RTX 4070 (2026-12-12; most of it is Isaac Sim starting 7 times).
#
#   1. scripts/setup/check_env.sh host train
#   2. make_test_motion.py -> csv_to_npz.py -> check_motion.py
#   3. run A: train_clip.sh with BeyondMimic's defaults (20 iterations, 64 envs) and its evaluation, then
#      check_train_defaults.py (the studio's stated defaults are still the tracker's)
#   4. run B: train_clip.sh as the studio runs it: StudioRunner, a smaller network, checkpoints every 10
#      iterations and a stop-early rule that fires as soon as it can; evaluation must rebuild the smaller network
#   5. the files each run must leave behind (checkpoints, run_manifest.json, eval/report.md, rollout.mp4, ONNX)
#
# Usage: scripts/smoke_test.sh            Exit code 0 only if every step passed.
# Output: logs/smoke/<stamp>/ (motion, step logs, summary.txt); runs logs/rsl_rl/g1_flat/<date>_smoke_<stamp>_{a,b}/
#         and their logs/train*_smoke_<stamp>_* logs. Nothing else is changed. Remove them with
#         rm -rf logs/smoke/<stamp> logs/rsl_rl/g1_flat/*_smoke_<stamp>_* logs/train*_smoke_<stamp>_*
# GPU jobs queue on logs/gpu.lock like every other GPU job (GPU_LOCK overrides it). TASK and DEVICE as in
# train_clip.sh.
set -uo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
cd "$R" || exit 1
STAMP=$(date +%Y%m%d_%H%M%S)
OUT=$R/logs/smoke/$STAMP
RUNS=$R/logs/rsl_rl/g1_flat
LOCK=${GPU_LOCK:-$R/logs/gpu.lock}
export GPU_LOCK=$LOCK
mkdir -p "$OUT"
FAILED=0

say() { echo "$(date '+%T') $*" | tee -a "$OUT/summary.txt"; }
ok() { say "PASS  $*"; }
bad() { say "FAIL  $*"; FAILED=$((FAILED + 1)); }
need() { if [ -s "$1" ]; then ok "${2:-${1#$R/}}"; else bad "${2:-missing}: ${1#$R/}"; fi; }
finish() {
  if [ "$FAILED" -eq 0 ]; then say "SMOKE TEST PASSED ($OUT)"; exit 0; fi
  say "SMOKE TEST FAILED: $FAILED check(s) ($OUT/summary.txt; step logs in $OUT)"; exit 1
}
run_dir() { ls -d "$RUNS"/????-??-??_??-??-??_"$1" 2>/dev/null | sort | tail -1; }

say "smoke test $STAMP"
# 1. environment
if scripts/setup/check_env.sh host train > "$OUT/check_env.log" 2>&1; then ok "check_env.sh host train"
else bad "check_env.sh host train (see $OUT/check_env.log)"; finish; fi

# 2. motion
scripts/isaaclab_run.sh scripts/make_test_motion.py "$OUT/motion.csv" --duration 6 > "$OUT/make_test_motion.log" 2>&1
need "$OUT/motion.csv" "make_test_motion.py"
flock "$LOCK" scripts/isaaclab_run.sh third_party/whole_body_tracking/scripts/csv_to_npz.py \
  --input_file "$OUT/motion.csv" --input_fps 30 --output_file "$OUT/motion.npz" --headless > "$OUT/csv_to_npz.log" 2>&1
need "$OUT/motion.npz" "csv_to_npz.py"
if scripts/isaaclab_run.sh scripts/check_motion.py "$OUT/motion.npz" > "$OUT/check_motion.log" 2>&1; then ok "check_motion.py"
else bad "check_motion.py (see $OUT/check_motion.log)"; fi
[ "$FAILED" -eq 0 ] || finish
export MOTION_FILE=$OUT/motion.npz SOURCE_VIDEO=$OUT/no_source_video.mp4

check_run() {  # <run name> <final checkpoint>
  local dir
  dir=$(run_dir "$1")
  if [ -z "$dir" ]; then bad "run $1: no run folder"; return; fi
  need "$dir/$2" "run $1: $2"
  need "$dir/params/env.yaml" "run $1: params/env.yaml"
  need "$dir/run_manifest.json" "run $1: run_manifest.json"
  need "$dir/eval/report.md" "run $1: eval/report.md"
  need "$dir/eval/rollout.mp4" "run $1: eval/rollout.mp4"
  need "$dir/exported_${2%.pt}/policy.onnx" "run $1: exported_${2%.pt}/policy.onnx"
}

# 3. run A: defaults
A=smoke_${STAMP}_a
if scripts/train_clip.sh smoke "$A" 20 64 none > "$OUT/run_a.log" 2>&1; then ok "train_clip.sh run A (defaults)"
else bad "train_clip.sh run A (see $OUT/run_a.log and logs/train_clip_$A.log)"; fi
check_run "$A" model_19.pt
DIR_A=$(run_dir "$A")
if [ -n "$DIR_A" ] && scripts/isaaclab_run.sh scripts/check_train_defaults.py "$DIR_A" > "$OUT/check_train_defaults.log" 2>&1
then ok "check_train_defaults.py: $(grep -m1 "studio defaults match" "$OUT/check_train_defaults.log")"
else bad "check_train_defaults.py (see $OUT/check_train_defaults.log)"; fi

# 4. run B: as the studio trains (the rule fires once 110 iterations are logged: window 10 + 100 for smoothing)
B=smoke_${STAMP}_b
if SAVE_EVERY=10 STUDIO_EARLY_STOP='{"min_it": 0, "eplen_pct": 0, "body_cm": 1000, "window": 10, "gain_pct": 1000}' \
   scripts/train_clip.sh smoke "$B" 400 64 none agent.class_name=studio_runner.StudioRunner agent.save_interval=10 \
   'agent.actor.hidden_dims=[64,64]' 'agent.critic.hidden_dims=[64,64]' > "$OUT/run_b.log" 2>&1
then ok "train_clip.sh run B (studio runner)"
else bad "train_clip.sh run B (see $OUT/run_b.log and logs/train_clip_$B.log)"; fi
DIR_B=$(run_dir "$B")
STOP_CKPT=$( [ -n "$DIR_B" ] && sed -n 's/.*"checkpoint": *"\(model_[0-9]*\.pt\)".*/\1/p' "$DIR_B/early_stop.json" 2>/dev/null )
if [ -n "$STOP_CKPT" ]; then ok "run B stopped early at $STOP_CKPT"; else bad "run B: no early_stop.json"; fi
need "$DIR_B/network.json" "run B: network.json"
if grep -q "network: agent.actor.hidden_dims=\[64,64\]" "logs/train_clip_$B.log" 2>/dev/null; then ok "run B: evaluation rebuilt the 64x64 network"
else bad "run B: evaluation did not pass the network overrides"; fi
check_run "$B" "${STOP_CKPT:-model_399.pt}"

finish
