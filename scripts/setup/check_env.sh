#!/usr/bin/env bash
# Check that this machine has what the pipeline needs, without running anything heavy. Prints PASS / WARN / FAIL per
# item and exits 1 if anything in the chosen sections FAILs. It changes nothing.
#
# Usage: scripts/setup/check_env.sh [host] [train] [capture] [studio]     (default: all four)
#   host     GPU, driver, disk, system tools
#   train    Isaac Lab (ISAACLAB_PATH, licence), rsl-rl, the patched tracker and the G1 robot description
#   capture  ViMoS (GENMO, GVHMR, GMR), SAM 3D Body: code, Python environments and model files (Phases 2 and 4)
#   studio   what the G1 Dance Studio adds (systemd user session, its venv)
set -uo pipefail

R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
# shellcheck source=../lib/common.sh
. "$R/scripts/lib/common.sh"
load_local_env "$R/local.env"
TP=$R/third_party
FAILS=0 WARNS=0

pass() { echo "  PASS  $*"; }
warn() { echo "  WARN  $*"; WARNS=$((WARNS + 1)); }
fail() { echo "  FAIL  $*"; FAILS=$((FAILS + 1)); }
have() { command -v "$1" > /dev/null 2>&1; }
file_ok() {  # <path> <what> [hint]
  if [ -s "$1" ]; then pass "$2"; else fail "$2: missing ${1#$R/}${3:+ ($3)}"; fi
}
commit_ok() {  # <folder> <expected commit> <what>
  local head
  head=$(git -C "$1" rev-parse HEAD 2>/dev/null || true)
  if [ -z "$head" ]; then fail "$3: no checkout at ${1#$R/} (scripts/setup/fetch_third_party.sh)"
  elif [ "$head" = "$2" ]; then pass "$3 @ ${2:0:12}"
  else warn "$3 is at ${head:0:12}, versions.md pins ${2:0:12}"
  fi
}
venv_ok() {  # <python> <what> <import>
  if [ ! -x "$1" ]; then fail "$2: no ${1#$R/} (docs/setup.md)"; return; fi
  if "$1" -c "import $3" > /dev/null 2>&1; then pass "$2 ($("$1" -c 'import sys; print(sys.version.split()[0])'))"
  else fail "$2: ${1#$R/} cannot import $3"
  fi
}

check_host() {
  echo "host"
  if have nvidia-smi && nvidia-smi > /dev/null 2>&1; then
    local name driver mem
    IFS=, read -r name driver mem < <(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits | head -1)
    mem=${mem// /} driver=${driver# }
    pass "GPU: ${name}, driver ${driver}, ${mem} MiB"
    if [ "${mem%.*}" -lt 8000 ]; then fail "GPU memory below 8 GB: training needs fewer envs than the scripts use (--num_envs)"
    elif [ "${mem%.*}" -lt 12000 ]; then warn "GPU memory below 12 GB: pass envs 8192 or 4096 to scripts/train_clip.sh"
    fi
  else
    fail "no NVIDIA GPU or driver (nvidia-smi)"
  fi
  local free_gb
  free_gb=$(df -BG --output=avail "$R" | tail -1 | tr -dc 0-9)
  if [ "$free_gb" -ge 100 ]; then pass "disk: ${free_gb} GB free"
  elif [ "$free_gb" -ge 30 ]; then warn "disk: ${free_gb} GB free (models and data take ~45 GB, each run ~0.1-0.5 GB)"
  else fail "disk: ${free_gb} GB free"
  fi
  local t
  for t in git curl python3 ffmpeg ffprobe flock uv; do
    if have "$t"; then pass "$t"; else fail "$t not found (docs/setup.md, system packages)"; fi
  done
  if ldconfig -p 2> /dev/null | grep -q 'libEGL.so.1'; then pass "EGL (offscreen MuJoCo and pyrender renders)"
  else warn "libEGL.so.1 not found: the QA renders of Phases 2 and 4 need it (libegl1)"
  fi
}

check_train() {
  echo "train"
  if [ -n "${ISAACLAB_PATH:-}" ] && [ -x "$ISAACLAB_PATH/isaaclab.sh" ]; then
    pass "ISAACLAB_PATH=$ISAACLAB_PATH"
    commit_ok "$ISAACLAB_PATH" af1bab4dc173ba69b08fab779c14ead61d13fd33 "Isaac Lab 3.0.0-beta2"
    local py=$ISAACLAB_PATH/_isaac_sim/python.sh ver
    if [ -x "$py" ]; then
      ver=$("$py" -c "import importlib.metadata as m; print(m.version('rsl-rl-lib'))" 2> /dev/null | tail -1)
      if [ "$ver" = 5.0.1 ]; then pass "rsl-rl-lib $ver"
      elif [ -n "$ver" ]; then warn "rsl-rl-lib $ver (tested with 5.0.1; scripts/studio_rl uses its private API)"
      else fail "rsl-rl-lib not installed in the Isaac Sim Python"
      fi
    else
      fail "no Isaac Sim at $ISAACLAB_PATH/_isaac_sim (link it to the Isaac Sim 6.0.1 install; docs/setup.md)"
    fi
  else
    fail "ISAACLAB_PATH not set to an Isaac Lab checkout (local.env; docs/setup.md)"
  fi
  if [ "${OMNI_KIT_ACCEPT_EULA:-}" = YES ]; then pass "NVIDIA Isaac Sim licence accepted (OMNI_KIT_ACCEPT_EULA=YES)"
  else fail "OMNI_KIT_ACCEPT_EULA is not YES (local.env, after reading the licence)"
  fi
  local wbt=$TP/whole_body_tracking
  commit_ok "$wbt" 88b4d74e64d7de2f20799542e0aa44eaa098726f "tracker (whole_body_tracking)"
  if [ -d "$wbt/.git" ]; then
    if diff -q <(git -C "$wbt" diff | grep -v '^index ') <(grep -v '^index ' "$R/patches/wbt-beta2.patch") > /dev/null; then
      pass "tracker working tree is exactly patches/wbt-beta2.patch"
    else
      fail "tracker working tree differs from patches/wbt-beta2.patch"
    fi
    local assets=$wbt/source/whole_body_tracking/whole_body_tracking/assets
    if (cd "$assets" 2> /dev/null && grep -v '^#' "$R/versions/g1-assets.sha256" | sha256sum -c --quiet --strict > /dev/null 2>&1); then
      pass "G1 robot description matches versions/g1-assets.sha256"
    else
      fail "G1 robot description missing or different (scripts/setup/fetch_third_party.sh tracker)"
    fi
  fi
}

check_capture() {
  echo "capture"
  local genmo=$TP/ViMoS/retarget/GENMO gmr=$TP/ViMoS/retarget/GMR sam=$TP/sam3dbody ck
  commit_ok "$genmo" 46ab3c3062e6a1dfefe44d8ddfe2417be9627fc7 "GENMO"
  commit_ok "$genmo/third_party/GVHMR" 088caff492aa38c2d82cea363b78a3c65a83118f "GVHMR"
  commit_ok "$gmr" 82240fc26e3d72b7c3404df1e8c4c5f91e3cb622 "GMR"
  commit_ok "$sam/repo" b5c765a0d89d789985e186d396315e7590887b94 "SAM 3D Body"
  commit_ok "$sam/MHR" 85fc2cbaf77f606e41346cb791d8ad96a75e1a4b "MHR"
  venv_ok "$genmo/.venv/bin/python" "GENMO venv" "hmr4d"
  venv_ok "$gmr/.venv/bin/python" "GMR venv" "general_motion_retargeting"
  venv_ok "$sam/.venv/bin/python" "SAM 3D Body venv" "torch"
  ck=$genmo/inputs/checkpoints
  file_ok "$ck/gvhmr/gvhmr_siga24_release.ckpt" "GVHMR checkpoint" "huggingface.co/camenduru/GVHMR"
  file_ok "$ck/vitpose/vitpose-h-multi-coco.pth" "ViTPose-H" "huggingface.co/camenduru/GVHMR"
  file_ok "$ck/yolo/yolov8x.pt" "YOLOv8x" "huggingface.co/camenduru/GVHMR"
  file_ok "$ck/hmr2/epoch=10-step=25000.ckpt" "HMR2" "huggingface.co/camenduru/GVHMR"
  file_ok "$ck/body_models/smplx/SMPLX_NEUTRAL.npz" "SMPL-X (GENMO)" "licence-gated: smpl-x.is.tue.mpg.de"
  file_ok "$ck/body_models/smpl/SMPL_NEUTRAL.pkl" "SMPL (GENMO)" "licence-gated: smpl.is.tue.mpg.de"
  file_ok "$gmr/assets/body_models/smplx/SMPLX_NEUTRAL.npz" "SMPL-X (GMR)" "licence-gated: smpl-x.is.tue.mpg.de"
  file_ok "$sam/body_models/smplx/SMPLX_NEUTRAL.npz" "SMPL-X (SAM 3D Body converter)" "link to the GENMO copy"
  file_ok "$sam/checkpoints/sam-3d-body-dinov3/model.ckpt" "SAM 3D Body weights" "gated: huggingface.co/facebook/sam-3d-body-dinov3"
  file_ok "$sam/checkpoints/sam-3d-body-dinov3/assets/mhr_model.pt" "MHR model" "MHR repo assets or the same HF repo"
  file_ok "$sam/checkpoints/moge-2-vitl-normal/model.pt" "MoGe-2" "huggingface.co/microsoft/moge-2-vitl-normal"
}

check_studio() {
  echo "studio"
  if systemctl --user show-environment > /dev/null 2>&1 && have systemd-run; then pass "systemd user session (studio jobs run in user scopes)"
  else fail "no systemd user session: the studio cannot start jobs (the command-line scripts still work)"
  fi
  if [ -x "$R/envs/studio/bin/python" ]; then venv_ok "$R/envs/studio/bin/python" "studio venv" "fastapi"
  else pass "studio venv not created yet (scripts/studio.sh creates it on first start)"
  fi
}

SECTIONS=("$@")
[ ${#SECTIONS[@]} -gt 0 ] || SECTIONS=(host train capture studio)
for s in "${SECTIONS[@]}"; do
  case $s in
    host) check_host ;; train) check_train ;; capture) check_capture ;; studio) check_studio ;;
    -h|--help) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown section: $s" >&2; exit 2 ;;
  esac
done
echo "$FAILS failed, $WARNS warnings"
[ "$FAILS" -eq 0 ]
