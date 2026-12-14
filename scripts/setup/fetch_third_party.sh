#!/usr/bin/env bash
# Fetch the external code this project builds on into third_party/, at the commits recorded in versions.md, apply
# patches/wbt-beta2.patch to the tracker, and install and check the G1 robot description.
#
# Safe to re-run: a checkout that already exists is only checked (commit, patch), never changed. It does not create
# the Python environments and does not download licence-gated model files; docs/setup.md covers both.
#
# Usage: scripts/setup/fetch_third_party.sh [--dry-run] [component ...]
#   components: tracker vimos sam3dbody   (default: these three, the training and body-capture pipeline)
#               wilor dexurdf             (Phase 3, hands)      all = the five above
# Environment: THIRD_PARTY_DIR (default <repo>/third_party)
set -euo pipefail

R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TP=${THIRD_PARTY_DIR:-$R/third_party}
PATCH=$R/patches/wbt-beta2.patch
G1_SUMS=$R/versions/g1-assets.sha256
G1_URL=https://storage.googleapis.com/qiayuanl_robot_descriptions/unitree_description.tar.gz
DRY=0
FAILED=0

# name | folder under third_party | URL | commit
REPOS=(
  "tracker|whole_body_tracking|https://github.com/Wenkai-Dong/whole_body_tracking.git|88b4d74e64d7de2f20799542e0aa44eaa098726f"
  "vimos|ViMoS|https://github.com/AKCIT-RL/ViMoS.git|4e48860f891501918621250e35217548684990e2"
  "sam3dbody|sam3dbody/repo|https://github.com/facebookresearch/sam-3d-body.git|b5c765a0d89d789985e186d396315e7590887b94"
  "sam3dbody|sam3dbody/MHR|https://github.com/facebookresearch/MHR.git|85fc2cbaf77f606e41346cb791d8ad96a75e1a4b"
  "wilor|WiLoR|https://github.com/rolpotamias/WiLoR.git|fcb911312a38fa8badd30d9656a167485d61b8f9"
  "dexurdf|dex-urdf|https://github.com/dexsuite/dex-urdf.git|f5e7132f22108164577fea4c25ef99b5cc0e1900"
)
# ViMoS submodules used here (the ViMoS commit pins them): GENMO, GMR, and GVHMR inside GENMO
VIMOS_SUBMODULES=("retarget/GENMO|46ab3c3062e6a1dfefe44d8ddfe2417be9627fc7" "retarget/GMR|82240fc26e3d72b7c3404df1e8c4c5f91e3cb622")
GVHMR_COMMIT=088caff492aa38c2d82cea363b78a3c65a83118f

say() { echo "[fetch] $*"; }
warn() { echo "[fetch] WARNING: $*" >&2; FAILED=1; }
run() { if [ $DRY = 1 ]; then echo "  would run: $*"; else "$@"; fi; }
head_of() { git -C "$1" rev-parse HEAD 2>/dev/null || true; }

# fetch_repo <folder> <url> <commit>: clone and check out the commit (detached), or check an existing checkout
fetch_repo() {
  local dir=$1 url=$2 commit=$3 head
  if [ -e "$dir" ]; then
    head=$(head_of "$dir")
    if [ -z "$head" ]; then warn "$dir exists but is not a git checkout; left as it is"
    elif [ "$head" = "$commit" ]; then say "ok      ${dir#$TP/} @ ${commit:0:12}"
    else warn "${dir#$TP/} is at ${head:0:12}, expected ${commit:0:12}; left as it is (check out $commit yourself)"
    fi
    return 0
  fi
  say "clone   ${dir#$TP/} @ ${commit:0:12} from $url"
  run git clone --quiet "$url" "$dir"
  run git -C "$dir" -c advice.detachedHead=false checkout --quiet "$commit"
}

strip_index() { grep -v '^index '; }

patch_tracker() {
  local dir=$TP/whole_body_tracking
  [ $DRY = 0 ] || { echo "  would apply $PATCH on branch humanoid-rl/beta2"; return 0; }
  [ -d "$dir/.git" ] || return 0
  if diff -q <(git -C "$dir" diff | strip_index) <(strip_index < "$PATCH") > /dev/null; then
    say "ok      tracker working tree is exactly patches/wbt-beta2.patch"
  elif [ -z "$(git -C "$dir" status --porcelain --untracked-files=no)" ] && [ "$(head_of "$dir")" = "${REPOS[0]##*|}" ]; then
    git -C "$dir" switch --quiet -c humanoid-rl/beta2 2>/dev/null || true
    git -C "$dir" apply --check "$PATCH" && git -C "$dir" apply "$PATCH" && say "patched tracker with patches/wbt-beta2.patch"
  else
    warn "the tracker has local changes that are not patches/wbt-beta2.patch; not patched (compare: git -C $dir diff)"
  fi
}

g1_assets() {
  local assets=$TP/whole_body_tracking/source/whole_body_tracking/whole_body_tracking/assets tmp
  [ $DRY = 0 ] || { echo "  would download $G1_URL into $assets and check versions/g1-assets.sha256"; return 0; }
  [ -d "$assets" ] || { warn "no tracker assets folder ($assets)"; return 0; }
  if [ ! -f "$assets/unitree_description/urdf/g1/main.urdf" ]; then
    say "download the G1 robot description ($G1_URL)"
    tmp=$(mktemp -d)
    curl -fsSL -o "$tmp/unitree_description.tar.gz" "$G1_URL"
    tar -xzf "$tmp/unitree_description.tar.gz" -C "$assets"
    rm -rf "$tmp"
  fi
  if (cd "$assets" && grep -v '^#' "$G1_SUMS" | sha256sum -c --quiet --strict); then
    say "ok      G1 robot description matches versions/g1-assets.sha256"
  else
    warn "the G1 robot description differs from versions/g1-assets.sha256 (the bucket file may have changed)"
  fi
}

vimos_submodules() {
  local vimos=$TP/ViMoS entry path commit
  [ -d "$vimos/.git" ] || [ $DRY = 1 ] || return 0
  for entry in "${VIMOS_SUBMODULES[@]}"; do
    path=${entry%%|*} commit=${entry##*|}
    if [ "$(head_of "$vimos/$path")" = "$commit" ]; then say "ok      ViMoS/$path @ ${commit:0:12}"; continue; fi
    if [ -e "$vimos/$path/.git" ]; then warn "ViMoS/$path is not at ${commit:0:12}; left as it is"; continue; fi
    say "init    ViMoS/$path"
    run git -C "$vimos" submodule update --init --quiet "$path"
  done
  if [ "$(head_of "$vimos/retarget/GENMO/third_party/GVHMR")" = "$GVHMR_COMMIT" ]; then
    say "ok      ViMoS/retarget/GENMO/third_party/GVHMR @ ${GVHMR_COMMIT:0:12}"
  elif [ ! -e "$vimos/retarget/GENMO/third_party/GVHMR/.git" ]; then
    say "init    ViMoS/retarget/GENMO/third_party/GVHMR"
    run git -C "$vimos/retarget/GENMO" submodule update --init --quiet third_party/GVHMR
  else
    warn "GVHMR is not at ${GVHMR_COMMIT:0:12}; left as it is"
  fi
}

WANT=()
for a in "$@"; do
  case $a in
    --dry-run) DRY=1 ;;
    -h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    all) WANT+=(tracker vimos sam3dbody wilor dexurdf) ;;
    tracker|vimos|sam3dbody|wilor|dexurdf) WANT+=("$a") ;;
    *) echo "unknown component: $a (see --help)" >&2; exit 2 ;;
  esac
done
[ ${#WANT[@]} -gt 0 ] || WANT=(tracker vimos sam3dbody)
wanted() { [[ " ${WANT[*]} " == *" $1 "* ]]; }
command -v git > /dev/null || { echo "git is required" >&2; exit 2; }
run mkdir -p "$TP"

for entry in "${REPOS[@]}"; do
  IFS='|' read -r name dir url commit <<< "$entry"
  wanted "$name" || continue
  fetch_repo "$TP/$dir" "$url" "$commit"
done
if wanted tracker; then patch_tracker; g1_assets; fi
if wanted vimos; then vimos_submodules; fi

if [ $FAILED = 1 ]; then
  say "finished with warnings (above)"
  exit 1
fi
say "done. Next: the Python environments and model files, docs/setup.md"
