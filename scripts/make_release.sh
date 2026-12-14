#!/usr/bin/env bash
# Build a source archive of a committed version: dist/humanoid_rl-<version>.tar.gz plus its .sha256.
# Uses `git archive`, so only committed files are included, and .gitattributes leaves out machine-specific and
# repository-only files. Internal records are gitignored; the archive is checked for them anyway. Nothing in
# data/, logs/ or third_party/ is ever included.
# It does not tag, commit or push: tag the release yourself first (git tag -a v0.1.0) after CHANGELOG.md is final.
#
# Usage: scripts/make_release.sh <version> [git ref]      e.g. scripts/make_release.sh 0.1.0 v0.1.0
#        The ref defaults to v<version>. Refuses to run if the ref does not exist.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
cd "$R"
VERSION=${1:?usage: scripts/make_release.sh <version> [git ref]}
REF=${2:-v$VERSION}
git rev-parse --verify --quiet "$REF^{commit}" > /dev/null || { echo "no git ref $REF (tag the release first)" >&2; exit 1; }
if ! git cat-file -e "$REF:LICENSE" 2> /dev/null; then echo "warning: $REF has no LICENSE file" >&2; fi
if git cat-file -e "$REF:metadata/web_candidates.csv" 2> /dev/null && ! git show "$REF:.gitattributes" 2> /dev/null \
     | grep -q "web_candidates.csv.*export-ignore"; then
  echo "$REF has metadata/web_candidates.csv but no export-ignore rule for it; refusing" >&2; exit 1
fi
mkdir -p dist
OUT=dist/humanoid_rl-$VERSION.tar.gz
git archive --format=tar.gz --prefix="humanoid_rl-$VERSION/" -o "$OUT" "$REF"
(cd dist && sha256sum "$(basename "$OUT")" > "$(basename "$OUT").sha256")
echo "$OUT ($(du -h "$OUT" | cut -f1)), $(tar -tzf "$OUT" | grep -vc '/$') files; sha256 in $OUT.sha256"
if tar -tzf "$OUT" | grep -E 'web_candidates|local\.env$|docs/internal/'; then echo "internal files in the archive!" >&2; exit 1; fi
