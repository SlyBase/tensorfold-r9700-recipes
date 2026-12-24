#!/usr/bin/env bash
# Build TensorFold from upstream + the SlyBase patch series for one model.
#
#   tools/upstream-setup.sh [TARGET] [DEST] [--ref REF] [--check] [--no-build]
#
# TARGET defaults to muse-glimmer-1.5-30b (also: qwen4-35b-a3b).
# DEST defaults to $HOME/src/tensorfold-<target>.
# --ref REF     upstream commit/tag to build on (default: versions.toml [upstream].base)
# --check       only verify that the series applies (no build)
# --no-build    apply the series but skip zig build
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="muse-glimmer-1.5-30b"
DEST=""
REF=""
CHECK=0
BUILD=1

POS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --ref) REF="${2:?}"; shift 2 ;;
    --check) CHECK=1; shift ;;
    --no-build) BUILD=0; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    -*) echo "unknown option: $1" >&2; exit 2 ;;
    *) POS+=("$1"); shift ;;
  esac
done
if [ ${#POS[@]} -ge 1 ]; then
  if [ -d "$HERE/patches/${POS[0]}" ]; then
    TARGET="${POS[0]}"
    DEST="${POS[1]:-}"
  else
    DEST="${POS[0]}"
  fi
fi

SERIES_DIR="$HERE/patches/$TARGET"
[ -d "$SERIES_DIR" ] || { echo "no patch series for target '$TARGET' (looked in $SERIES_DIR)" >&2; exit 2; }

if [ -z "$REF" ]; then
  REF="$(awk -F'"' '/^\[upstream\]/{f=1} f && /^base/{print $2; exit}' "$HERE/versions.toml")"
fi
[ -n "$REF" ] || { echo "cannot determine upstream ref (versions.toml missing [upstream].base?)" >&2; exit 2; }

UPSTREAM_REPO="$(awk -F'"' '/^\[upstream\]/{f=1} f && /^repo/{print $2; exit}' "$HERE/versions.toml")"
UPSTREAM_REPO="${UPSTREAM_REPO:-https://github.com/ashhart/TensorFold.git}"

if [ -z "$DEST" ]; then
  DEST="$HOME/src/tensorfold-$TARGET"
fi

echo "upstream: $UPSTREAM_REPO @ $REF"
echo "series:   $SERIES_DIR ($(ls "$SERIES_DIR"/*.patch | wc -l) patches)"
echo "dest:     $DEST"

if [ ! -d "$DEST/.git" ]; then
  git clone -q --filter=blob:none "$UPSTREAM_REPO" "$DEST"
fi
git -C "$DEST" fetch -q --tags origin
git -C "$DEST" checkout -q "$REF"

apply_series() {
  for p in "$SERIES_DIR"/*.patch; do
    if ! git -C "$DEST" apply --check "$p" >/dev/null 2>&1; then
      echo "PATCH CONFLICT: $(basename "$p")" >&2
      return 1
    fi
    git -C "$DEST" apply "$p"
  done
}

if [ "$CHECK" = 1 ]; then
  # check mode leaves the tree untouched: apply, then reset
  if apply_series; then
    git -C "$DEST" checkout -q -- . && git -C "$DEST" clean -qfd
    echo "SERIES OK on $REF"
    exit 0
  else
    git -C "$DEST" checkout -q -- . && git -C "$DEST" clean -qfd
    echo "SERIES CONFLICTS on $REF (upstream moved; rebase needed)" >&2
    exit 1
  fi
fi

apply_series || { echo "series did not apply cleanly to $REF" >&2; exit 1; }
echo "series applied"

if [ "$BUILD" = 1 ]; then
  command -v zig >/dev/null || { echo "zig not found (need Zig 0.17.0)" >&2; exit 1; }
  HIPCC="${HIPCC:-/opt/rocm/bin/hipcc}"
  [ -x "$HIPCC" ] || { echo "hipcc not found at $HIPCC (set HIPCC=...)" >&2; exit 1; }
  ( cd "$DEST" && zig build native-hip -Dhip=true -Doptimize=ReleaseFast \
      -Dhipcc="$HIPCC" -Dhip-arch=gfx1201 -Dhip-device-lib=/opt/rocm/lib/llvm/amdgcn/bitcode )
  echo "built: $DEST/zig-out/native-hip/bin/tensorfold-native"
fi
