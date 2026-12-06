#!/usr/bin/env bash
# Stage libmujoco so the Linux Caliper Studio bundles (AppImage + .deb) SHIP
# contact sim. The Linux counterpart of scripts/bundle_mujoco.sh (macOS).
#
# What it does:
#   1. fetches the pinned MuJoCo 3.9.0 shared library (reuses
#      scripts/fetch_mujoco.sh and its cache)
#   2. stages a COPY into apps/studio/src-tauri/vendor/ (gitignored), plus the
#      unversioned libmujoco.so symlink that `-lmujoco` resolves at LINK time
#   3. checks the library's SONAME, which is what the binary records as NEEDED
#      and what the bundles must carry under that exact name
#   4. prints the bundle-build command
#
# How the shipped binary finds the library at run time: build.rs adds the
# RUNPATH $ORIGIN/../lib/caliper-studio on Linux mujoco builds, and the
# overlay conf (tauri.linux.mujoco.conf.json) installs the library at
# /usr/lib/caliper-studio/ in the .deb and at usr/lib/caliper-studio/ inside
# the AppImage. The binary lives in usr/bin in both, so the one relative
# RUNPATH works for both.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MJ_VERSION="3.9.0"
CACHE="${MUJOCO_CACHE:-$HOME/.cache/caliper/mujoco-$MJ_VERSION}"
VENDOR="$ROOT/apps/studio/src-tauri/vendor"
LIB="libmujoco.so.$MJ_VERSION"

[ "$(uname -s)" = "Linux" ] || { echo "Linux only (macOS: scripts/bundle_mujoco.sh)" >&2; exit 1; }

"$ROOT/scripts/fetch_mujoco.sh" "$CACHE"
[ -f "$CACHE/$LIB" ] || { echo "expected $CACHE/$LIB after fetch" >&2; exit 1; }

mkdir -p "$VENDOR"
cp -f "$CACHE/$LIB" "$VENDOR/$LIB"
ln -sf "$LIB" "$VENDOR/libmujoco.so"

SONAME="$(readelf -d "$VENDOR/$LIB" | sed -n 's/.*(SONAME).*\[\(.*\)\]/\1/p')"
if [ "$SONAME" != "$LIB" ]; then
  echo "SONAME is '$SONAME', expected '$LIB': update the overlay conf paths" >&2
  exit 1
fi

echo "staged $VENDOR/$LIB (SONAME $SONAME)"
echo
echo "Build the Linux bundles from apps/studio:"
echo "  MUJOCO_DYNAMIC_LINK_DIR=\"$VENDOR\" LD_LIBRARY_PATH=\"$VENDOR\" npm run tauri build -- \\"
echo "    --features mujoco --bundles appimage,deb \\"
echo "    --config \"$ROOT/apps/studio/src-tauri/tauri.linux.mujoco.conf.json\""
