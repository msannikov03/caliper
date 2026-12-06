#!/usr/bin/env bash
# Launch a Linux Caliper Studio build on a virtual X display and prove it runs:
# the process stays up, the bundled libmujoco is loaded (from the bundle, not
# the system), and a screenshot of the window is taken.
#
#   scripts/ci/studio_linux_smoke.sh <out-dir> <command...>
#   e.g. scripts/ci/studio_linux_smoke.sh out ./Caliper_Studio.AppImage
#        scripts/ci/studio_linux_smoke.sh out /usr/bin/caliper-studio
#
# Needs Xvfb plus ImageMagick `import` (or ffmpeg) for the screenshot. Runs
# the app with a throwaway HOME so it never touches a real user profile.
set -uo pipefail

OUT="$1"; shift
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
DISP="${SMOKE_DISPLAY:-:99}"
WAIT="${SMOKE_WAIT:-25}"

export HOME="$OUT/home"; mkdir -p "$HOME"
export XDG_CONFIG_HOME="$HOME/.config" XDG_DATA_HOME="$HOME/.local/share" XDG_CACHE_HOME="$HOME/.cache"
export APPIMAGE_EXTRACT_AND_RUN=1 NO_AT_BRIDGE=1

Xvfb "$DISP" -screen 0 1600x1000x24 -nolisten tcp > "$OUT/xvfb.log" 2>&1 &
XPID=$!
sleep 2
export DISPLAY="$DISP"

"$@" > "$OUT/app.log" 2>&1 &
APID=$!
sleep "$WAIT"

fail=0
# the AppImage runtime may exec the real binary as a child: find it by its
# process name (exact match, so this script's own command line never counts)
BIN_PID="$(pgrep -x caliper-studio | head -n1)"
[ -n "$BIN_PID" ] || BIN_PID="$APID"
if kill -0 "$BIN_PID" 2>/dev/null; then
  echo "alive after ${WAIT}s: pid $BIN_PID"
else
  echo "NOT alive after ${WAIT}s"; fail=1
fi

MJ="$(grep -o '/[^ ]*libmujoco[^ ]*' "/proc/$BIN_PID/maps" 2>/dev/null | sort -u)"
if [ -n "$MJ" ]; then
  echo "libmujoco loaded from: $MJ"
  # the bundle's own copy: the .deb installs it in /usr/lib/caliper-studio/;
  # the AppImage carries it in its usr/lib/ (extracted, or FUSE-mounted)
  case "$MJ" in
    */lib/caliper-studio/libmujoco.so.3.9.0) ;;
    */appimage_extracted_*/usr/lib/libmujoco.so.3.9.0) ;;
    */.mount_*/usr/lib/libmujoco.so.3.9.0) ;;
    *) echo "libmujoco did not come from the bundle"; fail=1 ;;
  esac
else
  echo "libmujoco NOT loaded"; fail=1
fi

if command -v import >/dev/null; then
  import -display "$DISP" -window root "$OUT/screen.png" 2>/dev/null
elif command -v ffmpeg >/dev/null; then
  ffmpeg -loglevel error -y -f x11grab -video_size 1600x1000 -i "$DISP" -frames:v 1 "$OUT/screen.png"
fi
[ -s "$OUT/screen.png" ] && echo "screenshot: $OUT/screen.png" || echo "no screenshot"

kill "$APID" "$BIN_PID" 2>/dev/null; sleep 1
kill "$XPID" 2>/dev/null
echo "--- app log (tail)"; tail -n 30 "$OUT/app.log"
exit $fail
