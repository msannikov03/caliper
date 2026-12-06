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
# SMOKE_RUN_AS=<user> (when run as root): launch the app as that user, the
# way a desktop runs it, while this script keeps root for the diagnostics.
set -uo pipefail

OUT="$1"; shift
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
DISP="${SMOKE_DISPLAY:-:99}"
WAIT="${SMOKE_WAIT:-25}"

export HOME="$OUT/home"; mkdir -p "$HOME"
export XDG_CONFIG_HOME="$HOME/.config" XDG_DATA_HOME="$HOME/.local/share" XDG_CACHE_HOME="$HOME/.cache"
export APPIMAGE_EXTRACT_AND_RUN=1 NO_AT_BRIDGE=1

RUN=()
if [ -n "${SMOKE_RUN_AS:-}" ]; then
  chown -R "$SMOKE_RUN_AS" "$OUT"
  RUN=(runuser -u "$SMOKE_RUN_AS" -- env HOME="$HOME" XDG_CONFIG_HOME="$XDG_CONFIG_HOME"
       XDG_DATA_HOME="$XDG_DATA_HOME" XDG_CACHE_HOME="$XDG_CACHE_HOME"
       APPIMAGE_EXTRACT_AND_RUN=1 NO_AT_BRIDGE=1 DISPLAY="$DISP")
fi

# -ac: the app may run as another user than this display's owner
Xvfb "$DISP" -screen 0 1600x1000x24 -nolisten tcp -ac > "$OUT/xvfb.log" 2>&1 &
XPID=$!
sleep 2
if ! kill -0 "$XPID" 2>/dev/null; then
  echo "Xvfb did not start on $DISP"; cat "$OUT/xvfb.log"; exit 1
fi
export DISPLAY="$DISP"

# own session, so the app's whole process tree is ours: the AppImage runtime
# execs AppRun, which execs the real binary
setsid "${RUN[@]}" "$@" > "$OUT/app.log" 2>&1 &
APID=$!
sleep "$WAIT"

fail=0
# the Studio binary inside OUR session only (never another running instance)
BIN_PID="$(pgrep -s "$APID" -x caliper-studio | head -n1)"
[ -n "$BIN_PID" ] || BIN_PID="$APID"
if kill -0 "$BIN_PID" 2>/dev/null; then
  echo "alive after ${WAIT}s: pid $BIN_PID"
else
  echo "NOT alive after ${WAIT}s"; fail=1
fi

echo "--- processes in the app's session"
ps -s "$APID" -o pid,stat,etime,comm,args --no-headers 2>/dev/null | cut -c1-200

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
if [ -s "$OUT/screen.png" ]; then
  echo "screenshot: $OUT/screen.png"
  # a window that never painted its UI is one flat colour on a black root
  if command -v identify >/dev/null; then
    NCOL="$(identify -format %k "$OUT/screen.png" 2>/dev/null || echo 0)"
    echo "distinct colours on screen: $NCOL"
    if [ "${NCOL:-0}" -lt "${SMOKE_MIN_COLOURS:-64}" ]; then
      echo "the window looks blank (UI not painted)"; fail=1
    fi
  fi
else
  echo "no screenshot"; fail=1
fi

# the frontend logs this once React has mounted (src/main.tsx)
if grep -q "frontend mounted" "$OUT/app.log" "$HOME"/.local/share/*/logs/*.log 2>/dev/null; then
  echo "frontend mounted: yes"
else
  echo "frontend mounted: NO"; fail=1
fi
# ...and its WebGL probe result (src/webgl.ts): the 3D view needs it
if grep -q "webgl ok" "$OUT/app.log" "$HOME"/.local/share/*/logs/*.log 2>/dev/null; then
  echo "webgl: $(grep -h -o "webgl ok: .*" "$OUT/app.log" | head -n1)"
else
  echo "webgl: NOT available ($(grep -h -o "webgl unavailable: .*" "$OUT/app.log" | head -n1))"
  [ "${SMOKE_ALLOW_NO_WEBGL:-0}" = 1 ] || fail=1
fi
# ...and once three.js has actually built its renderer (App.tsx, onCreated):
# the probe passing does not prove the canvas works
if grep -q "renderer ready" "$OUT/app.log" "$HOME"/.local/share/*/logs/*.log 2>/dev/null; then
  echo "renderer: ready"
else
  echo "renderer: NOT ready"
  [ "${SMOKE_ALLOW_NO_WEBGL:-0}" = 1 ] || fail=1
fi
# ...and once a frame has really been drawn (App.tsx, FirstFrameLog): the
# renderer existing does not prove the scene renders without throwing
if grep -q "first frame drawn" "$OUT/app.log" "$HOME"/.local/share/*/logs/*.log 2>/dev/null; then
  echo "first frame: $(grep -h -o "first frame drawn.*" "$OUT/app.log" | head -n1)"
else
  echo "first frame: NOT drawn"
  [ "${SMOKE_ALLOW_NO_WEBGL:-0}" = 1 ] || fail=1
fi

# diagnostic: where is a live-but-unpainted app stuck? (SMOKE_BACKTRACE=1;
# needs gdb, and root with ptrace rights or passwordless sudo). The web
# process is the one that renders the page, so it is traced first.
if [ "$fail" = 1 ] && [ "${SMOKE_BACKTRACE:-0}" = 1 ] && kill -0 "$BIN_PID" 2>/dev/null; then
  SUDO=""; [ "$(id -u)" = 0 ] || SUDO="sudo -n"
  for P in $(pgrep -s "$APID" -f WebKitWebProcess) "$BIN_PID"; do
    echo "--- backtrace of pid $P ($(cat /proc/"$P"/comm 2>/dev/null))"
    $SUDO gdb -p "$P" -batch -ex "thread apply all bt 25" 2>&1 \
      | grep -E "^(Thread|#)|ptrace|denied|not permitted" | cut -c1-220 | head -n 160
  done
fi

kill -- -"$APID" 2>/dev/null; sleep 1
kill -9 -- -"$APID" 2>/dev/null
kill "$XPID" 2>/dev/null
echo "--- app log (tail)"; tail -n 40 "$OUT/app.log"
for f in "$HOME"/.local/share/*/logs/*.log; do
  [ -f "$f" ] && { echo "--- $f (tail)"; tail -n 40 "$f"; }
done
exit $fail
