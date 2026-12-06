#!/usr/bin/env bash
# Prove the Linux self-update end to end against the LIVE release manifest:
# launch an OLDER build as a normal user, click its update chip, and require
# that it downloads, verifies, installs and relaunches as the released version.
#
#   scripts/ci/studio_update_e2e.sh appimage <old.AppImage> <expect-version> <chip-x> <chip-y>
#   scripts/ci/studio_update_e2e.sh deb      <old.deb>      <expect-version> <chip-x> <chip-y>
#
# Run as root in a throwaway container (it adds a user, and for the .deb a
# passwordless sudo: with no pkexec/zenity there, the updater falls back to
# `sudo dpkg -i`, the path a terminal-launched desktop app takes).
set -uo pipefail

KIND="$1"; OLD="$2"; WANT="$3"; CX="$4"; CY="$5"
OUT="$PWD/e2e-$KIND"
# never judge this run by an earlier run's log: a used output dir is an error
if [ -e "$OUT" ]; then echo "FAIL: $OUT already exists (a previous run's log would count); use a fresh checkout"; exit 2; fi
mkdir -p "$OUT/home"
DISP=:95
useradd -m tester 2>/dev/null || true

case "$KIND" in
  appimage)
    # a directory the user owns: the updater replaces the file in place
    APP=/opt/studio/Caliper.Studio.AppImage
    mkdir -p /opt/studio && cp "$OLD" "$APP" && chmod 755 "$APP" && chown -R tester /opt/studio \
      || { echo "FAIL: could not stage the old AppImage"; exit 2; }
    sha256sum "$APP" | sed 's/^/starting AppImage sha256 /'
    CMD=("$APP")
    ;;
  deb)
    DEBIAN_FRONTEND=noninteractive apt-get install -y "$OLD" sudo >/dev/null \
      || { echo "FAIL: could not install the old package"; exit 2; }
    V0="$(dpkg-query -W -f '${Version}' caliper-studio)"
    echo "starting package version $V0"
    [ "$V0" != "$WANT" ] || { echo "FAIL: the old package is already v$WANT"; exit 2; }
    echo "tester ALL=(ALL) NOPASSWD: ALL" > /etc/sudoers.d/tester
    CMD=(/usr/bin/caliper-studio)
    ;;
  *) echo "unknown kind $KIND"; exit 2 ;;
esac
chown -R tester "$OUT"

Xvfb "$DISP" -screen 0 1600x1000x24 -nolisten tcp -ac > "$OUT/xvfb.log" 2>&1 &
XPID=$!
sleep 2
LOG="$OUT/home/.local/share/com.sannikov.studio/logs/studio.log"
runuser -u tester -- env HOME="$OUT/home" XDG_CONFIG_HOME="$OUT/home/.config" \
  XDG_DATA_HOME="$OUT/home/.local/share" XDG_CACHE_HOME="$OUT/home/.cache" \
  APPIMAGE_EXTRACT_AND_RUN=1 NO_AT_BRIDGE=1 DISPLAY="$DISP" \
  setsid "${CMD[@]}" > "$OUT/app.log" 2>&1 &

fail=0
for _ in $(seq 60); do grep -q "update check:" "$LOG" 2>/dev/null && break; sleep 1; done
grep -h "update check:" "$LOG" 2>/dev/null | head -n 3
if ! grep -q "update check: v$WANT available" "$LOG" 2>/dev/null; then
  echo "FAIL: the old build was not offered v$WANT"; fail=1
fi
sleep 2
import -display "$DISP" -window root "$OUT/1-offered.png" 2>/dev/null

if [ "$fail" = 0 ]; then
  DISPLAY="$DISP" xdotool mousemove "$CX" "$CY" click 1
  # download + verify + install + relaunch; the relaunched app checks again
  for _ in $(seq 300); do
    grep -q "update check: up to date" "$LOG" 2>/dev/null && break
    sleep 1
  done
  sleep 3
  import -display "$DISP" -window root "$OUT/2-after.png" 2>/dev/null
  echo "--- update lines"
  grep -h -E "update|frontend mounted|renderer ready" "$LOG" | cut -c1-200
  grep -q "update: downloading v$WANT" "$LOG" || { echo "FAIL: download never started (chip not clicked?)"; fail=1; }
  grep -q "update: installed, relaunching" "$LOG" || { echo "FAIL: not installed"; fail=1; }
  grep -q "update check: up to date" "$LOG" || { echo "FAIL: the relaunched app never came up as v$WANT"; fail=1; }
  case "$KIND" in
    appimage)
      curl -fsSL -o "$OUT/released.AppImage" \
        "https://github.com/msannikov03/caliper/releases/download/v$WANT/Caliper.Studio_${WANT}_amd64.AppImage"
      A="$(sha256sum "$APP" | cut -d' ' -f1)"; B="$(sha256sum "$OUT/released.AppImage" | cut -d' ' -f1)"
      echo "installed AppImage sha256 $A"; echo "released  AppImage sha256 $B"
      [ "$A" = "$B" ] || { echo "FAIL: the AppImage on disk is not the released one"; fail=1; }
      ;;
    deb)
      V="$(dpkg-query -W -f '${Version}' caliper-studio)"
      echo "installed package version $V"
      [ "$V" = "$WANT" ] || { echo "FAIL: package version $V, wanted $WANT"; fail=1; }
      ;;
  esac
fi

pkill -u tester 2>/dev/null; sleep 1; pkill -9 -u tester 2>/dev/null
kill "$XPID" 2>/dev/null
echo "--- app.log (tail)"; tail -n 30 "$OUT/app.log"
[ "$fail" = 0 ] && echo "PASS: $KIND updated itself to v$WANT"
exit $fail
