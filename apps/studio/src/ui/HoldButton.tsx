import { useEffect, useMemo, useRef, type KeyboardEvent, type MouseEvent, type PointerEvent, type ReactNode } from "react";
import { holdToRun } from "../hw/holdToRun";
import { useStore } from "../store";

/** Key events later than this, ms, end a hold by a key: they wait in line (a held key
 *  repeats, and a page that draws slowly takes them one by one), and its release would
 *  come as late. As long as the arm goes on without hearing from the window. */
export const LATE_KEYS_MS = 300;
/** How long ago it was pressed. */
const age = (ev: { timeStamp: number }) => performance.now() - ev.timeStamp;

/** A hold-to-run control for the real arm: it moves while held (press,
 *  Space or Enter), and stops on let go, on leaving it, on another button
 *  (a context menu can swallow the main one's release), on a lost window or
 *  a hidden tab. `press` sends one heartbeat of hold `h`. */
export function HoldButton({
  press,
  label,
  className,
  disabled = false,
  title,
  children,
}: {
  press: (h: number) => Promise<boolean>;
  label: string;
  className: string;
  disabled?: boolean;
  title?: string;
  children: ReactNode;
}) {
  // the newest press, so a hold keeps one controller while what it sends may change
  const pressRef = useRef(press);
  pressRef.current = press;
  const hold = useMemo(
    () =>
      holdToRun(
        (h) => pressRef.current(h),
        (h) => useStore.getState().hwJogRelease(h),
      ),
    [],
  );
  useEffect(() => {
    if (disabled) hold.stop();
  }, [disabled, hold]);
  // A key hold's release, and its repeats, wherever the focus is by then:
  // Stop clicked mid-hold takes the focus, and a button with the focus is
  // pressed by a Space let go on it (or by an Enter repeating on it), which
  // cleared the Stop just latched (WebKitGTK, driven 11 Dec). Taken at the
  // window before any button sees it; the release ends the hold.
  // A release that never comes here (the window lost the focus meanwhile)
  // must not leave it armed: the next Space let go would be swallowed, a
  // keyboard Stop among them. So it also ends on the window's blur, on a
  // fresh press of its key (proof the release was missed; that press is let
  // through), and when the button goes. Not on a press that comes right after
  // another key was let go: WebKitGTK loses track of repeats then, and calls
  // the next one of the key still held a fresh press. It would start a hold that
  // ended by itself anew, or take the arm back from the leader that F gave it to.
  const keyCatch = useRef<(() => void) | null>(null);
  const catchKey = (key: string, first: number) => {
    if (keyCatch.current) return;
    const done = () => {
      window.removeEventListener("keyup", on, true);
      window.removeEventListener("keydown", on, true);
      window.removeEventListener("blur", done);
      keyCatch.current = null;
    };
    let another = false;
    const on = (ev: globalThis.KeyboardEvent) => {
      // (against the hold's own first press: only the line that has grown since)
      if (age(ev) - first > LATE_KEYS_MS) hold.stop();
      if (ev.key !== key) {
        if (ev.type === "keyup") another = true;
        return;
      }
      if (ev.type === "keydown" && !ev.repeat && !another) return done();
      another = false;
      ev.preventDefault();
      ev.stopPropagation();
      if (ev.type !== "keyup") return;
      done();
      hold.stop();
    };
    keyCatch.current = done;
    window.addEventListener("keyup", on, true);
    window.addEventListener("keydown", on, true);
    window.addEventListener("blur", done);
  };
  useEffect(() => () => keyCatch.current?.(), []);
  useEffect(() => {
    const stop = () => hold.stop();
    const hidden = () => {
      if (document.hidden) hold.stop();
    };
    window.addEventListener("blur", stop);
    window.addEventListener("pointerup", stop);
    window.addEventListener("pointercancel", stop);
    document.addEventListener("visibilitychange", hidden);
    return () => {
      window.removeEventListener("blur", stop);
      window.removeEventListener("pointerup", stop);
      window.removeEventListener("pointercancel", stop);
      document.removeEventListener("visibilitychange", hidden);
      hold.stop();
    };
  }, [hold]);
  const stop = () => hold.stop();
  const isKey = (e: KeyboardEvent) => e.key === " " || e.key === "Enter";
  return (
    <button
      className={className}
      aria-label={label}
      disabled={disabled}
      title={title ?? `${label} (hold)`}
      onPointerDown={(e: PointerEvent) => {
        // WebKitGTK delivers pointerdown to a disabled button: nothing here
        if (disabled) return;
        // another button (a context menu can swallow the main one's release)
        if (e.button !== 0) {
          hold.stop();
          return;
        }
        e.preventDefault();
        hold.start();
      }}
      onPointerUp={stop}
      onPointerLeave={stop}
      onPointerCancel={stop}
      onBlur={stop}
      onContextMenu={(e: MouseEvent) => {
        e.preventDefault();
        hold.stop();
      }}
      // the app keymap must not see Space/Enter (Space would toggle playback)
      onKeyDown={(e: KeyboardEvent) => {
        if (!isKey(e)) return;
        e.preventDefault();
        e.stopPropagation();
        if (e.repeat || disabled) return;
        catchKey(e.key, age(e.nativeEvent));
        hold.start();
      }}
      onKeyUp={(e: KeyboardEvent) => {
        if (!isKey(e)) return;
        e.preventDefault();
        e.stopPropagation();
        hold.stop();
      }}
    >
      {children}
    </button>
  );
}
