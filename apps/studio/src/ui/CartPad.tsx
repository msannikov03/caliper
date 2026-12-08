// The Cartesian jog pad: hold a button to move the tool along a base axis.
// With a connected arm that can move, it is the arm (hold-to-run, through
// the slice's hwCartStart: the same hold, IK and limits as a tip drag); with
// none, the model is posed. Jog mode only.
import { useEffect, useRef } from "react";
import type { MouseEvent, PointerEvent } from "react";
import { useStore } from "../store";
import { hwCanJog, hwOwnsPose } from "../hw/hwSlice";
import { cartSpeed, cartTicker, type Axis, type Dir, type Ticker } from "../hw/cartJog";

const AXES = ["x", "y", "z"] as const;
const DIRS: Dir[] = [-1, 1];

export function CartPad() {
  const mode = useStore((s) => s.mode);
  const playing = useStore((s) => s.playing);
  const robot = useStore((s) => s.robot);
  const arm = useStore(hwOwnsPose);
  const armMoves = useStore((s) => s.mode === "jog" && hwCanJog(s.hw));
  // what this pad started, if anything: it ends only its own (a gizmo drag
  // passing over the card must not be ended by a pointer leaving a button)
  const on = useRef<"arm" | Ticker | null>(null);
  const off = !robot || (arm && !armMoves);

  const end = () => {
    const was = on.current;
    on.current = null;
    if (was === "arm") useStore.getState().hwDragEnd();
    else was?.stop();
  };
  const start = (axis: Axis, dir: Dir) => {
    end();
    const s = useStore.getState();
    if (hwOwnsPose(s)) {
      on.current = "arm";
      // the slice may refuse or end it on its own (Stop, a let go anywhere)
      s.hwCartStart(axis, dir, () => {
        if (on.current === "arm") on.current = null;
      });
      return;
    }
    const from = s.robot ? s.frames[s.robot.tip] : undefined;
    if (from?.length !== 16) return;
    on.current = cartTicker(from, axis, dir, cartSpeed(s.hwJogSpeed), (t) => {
      void useStore.getState().solveIkGoverned(t, false, { positionFirst: true });
    });
  };

  // a let go anywhere, the window's focus, a hidden tab, the pad going away
  // or turning off
  useEffect(() => {
    const hidden = () => {
      if (document.hidden) end();
    };
    window.addEventListener("pointerup", end, true);
    window.addEventListener("pointercancel", end, true);
    window.addEventListener("blur", end);
    document.addEventListener("visibilitychange", hidden);
    return () => {
      window.removeEventListener("pointerup", end, true);
      window.removeEventListener("pointercancel", end, true);
      window.removeEventListener("blur", end);
      document.removeEventListener("visibilitychange", hidden);
      end();
    };
    // `end` reads only refs and the store: one listener for the pad's life
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  useEffect(() => {
    if (off || playing || mode !== "jog") end();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [off, playing, mode]);
  // an arm taking the pose mid-press (or giving it back): what the pad was
  // doing was for the other one
  useEffect(() => {
    end();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [arm]);

  if (mode !== "jog" || playing || !robot) return null;
  return (
    <div className="cart-pad" role="group" aria-label="move the tool">
      <span className="cart-label">Move</span>
      {AXES.map((name, axis) =>
        DIRS.map((dir) => {
          const sign = dir < 0 ? "−" : "+";
          return (
            <button
              key={`${name}${dir}`}
              className="btn small cart"
              aria-label={`move the tool ${sign}${name}`}
              title={`${sign}${name} in the base frame (hold)${arm ? " · the arm at the jog speed, gripper kept" : ""}`}
              disabled={off}
              onPointerDown={(e: PointerEvent) => {
                // another button: a context menu can swallow the release
                if (e.button !== 0) {
                  end();
                  return;
                }
                e.preventDefault();
                start(axis as Axis, dir);
              }}
              onPointerUp={end}
              onPointerLeave={end}
              onPointerCancel={end}
              onBlur={end}
              onContextMenu={(e: MouseEvent) => {
                e.preventDefault();
                end();
              }}
            >
              {name}
              {sign}
            </button>
          );
        }),
      )}
    </div>
  );
}
