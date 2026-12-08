// ============================================================
// cartJog.ts — moving the tool along a base axis while a button is held.
//
// A Cartesian jog is a tip drag whose frames come from a timer instead of a
// pointer: every CART_TICK_MS the target is the tool pose at the press, moved
// along the axis by speed × time held. Time is counted in ticks, so a slowed
// timer (a busy or hidden window) moves it slower, never further. With a real
// arm the frames go to the drag (tipDrag.ts: hold-to-run, governed IK, the
// gripper locked, the jump guard and the leash); without one they pose the
// model.
// ============================================================

export type Axis = 0 | 1 | 2;
export type Dir = 1 | -1;

/** The timer's period, ms. */
export const CART_TICK_MS = 50;

/** The tool's speed, m/s, for a joint jog speed in °/s: 30°/s → 50 mm/s
 *  (about what the SO-101's tip does when its farthest joint turns at 30°/s,
 *  a quarter metre out). */
export function cartSpeed(speedDeg: number): number {
  return (speedDeg * 0.05) / 30;
}

/** `m` (column-major 4×4) moved `d` metres along base axis `axis`; the
 *  orientation kept. */
export function moved(m: number[], axis: Axis, d: number): number[] {
  const out = m.slice();
  out[12 + axis] += d;
  return out;
}

export interface Ticker {
  stop: () => void;
}

/** Call `to(target)` every `everyMs` with `start` moved along `axis` by
 *  `dir × speed × time held`, until stop(). The first target goes one tick in. */
export function cartTicker(
  start: number[],
  axis: Axis,
  dir: Dir,
  speed: number,
  to: (target: number[]) => void,
  everyMs = CART_TICK_MS,
): Ticker {
  let ticks = 0;
  const id = window.setInterval(() => {
    ticks += 1;
    to(moved(start, axis, (dir * speed * ticks * everyMs) / 1000));
  }, everyMs);
  let on = true;
  return {
    stop() {
      if (!on) return;
      on = false;
      window.clearInterval(id);
    },
  };
}
