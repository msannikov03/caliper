// ============================================================
// tipDrag.ts — dragging the tip of a real arm (hold-to-run).
//
// A drag is one hold: from drag start to drag end the target joints go to the
// session every PRESS_EVERY_MS (holdToRun), and the session moves the arm
// toward them at the jog speed, through the same gate as a jog. Each drag
// frame solves IK for the dragged tip pose:
//   - one solve at a time, the LAST request always solved (a drag that ends
//     while a solve is out keeps nothing: the hold is over by then);
//   - seeded off the last solution, not the lagging arm, so frames compose;
//   - the gripper locked: a drag never opens or closes it; with five joints
//     left, the tip goes where it is dragged and turns only as the arm must
//     (position first);
//   - an answer that misses (past the arm's reach, or a turn the arm cannot
//     make) is followed all the same: the arm goes as near as it can;
//   - a solution that swings an arm joint more than DRAG_JUMP_DEG from the
//     last one is refused (near a singularity IK can flip to another branch:
//     followed, the arm would sweep far for a small drag). The arm keeps the
//     last target; dragging back recovers;
//   - the target never leads the arm itself by more than MAX_LEAD_DEG on a
//     joint: frames each under the jump guard can still add up (a drag
//     faster than the arm, a slow flip near a singularity, a joint held at
//     its soft limit), so a frame past the leash waits, and is solved again
//     at each heartbeat until the arm has caught up. Let go of the handle,
//     the arm goes at most that far on its own.
// ============================================================
import { holdToRun, PRESS_EVERY_MS, type HoldToRun, type Timers } from "./holdToRun";

/** The largest swing of an arm joint one drag frame may ask, degrees. */
export const DRAG_JUMP_DEG = 20;

/** How far the target may lead the measured arm on any arm joint, degrees. */
export const MAX_LEAD_DEG = 30;

/** The SO-101's gripper joint: locked in a drag's IK. */
export const GRIPPER = 5;

/** The largest change of an arm joint (the gripper aside) from `a` to `b`, degrees. */
export function armJumpDeg(a: number[], b: number[]): number {
  let worst = 0;
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    if (i === GRIPPER) continue;
    const d = Math.abs(b[i] - a[i]);
    // a NaN is the worst jump there is
    worst = Number.isNaN(d) ? Infinity : Math.max(worst, d);
  }
  return (worst * 180) / Math.PI;
}

export interface TipDragDeps {
  /** IK for the tip pose `target` (column-major 4×4), seeded at `seed`, the
   *  gripper locked: the joints, or a rejection. */
  solve: (target: number[], seed: number[]) => Promise<number[]>;
  /** One heartbeat of hold `hold` toward joints `q`: true while on. */
  press: (hold: number, q: number[]) => Promise<boolean>;
  release: (hold: number) => void;
  /** Say why a drag frame is not followed. */
  refuse: (why: string) => void;
  /** Where the arm is now (measured). */
  armQ: () => number[];
}

export interface TipDrag {
  /** A new dragged tip pose (column-major 4×4). */
  to: (target: number[]) => void;
  /** Let go: the arm stops where it is. Idempotent. */
  end: () => void;
  /** The joints the drag holds the arm toward now. */
  readonly q: number[];
  readonly holding: boolean;
}

/** Start dragging from joints `start` (where the arm is). */
export function tipDrag(
  deps: TipDragDeps,
  start: number[],
  everyMs = PRESS_EVERY_MS,
  timers?: Timers,
): TipDrag {
  let q = start.slice();
  let busy = false;
  let pending: number[] | null = null;
  // a frame held back by the leash, solved again at the next heartbeat
  let waiting: number[] | null = null;
  let over = false;
  const hold: HoldToRun = holdToRun(
    (h) => {
      if (waiting && !busy) {
        const t = waiting;
        waiting = null;
        void solve(t);
      }
      return deps.press(h, q);
    },
    (h) => {
      // the hold over, by a let go or on its own (a heartbeat refused or
      // answered false): the drag with it
      over = true;
      pending = null;
      waiting = null;
      deps.release(h);
    },
    everyMs,
    timers,
  );

  async function solve(target: number[]) {
    busy = true;
    const seed = q;
    try {
      const sol = await deps.solve(target, seed);
      if (over) return;
      if (sol.length !== seed.length || armJumpDeg(seed, sol) > DRAG_JUMP_DEG) {
        deps.refuse("the tip cannot get there from here without a big swing: drag it back");
        return;
      }
      const next = sol.slice();
      next[GRIPPER] = seed[GRIPPER];
      if (armJumpDeg(deps.armQ(), next) > MAX_LEAD_DEG) {
        // a newer frame asked meanwhile is the drag now: this one is dropped
        if (!pending) waiting = target;
        return;
      }
      q = next;
    } catch (e) {
      if (!over) deps.refuse(String(e));
    } finally {
      busy = false;
      const p = pending;
      pending = null;
      if (p && !over) void solve(p);
    }
  }

  hold.start();
  return {
    to(target) {
      if (over) return;
      waiting = null; // a newer frame
      if (busy) {
        pending = target;
        return;
      }
      void solve(target);
    },
    end() {
      if (over) return;
      over = true;
      pending = null;
      hold.stop();
    },
    get q() {
      return q;
    },
    get holding() {
      return hold.holding;
    },
  };
}
