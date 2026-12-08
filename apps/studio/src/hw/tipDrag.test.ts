import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { armJumpDeg, DRAG_JUMP_DEG, GRIPPER, MAX_LEAD_DEG, tipDrag, type TipDragDeps } from "./tipDrag";

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

/** let the presses' and solves' answers land */
const settle = () => vi.advanceTimersByTimeAsync(0);

const START = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
const deg = (d: number) => (d * Math.PI) / 180;

/** Deps whose IK answers come from `answers` in order (or are held until let
 *  go); the arm is at `arm.q` (START unless a test moves it). */
function deps(answers: (number[] | Error)[] = []) {
  const solved: { target: number[]; seed: number[] }[] = [];
  const arm = { q: START };
  const d = {
    armQ: () => arm.q,
    solve: vi.fn(async (target: number[], seed: number[]) => {
      solved.push({ target, seed });
      const a = answers.shift();
      if (a instanceof Error) throw a;
      return a ?? seed;
    }),
    press: vi.fn(async (_h: number, _q: number[]) => true),
    release: vi.fn(),
    refuse: vi.fn(),
  } satisfies TipDragDeps;
  return { d, solved, arm };
}

const lastPress = (d: { press: { mock: { calls: unknown[][] } } }) =>
  d.press.mock.calls[d.press.mock.calls.length - 1] as [number, number[]];

describe("armJumpDeg", () => {
  it("is the largest arm-joint change in degrees, the gripper aside; NaN is the worst", () => {
    const b = START.slice();
    b[2] += deg(7);
    b[GRIPPER] += deg(90);
    expect(armJumpDeg(START, b)).toBeCloseTo(7, 9);
    b[1] = NaN;
    expect(armJumpDeg(START, b)).toBe(Infinity);
  });
});

describe("tipDrag", () => {
  it("holds the arm where it is at once, then follows each solved frame, the gripper kept", async () => {
    const sol = START.slice();
    sol[0] += deg(5);
    sol[GRIPPER] = 1.5; // IK's gripper is never used
    const { d, solved } = deps([sol]);
    const drag = tipDrag(d, START, 100);
    expect(d.press).toHaveBeenCalledTimes(1);
    expect(lastPress(d)[1]).toEqual(START);
    drag.to([1]);
    await settle();
    expect(solved[0].seed).toEqual(START);
    const want = sol.slice();
    want[GRIPPER] = START[GRIPPER];
    expect(drag.q).toEqual(want);
    await vi.advanceTimersByTimeAsync(100);
    expect(lastPress(d)[1]).toEqual(want);
    // one hold for the whole drag
    const ids = new Set(d.press.mock.calls.map((c) => c[0]));
    expect(ids.size).toBe(1);
    drag.end();
    drag.end();
    expect(d.release).toHaveBeenCalledTimes(1);
    expect(drag.holding).toBe(false);
  });

  it("seeds each solve off the last solution, so frames compose", async () => {
    const a = START.slice();
    a[1] += deg(3);
    const b = a.slice();
    b[1] += deg(3);
    const { d, solved } = deps([a, b]);
    const drag = tipDrag(d, START, 100);
    drag.to([1]);
    await settle();
    drag.to([2]);
    await settle();
    expect(solved[1].seed).toEqual(a);
    expect(drag.q[1]).toBeCloseTo(START[1] + deg(6), 12);
    drag.end();
  });

  it("refuses a frame that swings an arm joint too far, and keeps the last target", async () => {
    const flip = START.slice();
    flip[3] += deg(DRAG_JUMP_DEG + 1);
    const ok = START.slice();
    ok[3] += deg(DRAG_JUMP_DEG - 1);
    const { d } = deps([flip, ok]);
    const drag = tipDrag(d, START, 100);
    drag.to([1]);
    await settle();
    expect(d.refuse).toHaveBeenCalledWith(expect.stringMatching(/big swing/));
    expect(drag.q).toEqual(START);
    await vi.advanceTimersByTimeAsync(100);
    expect(lastPress(d)[1]).toEqual(START);
    drag.to([2]);
    await settle();
    expect(drag.q).toEqual(ok);
    drag.end();
  });

  it("one solve at a time; the last frame asked meanwhile is solved, the ones between dropped", async () => {
    let answer!: (q: number[]) => void;
    const { d, solved } = deps();
    d.solve.mockImplementationOnce(
      (target: number[], seed: number[]) =>
        new Promise((r) => {
          solved.push({ target, seed });
          answer = r;
        }),
    );
    const drag = tipDrag(d, START, 100);
    drag.to([1]);
    drag.to([2]);
    drag.to([3]);
    expect(d.solve).toHaveBeenCalledTimes(1);
    answer(START);
    await settle();
    expect(solved.map((s) => s.target)).toEqual([[1], [3]]);
    drag.end();
  });

  it("a solve that lands after the drag ended changes nothing; frames after it are ignored", async () => {
    let answer!: (q: number[]) => void;
    const { d } = deps();
    d.solve.mockImplementationOnce(() => new Promise((r) => (answer = r)));
    const drag = tipDrag(d, START, 100);
    drag.to([1]);
    drag.to([2]);
    drag.end();
    const far = START.map((x) => x + 0.1);
    answer(far);
    await settle();
    expect(drag.q).toEqual(START);
    expect(d.solve).toHaveBeenCalledTimes(1);
    drag.to([3]);
    await settle();
    expect(d.solve).toHaveBeenCalledTimes(1);
    expect(d.refuse).not.toHaveBeenCalled();
  });

  it("an IK error is said and the arm keeps its target; a wrong-length answer is refused", async () => {
    const { d } = deps([new Error("no robot loaded"), [0, 0]]);
    const drag = tipDrag(d, START, 100);
    drag.to([1]);
    await settle();
    expect(d.refuse).toHaveBeenCalledWith(expect.stringContaining("no robot loaded"));
    drag.to([2]);
    await settle();
    expect(d.refuse).toHaveBeenCalledTimes(2);
    expect(drag.q).toEqual(START);
    drag.end();
  });

  it("a heartbeat the session answers false ends the hold there", async () => {
    const { d } = deps();
    d.press.mockImplementation(async () => false);
    const drag = tipDrag(d, START, 100);
    await settle();
    expect(drag.holding).toBe(false);
    expect(d.release).toHaveBeenCalledTimes(1);
  });

  it("a frame leading the arm past the leash waits, is solved again each heartbeat, and goes once the arm caught up", async () => {
    const s1 = START.slice();
    s1[1] += deg(15);
    const s2 = s1.slice();
    s2[1] += deg(MAX_LEAD_DEG - 15 + 3); // 3° past the leash from START
    const { d, solved, arm } = deps();
    d.solve.mockImplementation(async (target: number[], seed: number[]) => {
      solved.push({ target, seed });
      return target[0] === 1 ? s1 : s2;
    });
    const drag = tipDrag(d, START, 100);
    drag.to([1]);
    await settle();
    expect(drag.q).toEqual(s1);
    drag.to([2]);
    await settle();
    expect(drag.q, "held back").toEqual(s1);
    expect(d.refuse).not.toHaveBeenCalled();
    await vi.advanceTimersByTimeAsync(100);
    expect(solved.length, "solved again at the heartbeat").toBe(3);
    expect(drag.q).toEqual(s1);
    arm.q = s1; // the arm caught up
    await vi.advanceTimersByTimeAsync(100);
    expect(drag.q).toEqual(s2);
    const n = solved.length;
    await vi.advanceTimersByTimeAsync(300);
    expect(solved.length, "nothing waits now").toBe(n);
    drag.end();
  });

  it("a newer frame drops the one waiting on the leash", async () => {
    const far = START.slice();
    far[2] += deg(19);
    const { d, solved, arm } = deps();
    arm.q = START.map((x, i) => (i === 2 ? x - deg(15) : x)); // the arm lags 15° behind
    d.solve.mockImplementation(async (target: number[], seed: number[]) => {
      solved.push({ target, seed });
      return target[0] === 1 ? far : seed;
    });
    const drag = tipDrag(d, START, 100);
    drag.to([1]);
    await settle();
    expect(drag.q).toEqual(START); // 34° ahead of the arm: waits
    drag.to([2]);
    await settle();
    await vi.advanceTimersByTimeAsync(300);
    expect(solved.map((x) => x.target[0])).toEqual([1, 2]);
    drag.end();
  });

  // A, solving, is overtaken by a newer frame B; A then lands past the leash.
  // B is the drag now: A must not wait on the leash and be solved again at a
  // heartbeat after B (the arm would head back to where the handle was).
  it("a frame overtaken while it solved never waits on the leash", async () => {
    const far = START.slice();
    far[2] += deg(19);
    let answerA!: (q: number[]) => void;
    const { d, solved, arm } = deps();
    arm.q = START.map((x, i) => (i === 2 ? x - deg(15) : x)); // the arm lags 15° behind
    d.solve.mockImplementation(async (target: number[], seed: number[]) => {
      solved.push({ target, seed });
      if (target[0] === 1) return new Promise<number[]>((r) => (answerA = r));
      return seed;
    });
    const drag = tipDrag(d, START, 100);
    drag.to([1]);
    drag.to([2]);
    answerA(far); // 34° ahead of the arm: past the leash
    await settle();
    expect(solved.map((x) => x.target[0])).toEqual([1, 2]);
    arm.q = START; // the arm caught up: a waiting frame would now go
    await vi.advanceTimersByTimeAsync(300);
    expect(solved.map((x) => x.target[0])).toEqual([1, 2]);
    expect(drag.q).toEqual(START);
    drag.end();
  });

  it("a hold that dies on its own (a heartbeat answered false) ends the drag: no more solves, no message over the real one", async () => {
    const { d } = deps([START, START]);
    let on = true;
    d.press.mockImplementation(async () => on);
    const drag = tipDrag(d, START, 100);
    drag.to([1]);
    await settle();
    on = false;
    await vi.advanceTimersByTimeAsync(100);
    expect(drag.holding).toBe(false);
    expect(d.release).toHaveBeenCalledTimes(1);
    const n = d.solve.mock.calls.length;
    drag.to([2]);
    await settle();
    expect(d.solve).toHaveBeenCalledTimes(n);
    expect(d.refuse).not.toHaveBeenCalled();
    drag.end();
    expect(d.release).toHaveBeenCalledTimes(1);
  });
});
