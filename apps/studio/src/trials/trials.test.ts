import { describe, expect, it } from "vitest";
import type { HwInfo } from "../hw/hw";
import type { HwPolicy } from "../pilot/pilot";
import {
  chance,
  compareLine,
  count,
  csv,
  fingerprint,
  fromFile,
  mixed,
  policyStep,
  range,
  rateLines,
  step,
  toFile,
  unjudged,
  type Series,
  type Try,
  type Verdict,
} from "./trials";

const made = (p: Partial<Try> = {}): Try => ({
  at: "2026-12-24T21:00:00.000Z",
  seconds: 4.2,
  end: "done",
  verdict: "worked",
  with: { plan: "pick", print: "aa", speeds: [30] },
  ...p,
});
const series = (...verdicts: Verdict[]): Series => ({
  id: "s",
  name: "cube",
  tries: verdicts.map((verdict) => made({ verdict })),
});
const of = (worked: number, judged: number) =>
  series(...Array(worked).fill("worked"), ...Array(judged - worked).fill("failed"));

describe("what a try is", () => {
  const hw = (run: object | null, p: object = {}) =>
    ({ estopped: false, jog: { latched: null, run, ...p }, ...p }) as unknown as HwInfo;
  const run = (p: object = {}) => ({ id: 3, t: 0, duration: 2, running: true, peak: 1, ...p });
  const on = { policy: false, run: 3, began: 0 };
  it("begins with the first motion of a plan, once for each time it is loaded", () => {
    expect(step(null, -1, null, 3)).toBeNull();
    expect(step(null, -1, hw(null), 3)).toBeNull();
    expect(step(null, -1, hw(run({ running: false })), 3)).toBeNull();
    expect(step(null, -1, hw(run()), 3)).toEqual({ is: "begins", run: 3 });
    // held and let go of between two states
    expect(step(null, -1, hw(run({ running: false, t: 0.1 })), 3)).toEqual({ is: "begins", run: 3 });
    // done, and Run still held; or taken up again after a latch
    expect(step(null, 3, hw(run({ t: 2 })), 3)).toBeNull();
    expect(step(null, 3, hw(run({ t: 1 })), 3)).toBeNull();
    expect(step(null, 3, hw(run({ id: 4 })), 4)).toEqual({ is: "begins", run: 4 });
  });
  it("goes on while its button is let go of, and ends with the plan or with what stopped it", () => {
    expect(step(on, -1, hw(run({ t: 1, running: false })), 3)).toBeNull();
    expect(step(on, -1, hw(run({ t: 2 })), 3)).toEqual({ is: "ends", end: "done" });
    // its plan is not on screen any more: it cannot be gone on with
    expect(step(on, -1, hw(run({ t: 1, running: false })), null)).toMatchObject({ end: expect.stringContaining("left") });
    expect(step(on, -1, hw(run({ t: 1 })), null)).toBeNull();
    expect(step(on, -1, hw(run({ t: 2 })), null)).toMatchObject({ end: "done" });
    const why = (h: HwInfo | null) => (step(on, -1, h, 3) as { end: string }).end;
    expect(why(null)).toContain("disconnected");
    expect(why(hw(run(), { estopped: true }))).toContain("Stop");
    expect(why(hw(run(), { latched: "joint 2 is 11.0° from where it was sent" }))).toContain("joint 2");
    expect(why(hw(null))).toContain("dropped");
    expect(why(hw(run({ id: 4 })))).toContain("dropped");
    // left where it is for a policy's run
    expect(why(hw(run({ t: 1, running: false }), { policy: { running: true } }))).toContain("a policy ran");
  });
  it("knows the same path at the same timing", () => {
    const a = { dt: 0.02, q: [[0, 1], [0.5, 1]] };
    const all = [true, true];
    expect(fingerprint(a, all)).toBe(fingerprint({ dt: 0.02, q: [[0, 1], [0.5 + 1e-6, 1]] }, all));
    for (const b of [{ ...a, dt: 0.04 }, { ...a, q: [[0, 1], [0.501, 1]] }, { ...a, q: [[0, 1]] }, { ...a, q: [[0, 1], [-0.5, 1]] }])
      expect(fingerprint(b, all)).not.toBe(fingerprint(a, all));
    // a gripper left alone reads what it reads
    const other = { dt: 0.02, q: [[0, 1.1], [0.5, 1.1]] };
    expect(fingerprint(other, all)).not.toBe(fingerprint(a, all));
    expect(fingerprint(other, [true, false])).toBe(fingerprint(a, [true, false]));
  });
});

describe("what tries can say", () => {
  it("counts only what was judged", () => {
    const s = series("worked", "failed", "void", null, "worked");
    expect(count(s)).toEqual({ worked: 2, judged: 3, open: 1, left: 1 });
    expect(unjudged(s)).toBeNull();
    expect(unjudged(series("worked", null))).toBe(1);
    expect(unjudged(series())).toBeNull();
  });
  // against scipy: binomtest(k, n).proportion_ci(method="wilson")
  it("gives the range the true rate is in", () => {
    const [lo, hi] = range(14, 20);
    expect(lo).toBeCloseTo(0.48103, 4);
    expect(hi).toBeCloseTo(0.85452, 4);
    expect(range(0, 10)[0]).toBe(0);
    expect(range(0, 10)[1]).toBeCloseTo(0.27753, 4);
    expect(range(20, 20)).toEqual([expect.closeTo(0.83887, 4), 1]);
    expect(range(0, 0)).toEqual([0, 1]);
  });
  // against the sum over every outcome, at a thousand rates
  it("says how often, at most, equal ones end up this far apart", () => {
    const p = (a: number, n: number, b: number, m: number) => chance({ worked: a, judged: n }, { worked: b, judged: m });
    expect([p(0, 0, 1, 1), p(1, 1, 0, 0), p(0, 0, 0, 0)]).toEqual([1, 1, 1]);
    expect(p(14, 20, 18, 20)).toBeCloseTo(0.26819, 4);
    expect(p(18, 20, 14, 20)).toBeCloseTo(0.26819, 4);
    expect(p(5, 20, 15, 20)).toBeCloseTo(0.00222, 4);
    expect(p(3, 3, 0, 3)).toBeCloseTo(0.03125, 5);
    expect(p(1, 1, 0, 1)).toBeCloseTo(0.5, 6);
    expect(p(2, 6, 0, 19)).toBeCloseTo(0.16293, 4);
    expect(p(11, 20, 18, 20)).toBeCloseTo(0.03848, 4);
    expect(p(10, 10, 6, 10)).toBeCloseTo(0.11532, 4);
    // the top of this one is between two of the rates tried first
    expect(p(1, 1, 24, 342)).toBeGreaterThan(0.05);
    expect(p(1, 1, 24, 342)).toBeCloseTo(0.0500009, 6);
    expect(p(9, 10, 9, 10)).toBe(1);
    expect(p(3, 6, 5, 10)).toBe(1);
    expect(p(150, 300, 200, 300)).toBeLessThan(0.001);
    expect(p(0, 600, 600, 600)).toBeLessThan(1e-9);
    // (seconds, for hundreds of tries on a busy machine)
  }, 60_000);
  it("puts it in words", () => {
    expect(rateLines(count(series())).rate).toBe("no try judged yet");
    expect(rateLines(count(of(14, 20)))).toEqual({
      rate: "14 of 20 worked: 70 %",
      trust: "as far as 20 tries can tell, it works 48 % to 86 % of the time",
    });
    expect(rateLines(count(of(1, 1))).trust).toContain("one try");
    // a range that is rounded still holds the rate's own
    expect(rateLines(count(of(1000, 1000))).trust).toContain("99 % to 100 %");
    expect(rateLines(count(of(0, 1000))).trust).toContain("0 % to 1 %");
    expect(compareLine(of(14, 20), of(18, 20))).toBe(
      "70 % here, 90 % there: not settled. Two equally good ones can end up this far apart up to 27 % of the time",
    );
    expect(compareLine(of(1, 1), of(0, 1))).toContain("up to 50 % of the time");
    expect(compareLine(of(5, 20), of(15, 20))).toBe(
      "25 % here, 75 % there: hardly chance. Two equally good ones end up this far apart less than 1 % of the time",
    );
    expect(compareLine(of(11, 20), of(18, 20))).toContain("hardly chance");
    expect(compareLine(of(12, 20), of(18, 20))).toContain("not settled");
    expect(compareLine(of(9, 10), of(18, 20))).toContain("no difference seen");
    expect(compareLine(of(5, 20), series())).toBe("nothing to compare yet");
  });
  it("says when the tries were not alike", () => {
    const s = of(2, 3);
    expect(mixed(s)).toBeNull();
    s.tries[1] = made({ with: { plan: "pick", print: "bb", speeds: [30, 60] } });
    expect(mixed(s)).toBe("not all alike: 2 different paths and speeds of 30, 60°/s");
    // one left out is no part of the rate
    s.tries[1].verdict = "void";
    expect(mixed(s)).toBeNull();
  });
});

describe("a try of a policy", () => {
  const p = (over: Partial<HwPolicy> = {}): HwPolicy => ({
    run: 2,
    running: true,
    thinking: false,
    approaching: false,
    blocked: null,
    ended: null,
    report: { time: 1, waited: 0, blocked: 0, slowed: 0, answers: 1, slowest: 0.1, heldBack: [], outside: [], still: false },
    ...over,
  });
  const at = (policy: HwPolicy | null, over: object = {}) =>
    ({ estopped: false, jog: { latched: null, run: null }, leader: null, policy, ...over }) as unknown as HwInfo;
  const on = { policy: true, run: 2, began: 0 };
  it("begins when a hold of Run moves the arm, once", () => {
    expect(policyStep(null, 0, at(null))).toBeNull();
    // still thinking: let go of now, nothing was tried
    expect(policyStep(null, 0, at(p({ thinking: true, report: null })))).toBeNull();
    expect(policyStep(null, 0, at(p()))).toEqual({ is: "begins", run: 2 });
    expect(policyStep(null, 0, at(p({ running: false })))).toEqual({ is: "begins", run: 2 });
    expect(policyStep(null, 2, at(p()))).toBeNull();
  });
  it("ends when Run is let go of, or with what ended it", () => {
    const end = (h: HwInfo | null) => (policyStep(on, 0, h) as { end: string } | null)?.end;
    expect(end(at(p()))).toBeUndefined();
    expect(end(at(p({ blocked: "the policy takes gripper_link below the surface" })))).toBeUndefined();
    const over = { running: false };
    expect(end(at(p(over)))).toBe("Run was let go of");
    expect(end(at(p({ ...over, ended: "policy: its front camera: no picture" })))).toContain("front camera");
    expect(end(at(p(over), { leader: { follow: { matched: false } } }))).toBe("taken over at the leader");
    // the next hold has begun already: why that one ended is not this one's
    expect(end(at(p({ run: 3, ended: "x" })))).toBe("Run was let go of");
    expect(end(at(null))).toContain("taken off");
    expect(end(null)).toContain("disconnected");
    expect(end(at(p(), { estopped: true }))).toContain("Stop");
  });
  it("of another policy, or run in another way, is not of one kind", () => {
    const s = series("worked", "worked");
    const plan = s.tries.map((t) => t.with);
    s.tries[0].with = { ...plan[0], how: "30 actions/s" };
    s.tries[1].with = { ...plan[1], how: "20 actions/s" };
    expect(mixed(s)).toContain("2 different ways");
    s.tries[1].with = { ...plan[1], how: "30 actions/s", print: "bb" };
    expect(mixed(s)).toContain("2 different policies");
  });
});

describe("the file", () => {
  it("comes back as it was; a try that still ran ended with the app", () => {
    const s = { ...of(1, 2), tries: [...of(1, 2).tries, made({ end: null, seconds: null, verdict: null })] };
    const back = fromFile(JSON.parse(JSON.stringify(toFile([s]))))!;
    expect(back[0].tries.slice(0, 2)).toEqual(s.tries.slice(0, 2));
    expect(back[0].tries[2]).toEqual({ ...s.tries[2], end: "the app was closed" });
  });
  it("is not guessed at", () => {
    const bad = toFile([{ ...of(1, 1), tries: [{ ...made(), verdict: "maybe" as Verdict }] }]);
    for (const doc of [null, 3, [], {}, { version: 2, series: [] }, { version: 1 }, { version: 1, series: [{}] }, bad])
      expect(fromFile(doc)).toBeNull();
    expect(fromFile({ version: 1, series: [] })).toEqual([]);
  });
  it("is a table for a spreadsheet, and no formula", () => {
    const s = series("worked", null);
    s.tries[0].with.plan = 'a "b", c';
    s.tries[1].with = { ...s.tries[1].with, plan: "=1+1", how: "30 actions/s, pick" };
    expect(csv(s).split("\n")).toEqual([
      "try,began,seconds,verdict,end,plan,plan_print,speeds_deg_per_s,how",
      '1,2026-12-24T21:00:00.000Z,4.2,worked,done,"a ""b"", c",aa,30,',
      "2,2026-12-24T21:00:00.000Z,4.2,,done,'=1+1,aa,30,\"30 actions/s, pick\"",
      "",
    ]);
  });
});
