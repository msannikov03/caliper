import { describe, expect, it } from "vitest";
import type { HwInfo } from "../hw/hw";
import {
  chance,
  compareLine,
  count,
  csv,
  fingerprint,
  fromFile,
  mixed,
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
  with: { plan: "pick", print: "aa", speedDeg: 30 },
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
  const on = { run: 3, began: 0 };
  it("begins with the first motion of a plan, once for each time it is loaded", () => {
    expect(step(null, -1, null)).toBeNull();
    expect(step(null, -1, hw(null))).toBeNull();
    expect(step(null, -1, hw(run({ running: false })))).toBeNull();
    expect(step(null, -1, hw(run()))).toEqual({ is: "begins", run: 3 });
    // done, and Run still held; or taken up again after a latch
    expect(step(null, 3, hw(run({ t: 2 })))).toBeNull();
    expect(step(null, 3, hw(run({ t: 1 })))).toBeNull();
    expect(step(null, 3, hw(run({ id: 4 })))).toEqual({ is: "begins", run: 4 });
  });
  it("goes on while its button is let go of, and ends with the plan or with what stopped it", () => {
    expect(step(on, -1, hw(run({ t: 1, running: false })))).toBeNull();
    expect(step(on, -1, hw(run({ t: 2 })))).toEqual({ is: "ends", end: "done" });
    const why = (h: HwInfo | null) => (step(on, -1, h) as { end: string }).end;
    expect(why(null)).toContain("disconnected");
    expect(why(hw(run(), { estopped: true }))).toContain("Stop");
    expect(why(hw(run(), { latched: "joint 2 is 11.0° from where it was sent" }))).toContain("joint 2");
    expect(why(hw(null))).toContain("dropped");
    expect(why(hw(run({ id: 4 })))).toContain("dropped");
  });
  it("knows the same path at the same timing", () => {
    const a = { dt: 0.02, q: [[0, 1], [0.5, 1]] };
    expect(fingerprint(a)).toBe(fingerprint({ dt: 0.02, q: [[0, 1], [0.5 + 1e-6, 1]] }));
    for (const b of [{ ...a, dt: 0.04 }, { ...a, q: [[0, 1], [0.501, 1]] }, { ...a, q: [[0, 1]] }, { ...a, q: [[0, 1], [-0.5, 1]] }])
      expect(fingerprint(b)).not.toBe(fingerprint(a));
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
  // against scipy: binomtest(k, n).proportion_ci(method="wilson"), fisher_exact
  it("gives the range the true rate is in", () => {
    const [lo, hi] = range(14, 20);
    expect(lo).toBeCloseTo(0.48103, 4);
    expect(hi).toBeCloseTo(0.85452, 4);
    expect(range(0, 10)[0]).toBe(0);
    expect(range(0, 10)[1]).toBeCloseTo(0.27753, 4);
    expect(range(20, 20)).toEqual([expect.closeTo(0.83887, 4), 1]);
    expect(range(0, 0)).toEqual([0, 1]);
  });
  it("says how often chance alone makes such a difference", () => {
    const p = (a: number, n: number, b: number, m: number) => chance({ worked: a, judged: n }, { worked: b, judged: m });
    expect(p(14, 20, 18, 20)).toBeCloseTo(0.23512, 4);
    expect(p(5, 20, 15, 20)).toBeCloseTo(0.0038475, 6);
    expect(p(3, 3, 0, 3)).toBeCloseTo(0.1, 6);
    expect(p(9, 10, 9, 10)).toBe(1);
    expect(p(18, 20, 14, 20)).toBeCloseTo(0.23512, 4);
    expect(p(150, 300, 200, 300)).toBeLessThan(0.001);
  });
  it("puts it in words", () => {
    expect(rateLines(count(series())).rate).toBe("no try judged yet");
    expect(rateLines(count(of(14, 20)))).toEqual({
      rate: "14 of 20 worked: 70 %",
      trust: "as far as 20 tries can tell, it works 48 % to 85 % of the time",
    });
    expect(rateLines(count(of(1, 1))).trust).toContain("one try");
    expect(compareLine(of(14, 20), of(18, 20))).toBe(
      "70 % here, 90 % there: not settled. Two equally good ones differ this much 24 % of the time",
    );
    expect(compareLine(of(5, 20), of(15, 20))).toContain("a real difference, most likely");
    expect(compareLine(of(5, 20), of(15, 20))).toContain("less than 1 % of the time");
    expect(compareLine(of(9, 10), of(9, 10))).toContain("nearly always");
    expect(compareLine(of(5, 20), series())).toBe("nothing to compare yet");
  });
  it("says when the tries were not alike", () => {
    const s = of(2, 3);
    expect(mixed(s)).toBeNull();
    s.tries[1] = made({ with: { plan: "pick", print: "bb", speedDeg: 60 } });
    expect(mixed(s)).toBe("not all alike: 2 different paths and speeds of 30, 60°/s");
    // one left out is no part of the rate
    s.tries[1].verdict = "void";
    expect(mixed(s)).toBeNull();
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
    s.tries[1].with.plan = "=1+1";
    expect(csv(s).split("\n")).toEqual([
      "try,began,seconds,verdict,end,plan,plan_print,speed_deg_per_s",
      '1,2026-12-24T21:00:00.000Z,4.2,worked,done,"a ""b"", c",aa,30',
      "2,2026-12-24T21:00:00.000Z,4.2,,done,'=1+1,aa,30",
      "",
    ]);
  });
});
