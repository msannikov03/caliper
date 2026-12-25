import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

let kept: TrialsFile = { is: "none" };
const saves: { series: { tries: unknown[] }[] }[] = [];
let full: string | null = null;
const files: Record<string, string> = {};
let fails: string | null = null;
vi.mock("@tauri-apps/api/core", () => ({
  invoke: async (cmd: string, args: Record<string, never> = {}) => {
    if (cmd === "trials_load") {
      if (fails) throw fails;
      return kept;
    }
    if (cmd === "trials_save") {
      if (full) throw full;
      saves.push(structuredClone(args.doc));
    }
    if (cmd === "trials_export") files[args.path] = args.text;
    return null;
  },
}));
const save = vi.fn();
vi.mock("@tauri-apps/plugin-dialog", () => ({ open: vi.fn(), save: (o: unknown) => save(o) }));

import type { StudioState } from "../store";
import { trialsPress, trialsSlice, type TrialsFile } from "./trialsSlice";

let S: StudioState;
const traj = { kind: "graph", dt: 0.02, q: [[0], [1]] };
let speedDeg = 30;
/** The arm's next state: plan `id` at `t` of 2 s. */
function arm(id: number | null, t = 0, p: object = {}): void {
  const run = id === null ? null : { id, t, duration: 2, running: true, peak: 1, ...p };
  S.hw = { sessionId: 1, estopped: false, jog: { latched: null, run, speedDeg } } as never;
  S.trialsWatch();
}
const tries = () => S.trials!.find((s) => s.id === S.trialsShown)!.tries;

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(new Date("2026-12-24T21:00:00Z"));
  kept = { is: "none" };
  fails = null;
  full = null;
  speedDeg = 30;
  saves.length = 0;
  for (const f of Object.keys(files)) delete files[f];
  S = { hw: null, traj, hwRunPlan: { id: 3, traj, drive: [true] }, graphName: "pick", hwJogSpeed: 99 } as never;
  Object.assign(S, trialsSlice((p) => Object.assign(S, p), () => S));
});
afterEach(() => vi.useRealTimers());

describe("counting a policy's holds", () => {
  const LOOK = { name: "act_pick/last", chunk: 100, takesTask: false, units: "degrees", cameras: [] };
  /** The arm's next state: hold `run` of the policy, `time` s in. */
  function hold(run: number, time: number, p: object = {}): void {
    const policy = { run, running: true, ended: null, report: { time }, ...p };
    S.hw = { sessionId: 1, estopped: false, jog: { latched: null, run: null, speedDeg }, policy } as never;
    S.trialsWatch();
  }
  beforeEach(async () => {
    Object.assign(S, { hwRunPlan: null, traj: null, pilotLook: LOOK, pilotReady: { print: "14297124ebd4" } });
    Object.assign(S, { pilotUnits: null, pilotSaid: {}, pilotFps: 30, pilotSteps: 50, pilotTask: "", pilotFloorMm: 10 });
    Object.assign(S, { pilotSpeed: 60, recPicks: [], recStatus: { cameras: [], dataset: null } });
    await S.trialsRead();
  });
  it("each is a try, with the policy it was and how it was run", () => {
    S.trialsBegin("cube");
    hold(1, 0);
    expect(tries()).toEqual([]);
    hold(1, 0.1);
    vi.advanceTimersByTime(12_300);
    S.pilotSpeed = 90;
    hold(1, 12.4);
    hold(1, 12.4, { running: false });
    expect(tries()).toMatchObject([
      {
        end: "Run was let go of",
        seconds: 12.3,
        verdict: null,
        with: {
          plan: "policy act_pick/last",
          print: "14297124ebd4",
          how: "30 actions/s, 50 steps, degrees, 10 mm",
          speeds: [60, 90],
        },
      },
    ]);
    expect(trialsPress(() => S, "worked")).toBe(true);
    hold(1, 12.4, { running: false });
    expect(tries()).toHaveLength(1);
    // the next one judged before its end
    hold(2, 1);
    trialsPress(() => S, "failed");
    hold(2, 1.5);
    expect(tries()).toHaveLength(2);
    expect(tries()[1]).toMatchObject({ verdict: "failed", end: "judged while it still ran" });
  });
  it("one under way when counting begins is none; another policy's first is one", () => {
    hold(1, 3);
    S.trialsBegin("cube");
    hold(1, 4);
    hold(1, 4, { running: false });
    expect(tries()).toEqual([]);
    hold(2, 1, { running: false });
    expect(tries()).toHaveLength(1);
    // taken off, and another loaded: its holds count from 1 again
    S.hw = { sessionId: 1, estopped: false, jog: { latched: null, run: null }, policy: null } as never;
    S.pilotReady = null;
    S.trialsWatch();
    S.pilotReady = { print: "another" } as never;
    hold(1, 1, { running: false });
    expect(tries()).toHaveLength(2);
    // that one's again, at the arm that was gone meanwhile: it has had its try
    S.hw = null;
    S.trialsWatch();
    S.hw = { sessionId: 2, estopped: false, jog: { latched: null, run: null }, policy: null } as never;
    S.trialsWatch();
    hold(1, 1, { running: false });
    expect(tries()).toHaveLength(2);
    hold(2, 1, { running: false });
    expect(tries()).toHaveLength(3);
  });
  it("of one that is taken off, nothing more is counted", () => {
    S.trialsBegin("cube");
    hold(1, 1, { running: false });
    S.pilotReady = null;
    hold(1, 1, { running: false });
    expect(tries()).toHaveLength(1);
  });
  it("a hold counts after a plan that was left before its end", () => {
    S.trialsBegin("cube");
    S.hwRunPlan = { id: 3, traj, drive: [true] } as never;
    S.traj = traj as never;
    arm(3, 0.5, { running: false });
    expect(tries()).toHaveLength(1);
    const run = { id: 3, t: 0.5, duration: 2, running: false, peak: 1 };
    const policy = { run: 1, running: true, ended: null, report: { time: 1 } };
    S.hw = { sessionId: 1, estopped: false, jog: { latched: null, run, speedDeg }, policy } as never;
    S.trialsWatch();
    S.trialsWatch();
    expect(tries().map((t) => t.with.plan)).toEqual([expect.any(String), "policy act_pick/last"]);
    expect(tries()[0].end).toContain("a policy ran");
  });
  it("a plan's run after it is counted as before", () => {
    S.trialsBegin("cube");
    hold(1, 1, { running: false });
    S.hwRunPlan = { id: 3, traj, drive: [true] } as never;
    S.traj = traj as never;
    arm(3, 0.5);
    arm(3, 2);
    expect(tries().map((t) => t.end)).toEqual(["Run was let go of", "done"]);
  });
});

describe("counting", () => {
  it("makes a try of each run, and asks whether it worked", async () => {
    await S.trialsRead();
    S.trialsBegin("  cube to bowl ");
    expect(S.trials![0].name).toBe("cube to bowl");
    arm(3, 0.1);
    expect(tries()).toEqual([
      {
        at: "2026-12-24T21:00:00.000Z",
        seconds: null,
        end: null,
        verdict: null,
        with: { plan: "pick", print: expect.stringMatching(/^[0-9a-f]{8}$/), speeds: [30] },
      },
    ]);
    vi.advanceTimersByTime(4200);
    arm(3, 1, { running: false });
    arm(3, 2);
    expect(tries()[0]).toMatchObject({ end: "done", seconds: 4.2, verdict: null });
    arm(3, 2); // Run still held
    expect(tries()).toHaveLength(1);
    expect(trialsPress(() => S, "worked")).toBe(true);
    expect(tries()[0].verdict).toBe("worked");
    // said: the key asks nothing more
    expect(trialsPress(() => S, "failed")).toBe(false);
    expect(tries()[0].verdict).toBe("worked");
    // the same plan loaded once more is the next one, judged before its end
    S.hwRunPlan = { ...S.hwRunPlan!, id: 4 };
    arm(4, 1.2);
    trialsPress(() => S, "failed");
    expect(tries()[1]).toMatchObject({ end: "ended by hand at 60 %", verdict: "failed" });
    arm(4, 1.4);
    expect(tries()).toHaveLength(2);
    await vi.advanceTimersByTimeAsync(0);
    expect(saves[saves.length - 1].series[0].tries).toEqual(tries());
  });

  it("does not count what was under way before it, nor anything once it is stopped", async () => {
    await S.trialsRead();
    arm(3, 0.5);
    S.trialsBegin("cube");
    arm(3, 0.7);
    arm(3, 2);
    expect(tries()).toEqual([]);
    arm(4, 0.1);
    S.trialsStop();
    expect(tries()[0].end).toBe("counting was stopped");
    arm(4, 0.3);
    arm(5, 0.3);
    expect(tries()).toHaveLength(1);
    expect(trialsPress(() => S, "worked")).toBe(false);
    // what was not said then can still be said
    S.trialsJudge(0, "void");
    expect(tries()[0].verdict).toBe("void");
  });

  it("counts a run that was over before it was seen, and says how it ended", async () => {
    await S.trialsRead();
    S.trialsBegin("cube");
    arm(3, 2);
    expect(tries()).toMatchObject([{ end: "done", verdict: null }]);
    S.hwRunPlan = { ...S.hwRunPlan!, id: 4 };
    arm(4, 0.4, { running: false });
    expect(tries()[1]).toMatchObject({ end: null });
  });

  it("notes a speed that was changed on the way", async () => {
    await S.trialsRead();
    S.trialsBegin("cube");
    arm(3, 0.5);
    speedDeg = 60;
    arm(3, 0.5, { running: false });
    expect(tries()[0].with.speeds).toEqual([30]);
    arm(3, 0.6);
    arm(3, 0.7);
    expect(tries()[0].with.speeds).toEqual([30, 60]);
    // held so shortly that no state said it ran
    speedDeg = 20;
    arm(3, 0.7, { running: false });
    expect(tries()[0].with.speeds).toHaveLength(2);
    arm(3, 0.8, { running: false });
    expect(tries()[0].with.speeds).toEqual([30, 60, 20]);
  });

  it("another run in its place: the one before has its own speeds, and both count", async () => {
    await S.trialsRead();
    S.trialsBegin("cube");
    arm(3, 0.5);
    speedDeg = 60;
    S.hwRunPlan = { ...S.hwRunPlan!, id: 4 };
    arm(4, 2, { running: false });
    expect(tries().map((t) => t.with.speeds)).toEqual([[30], [60]]);
    expect(tries().map((t) => t.end)).toEqual(["its plan was dropped before it was done", "done"]);
  });

  it("ends a try whose plan was put away, and counts no way to a start", async () => {
    await S.trialsRead();
    S.trialsBegin("cube");
    arm(3, 0.5);
    S.traj = null;
    arm(3, 0.5, { running: false });
    expect(tries()[0].end).toContain("left before it was done");
    // the next one could not be made: the one before is not gone on with either
    S.traj = traj as never;
    S.hwRunPlan = { ...S.hwRunPlan!, id: 6 };
    arm(6, 0.5, { running: false });
    expect(tries()[1].end).toBeNull();
    S.hwRunPlan = { ...S.hwRunPlan!, status: "refused" };
    arm(6, 0.5, { running: false });
    expect(tries()[1].end).toContain("left before it was done");
    S.traj = { ...traj, then: traj } as never;
    S.hwRunPlan = { ...S.hwRunPlan!, id: 7, traj: S.traj!, status: "ready" };
    arm(7, 0.5);
    arm(7, 2);
    expect(tries()).toHaveLength(2);
  });

  it("keeps the arm's reason when a try is cut short", async () => {
    await S.trialsRead();
    S.trialsBegin("cube");
    arm(3, 0.5);
    S.hw = null;
    S.trialsWatch();
    expect(tries()[0].end).toBe("the arm was disconnected");
  });
});

describe("the file", () => {
  const old: TrialsFile = { is: "kept", doc: { version: 1, series: [{ id: "a", name: "old", tries: [] }] } };
  const tick = () => vi.advanceTimersByTimeAsync(0);
  it("is read once, and what is new goes after what was there", async () => {
    kept = old;
    // (asked for twice while it is on its way)
    const first = S.trialsRead();
    fails = "busy";
    await Promise.all([first, S.trialsRead()]);
    expect(S.trialsError).toBeNull();
    expect(S.trialsShown).toBe("a");
    S.trialsBegin("new");
    S.trialsStop();
    await S.trialsRead();
    expect(S.trials!.map((s) => s.name)).toEqual(["old", "new"]);
    await tick();
    expect(saves[0].series).toHaveLength(2);
    S.trialsShow("a");
    S.trialsResume();
    arm(3, 0.1);
    expect(S.trials![0].tries).toHaveLength(1);
  });
  it("of a newer version, or that cannot be read now, is left alone: nothing is counted", async () => {
    kept = { is: "kept", doc: { version: 2, series: [] } };
    await S.trialsRead();
    expect(S.trialsError).toContain("a newer one's?");
    S.trialsBegin("cube");
    expect([S.trials, S.trialsOn]).toEqual([null, false]);
    fails = "the trials could not be read: permission denied";
    await S.trialsRead();
    expect(S.trialsError).toContain("permission denied");
    S.trialsBegin("cube");
    await tick();
    expect([S.trials, saves.length]).toEqual([null, 0]);
    // asked again, it can be
    fails = null;
    kept = old;
    await S.trialsRead();
    expect([S.trials!.length, S.trialsError]).toEqual([1, null]);
  });
  it("that was damaged was set aside: said, and a new one begins", async () => {
    kept = { is: "aside", why: "the trials kept are damaged; they are now in /x/trials.damaged-1.json" };
    await S.trialsRead();
    expect(S.trialsError).toContain("damaged-1");
    S.trialsBegin("cube");
    await tick();
    expect(saves).toHaveLength(1);
  });
  it("that could not be written is said until it is", async () => {
    await S.trialsRead();
    full = "no space left";
    S.trialsBegin("cube");
    await tick();
    expect(S.trialsUnsaved).toBe("no space left");
    save.mockResolvedValueOnce("/x/c.csv");
    await S.trialsExport();
    expect(S.trialsUnsaved).toBe("no space left");
    full = null;
    await S.trialsSave();
    expect([S.trialsUnsaved, saves.length]).toEqual([null, 1]);
  });
  it("is not begun before it was read", () => {
    S.trialsBegin("cube");
    expect([S.trials, S.trialsOn]).toEqual([null, false]);
  });
  it("saves a series where it is told", async () => {
    await S.trialsRead();
    S.trialsBegin('cube / "bowl"');
    save.mockResolvedValueOnce(null);
    await S.trialsExport();
    expect(files).toEqual({});
    save.mockResolvedValueOnce("/x/c.csv");
    await S.trialsExport();
    expect(save).toHaveBeenLastCalledWith(expect.objectContaining({ defaultPath: "cube  bowl.csv" }));
    expect(files["/x/c.csv"]).toMatch(/^try,/);
  });
});
