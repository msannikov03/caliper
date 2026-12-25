import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

let kept: unknown = null;
const saves: { series: { tries: unknown[] }[] }[] = [];
const files: Record<string, string> = {};
let fails: string | null = null;
vi.mock("@tauri-apps/api/core", () => ({
  invoke: async (cmd: string, args: Record<string, never> = {}) => {
    if (cmd === "trials_load") {
      if (fails) throw fails;
      return kept;
    }
    if (cmd === "trials_save") saves.push(structuredClone(args.doc));
    if (cmd === "trials_export") files[args.path] = args.text;
    return null;
  },
}));
const save = vi.fn();
vi.mock("@tauri-apps/plugin-dialog", () => ({ open: vi.fn(), save: (o: unknown) => save(o) }));

import type { StudioState } from "../store";
import { trialsPress, trialsSlice } from "./trialsSlice";

let S: StudioState;
const traj = { kind: "graph", dt: 0.02, q: [[0], [1]] };
/** The arm's next state: plan `id` at `t` of 2 s. */
function arm(id: number | null, t = 0, p: object = {}): void {
  const run = id === null ? null : { id, t, duration: 2, running: true, peak: 1, ...p };
  S.hw = { sessionId: 1, estopped: false, jog: { latched: null, run } } as never;
  S.trialsWatch();
}
const tries = () => S.trials!.find((s) => s.id === S.trialsShown)!.tries;

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(new Date("2026-12-24T21:00:00Z"));
  kept = null;
  fails = null;
  saves.length = 0;
  S = { hw: null, hwRunPlan: { id: 3, traj, drive: [true] }, graphName: "pick", hwJogSpeed: 30, hwRunLoad: vi.fn() } as never;
  Object.assign(S, trialsSlice((p) => Object.assign(S, p), () => S));
});
afterEach(() => vi.useRealTimers());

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
        with: { plan: "pick", print: expect.stringMatching(/^[0-9a-f]{8}$/), speedDeg: 30 },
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
    await S.trialsAgain();
    expect(S.hwRunLoad).toHaveBeenCalledWith(traj, [true]);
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
  const old = { version: 1, series: [{ id: "a", name: "old", tries: [] }] };
  it("is read once, and what is new goes after what was there", async () => {
    kept = old;
    await S.trialsRead();
    expect(S.trialsShown).toBe("a");
    S.trialsBegin("new");
    S.trialsStop();
    kept = null;
    await S.trialsRead();
    expect(S.trials!.map((s) => s.name)).toEqual(["old", "new"]);
    await vi.advanceTimersByTimeAsync(0);
    expect(saves[0].series).toHaveLength(2);
    S.trialsShow("a");
    S.trialsResume();
    arm(3, 0.1);
    expect(S.trials![0].tries).toHaveLength(1);
  });
  it("of a newer version is not written over", async () => {
    kept = { version: 2, series: [] };
    await S.trialsRead();
    expect(S.trialsError).toContain("not saved");
    S.trialsBegin("cube");
    await vi.advanceTimersByTimeAsync(0);
    expect(saves).toEqual([]);
  });
  it("that was damaged was set aside: said, and a new one begins", async () => {
    fails = "the trials kept are damaged; they are now in /x/trials.damaged-1.json";
    await S.trialsRead();
    expect(S.trialsError).toContain("damaged-1");
    S.trialsBegin("cube");
    await vi.advanceTimersByTimeAsync(0);
    expect(saves).toHaveLength(1);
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
