import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));
vi.mock("@tauri-apps/api/event", () => ({ listen: vi.fn(async () => () => {}) }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ save: vi.fn(), open: vi.fn() }));
vi.mock("@xyflow/react", () => ({
  applyNodeChanges: (_c: unknown, n: unknown[]) => n,
  applyEdgeChanges: (_c: unknown, e: unknown[]) => e,
  addEdge: (e: unknown, es: unknown[]) => [...es, e],
}));

import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { useStore, type TrajectoryDto } from "../store";
import { _resetHw } from "../hw/hwSlice";
import { hwInfoFromConnect, type HwInfo } from "../hw/hw";
import type { HwPolicy, PilotLook } from "./pilot";
import { pilotBlocked, pilotSlice, pilotTerms } from "./pilotSlice";

const mockInvoke = vi.mocked(invoke);
const sent = (cmd: string) => mockInvoke.mock.calls.filter(([c]) => c === cmd).map(([, a]) => a);
const S = () => useStore.getState();

const format = { width: 640, height: 480, fps: 30 };
const LOOK: PilotLook = {
  dir: "/p/act",
  name: "act",
  kind: "act",
  chunk: 100,
  steps: 50,
  takesTask: false,
  trainedOn: null,
  trainSteps: null,
  cameras: [{ key: "observation.images.front", robot: "front", width: 640, height: 480 }],
  units: "degrees",
  unitsSure: true,
  fps: null,
  dataset: null,
};
const POLICY: HwPolicy = { run: 1, running: true, thinking: false, approaching: false, blocked: null, ended: null, report: null };
const TRAJ = { kind: "policy", q: [[0]], times: [0], frames: [[]] } as unknown as TrajectoryDto;
const arm = (p: Partial<HwInfo> = {}): HwInfo => ({
  ...hwInfoFromConnect(7, "virtual"),
  seen: true,
  holding: true,
  enabled: true,
  link: "arm",
  jog: { speedDeg: 30, latched: null, joint: null, target: null, run: null },
  ...p,
});

const kept = new Map<string, string>();
vi.stubGlobal("localStorage", {
  getItem: (k: string) => kept.get(k) ?? null,
  setItem: (k: string, v: string) => void kept.set(k, v),
});

let answer: Record<string, (args: Record<string, unknown>) => unknown>;
beforeEach(() => {
  kept.clear();
  mockInvoke.mockReset();
  answer = {
    pilot_look: ({ dir }) => ({ ...LOOK, dir }),
    pilot_check: () => [],
    pilot_terms: () => [],
    pilot_pythons: () => ["/envs/lerobot/bin/python"],
    pilot_load: () => ({ device: "mps", lerobot: "0.7.1", warmMs: 40, print: "abc" }),
    pilot_preview: () => ({ traj: TRAJ, cut: null, took: 0.2 }),
    hw_run_policy: () => true,
  };
  mockInvoke.mockImplementation(async (cmd, args) => answer[cmd]?.((args ?? {}) as Record<string, unknown>));
  useStore.setState({
    recRoot: null,
    ...pilotSlice(useStore.setState, useStore.getState),
    mode: "motion",
    hw: arm(),
    hwError: null,
    traj: null,
    recRuns: false,
    recPicks: [{ id: "cam", name: "front", format }],
    recStatus: { cameras: [{ id: "cam", name: null, format, seq: 1, error: null }], dataset: null },
  });
});
afterEach(() => _resetHw());

async function loaded(): Promise<void> {
  vi.mocked(open).mockResolvedValueOnce("/p/act");
  await S().pilotChoose();
  S().pilotSetPython("/envs/lerobot/bin/python");
  await S().pilotLoad();
}

describe("a policy", () => {
  it("is looked at when it is chosen, and judged for the arm and its cameras", async () => {
    answer.pilot_check = () => [{ code: "F010", severity: "warning", message: "a joint never moved" }];
    vi.mocked(open).mockResolvedValueOnce("/p/act");
    await S().pilotChoose();
    expect(S().pilotLook?.dir).toBe("/p/act");
    expect(S().pilotSteps).toBe(50);
    expect(sent("pilot_check")).toEqual([
      { req: { dir: "/p/act", sessionId: 7, units: "degrees", cameras: [{ key: "observation.images.front", id: "cam" }], dataset: null } },
    ]);
    expect(S().pilotFindings).toHaveLength(1);
    expect(pilotBlocked(S())).toBe("load the policy first");
  });

  it("is asked for once at a time", async () => {
    vi.mocked(open).mockClear();
    let pick!: (dir: string | null) => void;
    vi.mocked(open).mockReturnValueOnce(new Promise((r) => (pick = r)) as never);
    const first = S().pilotChoose();
    await S().pilotChoose();
    await S().pilotChoosePython();
    expect(open).toHaveBeenCalledTimes(1);
    pick(null);
    await first;
    expect(S().pilotLook).toBeNull();
    vi.mocked(open).mockResolvedValueOnce("/p/act");
    await S().pilotChoose();
    expect(S().pilotLook?.dir).toBe("/p/act");
  });

  it("is run at the rate its dataset was recorded at, which may be the one at hand", async () => {
    useStore.setState({ recRoot: "/data/pick" });
    const rate = async (fps: number | null) => {
      answer.pilot_look = ({ dir }) => ({ ...LOOK, dir, fps, dataset: "pick" });
      vi.mocked(open).mockResolvedValueOnce("/p/act");
      await S().pilotChoose();
      return S().pilotFps;
    };
    expect(await rate(25)).toBe(25);
    expect(sent("pilot_look")).toEqual([{ dir: "/p/act", dataset: "/data/pick" }]);
    expect(sent("pilot_check")).toMatchObject([{ req: { dataset: "/data/pick" } }]);
    expect(pilotTerms(S())).toMatchObject({ fps: 25, dataset: "/data/pick" });
    // one that nobody can run it at, or none: LeRobot's
    expect(await rate(1000)).toBe(30);
    S().pilotSet({ pilotFps: 12 });
    expect(await rate(null)).toBe(30);
  });

  it("last time's is looked at again, quietly if it is gone", async () => {
    kept.set("caliper.pilot.dir", "/gone");
    answer.pilot_look = () => Promise.reject("no such folder");
    await S().pilotBegin();
    await vi.waitFor(() => expect(sent("pilot_look")).toEqual([{ dir: "/gone", dataset: null }]));
    expect(S().pilotError).toBeNull();
    expect(S().pilotPython).toBe("/envs/lerobot/bin/python");
  });

  it("told how to run it with each hold, runs while its Run is pressed", async () => {
    await loaded();
    expect(pilotBlocked(S())).toBeNull();
    expect(await S().pilotPress(1)).toBe(true);
    expect(await S().pilotPress(1)).toBe(true);
    expect(sent("pilot_terms")).toHaveLength(1);
    expect(sent("hw_run_policy")).toEqual(Array(2).fill({ sessionId: 7, hold: 1, speedDeg: 60 }));
    S().pilotSet({ pilotFps: 20 });
    expect(await S().pilotPress(2)).toBe(true);
    expect(sent("pilot_terms")[1]).toMatchObject({ sessionId: 7, terms: { fps: 20, steps: 50, floorMm: 10 } });
    // nothing said anew, but the camera may be on again, or the arm elsewhere: judged by now
    answer.pilot_terms = () => [{ code: "F012", severity: "warning", message: "it is far off" }];
    expect(await S().pilotPress(3)).toBe(true);
    expect(sent("pilot_terms")).toHaveLength(3);
    expect(S().pilotFindings).toMatchObject([{ code: "F012" }]);
    await S().pilotAsk();
    await S().pilotAsk();
    expect(sent("pilot_terms")).toHaveLength(5);
  });

  it("the one that is loaded stays on the card, whatever was picked meanwhile", async () => {
    vi.mocked(open).mockResolvedValueOnce("/p/act");
    await S().pilotChoose();
    S().pilotSetPython("/envs/lerobot/bin/python");
    let pick!: (dir: string) => void;
    vi.mocked(open).mockReturnValueOnce(new Promise((r) => (pick = r)) as never);
    const choosing = S().pilotChoose();
    await S().pilotLoad();
    pick("/p/other");
    await choosing;
    expect(S().pilotLook?.dir).toBe("/p/act");
    // and one picked before, looked at until after
    await S().pilotUnload();
    let seen!: () => void;
    answer.pilot_look = ({ dir }) => new Promise((r) => (seen = () => r({ ...LOOK, dir })));
    vi.mocked(open).mockResolvedValueOnce("/p/other");
    const looking = S().pilotChoose();
    await vi.waitFor(() => expect(seen).toBeDefined());
    const loading = S().pilotLoad();
    seen();
    await looking;
    await loading;
    expect(S().pilotLook?.dir).toBe("/p/act");
  });

  it("is loaded only once the one before is off", async () => {
    await loaded();
    let off!: () => void;
    answer.pilot_unload = () => new Promise<void>((r) => (off = r));
    const unloading = S().pilotUnload();
    const loading = S().pilotLoad();
    await Promise.resolve();
    expect(S().pilotLoading).toBe(true);
    expect(sent("pilot_load")).toHaveLength(1);
    off();
    await unloading;
    await loading;
    expect(sent("pilot_load")).toHaveLength(2);
    expect(S().pilotReady).not.toBeNull();
  });

  it("does not move the arm when what it needs is not said, or is refused", async () => {
    await loaded();
    S().pilotSet({ pilotSteps: null });
    expect(await S().pilotPress(1)).toBe(false);
    S().pilotSet({ pilotSteps: 10 });
    answer.pilot_terms = () => Promise.reject("its front camera gives another size");
    expect(await S().pilotPress(2)).toBe(false);
    expect(S().pilotError).toBe("its front camera gives another size");
    expect(sent("hw_run_policy")).toEqual([]);
  });

  it("goes on being pressed while it runs: its own run is no reason against it", async () => {
    await loaded();
    useStore.setState({ hw: arm({ policy: POLICY }) });
    expect(pilotBlocked(S())).toBeNull();
    // but a jog has to wait
    expect(await S().pilotPress(1)).toBe(true);
  });

  it("shows what it would do, and nothing goes to the arm", async () => {
    await loaded();
    await S().pilotAsk();
    expect(S().traj?.kind).toBe("policy");
    expect(S().playing).toBe(true);
    expect(S().hwRunPlan).toBeNull();
    expect(sent("hw_run_load")).toEqual([]);
    // it runs: the preview is over
    await S().pilotPress(1);
    expect(S().traj).toBeNull();
    // and so it is when the policy is taken off
    await S().pilotAsk();
    expect(S().traj?.kind).toBe("policy");
    await S().pilotUnload();
    expect([S().traj, S().pilotPreview, S().playing]).toEqual([null, null, false]);
  });

  it("what it would do is played, from its start", async () => {
    await loaded();
    const play = vi.fn();
    useStore.setState({ play, playhead: 1.5 });
    await S().pilotAsk();
    expect(play).toHaveBeenCalledTimes(1);
    expect(S().playhead).toBe(0);
  });

  it("what it would do is not shown once it is taken off, or on another page", async () => {
    for (const leave of [() => S().pilotUnload(), async () => S().setMode("jog")]) {
      await loaded();
      useStore.setState({ mode: "motion" });
      let shows!: () => void;
      answer.pilot_preview = () => new Promise((r) => (shows = () => r({ traj: TRAJ, cut: null, took: 0.2 })));
      const asking = S().pilotAsk();
      await vi.waitFor(() => expect(shows).toBeDefined());
      await leave();
      const mode = S().mode;
      shows();
      await asking;
      expect([S().traj, S().pilotPreview, S().mode, S().pilotError]).toEqual([null, null, mode, null]);
    }
  });

  it("the arm is told one thing after the other, and last what was said last", async () => {
    await loaded();
    const said: (() => void)[] = [];
    answer.pilot_terms = () => new Promise((r) => said.push(() => r([])));
    S().pilotSet({ pilotFps: 40 });
    const first = S().pilotPress(1);
    await vi.waitFor(() => expect(said).toHaveLength(1));
    S().pilotSet({ pilotFps: 20 });
    const second = S().pilotPress(2);
    await new Promise((r) => setTimeout(r, 5));
    expect(said).toHaveLength(1);
    said[0]();
    await vi.waitFor(() => expect(said).toHaveLength(2));
    said[1]();
    await Promise.all([first, second]);
    expect(sent("pilot_terms").map((a) => (a as { terms: { fps: number } }).terms.fps)).toEqual([40, 20]);
  });

  it("a hold right after another is one of its own, also while the arm still says it runs", async () => {
    await loaded();
    const begun: number[] = [];
    useStore.setState({ recRuns: true, recRunBegins: async (hold: number) => (begun.push(hold), "go" as const) });
    await S().pilotPress(1);
    useStore.setState({ hw: arm({ policy: POLICY }) });
    await S().pilotPress(1);
    await S().pilotPress(2);
    expect(begun).toEqual([1, 2]);
    expect(sent("pilot_terms")).toHaveLength(2);
  });

  it("taken off while it loads, is not there when that ends", async () => {
    let done: (v: unknown) => void = () => {};
    answer.pilot_load = () => new Promise((r) => (done = r));
    vi.mocked(open).mockResolvedValueOnce("/p/act");
    await S().pilotChoose();
    S().pilotSetPython("/py");
    const loading = S().pilotLoad();
    expect(S().pilotLoading).toBe(true);
    await S().pilotUnload();
    expect(S().pilotLoading).toBe(false);
    done({ device: "cpu", lerobot: "0.7.1", warmMs: 1, print: "x" });
    await loading;
    expect(S().pilotReady).toBeNull();
    expect(sent("pilot_unload")).toHaveLength(1);
  });

  it("with every run a take, does not run without one", async () => {
    await loaded();
    useStore.setState({ recRuns: true, recRunBegins: async () => "refused", recError: "the disk is full" });
    expect(await S().pilotPress(5)).toBe(false);
    expect(S().pilotError).toBe("the disk is full");
    expect(sent("hw_run_policy")).toEqual([]);
  });
});
