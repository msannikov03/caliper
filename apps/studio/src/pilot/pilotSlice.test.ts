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

  it("told how to run it once, runs while its Run is pressed", async () => {
    await loaded();
    expect(pilotBlocked(S())).toBeNull();
    expect(await S().pilotPress(1)).toBe(true);
    expect(await S().pilotPress(1)).toBe(true);
    expect(sent("pilot_terms")).toHaveLength(1);
    expect(sent("hw_run_policy")).toEqual(Array(2).fill({ sessionId: 7, hold: 1, speedDeg: 60 }));
    // a change is told before the next hold
    S().pilotSet({ pilotFps: 20 });
    expect(await S().pilotPress(2)).toBe(true);
    expect(sent("pilot_terms")[1]).toMatchObject({ sessionId: 7, terms: { fps: 20, steps: 50, floorMm: 10 } });
    // and so is another arm
    useStore.setState({ hw: { ...arm(), sessionId: 8 } });
    await S().pilotPress(3);
    expect(sent("pilot_terms")).toHaveLength(3);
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
