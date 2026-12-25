import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const calls: { cmd: string; args: Record<string, unknown> }[] = [];
let answer: (cmd: string, args: Record<string, unknown>) => unknown = () => undefined;
vi.mock("@tauri-apps/api/core", () => ({
  invoke: async (cmd: string, args: Record<string, unknown> = {}) => {
    if (cmd !== "rec_status") calls.push({ cmd, args });
    return answer(cmd, args);
  },
}));
const dialog = { open: vi.fn(), save: vi.fn() };
vi.mock("@tauri-apps/plugin-dialog", () => ({
  open: (o: unknown) => dialog.open(o),
  save: (o: unknown) => dialog.save(o),
}));

import { VIRTUAL_PORT } from "../hw/hw";
import type { StudioState } from "../store";
import { recPress, recSlice } from "./recSlice";
import type { RecStatus, RecTake } from "./rec";

let S: StudioState;
let status: RecStatus;
const take = (p: Partial<RecTake> = {}): RecTake => ({
  id: 1,
  task: "pick",
  state: { is: "waiting" },
  rows: 30,
  seconds: 1,
  faults: [],
  repeated: [],
  missing: [],
  ...p,
});
const format = { width: 640, height: 480, fps: 30 };
const camera = { id: "usb-1", name: "Webcam", formats: [format] };
const dataset = (takes: RecTake[] = []) => ({
  id: 5,
  root: "/data/set",
  sessionId: 7,
  fps: 30,
  episodes: 0,
  sources: [{ name: "arm", ageMs: 3, rate: 100, ok: true }],
  commanded: true,
  takes,
  checked: 0,
  notes: [],
});
const did = () => calls.map((c) => c.cmd);

beforeEach(() => {
  vi.useFakeTimers();
  const kept = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (k: string) => kept.get(k) ?? null,
    setItem: (k: string, v: string) => void kept.set(k, v),
  });
  calls.length = 0;
  status = { cameras: [], dataset: null };
  answer = (cmd) => (cmd === "rec_status" ? structuredClone(status) : undefined);
  S = { hw: { sessionId: 7, link: "arm", port: "/dev/ttyACM0" }, hwConnecting: false } as never;
  Object.assign(S, recSlice((p) => Object.assign(S, p), () => S));
});
afterEach(() => {
  vi.clearAllTimers();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("setting up", () => {
  it("offers the made-up cameras to the virtual arm only", async () => {
    answer = (cmd) => (cmd === "rec_status" ? status : [camera]);
    await S.recLook();
    expect(calls[0]).toEqual({ cmd: "rec_cameras", args: { virtualToo: false } });
    S.hw = { ...S.hw!, port: VIRTUAL_PORT };
    await S.recLook();
    expect(calls[1]).toEqual({ cmd: "rec_cameras", args: { virtualToo: true } });
  });
  it("starts a picked camera at once and remembers it for the next time", async () => {
    await S.recPickCamera(camera, true);
    expect(calls).toEqual([{ cmd: "rec_camera_start", args: { id: "usb-1", format } }]);
    expect(S.recPicks).toEqual([{ id: "usb-1", name: "front", format }]);
    const again = recSlice(() => {}, () => S);
    expect(again.recPicks).toEqual(S.recPicks);
    await S.recPickCamera(camera, false);
    expect(did()).toEqual(["rec_camera_start", "rec_camera_stop"]);
    expect(S.recPicks).toEqual([]);
  });
  it("opens the dataset for this session, or says why not", async () => {
    await S.recOpen();
    expect(did()).toEqual([]);
    expect(S.recError).toMatch(/where/);
    dialog.save.mockResolvedValue("/data/set");
    await S.recChoose(false);
    await S.recOpen();
    expect(calls).toEqual([
      { cmd: "rec_open", args: { req: { sessionId: 7, root: "/data/set", fps: 30, cameras: [] } } },
    ]);
  });
  it("opens one file dialog at a time", async () => {
    let choose: (p: string | null) => void = () => {};
    dialog.save.mockClear().mockReturnValue(new Promise((ok) => (choose = ok)));
    const first = S.recChoose(false);
    await S.recChoose(false);
    await S.recChoose(true);
    expect(dialog.save).toHaveBeenCalledOnce();
    expect(dialog.open).not.toHaveBeenCalled();
    choose(null);
    await first;
    expect([S.recBusy, S.recRoot]).toEqual([false, null]);
  });
  it("shows what the backend refused", async () => {
    S.recRoot = "/data/set";
    answer = (cmd) => {
      if (cmd === "rec_open") throw "this dataset was recorded differently";
      return structuredClone(status);
    };
    await S.recOpen();
    expect(S.recError).toBe("this dataset was recorded differently");
    expect(S.recBusy).toBe(false);
  });
});

describe("take after take", () => {
  beforeEach(async () => {
    status.dataset = dataset();
    await S.recPoll();
    S.recTask = " pick the cube ";
  });
  it("begins and ends with the one key, keeps with another, never a bad one", async () => {
    recPress(() => S, "record");
    await vi.advanceTimersByTimeAsync(0);
    expect(calls.pop()).toEqual({ cmd: "rec_start", args: { dataset: 5, task: "pick the cube" } });
    status.dataset = dataset([take({ state: { is: "recording" } })]);
    await S.recPoll();
    recPress(() => S, "keep");
    recPress(() => S, "discard");
    await vi.advanceTimersByTimeAsync(0);
    expect(did()).toEqual([]);
    recPress(() => S, "record");
    await vi.advanceTimersByTimeAsync(0);
    expect(did()).toEqual(["rec_stop"]);
    status.dataset = dataset([take({ faults: [{ source: "arm", at: 1, what: "Stop was pressed" }] })]);
    await S.recPoll();
    recPress(() => S, "keep");
    await vi.advanceTimersByTimeAsync(0);
    expect(did()).toEqual(["rec_stop"]);
    status.dataset = dataset([take()]);
    await S.recPoll();
    recPress(() => S, "keep");
    await vi.advanceTimersByTimeAsync(0);
    expect(calls.pop()).toEqual({ cmd: "rec_keep", args: { dataset: 5, id: 1, evenIfBad: false } });
  });
  it("asks for the status five times a second while there is something to ask about", async () => {
    let asked = 0;
    answer = (cmd) => {
      if (cmd === "rec_status") asked += 1;
      return structuredClone(status);
    };
    await vi.advanceTimersByTimeAsync(1000);
    expect(asked).toBe(5);
    status.dataset = null;
    await vi.advanceTimersByTimeAsync(200);
    asked = 0;
    await vi.advanceTimersByTimeAsync(2000);
    expect(asked).toBe(0);
  });
  it("closes the dataset and lets go of the cameras when the arm has gone", async () => {
    status.cameras = [{ id: "usb-1", name: "front", format, seq: 1, error: null }];
    S.hw = null;
    answer = (cmd, args) => {
      if (cmd === "rec_close") status.dataset = null;
      if (cmd === "rec_camera_stop") status.cameras = status.cameras.filter((c) => c.id !== args.id);
      return structuredClone(status);
    };
    await S.recPoll();
    await vi.advanceTimersByTimeAsync(1000);
    expect(did()).toEqual(["rec_close", "rec_camera_stop"]);
    expect(S.recStatus).toEqual({ cameras: [], dataset: null });
    expect(S.recError).toMatch(/session ended/);
  });
});

describe("what is asked of a dataset", () => {
  it("names the one it was meant for", async () => {
    status.dataset = dataset([take()]);
    await S.recPoll();
    S.recTask = "pick";
    await S.recKeep(take(), false);
    await S.recDiscard(take());
    await S.recStart();
    status.dataset = dataset([take({ state: { is: "recording" } })]);
    await S.recPoll();
    await S.recStop();
    expect(calls.map((c) => [c.cmd, c.args.dataset])).toEqual([
      ["rec_keep", 5],
      ["rec_discard", 5],
      ["rec_start", 5],
      ["rec_stop", 5],
    ]);
  });
  it("is not asked by a key once another arm is there, nor of a take that could not be saved", async () => {
    status.dataset = dataset([take({ state: { is: "failed", why: "full" } })]);
    await S.recPoll();
    recPress(() => S, "discard");
    expect(did()).toEqual([]);
    status.dataset = dataset([take()]);
    await S.recPoll();
    S.hw = { ...S.hw!, sessionId: 8 };
    recPress(() => S, "discard");
    expect(did()).toEqual([]);
    S.hw = { ...S.hw!, sessionId: 7 };
    recPress(() => S, "discard");
    expect(did()).toEqual(["rec_discard"]);
  });
  it("is asked about again after an answer that did not come", async () => {
    answer = () => {
      throw "busy";
    };
    await S.recPoll();
    expect(S.recStatus.dataset).toBeNull();
    status.dataset = dataset();
    answer = (cmd) => (cmd === "rec_status" ? structuredClone(status) : undefined);
    await vi.advanceTimersByTimeAsync(1100);
    expect(S.recStatus.dataset?.id).toBe(5);
  });
});

describe("every run a take", () => {
  beforeEach(async () => {
    status.dataset = dataset();
    await S.recPoll();
    S.recTask = "pick";
    answer = (cmd) => {
      if (cmd === "rec_start") status.dataset = dataset([take({ state: { is: "recording" } })]);
      if (cmd === "rec_stop") status.dataset = dataset([take()]);
      return cmd === "rec_status" ? structuredClone(status) : 1;
    };
  });
  it("does nothing unless asked to", async () => {
    expect(await S.recRunBegins(1)).toBe(true);
    await S.recRunEnded(1);
    expect(did()).toEqual([]);
  });
  it("begins before the run and ends once the arm is at rest", async () => {
    S.recSetRuns(true);
    expect(await S.recRunBegins(1)).toBe(true);
    expect(did()).toEqual(["rec_start"]);
    const ended = S.recRunEnded(1);
    await vi.advanceTimersByTimeAsync(200);
    expect(did()).toEqual(["rec_start"]);
    // the next run waits for that
    const next = S.recRunBegins(2);
    await vi.advanceTimersByTimeAsync(100);
    await ended;
    expect(await next).toBe(true);
    expect(did()).toEqual(["rec_start", "rec_stop", "rec_start"]);
    // ended once, though told twice, and only by its own hold
    void S.recRunEnded(1);
    await vi.advanceTimersByTimeAsync(300);
    expect(did()).toHaveLength(3);
    const again = [S.recRunEnded(2), S.recRunEnded(2)];
    await vi.advanceTimersByTimeAsync(300);
    await Promise.all(again);
    expect(did()).toEqual(["rec_start", "rec_stop", "rec_start", "rec_stop"]);
  });
  it("leaves a take begun by hand to the hand", async () => {
    S.recSetRuns(true);
    await S.recStart();
    expect(await S.recRunBegins(3)).toBe(true);
    const ended = S.recRunEnded(3);
    await vi.advanceTimersByTimeAsync(300);
    await ended;
    expect(did()).toEqual(["rec_start"]);
  });
  it("does not end the take begun by hand after its own", async () => {
    S.recSetRuns(true);
    await S.recRunBegins(4);
    const ended = S.recRunEnded(4);
    await S.recStop();
    status.dataset = dataset([take(), take({ id: 2, state: { is: "recording" } })]);
    await S.recPoll();
    await vi.advanceTimersByTimeAsync(300);
    await ended;
    expect(did()).toEqual(["rec_start", "rec_stop"]);
  });
  it("keeps the arm still when the take cannot begin", async () => {
    S.recSetRuns(true);
    S.recTask = "";
    expect(await S.recRunBegins(5)).toBe(false);
    expect(S.recError).toMatch(/task/);
  });
});
