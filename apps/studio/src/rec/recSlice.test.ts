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
  it("looking by itself says what fails now, not what failed before", async () => {
    answer = (cmd) => {
      if (cmd === "rec_camera_start") throw "turn it on in System Settings";
      return cmd === "rec_status" ? structuredClone(status) : [camera];
    };
    S.recPicks = [{ id: "usb-1", name: "front", format }];
    S.recError = "macOS is asking you now";
    await S.recLook(true);
    expect(S.recError).toBe("turn it on in System Settings");
  });
  it("looking by itself leaves an earlier failure said; asked to look, it does not", async () => {
    answer = (cmd) => (cmd === "rec_status" ? structuredClone(status) : [camera]);
    S.recPicks = [{ id: "usb-1", name: "front", format }];
    S.recError = "the last take could not be saved: the disk is full";
    await S.recLook(true);
    expect(did()).toEqual(["rec_cameras", "rec_camera_start"]);
    expect(S.recError).toMatch(/could not be saved/);
    await S.recLook();
    expect(S.recError).toBeNull();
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
  it("keeps the cameras on when another session is there by then", async () => {
    status.cameras = [{ id: "usb-1", name: "front", format, seq: 1, error: null }];
    S.hw = null;
    answer = (cmd) => {
      if (cmd === "rec_close") {
        status.dataset = null;
        S.hw = { sessionId: 8, link: "arm", port: "/dev/ttyACM0" } as never;
      }
      return structuredClone(status);
    };
    await S.recPoll();
    await vi.advanceTimersByTimeAsync(1000);
    expect(did()).toEqual(["rec_close"]);
    expect(S.recStatus.cameras).toHaveLength(1);
  });
  it("lets go of the cameras for an arm that is not calibrated: no card shows them", async () => {
    status.cameras = [{ id: "usb-1", name: "front", format, seq: 1, error: null }];
    status.dataset = null;
    S.hw = { sessionId: 8, link: "uncalibrated", port: "/dev/ttyACM0" } as never;
    answer = (cmd, args) => {
      if (cmd === "rec_camera_stop") status.cameras = status.cameras.filter((c) => c.id !== args.id);
      return structuredClone(status);
    };
    await S.recPoll();
    await vi.advanceTimersByTimeAsync(1000);
    expect(did()).toEqual(["rec_camera_stop"]);
    expect(S.recBusy).toBe(false);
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
    expect(await S.recRunBegins(1)).toBe("go");
    await S.recRunEnded(1);
    expect(did()).toEqual([]);
  });
  it("records no way to a plan's start", async () => {
    S.recSetRuns(true);
    S.hwRunPlan = { traj: { then: {} } } as never;
    expect(await S.recRunBegins(1)).toBe("go");
    await S.recRunEnded(1);
    expect(did()).toEqual([]);
  });
  it("begins before the run and ends once the arm is at rest", async () => {
    S.recSetRuns(true);
    expect(await S.recRunBegins(1)).toBe("go");
    expect(did()).toEqual(["rec_start"]);
    const ended = S.recRunEnded(1);
    await vi.advanceTimersByTimeAsync(200);
    expect(did()).toEqual(["rec_start"]);
    // the next run waits for that
    const next = S.recRunBegins(2);
    await vi.advanceTimersByTimeAsync(100);
    await ended;
    expect(await next).toBe("go");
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
  it("a replay's take is of the episode's task; any other's, of the card's", async () => {
    S.recSetRuns(true);
    S.recTask = "wipe";
    const plan = (episode?: object) => ({ traj: { kind: "replay", episode } }) as never;
    S.hwRunPlan = plan({ index: 2, task: "pick the red cube" });
    await S.recRunBegins(1);
    expect(calls[calls.length - 1]).toMatchObject({ cmd: "rec_start", args: { task: "pick the red cube" } });
    const ended = S.recRunEnded(1);
    await vi.advanceTimersByTimeAsync(300);
    await ended;
    // (an episode with no task has nothing to say)
    for (const [hold, p] of [[2, plan({ index: 2, task: "" })], [3, plan()]] as const) {
      S.hwRunPlan = p;
      calls.length = 0;
      await S.recRunBegins(hold);
      expect(calls[0]).toMatchObject({ cmd: "rec_start", args: { task: "wipe" } });
      const over = S.recRunEnded(hold);
      await vi.advanceTimersByTimeAsync(300);
      await over;
    }
  });
  it("a policy's take has its own task, whatever plan is there", async () => {
    S.recSetRuns(true);
    S.recTask = "wipe";
    S.hwRunPlan = { traj: { kind: "replay", episode: { index: 2, task: "pick" }, then: {} } } as never;
    for (const [hold, task, is] of [[1, "put it in the bowl ", "put it in the bowl"], [2, "", "wipe"]] as const) {
      calls.length = 0;
      await S.recRunBegins(hold, { task });
      expect(calls[0]).toMatchObject({ cmd: "rec_start", args: { task: is } });
      const over = S.recRunEnded(hold);
      await vi.advanceTimersByTimeAsync(300);
      await over;
    }
  });
  it("a policy's take goes on while a person follows it up at the leader", async () => {
    S.recSetRuns(true);
    await S.recRunBegins(1, { task: "" });
    S.hwFollowOn = true; // Follow took over: the hold of Run is over
    const over = [S.recRunEnded(1), S.recRunEnded(1)];
    await vi.advanceTimersByTimeAsync(300);
    await Promise.all(over);
    expect(did()).toEqual(["rec_start"]);
    S.hwFollowOn = false;
    const ended = S.recRunEnded(2); // Follow's hold
    await vi.advanceTimersByTimeAsync(300);
    await ended;
    expect(did()).toEqual(["rec_start", "rec_stop"]);
  });
  it("leaves a take begun by hand to the hand", async () => {
    S.recSetRuns(true);
    await S.recStart();
    expect(await S.recRunBegins(3)).toBe("go");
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
    expect(await S.recRunBegins(5)).toBe("refused");
    expect(S.recError).toMatch(/task/);
  });
  it("ends the take of a run let go of before it had begun", async () => {
    S.recSetRuns(true);
    let go!: () => void;
    const before = answer;
    answer = (cmd, args) =>
      cmd === "rec_start"
        ? new Promise((r) => (go = () => r(before(cmd, args))))
        : before(cmd, args);
    const begins = S.recRunBegins(6);
    await vi.advanceTimersByTimeAsync(0);
    const ended = S.recRunEnded(6);
    go();
    expect(await begins).toBe("over");
    await ended;
    expect(did()).toEqual(["rec_start", "rec_stop"]);
    expect(S.recStatus.dataset?.takes[0].state.is).toBe("waiting");
    // and one let go of while it still waited for the run before begins none
    answer = before;
    await S.recRunBegins(7);
    void S.recRunEnded(7);
    const late = S.recRunBegins(8);
    void S.recRunEnded(8);
    await vi.advanceTimersByTimeAsync(300);
    expect(await late).toBe("over");
    expect(did()).toEqual(["rec_start", "rec_stop", "rec_start", "rec_stop"]);
  });
  it("begins none for a run let go of before it was asked for", async () => {
    S.recSetRuns(true);
    await S.recRunEnded(10);
    expect(await S.recRunBegins(10)).toBe("over");
    expect(did()).toEqual([]);
    // (nor for one before it, whose turn comes late)
    expect(await S.recRunBegins(9)).toBe("over");
    expect(did()).toEqual([]);
    expect(await S.recRunBegins(11)).toBe("go");
  });
  it("begins none in a dataset of the arm before", async () => {
    S.recSetRuns(true);
    S.hw = { ...S.hw!, sessionId: 8 };
    expect(await S.recRunBegins(9)).toBe("go");
    expect(did()).toEqual([]);
  });
});

describe("while something is asked for", () => {
  it("is busy until what came of it is known", async () => {
    status.dataset = dataset([take()]);
    await S.recPoll();
    S.recTask = "pick";
    let tell!: () => void;
    answer = (cmd) => {
      if (cmd === "rec_start") return 2;
      return new Promise((r) => (tell = () => r(structuredClone(status))));
    };
    const start = S.recStart();
    await vi.advanceTimersByTimeAsync(0);
    // begun, but not known here yet: the key would discard the take before
    expect(did()).toEqual(["rec_start"]);
    recPress(() => S, "discard");
    status.dataset = dataset([take(), take({ id: 2, state: { is: "recording" } })]);
    tell();
    await start;
    expect(S.recBusy).toBe(false);
    recPress(() => S, "discard");
    expect(did()).toEqual(["rec_start"]);
  });
  it("stays busy until the last of several is answered", async () => {
    const answers: Record<string, () => void> = {};
    answer = (cmd) =>
      cmd === "rec_status"
        ? structuredClone(status)
        : new Promise((r) => (answers[cmd] = () => r(undefined)));
    const both = [S.recClose(), S.recPickCamera({ ...camera } as never, false)];
    await vi.advanceTimersByTimeAsync(0);
    expect(S.recClosing).toBe(true);
    answers.rec_camera_stop();
    await both[1];
    expect(S.recBusy).toBe(true);
    answers.rec_close();
    await both[0];
    expect([S.recBusy, S.recClosing]).toEqual([false, false]);
  });
  it("waits for the newest answer, and says no older failure", async () => {
    const waiting: { yes: (s: RecStatus) => void; no: (e: string) => void }[] = [];
    answer = () => new Promise((yes, no) => waiting.push({ yes: yes as never, no }));
    let told = 0;
    const polls = [S.recPoll(), S.recPoll(), S.recPoll()].map((p) => p.then(() => (told += 1)));
    waiting[0].no("the older one");
    waiting[1].yes(status);
    await vi.advanceTimersByTimeAsync(0);
    expect([told, S.recError]).toEqual([0, null]);
    waiting[2].yes({ ...status, dataset: dataset() as never });
    await Promise.all(polls);
    expect(S.recStatus.dataset?.id).toBe(5);
  });
  it("lets go of a camera that is not there any more, and keeps what went wrong first", async () => {
    const other = { id: "usb-2", name: "Other", formats: [format] };
    const gone = { id: "usb-3", name: "Gone", formats: [format] };
    for (const c of [camera, other, gone]) await S.recPickCamera(c as never, true);
    status.cameras = [{ id: "usb-3", format, rate: 0, error: "unplugged" } as never];
    calls.length = 0;
    answer = (cmd, args) => {
      if (cmd === "rec_status") return structuredClone(status);
      if (cmd === "rec_cameras") return [camera, other];
      if (cmd === "rec_camera_start" && args.id === "usb-1") return Promise.reject("in use");
      return undefined;
    };
    await S.recPoll();
    await S.recLook();
    expect(calls.map((c) => [c.cmd, c.args.id])).toEqual([
      ["rec_cameras", undefined],
      ["rec_camera_stop", "usb-3"],
      ["rec_camera_start", "usb-1"],
      ["rec_camera_start", "usb-2"],
    ]);
    expect(S.recError).toBe("in use");
  });
});
