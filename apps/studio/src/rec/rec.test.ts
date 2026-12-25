import { describe, expect, it } from "vitest";
import {
  faultLines,
  firstFormat,
  lostPictures,
  repeatedPictures,
  nameProblem,
  newestNotes,
  nextName,
  openBlocker,
  recKey,
  replayBlocker,
  replayPace,
  startBlocker,
  takeLabel,
  takeTone,
  waitingTake,
  type RecDataset,
  type RecTake,
} from "./rec";

const take = (p: Partial<RecTake> = {}): RecTake => ({
  id: 1,
  task: "pick",
  state: { is: "waiting" },
  rows: 90,
  seconds: 3,
  faults: [],
  repeated: [0],
  missing: [0],
  ...p,
});

const dataset = (p: Partial<RecDataset> = {}): RecDataset => ({
  id: 1,
  root: "/data/set",
  sessionId: 1,
  fps: 30,
  episodes: 0,
  sources: [
    { name: "arm", ageMs: 4, rate: 99.8, ok: true },
    { name: "front", ageMs: 20, rate: 30, ok: true },
  ],
  commanded: true,
  takes: [],
  checked: 0,
  notes: [],
  ...p,
});

describe("choosing cameras", () => {
  const f = (width: number, height: number, fps: number) => ({ width, height, fps });
  it("starts at 640 x 480 at 30, or what is nearest, and never at an odd size", () => {
    const all = [f(1920, 1080, 30), f(640, 480, 15), f(640, 480, 30), f(640, 480, 60), f(320, 240, 30)];
    expect(firstFormat(all)).toEqual(f(640, 480, 30));
    expect(firstFormat([f(1920, 1080, 30), f(848, 480, 30)])).toEqual(f(848, 480, 30));
    expect(firstFormat([f(641, 480, 30), f(1280, 720, 30)])).toEqual(f(1280, 720, 30));
    expect(firstFormat([f(641, 480, 30)])).toBeNull();
  });
  it("names them as LeRobot's sets do, each once", () => {
    expect(nextName([])).toBe("front");
    expect(nextName(["front", "top"])).toBe("wrist");
    expect(nextName(["front", "wrist", "top", "side"])).toBe("camera5");
    expect(nextName(["front", "wrist", "top", "side", "camera5"])).toBe("camera6");
  });
  it("says what is wrong with a name", () => {
    expect(nameProblem("front", ["wrist"])).toBeNull();
    expect(nameProblem("Front", ["front"])).toBe("two cameras are called Front");
    expect(nameProblem("my cam", [])).toMatch(/letters/);
    expect(nameProblem("arm", [])).toMatch(/cannot/);
    expect(nameProblem("", [])).toMatch(/name/);
  });
});

describe("what is possible, and why not", () => {
  const format = { width: 640, height: 480, fps: 30 };
  const pick = { id: "usb-1", name: "front", format };
  const feed = { id: "usb-1", name: null, format, seq: 5, error: null };
  it("opens a dataset with an arm, a place and running cameras", () => {
    const p = { arm: true, root: "/data/set", picks: [pick], feeds: [feed] };
    expect(openBlocker(p)).toBeNull();
    expect(openBlocker({ ...p, picks: [], feeds: [] })).toBeNull();
    expect(openBlocker({ ...p, arm: false })).toMatch(/calibrate/);
    expect(openBlocker({ ...p, root: null })).toMatch(/where/);
    expect(openBlocker({ ...p, feeds: [] })).toBe("front is not running");
    expect(openBlocker({ ...p, feeds: [{ ...feed, error: "unplugged" }] })).toBe("front: unplugged");
    expect(openBlocker({ ...p, picks: [pick, { ...pick, id: "usb-2" }] })).toMatch(/two cameras/);
  });
  it("begins a take only when it can be a good one, and names who is missing", () => {
    expect(startBlocker(dataset(), "pick")).toBeNull();
    expect(startBlocker(dataset(), "  ")).toMatch(/task/);
    expect(startBlocker(dataset({ sources: [] }), "pick")).toMatch(/nothing is coming in/);
    const silent = dataset().sources.map((s) => ({ ...s, ok: s.name === "arm" }));
    expect(startBlocker(dataset({ sources: silent }), "pick")).toBe("nothing is coming from front");
    expect(startBlocker(dataset({ commanded: false }), "pick")).toMatch(/torque/);
  });
  it("asks about the newest take that is not decided on", () => {
    const saved = take({ id: 3, state: { is: "saved", episode: 0 } });
    const failed = take({ id: 2, state: { is: "failed", why: "disk: full" } });
    expect(waitingTake(dataset({ takes: [take(), failed, saved] }))?.id).toBe(2);
    expect(waitingTake(dataset({ takes: [saved] }))).toBeNull();
  });
});

describe("what a take is worth", () => {
  it("is said in words", () => {
    const bad = take({ faults: [{ source: "front", at: 1.24, what: "no picture for 120 ms" }] });
    expect([takeLabel(take()), takeTone(take())]).toEqual(["good", "ok"]);
    expect([takeLabel(bad), takeTone(bad)]).toEqual(["bad", "danger"]);
    expect(faultLines(bad)).toEqual(["front, at 1.2 s: no picture for 120 ms"]);
    const failed = take({ state: { is: "failed", why: "disk: full" } });
    expect([faultLines(failed)[0], takeTone(failed)]).toEqual(["not saved: disk: full", "danger"]);
    expect(takeLabel(take({ state: { is: "saved", episode: 7 } }))).toBe("episode 7");
  });
  it("counts the pictures lost, by camera", () => {
    expect(lostPictures(take(), ["front"])).toBeNull();
    expect(lostPictures(take({ missing: [0, 3] }), ["front", "wrist"])).toBe(
      "pictures lost on the way: 3 of wrist",
    );
  });
  it("says when a camera gave too few pictures", () => {
    const of = (repeated: number[], rows = 300) => repeatedPictures(take({ rows, repeated }), ["front", "wrist"]);
    expect([of([0, 0]), of([14, 0]), of([0], 0)]).toEqual([null, null, null]);
    expect(of([14, 150])).toContain("50% of wrist: too few");
    expect(of([150, 150])).toContain("50% of front, 50% of wrist");
  });
  it("says each kind of remark once, the newest episode's first", () => {
    const note = (code: string, episode: number | null) => ({
      code,
      severity: "warning",
      episode,
      message: `${code} ${episode}`,
    });
    const notes = [note("D005", null), note("D018", 1), note("D005", null), note("D018", 4), note("D008", 2)];
    const said = newestNotes(dataset({ notes }));
    expect(said.notes.map((n) => [n.message, n.more])).toEqual([
      ["D018 4", 1],
      ["D008 2", 0],
    ]);
    expect(said.rest).toBe(1);
    expect(newestNotes(dataset()).rest).toBe(0);
  });
});

describe("the keys", () => {
  const key = (k: string, p: object = {}) =>
    recKey({
      key: k,
      repeat: false,
      metaKey: false,
      ctrlKey: false,
      altKey: false,
      defaultPrevented: false,
      isComposing: false,
      target: null,
      ...p,
    });
  it("record, keep, throw away; nothing while typing, held or with a modifier", () => {
    expect([key("r"), key("R"), key("k"), key("x"), key("a")]).toEqual([
      "record",
      "record",
      "keep",
      "discard",
      null,
    ]);
    expect(key("r", { repeat: true })).toBeNull();
    expect(key("r", { metaKey: true })).toBeNull();
    expect(key("x", { defaultPrevented: true })).toBeNull();
    expect(key("x", { isComposing: true })).toBeNull();
    const within = (what: string) => ({ closest: (css: string) => (css.includes(what) ? {} : null) });
    for (const what of ["input:not([type=range], [type=checkbox])", "textarea", "select", "[contenteditable]"])
      expect(key("k", { target: within(what) })).toBeNull();
    // a slider just moved, or a box just ticked, keeps the focus, and is not typed in
    expect(key("k", { target: within("button") })).toBe("keep");
  });
});

describe("replaying an episode", () => {
  const d = (takes: RecTake[] = []) => ({ takes }) as unknown as RecDataset;
  const ok = { d: d(), arm: true, following: false, running: false };
  it("is off while the arm or the recorder is busy, and says with what", () => {
    expect(replayBlocker(ok)).toBeNull();
    expect(replayBlocker({ ...ok, d: d([take({ state: { is: "recording" } })]) })).toMatch(/take is being recorded/);
    expect(replayBlocker({ ...ok, d: d([take()]) })).toBeNull();
    expect(replayBlocker({ ...ok, following: true })).toMatch(/Follow is on/);
    expect(replayBlocker({ ...ok, running: true })).toMatch(/let go of Run/);
    expect(replayBlocker({ ...ok, arm: false })).toMatch(/not read yet/);
  });
  it("says how much slower than it was recorded", () => {
    expect(replayPace(4.21, 0.4)).toBe("4.2 s, at 40% of its speed");
    expect(replayPace(4.21, 1)).toBe("4.2 s, as fast as it was recorded");
    expect(replayPace(400, 0.001)).toBe("400.0 s, at 1% of its speed");
  });
});
