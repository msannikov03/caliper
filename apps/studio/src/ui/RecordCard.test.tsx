import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const S: Record<string, unknown> = {};
vi.mock("../store", () => ({
  useStore: Object.assign((sel: (s: Record<string, unknown>) => unknown) => sel(S), {
    getState: () => S,
    setState: (p: object) => Object.assign(S, p),
  }),
}));
vi.mock("@tauri-apps/api/core", () => ({ invoke: async () => new ArrayBuffer(0) }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ open: vi.fn(), save: vi.fn() }));

import { RecordCard } from "./RecordCard";
import type { RecFeed, RecTake } from "../rec/rec";

const format = { width: 640, height: 480, fps: 30 };
const take = (p: Partial<RecTake> = {}): RecTake => ({
  id: 4,
  task: "pick",
  state: { is: "waiting" },
  rows: 96,
  seconds: 3.2,
  faults: [],
  repeated: [0],
  missing: [0],
  ...p,
});
const dataset = (p: object = {}) => ({
  id: 1,
  root: "/data/pick-cube",
  sessionId: 1,
  fps: 30,
  episodes: 2,
  sources: [
    { name: "arm", ageMs: 4, rate: 99.7, ok: true },
    { name: "front", ageMs: 20, rate: 30, ok: true },
  ],
  commanded: true,
  takes: [],
  checked: 2,
  notes: [],
  ...p,
});

(globalThis as Record<string, unknown>).IS_REACT_ACT_ENVIRONMENT = true;
let root: Root;
let host: HTMLElement;
beforeEach(() => {
  for (const k of Object.keys(S)) delete S[k];
  Object.assign(S, {
    mode: "jog",
    hw: { sessionId: 1, link: "arm", port: "/dev/ttyACM0" },
    recCameras: [{ id: "usb-1", name: "USB Camera", formats: [format] }],
    recPicks: [],
    recRoot: null,
    recTask: "pick",
    recStatus: { cameras: [], dataset: null },
    recBusy: false,
    recError: null,
    recRuns: false,
  });
  for (const f of ["Look", "PickCamera", "SetFormat", "SetName", "SetTask", "SetRuns", "Choose", "Open", "Close"])
    S[`rec${f}`] = vi.fn();
  for (const f of ["Show", "Start", "Stop", "Keep", "Discard"]) S[`rec${f}`] = vi.fn();
  host = document.body.appendChild(document.createElement("div"));
  root = createRoot(host);
});
afterEach(() => {
  act(() => root.unmount());
  host.remove();
});

const draw = () => act(() => root.render(<RecordCard />));
const button = (text: string) => {
  const all = [...host.querySelectorAll("button")];
  const b = all.find((x) => (x.textContent + (x.getAttribute("aria-label") ?? "")).includes(text));
  if (!b) throw new Error(`no button "${text}" in: ${host.textContent}`);
  return b;
};
const press = (b: HTMLElement) => act(() => b.click());

describe("RecordCard", () => {
  it("is there for a calibrated arm only", () => {
    S.hw = null;
    draw();
    expect(host.textContent).toBe("");
    S.hw = { sessionId: 1, link: "uncalibrated" };
    draw();
    expect(host.textContent).toBe("");
  });

  it("open while the arm was gone, it turns the ticked cameras on again once it is back", () => {
    const feed = { id: "usb-1", name: "front", format, seq: 1, error: null };
    S.recPicks = [{ id: "usb-1", name: "front", format }];
    S.recStatus = { cameras: [feed], dataset: null };
    draw();
    press(button("record demonstrations"));
    expect(S.recLook).toHaveBeenCalledOnce();
    Object.assign(S, { hw: null, recStatus: { cameras: [], dataset: null } });
    draw();
    // the dataset of the session before is closed first
    Object.assign(S, {
      hw: { sessionId: 2, link: "arm", port: "/dev/ttyACM0" },
      recStatus: { cameras: [], dataset: dataset() },
    });
    draw();
    expect(S.recLook).toHaveBeenCalledOnce();
    S.recStatus = { cameras: [], dataset: null };
    draw();
    expect(S.recLook).toHaveBeenCalledTimes(2);
    // on already: left alone
    Object.assign(S, {
      hw: { sessionId: 3, link: "arm", port: "/dev/ttyACM0" },
      recStatus: { cameras: [feed], dataset: null },
    });
    draw();
    expect(S.recLook).toHaveBeenCalledTimes(2);
  });

  it("looks for cameras when it is opened, not before, and shows why it cannot begin", () => {
    draw();
    expect(S.recLook).not.toHaveBeenCalled();
    press(button("record demonstrations"));
    expect(S.recLook).toHaveBeenCalledOnce();
    expect(host.textContent).toContain("USB Camera");
    expect(button("Open").disabled).toBe(true);
    expect(host.textContent).toContain("choose where the dataset goes");
    press(host.querySelector<HTMLElement>("input[type=checkbox]")!);
    expect(S.recPickCamera).toHaveBeenCalledWith((S.recCameras as object[])[0], true);
    S.recRoot = "/data/pick-cube";
    draw();
    press(button("Open"));
    expect(S.recOpen).toHaveBeenCalledOnce();
  });

  it("a button pressed for one take never acts on the next", () => {
    const first = dataset({ takes: [take()] });
    S.recStatus = { cameras: [], dataset: first };
    draw();
    const old = button("Throw away");
    // the newer one, meant to be kept, could not be saved
    const failed = take({ id: 2, state: { is: "failed", why: "the disk is full" } });
    S.recStatus = { cameras: [], dataset: dataset({ takes: [take(), failed] }) };
    draw();
    expect(old.isConnected).toBe(false);
    expect(button("Throw away").isConnected).toBe(true);
  });

  it("shows nothing of a dataset that belongs to the arm before", () => {
    S.recStatus = { cameras: [], dataset: dataset({ sessionId: 0, takes: [take()] }) };
    draw();
    expect(host.textContent).toBe("Record");
  });

  it("the keys act on it, but not through a palette or a dialog", () => {
    S.recStatus = { cameras: [], dataset: dataset({ takes: [take()] }) };
    draw();
    const x = () => act(() => void window.dispatchEvent(new KeyboardEvent("keydown", { key: "x" })));
    for (const over of ['<div class="cmdk-backdrop"></div>', '<div role="dialog"></div>']) {
      const above = document.body.appendChild(document.createElement("div"));
      above.innerHTML = over;
      x();
      expect(S.recDiscard).not.toHaveBeenCalled();
      above.remove();
    }
    x();
    expect(S.recDiscard).toHaveBeenCalledOnce();
  });

  it("names the silent source and keeps the button off", () => {
    const d = dataset();
    d.sources[1].ok = false;
    S.recStatus = { cameras: [], dataset: d };
    draw();
    expect(button("Record a take").disabled).toBe(true);
    expect(host.textContent).toContain("nothing is coming from front");
    d.sources[1].ok = true;
    S.recStatus = { cameras: [], dataset: d };
    draw();
    press(button("Record a take"));
    expect(S.recStart).toHaveBeenCalledOnce();
  });

  it("says what is wrong with a camera, before and after the dataset is open", () => {
    const feed: RecFeed = { id: "usb-1", name: "front", format, seq: 0, error: "it is no longer connected" };
    S.recPicks = [{ id: "usb-1", name: "front", format }];
    S.recStatus = { cameras: [feed], dataset: null };
    draw();
    press(button("record demonstrations"));
    expect(host.textContent).toContain("it is no longer connected");
    S.recStatus = { cameras: [feed], dataset: dataset() };
    draw();
    expect(host.textContent).toContain("front: it is no longer connected");
  });

  it("shows a fault while the take still runs", () => {
    const now = take({ state: { is: "recording" }, faults: [{ source: "front", at: 1, what: "it has gone silent" }] });
    S.recStatus = { cameras: [], dataset: dataset({ takes: [now] }) };
    draw();
    expect(host.textContent).toContain("front: it has gone silent");
    press(button("End the take"));
    expect(S.recStop).toHaveBeenCalledOnce();
  });

  it("offers to keep a good take, and a bad one only by saying so", () => {
    S.recStatus = { cameras: [], dataset: dataset({ takes: [take()] }) };
    draw();
    expect(host.textContent).toContain("Take 4: good");
    press(button("Keep"));
    expect(S.recKeep).toHaveBeenCalledWith(take(), false);
    const bad = take({ faults: [{ source: "front", at: 1.2, what: "no picture for 130 ms" }] });
    S.recStatus = { cameras: [], dataset: dataset({ takes: [bad] }) };
    draw();
    expect(host.textContent).toContain("front, at 1.2 s: no picture for 130 ms");
    press(button("Keep anyway"));
    expect(S.recKeep).toHaveBeenLastCalledWith(bad, true);
    press(button("Throw away"));
    expect(S.recDiscard).toHaveBeenCalledWith(bad);
  });

  it("says what the doctor found in few words", () => {
    const note = (code: string, message: string) => ({ code, severity: "warning", episode: null, message });
    const rest = [note("D005", "joint 2 never moves"), note("D005", "joint 3 never moves")];
    S.recStatus = { cameras: [], dataset: dataset({ notes: rest }) };
    draw();
    expect(host.textContent).toContain("joint 2 never movesand 1 more like it");
    expect(host.textContent).not.toContain("joint 3");
  });

  it("has keys while a dataset is open, and none after", () => {
    const key = (k: string) => act(() => void window.dispatchEvent(new KeyboardEvent("keydown", { key: k })));
    draw();
    key("r");
    expect(S.recStart).not.toHaveBeenCalled();
    S.recStatus = { cameras: [], dataset: dataset({ takes: [take()] }) };
    draw();
    key("r");
    expect(S.recStart).toHaveBeenCalledOnce();
    key("k");
    expect(S.recKeep).toHaveBeenCalledWith(take(), false);
    S.recStatus = { cameras: [], dataset: null };
    draw();
    key("r");
    expect(S.recStart).toHaveBeenCalledOnce();
  });

  it("goes on saying what went wrong after the arm has gone", () => {
    S.hw = null;
    S.recError = "the arm's session ended";
    draw();
    expect(host.textContent).toContain("the arm's session ended");
    press(button("dismiss"));
    expect(S.recError).toBeNull();
  });
});
