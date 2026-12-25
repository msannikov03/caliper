import { describe, expect, it } from "vitest";
import { hwInfoFromConnect, type HwInfo } from "../hw/hw";
import type { RecFeed, RecPick } from "../rec/rec";
import {
  isPiloted,
  lookLine,
  matchCameras,
  namedFeeds,
  pilotLine,
  pauseOf,
  pythonName,
  reportLines,
  slowLine,
  runBlocker,
  termsOf,
  wholeNumber,
  type HwPolicy,
  type PilotLook,
  type PilotReport,
  type PilotSaid,
} from "./pilot";

const format = { width: 640, height: 480, fps: 30 };
const LOOK: PilotLook = {
  dir: "/p/act",
  name: "act",
  kind: "act",
  chunk: 100,
  steps: 100,
  takesTask: false,
  trainedOn: "someone/pick",
  trainSteps: 100000,
  cameras: [
    { key: "observation.images.front", robot: "front", width: 640, height: 480 },
    { key: "observation.images.camera2", robot: "wrist", width: 640, height: 480 },
  ],
  units: "degrees",
  unitsSure: true,
  fps: null,
  dataset: null,
};
const FEEDS = [
  { id: "a", name: "front", width: 640, height: 480 },
  { id: "b", name: "side", width: 1280, height: 720 },
];
const said = (p: Partial<PilotSaid> = {}): PilotSaid => ({
  look: LOOK,
  units: "degrees",
  cameras: { "observation.images.front": "a", "observation.images.camera2": "b" },
  fps: 30,
  steps: 100,
  task: "",
  floorMm: 10,
  ...p,
});
const POLICY: HwPolicy = { run: 1, running: true, thinking: false, approaching: false, blocked: null, ended: null, report: null };

describe("which camera is which", () => {
  it("offers the cameras being read, by the name they have in Record", () => {
    const picks: RecPick[] = [
      { id: "a", name: "front", format },
      { id: "off", name: "wrist", format },
    ];
    const feeds: RecFeed[] = [{ id: "a", name: null, format, seq: 3, error: null }];
    expect(namedFeeds(picks, feeds)).toEqual([FEEDS[0]]);
  });

  // LeRobot #5118: a camera that is not there must never be filled by another by itself
  it("matches by name only, and leaves the rest to be said", () => {
    expect(matchCameras(LOOK.cameras, FEEDS, {})).toEqual({ "observation.images.front": "a" });
  });

  it("takes the person's word, as long as that camera is there", () => {
    const word = { "observation.images.front": "b", "observation.images.camera2": null };
    expect(matchCameras(LOOK.cameras, FEEDS, word)).toEqual(word);
    // the side camera is gone: front is the front one again
    expect(matchCameras(LOOK.cameras, FEEDS.slice(0, 1), word)).toEqual({
      "observation.images.front": "a",
      "observation.images.camera2": null,
    });
  });
});

describe("how it is to be run", () => {
  it("is all said, or names what is not", () => {
    expect(termsOf(said())).toMatchObject({ units: "degrees", fps: 30, cameras: [{ id: "a" }, { id: "b" }] });
    expect(termsOf(said({ cameras: { "observation.images.front": "a" } }))).toContain('"wrist"');
    expect(termsOf(said({ units: null }))).toContain("degrees");
    expect(termsOf(said({ fps: null }))).toContain("actions a second");
    expect(termsOf(said({ steps: null }))).toContain("1 to 100");
    const vla = { ...LOOK, takesTask: true };
    expect(termsOf(said({ look: vla, task: " " }))).toContain("task");
    expect(termsOf(said({ look: vla, task: " pick " }))).toMatchObject({ task: "pick" });
  });

  it("is refused for the first reason there is", () => {
    const terms = termsOf(said());
    const ok = { loaded: true, terms, findings: [], moveBlocked: null };
    expect(runBlocker(ok)).toBeNull();
    expect(runBlocker({ ...ok, loaded: false })).toContain("load");
    expect(runBlocker({ ...ok, terms: "say the task" })).toBe("say the task");
    expect(runBlocker({ ...ok, moveBlocked: "turn the torque on" })).toBe("turn the torque on");
    const finding = (severity: "error" | "warning") => ({ code: "F008", severity, message: "another size" });
    expect(runBlocker({ ...ok, findings: [finding("warning")] })).toBeNull();
    expect(runBlocker({ ...ok, findings: [finding("error")] })).toBe("another size");
  });

  it("counts only whole numbers in range", () => {
    expect(wholeNumber("30", 1, 100)).toBe(30);
    for (const t of ["", " ", "0", "101", "2.5", "x", "-3"]) expect(wholeNumber(t, 1, 100)).toBeNull();
  });
});

describe("what is said of it", () => {
  it("names what it was trained on", () => {
    expect(lookLine(LOOK)).toBe("100 actions an answer · trained on someone/pick · 100,000 steps");
    expect(lookLine({ ...LOOK, chunk: 1, trainedOn: null, trainSteps: null })).toBe("1 action an answer");
  });

  it("says what the arm is doing, the reason it stands first", () => {
    expect(pilotLine(POLICY).text).toBe("it drives the arm");
    expect(pilotLine({ ...POLICY, thinking: true }).text).toContain("thinks");
    expect(pilotLine({ ...POLICY, approaching: true }).text).toContain("slowly");
    const blocked = { ...POLICY, approaching: true, blocked: "the policy takes gripper_link below the surface" };
    expect(pilotLine(blocked)).toMatchObject({ tone: "warn", text: expect.stringContaining("below the surface") });
    const ended = { ...POLICY, running: false, ended: "policy: its front camera: no picture for 0.5 s" };
    expect(pilotLine(ended)).toMatchObject({ tone: "danger", text: expect.stringContaining("front camera") });
  });

  it("reports only what went another way than it meant", () => {
    const r: PilotReport = { time: 20, waited: 0, blocked: 0, slowed: 0.05, answers: 6, slowest: 0.214, heldBack: [0, 0, 0, 0, 0, 0], outside: [0, 0, 0, 0, 0, 0.1], still: false };
    expect(reportLines(r)).toEqual(["20.0 s: 6 answers, the slowest 0.21 s"]);
    const bad = reportLines({ ...r, waited: 3, blocked: 1, slowed: 2, heldBack: [0, 1.5, 0, 0, 0, 0], outside: [0, 0, 0, 0, 0, 4] });
    expect(bad).toHaveLength(6);
    expect(bad[4]).toBe("shoulder_lift was held at its limit for 1.5 s");
    expect(bad[5]).toBe("gripper was for 4.0 s where it never was in training");
    expect(reportLines({ ...r, still: true })[1]).toContain("the arm hardly moved");
    expect(reportLines({ ...r, answers: 0 })).toEqual([]);
  });

  // (the same table as how_long_it_stands_between_answers in caliper-policy's play.rs, which
  // plays them)
  it.each([
    [100, 100, 0.02, 0],
    [50, 50, 0.25, 0],
    [50, 50, 0.7, 0],
    [50, 50, 1.0, 1.0],
    [50, 50, 1.9, 1.9],
    [50, 10, 1.0, 0.18],
    [100, 1, 2.0, 0.35],
    [15, 8, 0.1, 0],
    [15, 8, 0.23, 0.03],
    [15, 8, 0.44, 0.24],
    [15, 8, 2.15, 1.95],
  ])("knows how long the arm stands: %i actions, again after %i, %f s", (chunk, steps, takes, pause) => {
    expect(pauseOf(chunk, steps, 30, takes)).toBeCloseTo(pause, 1);
  });

  it("says beforehand that the arm will stand between answers", () => {
    const smolvla = { ...LOOK, chunk: 50, steps: 50 };
    expect(slowLine(smolvla, 250, 30, null)).toBeNull();
    expect(slowLine(smolvla, 1000, 30, null)).toBe(
      "An answer takes 1.0 s here and is 1.7 s of motion: the arm will stand for about 1.0 s after each. A faster GPU helps.",
    );
    // it depends on what is set
    expect(slowLine(smolvla, 1000, 15, null)).toBeNull();
    expect(slowLine(smolvla, 1000, 30, 10)).toMatch(/about 0\.2 s/);
    const diffusion = { ...LOOK, kind: "diffusion", chunk: 15, steps: 8 };
    expect(slowLine(diffusion, 230, 30, null)).toBeNull();
    expect(slowLine(diffusion, 440, null, null)).toMatch(/0\.4 s here and is 0\.5 s.*about 0\.2 s.*DDIM/);
  });

  it("calls a Python by its environment", () => {
    expect(pythonName("/home/me/lerobot/.venv/bin/python")).toBe("lerobot/.venv");
    expect(pythonName("/opt/miniforge3/envs/lerobot/bin/python3.12")).toBe("envs/lerobot");
    expect(pythonName("C:\\lerobot\\.venv\\Scripts\\python.exe")).toBe("lerobot/.venv");
    expect(pythonName("/usr/bin/python3")).toBe("usr");
    expect(pythonName("python3")).toBe("python3");
  });

  it("drives the arm only while Run is held", () => {
    const hw: HwInfo = hwInfoFromConnect(1, "virtual");
    expect(isPiloted(null) || isPiloted(hw)).toBe(false);
    expect(isPiloted({ ...hw, policy: POLICY })).toBe(true);
    expect(isPiloted({ ...hw, policy: { ...POLICY, running: false } })).toBe(false);
  });
});
