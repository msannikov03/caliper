import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SO101_JOINTS } from "../hw/hw";

// a plain object the mocked store reads from; each test sets what it needs
const S: Record<string, unknown> = {};
const setJoint = vi.fn();
vi.mock("../store", () => {
  const useStore = (sel: (s: Record<string, unknown>) => unknown) => sel(S);
  useStore.getState = () => S;
  return { useStore };
});

import { Deck, nudgeJoint } from "./Deck";

function reset() {
  for (const k of Object.keys(S)) delete S[k];
  setJoint.mockClear();
  Object.assign(S, {
    robot: {
      name: "so101",
      ndof: 6,
      jointNames: SO101_JOINTS,
      jointKinds: SO101_JOINTS.map(() => "revolute"),
      limits: SO101_JOINTS.map(() => [-2, 2]),
    },
    q: [0, 0, 0, 0, 0, 0],
    mode: "jog",
    playing: false,
    live: null,
    liveTarget: [],
    liveJoint: 0,
    hw: null,
    hwConnecting: false,
    poses: [],
    savePose: vi.fn(),
    toggleGripper: vi.fn(),
    setJoint,
    selectLiveJoint: vi.fn(),
  });
}

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  reset();
  host = document.createElement("div");
  document.body.appendChild(host);
  root = createRoot(host);
});
afterEach(() => {
  act(() => root.unmount());
  host.remove();
});

const render = () => act(() => root.render(<Deck />));
const home = () => host.querySelector('button[title^="all joints to zero"]');
const nudges = () => [...host.querySelectorAll<HTMLButtonElement>('button[aria-label$=": step up"]')];
const saveBtn = () => [...host.querySelectorAll("button")].find((b) => b.textContent?.includes("Save pose"));

describe("the deck with an arm connected", () => {
  it("with no arm, the bars edit and Home is there", () => {
    render();
    expect(home()).not.toBeNull();
    expect(nudges()).toHaveLength(6);
    expect(nudges().every((b) => !b.disabled)).toBe(true);
    expect(saveBtn()).toBeDefined();
  });

  it("a connected arm locks the bars and takes Home away, and its pose can still be saved", () => {
    S.hw = { sessionId: 1 };
    render();
    expect(home()).toBeNull();
    expect(nudges()).toHaveLength(6);
    expect(nudges().every((b) => b.disabled)).toBe(true);
    expect(host.querySelector(".deck-bars [data-locked]")).not.toBeNull();
    expect(saveBtn()).toBeDefined();
  });

  it("an arm being connected already owns the pose", () => {
    S.hwConnecting = true;
    render();
    expect(home()).toBeNull();
    expect(nudges().every((b) => b.disabled)).toBe(true);
  });

  it("no way in edits a joint while an arm owns the pose (keys, a held nudge)", () => {
    nudgeJoint(1, 1);
    expect(setJoint).toHaveBeenCalledTimes(1);
    S.hw = { sessionId: 1 };
    nudgeJoint(1, 1);
    S.hw = null;
    S.hwConnecting = true;
    nudgeJoint(1, -1);
    expect(setJoint).toHaveBeenCalledTimes(1);
  });
});
