import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// a plain object the mocked store reads from; each test sets what it needs
const S: Record<string, unknown> = {};
vi.mock("../store", () => {
  const useStore = (sel: (s: Record<string, unknown>) => unknown) => sel(S);
  useStore.getState = () => S;
  return { useStore };
});

import { CartPad } from "./CartPad";

const TOOL = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0.2, 0, 0.1, 1];
const ARM = {
  sessionId: 1,
  seen: true,
  link: "arm",
  holding: true,
  enabled: true,
  estopped: false,
  check: null,
  motors: [],
  jog: { speedDeg: 30, latched: null, joint: null, target: null, run: null },
};

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  vi.useFakeTimers();
  for (const k of Object.keys(S)) delete S[k];
  Object.assign(S, {
    robot: { name: "so101", ndof: 6, tip: 0, frames: [{ name: "moving_jaw" }] },
    frames: [TOOL],
    mode: "jog",
    playing: false,
    hw: null,
    hwConnecting: false,
    hwJogSpeed: 30,
    hwCartStart: vi.fn(),
    hwDragEnd: vi.fn(),
    solveIkGoverned: vi.fn(async () => {}),
  });
  host = document.createElement("div");
  document.body.appendChild(host);
  root = createRoot(host);
});
afterEach(() => {
  act(() => root.unmount());
  host.remove();
  vi.useRealTimers();
});

const render = () => act(() => root.render(<CartPad />));
// by comparison: jsdom's selector engine misses a "+" inside an attribute value
const btn = (label: string) =>
  [...host.querySelectorAll<HTMLButtonElement>("button")].find(
    (b) => b.getAttribute("aria-label") === `move the tool ${label}`,
  ) ?? null;
const fire = (el: EventTarget, type: string, init: MouseEventInit = {}) =>
  act(() => {
    el.dispatchEvent(new MouseEvent(type, { bubbles: true, button: 0, ...init }));
  });
const fn = (k: string) => S[k] as ReturnType<typeof vi.fn>;

describe("CartPad", () => {
  it("six buttons in Jog mode; none in another mode, in playback or with no robot", () => {
    render();
    expect(host.querySelectorAll("button.cart")).toHaveLength(6);
    for (const p of [{ mode: "motion" }, { playing: true }, { robot: null }]) {
      Object.assign(S, p);
      render();
      expect(host.querySelectorAll("button.cart"), JSON.stringify(p)).toHaveLength(0);
      Object.assign(S, { mode: "jog", playing: false, robot: { name: "so101", ndof: 6, tip: 0, frames: [{ name: "moving_jaw" }] } });
    }
  });

  it("with no arm: held, it poses the model along the axis (position first); let go, it stops", async () => {
    render();
    fire(btn("+z")!, "pointerdown");
    await act(() => vi.advanceTimersByTimeAsync(100));
    const calls = fn("solveIkGoverned").mock.calls;
    expect(calls).toHaveLength(2);
    expect(calls[1][0][14]).toBeCloseTo(0.1 + 0.005, 12);
    expect(calls[1][1]).toBe(false);
    expect(calls[1][2]).toEqual({ positionFirst: true });
    fire(btn("+z")!, "pointerup");
    await act(() => vi.advanceTimersByTimeAsync(300));
    expect(calls).toHaveLength(2);
    expect(fn("hwCartStart")).not.toHaveBeenCalled();
    expect(fn("hwDragEnd")).not.toHaveBeenCalled();
  });

  it("with an arm that can move: held, it is the arm's Cartesian jog; let go, the drag ends", () => {
    S.hw = { ...ARM };
    render();
    expect(btn("−y")!.title).toMatch(/the arm at the jog speed, gripper kept/);
    fire(btn("−y")!, "pointerdown");
    expect(fn("hwCartStart")).toHaveBeenCalledWith(1, -1, expect.any(Function));
    expect(fn("solveIkGoverned")).not.toHaveBeenCalled();
    // React's onPointerLeave comes from a pointerout to outside the button
    fire(btn("−y")!, "pointerout", { relatedTarget: document.body });
    expect(fn("hwDragEnd")).toHaveBeenCalledTimes(1);
    // ended: the button's own pointer-up after it is nothing more
    fire(btn("−y")!, "pointerup");
    expect(fn("hwDragEnd")).toHaveBeenCalledTimes(1);
  });

  it("ends only what it started: a pointer leaving a button mid-gizmo-drag ends nothing", () => {
    S.hw = { ...ARM };
    render();
    fire(btn("+x")!, "pointerout", { relatedTarget: document.body });
    fire(window, "pointerup");
    expect(fn("hwDragEnd")).not.toHaveBeenCalled();
  });

  it("an arm that cannot move: the buttons are off; one that stops mid-jog ends it", () => {
    S.hw = { ...ARM };
    render();
    fire(btn("+x")!, "pointerdown");
    expect(fn("hwCartStart")).toHaveBeenCalledTimes(1);
    S.hw = { ...ARM, enabled: false };
    render();
    expect(btn("+x")!.disabled).toBe(true);
    expect(fn("hwDragEnd")).toHaveBeenCalledTimes(1);
  });

  it("a let go anywhere, the window's focus or a hidden tab ends it; another mouse button never starts it", async () => {
    render();
    const hide = () =>
      act(() => {
        Object.defineProperty(document, "hidden", { value: true, configurable: true });
        document.dispatchEvent(new Event("visibilitychange"));
        delete (document as { hidden?: boolean }).hidden;
      });
    for (const end of [
      () => fire(window, "pointerup"),
      () => fire(window, "pointercancel"),
      () => fire(window, "blur"),
      hide,
    ]) {
      fire(btn("+x")!, "pointerdown");
      end();
      await act(() => vi.advanceTimersByTimeAsync(300));
      expect(fn("solveIkGoverned")).not.toHaveBeenCalled();
    }
    fire(btn("+z")!, "pointerdown", { button: 2 });
    await act(() => vi.advanceTimersByTimeAsync(300));
    expect(fn("solveIkGoverned")).not.toHaveBeenCalled();
  });

  it("an arm taking the pose mid-press ends the model's jog; it does not come back with the arm gone", async () => {
    render();
    fire(btn("+z")!, "pointerdown");
    await act(() => vi.advanceTimersByTimeAsync(100));
    const n = fn("solveIkGoverned").mock.calls.length;
    expect(n).toBeGreaterThan(0);
    S.hw = { ...ARM };
    render();
    await act(() => vi.advanceTimersByTimeAsync(300));
    S.hw = null;
    render();
    await act(() => vi.advanceTimersByTimeAsync(300));
    expect(fn("solveIkGoverned").mock.calls).toHaveLength(n);
    expect(fn("hwDragEnd")).not.toHaveBeenCalled();
  });

  it("the slice ending the arm's jog on its own (Stop, a let go it saw) frees the pad", () => {
    S.hw = { ...ARM };
    render();
    fire(btn("+x")!, "pointerdown");
    const onEnd = fn("hwCartStart").mock.calls[0][2] as () => void;
    act(() => onEnd());
    fire(btn("+x")!, "pointerout", { relatedTarget: document.body });
    expect(fn("hwDragEnd")).not.toHaveBeenCalled();
  });
});
