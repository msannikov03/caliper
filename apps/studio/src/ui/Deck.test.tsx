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

describe("going to a pose on a real arm (hold-to-run)", () => {
  const move = vi.fn(async () => true);
  const release = vi.fn();
  const plan = vi.fn();
  const pose = { name: "pick", q: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6] };
  const arm = {
    sessionId: 1,
    seen: true,
    link: "arm",
    holding: true,
    enabled: true,
    estopped: false,
    check: null,
    motors: [] as { torqueOn: boolean | null }[],
    jog: { speedDeg: 30, latched: null, joint: null, target: null, run: null } as Record<string, unknown>,
  };
  beforeEach(() => {
    move.mockClear();
    release.mockClear();
    plan.mockClear();
    Object.assign(S, {
      mode: "motion",
      poses: [pose],
      hw: { ...arm },
      hwMovePress: move,
      hwJogRelease: release,
      planMoveToPose: plan,
      planMoveJ: plan,
      deletePose: vi.fn(),
      lastPlan: null,
    });
  });
  const btn = (label: string) => host.querySelector<HTMLButtonElement>(`button[aria-label="${label}"]`);
  const fire = (el: Element, type: string, init: MouseEventInit = {}) =>
    act(() => {
      el.dispatchEvent(new MouseEvent(type, { bubbles: true, button: 0, ...init }));
    });
  const hint = () => host.querySelector(".deck-hint")?.textContent ?? "";

  it("held, Go to sends the pose with one hold; let go, that hold is released; Go home sends zeros", () => {
    render();
    expect(hint()).toMatch(/hold Go.*not checked for collisions.*the gripper stays/);
    fire(btn("go to pick")!, "pointerdown");
    expect(move).toHaveBeenCalledTimes(1);
    const [hold, q] = move.mock.calls[0] as unknown as [number, number[]];
    expect(q).toEqual(pose.q);
    fire(btn("go to pick")!, "pointerup");
    expect(release).toHaveBeenCalledWith(hold);
    fire(btn("go home")!, "pointerdown");
    expect((move.mock.calls[1] as unknown as [number, number[]])[1]).toEqual([0, 0, 0, 0, 0, 0]);
    fire(btn("go home")!, "pointerup");
    expect(plan).not.toHaveBeenCalled();
    expect([...host.querySelectorAll("button")].some((b) => /Move to|Plan to home/.test(b.textContent ?? ""))).toBe(false);
  });

  it("a pose saved again under its name: Go sends the new joints", () => {
    render();
    S.poses = [{ name: "pick", q: [1, 1, 1, 1, 1, 1] }];
    render();
    fire(btn("go to pick")!, "pointerdown");
    expect((move.mock.calls[0] as unknown as [number, number[]])[1]).toEqual([1, 1, 1, 1, 1, 1]);
    fire(btn("go to pick")!, "pointerup");
  });

  it("an arm that cannot move now: Go is there but off, and the deck says why", () => {
    const cases: [Record<string, unknown>, RegExp][] = [
      [{ enabled: false }, /turn the torque on/],
      [{ holding: false }, /turn the torque on/],
      [{ estopped: true, enabled: false }, /Stop is latched/],
      [{ check: { final: false }, enabled: false }, /calibration check/],
      [{ link: "uncalibrated", jog: null }, /calibrate the arm/],
      [{ jog: { ...arm.jog, latched: "joint 3 is 12.0° from where it was sent" }, enabled: false }, /^joint 3 is 12\.0°.*Clear it in Jog/],
      [{ jog: null, notice: "jogging is off: no range" }, /^jogging is off/],
      [{ seen: false }, /not read yet/],
    ];
    for (const [p, why] of cases) {
      S.hw = { ...arm, ...p };
      render();
      expect(btn("go to pick"), JSON.stringify(p)).toHaveProperty("disabled", true);
      expect(btn("go home")).toHaveProperty("disabled", true);
      expect(hint(), JSON.stringify(p)).toMatch(why);
    }
  });

  it("Stop (or anything that takes the move away) while held ends the hold", () => {
    render();
    fire(btn("go to pick")!, "pointerdown");
    S.hw = { ...arm, estopped: true };
    render();
    expect(release).toHaveBeenCalledTimes(1);
  });

  it("with no arm, a pose is planned to, not driven", () => {
    S.hw = null;
    render();
    expect(btn("go to pick")).toBeNull();
    const moveTo = [...host.querySelectorAll("button")].find((b) => b.textContent?.includes("Move to"))!;
    fire(moveTo, "click");
    expect(plan).toHaveBeenCalledWith("pick");
    expect(move).not.toHaveBeenCalled();
  });

  it("a held go-to says where it is, and which joints stop short", () => {
    S.hw = { ...arm, jog: { ...arm.jog, target: { arrived: false, short: [1] } } };
    render();
    expect(hint()).toBe("shoulder_lift stops short: past the arm's range");
    S.hw = { ...arm, jog: { ...arm.jog, target: { arrived: true, short: [] } } };
    render();
    expect(hint()).toBe("there · let go");
  });
});

describe("jogging a real arm (hold-to-run)", () => {
  const press = vi.fn(async (_h: number, _i: number, _d: number) => true);
  const release = vi.fn((_h: number) => {});
  const setSpeed = vi.fn(async (_v: number) => {});
  const holdingArm = {
    sessionId: 1,
    seen: true,
    link: "arm",
    holding: true,
    enabled: true,
    estopped: false,
    check: null,
    motors: [] as { torqueOn: boolean | null }[],
    jog: { speedDeg: 30, latched: null } as null | { speedDeg: number; latched: string | null; joint?: number | null },
  };
  beforeEach(() => {
    press.mockClear();
    press.mockImplementation(async () => true);
    release.mockClear();
    setSpeed.mockClear();
    Object.assign(S, {
      hw: { ...holdingArm },
      hwBusy: false,
      hwJogSpeed: 30,
      hwJogPress: press,
      hwJogRelease: release,
      hwSetJogSpeed: setSpeed,
    });
  });
  const ups = () => [...host.querySelectorAll<HTMLButtonElement>('button[aria-label$=": turn up"]')];
  const fire = (el: Element, type: string, init: MouseEventInit = {}) =>
    act(() => {
      el.dispatchEvent(new MouseEvent(type, { bubbles: true, button: 0, ...init }));
    });
  const key = (el: Element, type: string, k: string, repeat = false) =>
    act(() => {
      el.dispatchEvent(new KeyboardEvent(type, { bubbles: true, key: k, repeat }));
    });

  it("a latched jog says why and offers Clear instead of jogging", () => {
    const clear = vi.fn(async () => {});
    Object.assign(S, {
      hwJogClear: clear,
      hw: { ...holdingArm, enabled: false, jog: { speedDeg: 30, latched: "joint 3 is 12.0° from where it was sent", joint: null } },
    });
    render();
    expect(host.querySelector(".deck-title")?.textContent).toBe("Jogging stopped");
    expect(host.querySelector(".deck-latch")?.textContent).toContain("joint 3 is 12.0°");
    expect(host.querySelector(".deck-speed")).toBeNull();
    fire(ups()[0] ?? host, "pointerdown");
    expect(press).not.toHaveBeenCalled();
    const btn = [...host.querySelectorAll<HTMLButtonElement>("button")].find((b) => b.textContent === "Clear")!;
    fire(btn, "click");
    expect(clear).toHaveBeenCalledTimes(1);
  });

  it("a latch is not shown as holding the arm once it is limp, stopped or checked", () => {
    const latched = { speedDeg: 30, latched: "joint 3 is 12.0° from where it was sent", joint: null };
    for (const p of [{ holding: false }, { estopped: true }, { check: { final: false, rows: [], error: null } }]) {
      S.hw = { ...holdingArm, enabled: false, jog: latched, ...p };
      render();
      expect(host.querySelector(".deck-latch"), JSON.stringify(p)).toBeNull();
      expect([...host.querySelectorAll("button")].some((b) => b.textContent === "Clear")).toBe(false);
    }
  });

  it("jogs only under this session's torque on, with nothing stopping it", () => {
    const off: object[] = [
      { enabled: false },
      { holding: false },
      { estopped: true },
      { check: { final: false, rows: [], error: null } },
      { link: "uncalibrated" },
      { seen: false },
      { jog: { speedDeg: 30, latched: "x", joint: null } },
      // no gate (it could not be made): every press would be refused
      { jog: null },
    ];
    for (const p of off) {
      S.hw = { ...holdingArm, ...p };
      render();
      expect(host.querySelector(".deck-speed"), JSON.stringify(p)).toBeNull();
    }
    S.hw = { ...holdingArm, jog: { speedDeg: 30, latched: null, joint: 2 } };
    render();
    expect(host.querySelector(".deck-speed")).not.toBeNull();
  });

  it("held, a joint turns; let go, the same hold is released; the track stays locked", () => {
    render();
    expect(ups()).toHaveLength(6);
    expect(nudges()).toHaveLength(0);
    fire(ups()[2], "pointerdown");
    expect(press).toHaveBeenCalledTimes(1);
    const [hold, joint, dir] = press.mock.calls[0];
    expect([joint, dir]).toEqual([2, 1]);
    fire(ups()[2], "pointerup");
    expect(release).toHaveBeenCalledWith(hold);
    expect(host.querySelector(".deck-bars [data-locked]")).not.toBeNull();
    expect(host.querySelector('[aria-label$="value in rad"]')).toHaveProperty("disabled", true);
  });

  it("leaving the button, a pointer let go anywhere, the window's focus or a hidden tab end the hold", () => {
    render();
    const ends: (() => void)[] = [
      // React's onPointerLeave comes from a pointerout to outside the button
      () => fire(ups()[0], "pointerout", { relatedTarget: document.body }),
      () => act(() => void window.dispatchEvent(new MouseEvent("pointerup"))),
      () => act(() => void window.dispatchEvent(new Event("blur"))),
      () => {
        Object.defineProperty(document, "hidden", { configurable: true, get: () => true });
        act(() => void document.dispatchEvent(new Event("visibilitychange")));
        Object.defineProperty(document, "hidden", { configurable: true, get: () => false });
      },
    ];
    for (const [k, end] of ends.entries()) {
      fire(ups()[0], "pointerdown");
      end();
      expect(release, `way ${k}`).toHaveBeenCalledTimes(k + 1);
    }
  });

  it("the buttons going away (Stop) end the hold", () => {
    render();
    fire(ups()[4], "pointerdown");
    S.hw = { ...holdingArm, estopped: true };
    render();
    expect(release).toHaveBeenCalledTimes(1);
    expect(ups()).toHaveLength(0);
  });

  it("a press the session refuses ends the hold", async () => {
    press.mockImplementation(async () => false);
    render();
    fire(ups()[1], "pointerdown");
    await act(async () => {});
    expect(release).toHaveBeenCalledTimes(1);
  });

  it("Space held turns the joint once per hold (auto-repeat is not a new hold); let go, it stops", () => {
    render();
    key(ups()[3], "keydown", " ");
    key(ups()[3], "keydown", " ", true);
    expect(press).toHaveBeenCalledTimes(1);
    key(ups()[3], "keyup", " ");
    expect(release).toHaveBeenCalledTimes(1);
    key(ups()[3], "keydown", "a");
    expect(press).toHaveBeenCalledTimes(1);
  });

  it("a key still held after the session refused it starts no new hold; only a new press does", async () => {
    press.mockImplementation(async () => false);
    render();
    key(ups()[3], "keydown", " ");
    await act(async () => {});
    expect(release).toHaveBeenCalledTimes(1);
    key(ups()[3], "keydown", " ", true);
    expect(press).toHaveBeenCalledTimes(1);
  });

  it("only the main button holds", () => {
    render();
    fire(ups()[0], "pointerdown", { button: 2 });
    expect(press).not.toHaveBeenCalled();
  });

  it("only a calibrated arm that holds, not stopped and not checking, is jogged", () => {
    for (const hw of [
      { ...holdingArm, holding: false },
      { ...holdingArm, estopped: true },
      { ...holdingArm, check: { final: false } },
      { ...holdingArm, link: "uncalibrated" },
      { ...holdingArm, seen: false },
    ]) {
      S.hw = hw;
      render();
      expect(ups()).toHaveLength(0);
      expect(nudges().every((b) => b.disabled)).toBe(true);
      expect(host.querySelector(".deck-speed")).toBeNull();
    }
  });

  it("the speed goes to the session when the slider is let go", () => {
    render();
    const slider = host.querySelector<HTMLInputElement>('.deck-speed input[type="range"]')!;
    expect(host.querySelector(".deck-speed")?.textContent).toContain("30°/s");
    act(() => {
      const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
      set.call(slider, "45");
      slider.dispatchEvent(new Event("input", { bubbles: true }));
    });
    expect(host.querySelector(".deck-speed")?.textContent).toContain("45°/s");
    expect(setSpeed).not.toHaveBeenCalled();
    fire(slider, "pointerup");
    expect(setSpeed).toHaveBeenCalledWith(45);
  });

  const drag = (to: string) => {
    const slider = host.querySelector<HTMLInputElement>('.deck-speed input[type="range"]')!;
    act(() => {
      const set = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!;
      set.call(slider, to);
      slider.dispatchEvent(new Event("input", { bubbles: true }));
    });
    return slider;
  };

  it("a slider let go off itself is sent too, once, however many ways it ends", async () => {
    render();
    const slider = drag("10");
    act(() => void window.dispatchEvent(new MouseEvent("pointerup")));
    act(() => void slider.dispatchEvent(new FocusEvent("focusout", { bubbles: true })));
    await act(async () => {});
    act(() => void window.dispatchEvent(new MouseEvent("pointerup")));
    expect(setSpeed).toHaveBeenCalledTimes(1);
    expect(setSpeed).toHaveBeenCalledWith(10);
  });

  it("a drag the slider was disabled in is dropped: the session's speed shows, nothing is sent", () => {
    render();
    drag("80");
    expect(host.querySelector(".deck-speed")?.textContent).toContain("80°/s");
    S.hwBusy = true;
    render();
    expect(host.querySelector(".deck-speed")?.textContent).toContain("30°/s");
    act(() => void window.dispatchEvent(new MouseEvent("pointerup")));
    expect(setSpeed).not.toHaveBeenCalled();
  });

  it("a context menu, another button or a cancelled pointer anywhere ends the hold", () => {
    render();
    const ends: (() => void)[] = [
      () => fire(ups()[0], "contextmenu"),
      () => fire(ups()[0], "pointerdown", { button: 2 }),
      () => act(() => void window.dispatchEvent(new MouseEvent("pointercancel"))),
    ];
    for (const [k, end] of ends.entries()) {
      fire(ups()[0], "pointerdown");
      end();
      expect(release, `way ${k}`).toHaveBeenCalledTimes(k + 1);
    }
  });
});
