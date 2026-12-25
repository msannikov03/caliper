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

// the chart draws with uPlot (no canvas here): what it is given is the test
vi.mock("../data/EpisodeChart", () => ({
  EpisodeChart: (p: { times: number[]; series: number[][]; labels: string[]; cursorT: number | null }) => (
    <div className="chart-stub" data-props={JSON.stringify(p)} />
  ),
}));

import { Deck, nudgeJoint, worstJoint } from "./Deck";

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

  // the graph's program, with an arm: Load while the graph is the one it ran
  // from (one View); otherwise why not, said on the card
  it("the graph's program is a card among the poses: Load it, or why not", async () => {
    const { graphKey } = await import("../graph/program");
    const load = vi.fn();
    const G = { duration: 2.345, kind: "graph", q: [[0, 0, 0, 0, 0, 0]] };
    const key = graphKey([], [], "so101");
    Object.assign(S, { graphNodes: [], graphEdges: [], loadGraphProgram: load, graphProgram: null });
    render();
    expect(host.querySelector(".program-card")).toBeNull(); // no graph ran
    S.graphProgram = { traj: G, key, views: 1 };
    render();
    const card = () => host.querySelector(".program-card")!;
    const loadBtn = () => [...card().querySelectorAll("button")].find((b) => b.textContent === "Load")!;
    expect(card().textContent).toContain("graph program2.3 s");
    expect(loadBtn().disabled).toBe(false);
    act(() => loadBtn().click());
    expect(load).toHaveBeenCalledTimes(1);
    // two Views: which clip runs is not said
    S.graphProgram = { traj: G, key, views: 2 };
    render();
    expect(card().textContent).toContain("needs one View");
    expect(loadBtn().disabled).toBe(true);
    expect(loadBtn().title).toMatch(/exactly one View/);
    // the graph edited since it ran
    S.graphProgram = { traj: G, key: graphKey([], [], "other"), views: 1 };
    render();
    expect(card().textContent).toContain("changed: run it again");
    expect(loadBtn().disabled).toBe(true);
    // no arm: no card (a program runs on the arm; Graph plays it)
    S.graphProgram = { traj: G, key, views: 1 };
    S.hw = null;
    render();
    expect(host.querySelector(".program-card")).toBeNull();
  });

  it("held, Go to sends the pose with one hold; let go, that hold is released; Go home sends zeros", () => {
    render();
    expect(hint()).toMatch(/hold Go.*unchecked.*Plan.*checked for collisions.*Go and Plan leave the gripper as it is/);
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

  it("with the arm read, Plan plans a checked move to the pose or home; until then it is off", () => {
    render();
    const planBtn = () => [...host.querySelectorAll<HTMLButtonElement>(".pose-card button")].find((b) => b.textContent === "Plan")!;
    const planHome = () => [...host.querySelectorAll<HTMLButtonElement>("button")].find((b) => b.textContent === "Plan home")!;
    act(() => planBtn().click());
    expect(plan).toHaveBeenCalledWith("pick");
    act(() => planHome().click());
    expect(plan).toHaveBeenLastCalledWith([0, 0, 0, 0, 0, 0]);
    // connected but not read as an arm yet (no jog): nothing to plan from
    S.hw = { ...arm, jog: null };
    render();
    expect(planBtn().disabled && planHome().disabled).toBe(true);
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
      // holding, but not turned on since a Stop or the connect: off, then on
      [{ enabled: false }, /not turned on since a Stop.*Torque off, then on/],
      // held as this app left it: Torque on takes it over, as the Arm card says
      [{ enabled: false, keepsHold: true }, /not turned on since a Stop.*Torque on in the Arm card takes the hold over/],
      [{ holding: false, enabled: false }, /^turn the torque on/],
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

  it("a latch whose hold is tried again, or with a motor let go, is not said to hold the arm", () => {
    const why = "joint 1 is 12.0° from where it was sent";
    const cases: [boolean | undefined, string, string][] = [
      [undefined, why, `${why} · held where it is`],
      [true, why, `${why} · held where it is`],
      [false, `${why}; holding it failed (no answer): trying again`, `${why}; holding it failed (no answer): trying again`],
      [false, "joint 1 (shoulder_pan) reports an overload", "joint 1 (shoulder_pan) reports an overload · a motor let go"],
    ];
    for (const [held, latched, said] of cases) {
      S.hw = { ...holdingArm, enabled: false, jog: { speedDeg: 30, latched, held, joint: null } };
      render();
      expect(host.querySelector(".deck-latch")?.textContent, String(held)).toBe(said);
    }
  });

  it("a latch is not shown under a Stop or a check, which say so themselves", () => {
    const latched = { speedDeg: 30, latched: "joint 3 is 12.0° from where it was sent", joint: null };
    for (const p of [{ estopped: true }, { check: { final: false, rows: [], error: null } }]) {
      S.hw = { ...holdingArm, enabled: false, jog: latched, ...p };
      render();
      expect(host.querySelector(".deck-latch"), JSON.stringify(p)).toBeNull();
      expect([...host.querySelectorAll("button")].some((b) => b.textContent === "Clear")).toBe(false);
    }
  });

  // limp (a torque off, or a reconnect to a limp arm): a press is told to
  // clear it first, so Clear is there, and the arm is not said to be held
  it("a latch on a limp arm is shown with its Clear, and says the torque is off", () => {
    const clear = vi.fn(async () => {});
    const why = "joint 3 is 12.0° from where it was sent";
    for (const held of [undefined, true, false]) {
      Object.assign(S, {
        hwJogClear: clear,
        hw: { ...holdingArm, enabled: false, holding: false, jog: { speedDeg: 30, latched: why, held, joint: null } },
      });
      render();
      expect(host.querySelector(".deck-latch")?.textContent, String(held)).toBe(`${why} · the torque is off`);
    }
    const btn = [...host.querySelectorAll<HTMLButtonElement>("button")].find((b) => b.textContent === "Clear")!;
    fire(btn, "click");
    expect(clear).toHaveBeenCalledTimes(1);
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

  // the gripper's own button squeezes no harder than the grip: it is set here too
  it("the grip is beside the speed while the arm is jogged", () => {
    Object.assign(S, { hwGrip: 7 });
    render();
    expect(host.querySelector<HTMLInputElement>('.deck-head input[aria-label="grip, degrees"]')!.value).toBe("7");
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

  // its own request makes the app busy: a disabled slider would lose the
  // focus, and the arrow keys with it
  it("the slider stays on (and focused) while its own speed goes out; a step made meanwhile is sent after", async () => {
    let done: () => void = () => {};
    setSpeed.mockImplementation(() => new Promise<void>((ok) => (done = ok)));
    render();
    const slider = drag("45");
    slider.focus();
    expect(document.activeElement).toBe(slider);
    act(() => void slider.dispatchEvent(new KeyboardEvent("keyup", { key: "ArrowRight", bubbles: true })));
    expect(setSpeed).toHaveBeenCalledWith(45);
    S.hwBusy = true;
    render();
    expect(slider.disabled).toBe(false);
    expect(document.activeElement).toBe(slider);
    drag("50");
    act(() => void slider.dispatchEvent(new KeyboardEvent("keyup", { key: "ArrowRight", bubbles: true })));
    expect(setSpeed).toHaveBeenCalledTimes(1);
    S.hwBusy = false;
    await act(async () => done());
    expect(setSpeed).toHaveBeenCalledTimes(2);
    expect(setSpeed).toHaveBeenLastCalledWith(50);
    setSpeed.mockImplementation(async () => {});
  });

  // a value passed over on the way was sent (Codex 11 Dec): dragged on
  // while one went out, the next goes when let go, as it is then
  it("dragged on while its speed goes out, nothing more is sent until let go", async () => {
    let done: () => void = () => {};
    setSpeed.mockImplementation(() => new Promise<void>((ok) => (done = ok)));
    render();
    const slider = drag("45");
    fire(slider, "pointerup");
    expect(setSpeed).toHaveBeenCalledWith(45);
    drag("85");
    await act(async () => done());
    expect(setSpeed).toHaveBeenCalledTimes(1);
    drag("30");
    act(() => void window.dispatchEvent(new MouseEvent("pointerup")));
    await act(async () => done());
    expect(setSpeed).toHaveBeenCalledTimes(2);
    expect(setSpeed).toHaveBeenLastCalledWith(30);
    setSpeed.mockImplementation(async () => {});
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

/** what a plan drives: the arm, its gripper left alone */
const ARM_ONLY = [true, true, true, true, true, false];

describe("the Run bar (a plan run on the arm, hold-to-run)", () => {
  const press = vi.fn(async () => true);
  const release = vi.fn();
  const T = { duration: 0.4, dt: 0.02, ok: true };
  const run = (p: Record<string, unknown> = {}) => ({ id: 3, t: 0, duration: 2, running: false, peak: 1, ...p });
  const arm = (r: unknown) => ({
    sessionId: 1,
    seen: true,
    link: "arm",
    holding: true,
    enabled: true,
    estopped: false,
    check: null,
    motors: [],
    notice: null,
    jog: { speedDeg: 30, latched: null, joint: null, target: null, run: r },
  });
  beforeEach(() => {
    press.mockClear();
    release.mockClear();
    Object.assign(S, {
      mode: "motion",
      poses: [],
      traj: T,
      hwJogSpeed: 30,
      hw: arm(run()),
      hwRunPlan: { id: 3, traj: T, status: "ready", why: null, seen: true, refusal: null, drive: ARM_ONLY },
      hwRunPress: press,
      hwJogRelease: release,
      planMoveJ: vi.fn(),
      planMoveToPose: vi.fn(),
      deletePose: vi.fn(),
    });
  });
  const bar = () => host.querySelector(".run-bar");
  const note = () => host.querySelector(".run-note")?.textContent ?? "";
  const runBtn = () => host.querySelector<HTMLButtonElement>('button[aria-label="run the plan"]')!;
  const progress = () => Number(host.querySelector('[role="progressbar"]')?.getAttribute("aria-valuenow"));
  const fire = (el: Element, type: string) =>
    act(() => {
      el.dispatchEvent(new MouseEvent(type, { bubbles: true, button: 0 }));
    });

  it("Grip is there for a plan that drives the gripper, and only then", () => {
    const slider = () => host.querySelector<HTMLInputElement>('input[aria-label="grip, degrees"]');
    const set = vi.fn();
    Object.assign(S, { hwGrip: 5, hwSetGrip: set });
    S.hwRunPlan = { id: 3, traj: T, status: "ready", why: null, seen: true, refusal: null, drive: ARM_ONLY };
    render();
    expect(slider()).toBeNull();
    S.hwRunPlan = { id: 3, traj: T, status: "ready", why: null, seen: true, refusal: null, drive: ARM_ONLY.map(() => true) };
    render();
    expect(slider()!.value).toBe("5");
    act(() => {
      Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")!.set!.call(slider()!, "12");
      slider()!.dispatchEvent(new Event("input", { bubbles: true }));
    });
    expect(set).toHaveBeenCalledWith(12);
  });

  it("ready: how long it takes at the jog speed; held, Run presses for the plan; let go, released", () => {
    render();
    // 2 s of plan, its fastest joint 1 rad/s, run at 30°/s: 2 / 0.5236 = 3.8 s
    expect(note()).toBe("about 3.8 s, its fastest joint peaking at 30°/s · hold Run, let go to stop");
    expect(runBtn().disabled).toBe(false);
    fire(runBtn(), "pointerdown");
    expect(press).toHaveBeenCalledTimes(1);
    const hold = (press.mock.calls[0] as unknown as [number])[0];
    fire(runBtn(), "pointerup");
    expect(release).toHaveBeenCalledWith(hold);
  });

  it("the run's speed is set here (going to Jog for it would drop the plan)", () => {
    S.hwBusy = false;
    render();
    const slider = host.querySelector<HTMLInputElement>('.run-bar input[aria-label="jog speed, degrees per second"]');
    expect(slider?.value).toBe("30");
  });

  it("running, stopped part way, done: progress from the arm's own clock", () => {
    S.hw = arm(run({ t: 1, running: true }));
    render();
    expect(note()).toBe("50% · 1.9 s left");
    expect(progress()).toBe(50);
    S.hw = arm(run({ t: 1 }));
    render();
    expect(note()).toBe("stopped at 50% · hold Run to go on");
    S.hw = arm(run({ t: 2 }));
    render();
    expect(note()).toMatch(/^done/);
    expect(progress()).toBe(100);
    expect(runBtn().disabled).toBe(true);
  });

  it("a plan no faster than its own timing: a slow plan runs in its time", () => {
    // fastest joint 0.1 rad/s, under the 30°/s jog speed: the plan's 2 s
    S.hw = arm(run({ peak: 0.1 }));
    render();
    // and its fastest joint peaks at its own 0.1 rad/s, not the 30°/s
    expect(note()).toBe("about 2.0 s, its fastest joint peaking at 5.7°/s · hold Run, let go to stop");
  });

  it("checking, refused (why), or dropped by the arm: Run is off", () => {
    S.hwRunPlan = { id: 3, traj: T, status: "checking", why: null, seen: false, refusal: null, drive: ARM_ONLY };
    render();
    expect(note()).toMatch(/checking its path/);
    expect(runBtn().disabled).toBe(true);
    const why = "the arm reads as touching itself where the plan starts (a and b): jog it clear, then plan again";
    S.hwRunPlan = { id: 3, traj: T, status: "refused", why, seen: false, refusal: null, drive: ARM_ONLY };
    render();
    expect(note()).toBe(why);
    expect(host.querySelector(".run-note.bad")).not.toBeNull();
    expect(runBtn().disabled).toBe(true);
    // ready here, but the arm holds another plan (or none): not this one to run
    S.hwRunPlan = { id: 3, traj: T, status: "ready", why: null, seen: true, refusal: null, drive: ARM_ONLY };
    S.hw = arm(run({ id: 4 }));
    render();
    expect(note()).toMatch(/no longer on the arm/);
    expect(runBtn().disabled).toBe(true);
  });

  it("a press refused says why in the bar, Run still there to try again", () => {
    const why = "the arm left the plan's path (joint 1 is 3.0° off): plan again";
    S.hwRunPlan = { id: 3, traj: T, status: "ready", why: null, seen: true, refusal: why, drive: ARM_ONLY };
    render();
    expect(note()).toBe(why);
    expect(host.querySelector(".run-note.bad")).not.toBeNull();
    expect(runBtn().disabled).toBe(false);
  });

  it("an arm that cannot move now: Run is off and says why, not \"hold Run\"", () => {
    S.hw = { ...arm(run()), enabled: false };
    render();
    expect(runBtn().disabled).toBe(true);
    // off means off: WebKitGTK delivers pointerdown to a disabled button
    fire(runBtn(), "pointerdown");
    act(() => {
      runBtn().dispatchEvent(new KeyboardEvent("keydown", { key: " ", bubbles: true, cancelable: true }));
    });
    expect(press).not.toHaveBeenCalled();
    expect(runBtn().title).toMatch(/Torque off, then on/);
    expect(note()).toMatch(/^the torque was not turned on/);
    S.hw = { ...arm(run({ t: 1 })), estopped: true, enabled: false };
    render();
    expect(note()).toBe("stopped at 50% · Stop is latched: clear it first");
  });

  // moved away (Go home) after a part run: said before a press, Run off
  // (pressed, it was refused with the same words, driven 11 Dec)
  it("a hold the session would refuse from where the arm is: Run is off, and the note says why", () => {
    const why = "the arm left the plan's path (joint 1 is 22.9° off it): plan again";
    S.hw = arm(run({ t: 1, off: why }));
    render();
    expect(runBtn().disabled).toBe(true);
    expect(note()).toBe(`stopped at 50% · ${why}`);
    // at the start, said alone
    const start = "the arm is not at the plan's start (joint 2 is 3.0° off it): plan from where it is";
    S.hw = arm(run({ t: 0, off: start }));
    render();
    expect(runBtn().disabled).toBe(true);
    expect(note()).toBe(`${start}, or plan to its start`);
    // back on it: on again
    S.hw = arm(run({ t: 1, off: null }));
    render();
    expect(runBtn().disabled).toBe(false);
    expect(note()).toBe("stopped at 50% · hold Run to go on");
  });

  const planTo = () => [...host.querySelectorAll<HTMLButtonElement>(".run-bar button")].find((b) => b.textContent === "Plan to its start");
  // a graph program runs from where the graph says: off its start, the way
  // there is planned (checked as any), the session's "plan from where it is" not said
  it("off a plan's start: the way there is planned, not driven straight", () => {
    const move = vi.fn(async () => true);
    const way = vi.fn(async () => {});
    const G = { ...T, kind: "graph", q: [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [0.2, 0.3, 0.4, 0.5, 0.6, 0.6]] };
    Object.assign(S, { traj: G, hwMovePress: move, planToStart: way });
    S.hwRunPlan = { id: 3, traj: G, status: "ready", why: null, seen: true, refusal: null, drive: ARM_ONLY };
    const off = "the arm is not at the plan's start (joint 2 is 13.0° off it): plan from where it is";
    S.hw = arm(run({ t: 0, off }));
    render();
    expect(runBtn().disabled).toBe(true);
    expect(note()).toBe("the arm is not at the plan's start (joint 2 is 13.0° off it): plan to its start first");
    act(() => planTo()!.click());
    expect(way).toHaveBeenCalledTimes(1);
    expect(move).not.toHaveBeenCalled();
    // none there: said, until the arm is at the start some other way
    S.hwRunPlan = { ...(S.hwRunPlan as object), refusal: "no way to its start: joint 2 would hit the table" };
    render();
    expect(note()).toBe("no way to its start: joint 2 would hit the table");
    S.hw = arm(run({ t: 0, off: null }));
    render();
    expect(runBtn().disabled).toBe(false);
    expect(note()).toContain("hold Run, let go to stop");
    expect(planTo()).toBeUndefined();
    // off at the gripper: the same
    S.hwRunPlan = { ...(S.hwRunPlan as object), refusal: null };
    const grip = "the arm is not at the plan's start (joint 6 is 9.0° off it): plan from where it is";
    S.hw = arm(run({ t: 0, off: grip }));
    render();
    expect(note()).toBe("the arm is not at the plan's start (joint 6 is 9.0° off it): plan to its start first");
    expect(planTo()).toBeDefined();
    // latched: nothing is offered before the Stop is cleared
    S.hw = { ...arm(run({ t: 0, off })), estopped: true };
    render();
    expect(planTo()).toBeUndefined();
    // a plan of Motion's, run again: the same offer
    S.hwRunPlan = { id: 3, traj: { ...G, kind: "moveJ" }, status: "ready", why: null, seen: true, refusal: null, drive: ARM_ONLY };
    S.traj = (S.hwRunPlan as { traj: unknown }).traj;
    S.hw = arm(run({ t: 0, off }));
    render();
    expect(note()).toBe(`${off}, or plan to its start`);
    expect(planTo()).toBeDefined();
    // Run is the last of the row: it does not move when the others go
    expect(host.querySelector(".run-head")!.lastElementChild!.textContent).toBe("Run");
  });

  it("the way to a start says where it leads, and goes back without moving", () => {
    const again = vi.fn(async () => {});
    const G = { ...T, kind: "graph" };
    const W = { ...T, q: [[0, 0, 0, 0, 0, 0.8], [0, 0, 0, 0, 0, 0.1]], then: G };
    Object.assign(S, { traj: W, loadPlanAgain: again });
    S.hwRunPlan = { id: 4, traj: W, status: "ready", why: null, seen: true, refusal: null, drive: ARM_ONLY };
    S.hw = arm({ ...run({ off: null }), id: 4 });
    render();
    expect(note()).toMatch(/s to the start of the program · hold Run, let go to stop/);
    // it opens the gripper, which may hold something
    const O = { ...W, q: [[0, 0, 0, 0, 0, 0.1], [0, 0, 0, 0, 0, 0.8]] };
    S.traj = O;
    S.hwRunPlan = { ...(S.hwRunPlan as object), traj: O };
    render();
    expect(note()).toContain("to the start of the program, the gripper opening on the way · hold Run");
    // said again half-way
    S.hw = arm({ ...run({ t: 0.5 }), id: 4 });
    render();
    expect(note()).toMatch(/^stopped at \d+% · hold Run to go on, the gripper opening on the way$/);
    S.hw = arm({ ...run({ off: null }), id: 4 });
    const back = [...host.querySelectorAll<HTMLButtonElement>(".run-bar button")].find((b) => b.textContent === "Back to the program")!;
    act(() => back.click());
    expect(again).toHaveBeenCalledTimes(1);
    S.hw = arm({ ...run({ t: 2 }), id: 4 });
    render();
    expect(note()).toBe("there · loading the program");
    S.hwRunPlan = { ...(S.hwRunPlan as object), status: "refused", why: "it meets the table" };
    render();
    expect(note()).toBe("the way to the start of the program: it meets the table");
  });

  it("a program's refusals in its own words: its start, the gripper, a start past a soft limit", () => {
    const G = { ...T, kind: "graph", q: [[0, 0, 0, 0, 0, 0], [0.1, 0, 0, 0, 0, 0]] };
    Object.assign(S, { traj: G, hwMovePress: vi.fn() });
    // a press refused off its start (a race: Run is off while it is): not "plan"
    const off = "the arm is not at the plan's start (joint 3 is 4.0° off it): plan from where it is";
    S.hwRunPlan = { id: 3, traj: G, status: "ready", why: null, seen: true, refusal: off, drive: ARM_ONLY };
    render();
    expect(note()).toBe("the arm is not at the plan's start (joint 3 is 4.0° off it): plan to its start first");
    // the session refused it at load: its start past a soft limit
    const past = "joint 2 reads -106.0°, past its soft limit at -103.1°: jog it inward (or Go to a pose), then plan again";
    S.hwRunPlan = { id: 3, traj: G, status: "refused", why: past, seen: false, refusal: null, drive: ARM_ONLY };
    render();
    expect(note()).toBe(
      "the program starts joint 2 at -106.0°, past its soft limit at -103.1°: set its start inside it in Graph, then run the graph again",
    );
    // a Motion plan: the session's words as they are
    S.hwRunPlan = { id: 3, traj: { ...G, kind: "moveJ" }, status: "refused", why: past, seen: false, refusal: null, drive: ARM_ONLY };
    S.traj = (S.hwRunPlan as { traj: unknown }).traj;
    render();
    expect(note()).toBe(past);
  });

  it("programWords: other words pass", async () => {
    const { programWords } = await import("./Deck");
    for (const t of ["the arm left the plan's path (joint 1 is 3.4° off it): plan again", "Stop is latched: clear it first", ""]) {
      expect(programWords(t)).toBe(t);
    }
  });

  it("an episode replayed: how long and how fast against its recording, the way to its start, its own words", () => {
    const way = vi.fn(async () => {});
    const start = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    const E = { ...T, kind: "replay", q: [start, start.map((v) => v + 0.1)], episode: { index: 3, task: "pick" } };
    const plan = { id: 3, traj: E, status: "ready", why: null, seen: true, refusal: null, drive: ARM_ONLY };
    Object.assign(S, { traj: E, planToStart: way, hwRunPlan: plan });
    S.hw = arm(run({ off: null }));
    render();
    // 2 s recorded, its fastest joint at 1 rad/s, run at 30°/s
    expect(note()).toBe("episode 3: 3.8 s, at 52% of its speed · hold Run, let go to stop");
    S.hwJogSpeed = 90;
    render();
    expect(note()).toBe("episode 3: 2.0 s, as fast as it was recorded · hold Run, let go to stop");
    S.hw = arm(run({ off: "the arm is not at the plan's start (joint 2 is 13.0° off it): plan from where it is" }));
    render();
    expect(runBtn().disabled).toBe(true);
    expect(note()).toContain("plan to its start first");
    act(() => planTo()!.click());
    expect(way).toHaveBeenCalledTimes(1);
    S.hw = arm(run({ t: 2 }));
    render();
    expect(note()).toBe("done · Replay it again for another run");
    S.hwRunPlan = { ...plan, status: "refused", why: "the arm would hit itself at its pose 12" };
    render();
    expect(note()).toBe("episode 3: the arm would hit itself at its pose 12");
  });

  it("no tooltip over the note while Run can run, nor from its speed slider", () => {
    render();
    expect(runBtn().title).toBe("");
    expect(host.querySelector(".run-bar .deck-speed")!.getAttribute("title")).toBe("");
  });

  it("a key held on Run: its release and repeats are caught wherever the focus went (Stop clicked mid-hold)", () => {
    render();
    act(() => {
      runBtn().dispatchEvent(new KeyboardEvent("keydown", { key: " ", bubbles: true, cancelable: true }));
    });
    expect(press).toHaveBeenCalledTimes(1);
    const hold = (press.mock.calls[0] as unknown as [number])[0];
    // the focus is on another button now (the Arm card's Stop, turned Clear stop)
    const other = document.createElement("button");
    const clicked = vi.fn();
    other.addEventListener("keyup", clicked);
    other.addEventListener("keydown", clicked);
    document.body.appendChild(other);
    const repeat = new KeyboardEvent("keydown", { key: " ", repeat: true, bubbles: true, cancelable: true });
    const up = new KeyboardEvent("keyup", { key: " ", bubbles: true, cancelable: true });
    act(() => {
      other.dispatchEvent(repeat);
      other.dispatchEvent(up);
    });
    expect(repeat.defaultPrevented && up.defaultPrevented).toBe(true);
    expect(clicked).not.toHaveBeenCalled();
    expect(release).toHaveBeenCalledWith(hold);
    // caught once: the next Space is the other button's
    const next = new KeyboardEvent("keyup", { key: " ", bubbles: true, cancelable: true });
    act(() => {
      other.dispatchEvent(next);
    });
    expect(next.defaultPrevented).toBe(false);
    other.remove();
  });

  // a release that never reaches the window must not leave the catch armed:
  // the next Space let go (a keyboard Stop) would be swallowed
  it("a missed release does not leave the catch armed: the window's blur, a fresh press, or the button going ends it", () => {
    const down = () =>
      act(() => {
        runBtn().dispatchEvent(new KeyboardEvent("keydown", { key: " ", bubbles: true, cancelable: true }));
      });
    const upOnBody = () => {
      const e = new KeyboardEvent("keyup", { key: " ", bubbles: true, cancelable: true });
      act(() => {
        document.body.dispatchEvent(e);
      });
      return e.defaultPrevented;
    };
    render();
    // the window loses the focus mid-hold
    down();
    act(() => {
      window.dispatchEvent(new Event("blur"));
    });
    expect(upOnBody()).toBe(false);
    // a fresh press of the key proves the release was missed: let through, and
    // the catch it arms is its own
    down();
    const fresh = new KeyboardEvent("keydown", { key: " ", bubbles: true, cancelable: true });
    act(() => {
      document.body.dispatchEvent(fresh);
    });
    expect(fresh.defaultPrevented).toBe(false);
    expect(upOnBody()).toBe(false);
    // the button goes mid-hold
    down();
    S.hwRunPlan = null;
    render();
    expect(runBtn()).toBeNull();
    expect(upOnBody()).toBe(false);
  });

  it("no plan for this arm, or another on screen: no Run bar", () => {
    S.hwRunPlan = null;
    render();
    expect(bar()).toBeNull();
    S.hwRunPlan = { id: 3, traj: { ...T }, status: "ready", why: null, seen: true, refusal: null, drive: ARM_ONLY };
    render();
    expect(bar()).toBeNull();
  });
});

describe("the last run's report (what the arm did while Run was held)", () => {
  const save = vi.fn(async () => {});
  const T = {
    duration: 0.4,
    dt: 0.02,
    ok: true,
    report: { cycleTime: 0.4, minSigmaMin: 0.01, velUtil: 0.5, velUtilJoint: 1, accUtil: 0.2, accUtilJoint: 1, limitMargin: null, limitMarginJoint: -1 },
  };
  const R = (p: Record<string, unknown> = {}) => ({
    id: 3,
    rows: 120,
    held: 1.2,
    truncated: false,
    // a Motion plan's: the gripper held
    drive: [true, true, true, true, true, false],
    // joint 3 lagged most
    joints: [0.01, 0.02, 0.05, 0.01, 0.0, 0.001].map((max, i) => ({ max, rms: max / 2, atHeld: 0.1 * (i + 1), atT: 0.05 * (i + 1) })),
    series: {
      held: [0, 0.5, 1.2],
      t: [0, 0.2, 0.4],
      goal: [[0, 0, 0, 0, 0, 0], [0, 0, Math.PI / 2, 0, 0, 0], [0, 0, Math.PI, 0, 0, 0]],
      measured: [[0, 0, 0, 0, 0, 0], [0, 0, Math.PI / 4, 0, 0, 0], [0, 0, Math.PI, 0, 0, 0]],
      starts: [0],
    },
    ...p,
  });
  const arm = (runId: number) => ({
    sessionId: 1,
    seen: true,
    link: "arm",
    holding: true,
    enabled: true,
    estopped: false,
    check: null,
    motors: [],
    notice: null,
    jog: { speedDeg: 30, latched: null, joint: null, target: null, run: { id: runId, t: 0.4, duration: 0.4, running: false, peak: 1 } },
  });
  beforeEach(() => {
    save.mockClear();
    Object.assign(S, {
      mode: "motion",
      poses: [{ name: "pick", q: [0, 0, 0, 0, 0, 0] }],
      traj: T,
      hwJogSpeed: 30,
      hwBusy: false,
      hw: arm(3),
      hwRunPlan: { id: 3, traj: T, status: "ready", why: null, seen: true, refusal: null, drive: ARM_ONLY },
      hwRunReport: R(),
      hwRunExport: save,
      hwRunPress: vi.fn(async () => true),
      hwJogRelease: vi.fn(),
      planMoveJ: vi.fn(),
      planMoveToPose: vi.fn(),
      deletePose: vi.fn(),
    });
  });
  const tab = (name: string) =>
    [...host.querySelectorAll<HTMLButtonElement>('[role="tab"]')].find((b) => b.textContent === name)!;
  const rows = () => [...host.querySelectorAll(".run-errors tbody tr")].map((r) => r.textContent);
  const button = (name: string) =>
    [...host.querySelectorAll<HTMLButtonElement>("button")].find((b) => b.textContent === name)!;
  const chart = () => {
    const el = host.querySelector(".chart-stub");
    return el ? JSON.parse(el.getAttribute("data-props")!) : null;
  };

  const worst = () => host.querySelector(".run-worst")?.textContent ?? null;
  const tableJoints = () => [...host.querySelectorAll<HTMLButtonElement>(".run-errors .run-joint")];

  // a 1280x800 window leaves the card about two lines (driven 11 Dec)
  it("a report landing is shown in two lines: the joint that fell farthest behind, then how long Run was held", () => {
    render();
    expect(tab("Last run").getAttribute("aria-selected")).toBe("true");
    expect(worst()).toBe(`${SO101_JOINTS[2]} lagged most: 2.86°`);
    expect(host.querySelector(".run-worst .run-joint")?.textContent).toBe(SO101_JOINTS[2]);
    expect(host.querySelector(".run-sum")?.textContent).toBe("rms 1.43° · held 1.2 s · 120 reads");
    expect(host.querySelector(".run-sum.bad")).toBeNull();
    // every joint is in Details, not here
    expect(host.querySelector(".run-errors")).toBeNull();
  });

  it("the plan's numbers are a switch away; the next report brings the run back; without a run, no switch", () => {
    render();
    act(() => tab("Last plan").click());
    expect(host.textContent).toContain("cycle time");
    expect(worst()).toBeNull();
    S.hwRunReport = R({ rows: 140 });
    render();
    expect(tab("Last run").getAttribute("aria-selected")).toBe("true");
    S.hwRunReport = null;
    render();
    expect(host.querySelector('[role="tab"]')).toBeNull();
    expect(host.textContent).toContain("Last plan");
  });

  it("a log that filled up says the report covers its first reads, in the held line's place", () => {
    S.hwRunReport = R({ truncated: true, rows: 60000 });
    render();
    // the time held kept (Codex 11 Dec: it went with the full log)
    expect(host.querySelector(".run-sum.bad")?.textContent).toBe("rms 1.43° · held 1.2 s · the log is full: its first 60000 reads");
    expect(worst()).not.toBeNull();
  });

  it("Details puts every joint (largest gap, RMS, when, in degrees; the gripper said held) and one charted where the poses were", () => {
    render();
    expect(chart()).toBeNull();
    act(() => button("Details").click());
    expect(host.querySelector(".pose-grid")).toBeNull();
    expect(rows()).toHaveLength(6);
    expect(rows()[2]).toBe(`${SO101_JOINTS[2]}2.86°1.43°0.30 s`);
    expect(rows()[5]).toBe(`${SO101_JOINTS[5]} · held0.06°0.03°0.60 s`);
    // the joint that lagged most is the one charted
    expect(host.querySelector(".run-errors tr.sel")?.textContent).toContain(SO101_JOINTS[2]);
    const c = chart();
    expect(c.times).toEqual([0, 0.5, 1.2]);
    expect(c.series[0].map(Math.round)).toEqual([0, 90, 180]);
    expect(c.series[1].map(Math.round)).toEqual([0, 45, 180]);
    expect(c.labels).toEqual([`${SO101_JOINTS[2]} sent °`, `${SO101_JOINTS[2]} read °`]);
    expect(c.cursorT).toBeCloseTo(0.3);
    // a joint picked in the table is charted
    act(() => tableJoints()[0].click());
    expect(chart().labels[0]).toBe(`${SO101_JOINTS[0]} sent °`);
    expect(chart().cursorT).toBeCloseTo(0.1);
    expect(host.querySelector(".run-errors tr.sel")?.textContent).toContain(SO101_JOINTS[0]);
    act(() => button("Poses").click());
    expect(chart()).toBeNull();
    expect(host.querySelector(".run-errors")).toBeNull();
    expect(host.querySelector(".pose-grid")).not.toBeNull();
  });

  it("a joint is said held only when the run did not drive it (a program moving the gripper drove it)", () => {
    S.hwRunReport = R({ drive: [true, true, true, true, true, true] });
    render();
    act(() => button("Details").click());
    expect(rows()[5]).toBe(`${SO101_JOINTS[5]}0.06°0.03°0.60 s`);
    expect(rows().some((row) => row?.includes("held"))).toBe(false);
    S.hwRunReport = R({ drive: [true, false, true, true, true, true] });
    render();
    expect(rows()[1]).toContain(`${SO101_JOINTS[1]} · held`);
    expect(rows()[5]).not.toContain("held");
  });

  it("the worst joint in the card opens Details on it; the plan's view closes it; a new run starts on its own worst joint", () => {
    render();
    act(() => host.querySelector<HTMLButtonElement>(".run-worst .run-joint")!.click());
    expect(chart().labels[0]).toBe(`${SO101_JOINTS[2]} sent °`);
    act(() => tableJoints()[1].click());
    expect(chart().labels[0]).toBe(`${SO101_JOINTS[1]} sent °`);
    act(() => tab("Last plan").click());
    expect(chart()).toBeNull();
    // back on the run, Details stays closed: opened again by hand
    act(() => tab("Last run").click());
    expect(chart()).toBeNull();
    // another plan's run: its worst joint, not the one picked before
    S.hwRunReport = R({ id: 5 });
    render();
    act(() => button("Details").click());
    expect(host.querySelector(".run-errors tr.sel")?.textContent).toContain(SO101_JOINTS[2]);
  });

  // Details open, then the plan's view: the next report brought its tab back
  // and Details with it, over the poses (a held Go there let go; Codex 11 Dec)
  it("a report landing on the plan's view never reopens Details over the poses", () => {
    render();
    act(() => button("Details").click());
    expect(chart()).not.toBeNull();
    act(() => tab("Last plan").click());
    S.hwRunReport = R({ rows: 140 });
    render();
    expect(tab("Last run").getAttribute("aria-selected")).toBe("true");
    expect(chart()).toBeNull();
    expect(host.querySelector(".pose-grid")).not.toBeNull();
  });

  it("a report landing never opens Details over the poses by itself", () => {
    S.hwRunReport = null;
    render();
    S.hwRunReport = R();
    render();
    expect(tab("Last run").getAttribute("aria-selected")).toBe("true");
    expect(chart()).toBeNull();
    expect(host.querySelector(".pose-grid")).not.toBeNull();
  });

  it("Export saves while its plan is on the arm; another plan loaded, the report stays and says why not", () => {
    render();
    expect(button("Export…").disabled).toBe(false);
    act(() => button("Export…").click());
    expect(save).toHaveBeenCalledTimes(1);
    // saved: said beside it, for this report only
    expect(host.querySelector(".report-saved")).toBeNull();
    S.hwRunSaved = { id: 3, rows: 120, name: "run-3.csv" };
    render();
    expect(host.querySelector(".report-saved")?.textContent).toBe("saved run-3.csv");
    // held on since (more rows): not what was saved
    S.hwRunSaved = { id: 3, rows: 119, name: "run-3.csv" };
    render();
    expect(host.querySelector(".report-saved")).toBeNull();
    S.hwRunSaved = { id: 2, rows: 120, name: "run-2.csv" };
    render();
    expect(host.querySelector(".report-saved")).toBeNull();
    S.hwRunSaved = null;
    S.hwRunPlan = { id: 4, traj: T, status: "ready", why: null, seen: true, refusal: null, drive: ARM_ONLY };
    S.hw = arm(4);
    render();
    expect(worst()).not.toBeNull();
    expect(button("Export…").disabled).toBe(true);
    expect(button("Export…").title).toMatch(/no longer on the arm/);
    // busy: off too
    S.hwBusy = true;
    S.hwRunPlan = { id: 3, traj: T, status: "ready", why: null, seen: true, refusal: null, drive: ARM_ONLY };
    S.hw = arm(3);
    render();
    expect(button("Export…").disabled).toBe(true);
  });

  // a short window cut the buttons off below the table (driven 11 Dec)
  it("Details and Export… sit in the card's head, above what scrolls; the plan's view has neither", () => {
    render();
    const head = host.querySelector(".report-head")!;
    expect([...head.querySelectorAll("button")].map((b) => b.textContent)).toEqual(["Last plan", "Last run", "Details", "Export…"]);
    expect(host.querySelector(".report-body .run-worst")).not.toBeNull();
    expect(host.querySelector(".report-body button.btn")).toBeNull();
    act(() => tab("Last plan").click());
    expect([...host.querySelector(".report-head")!.querySelectorAll("button")].map((b) => b.textContent)).toEqual(["Last plan", "Last run"]);
  });

  // it kept its place, and hid the held line of the next (driven 11 Dec)
  it("a new report, or the other tab, is read from the card's top", () => {
    render();
    const body = host.querySelector<HTMLDivElement>(".report-body")!;
    body.scrollTop = 40;
    expect(body.scrollTop).toBe(40);
    S.hwRunReport = R({ rows: 160 });
    render();
    expect(body.scrollTop).toBe(0);
    body.scrollTop = 40;
    act(() => tab("Last plan").click());
    expect(body.scrollTop).toBe(0);
  });

  it("the chart says which line is which", () => {
    render();
    act(() => button("Details").click());
    expect(host.querySelector(".run-chart-key")?.textContent).toBe(
      `sentread · ${SO101_JOINTS[2]}, ° over the time held, s · dashed: its largest gap`,
    );
  });

  it("a gripper that held something is no worst joint, and the table says it gripped", () => {
    const joints = [0.3, 1.2, 0.8, 0.1, 0.2, 5].map((max) => ({ max, rms: 0, atHeld: 0, atT: 0 }));
    expect(worstJoint(R({ joints }) as never)).toBe(5);
    expect(worstJoint(R({ joints, gripped: 5 }) as never)).toBe(1);
    // nor when the first joint is the one left out
    expect(worstJoint(R({ joints: [...joints].reverse(), gripped: 0 }) as never)).toBe(4);
    S.hwRunReport = R({ joints, gripped: 5, drive: [true, true, true, true, true, true] });
    render();
    expect(worst()).toContain(SO101_JOINTS[1]);
    act(() => button("Details").click());
    expect(rows()[5]).toContain("gripping");
    expect(rows()[1]).not.toContain("gripping");
  });

  it("the worst joint is the one with the largest max", () => {
    expect(worstJoint(R() as never)).toBe(2);
    expect(worstJoint(R({ joints: [{ max: 0.3, rms: 0, atHeld: 0, atT: 0 }, { max: 0.1, rms: 0, atHeld: 0, atT: 0 }] }) as never)).toBe(0);
  });
});
