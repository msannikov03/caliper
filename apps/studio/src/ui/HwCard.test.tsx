import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SO101_JOINTS, VIRTUAL_PORT, type HwInfo, type HwMotor } from "../hw/hw";

// a plain object the mocked store reads from; each test sets what it needs
const S: Record<string, unknown> = {};
vi.mock("../store", () => ({
  useStore: (sel: (s: Record<string, unknown>) => unknown) => sel(S),
}));

import { HwCard, HwMotorsCard } from "./HwCard";

const motors = (on: boolean, extra: Partial<HwMotor> = {}): HwMotor[] =>
  SO101_JOINTS.map((name, i) => ({
    id: i + 1,
    name,
    position: 2048,
    load: 120,
    voltage: 7.4,
    temperatureC: 31,
    alarms: [],
    torqueOn: on,
    ...extra,
  }));

const connected = (p: Partial<HwInfo> = {}): HwInfo => ({
  link: "arm",
  calib: null,
  check: null,
  jog: null,
  file: null,
  unsaved: false,
  notice: null,
  sessionId: 1,
  port: "/dev/ttyACM0",
  seen: true,
  holding: true,
  enabled: true,
  estopped: false,
  keepsHold: false,
  motors: motors(true),
  readHz: 99,
  readErrors: 0,
  ...p,
});

function reset() {
  for (const k of Object.keys(S)) delete S[k];
  Object.assign(S, {
    mode: "jog",
    robot: { jointNames: SO101_JOINTS },
    hw: null,
    hwPorts: [
      { name: VIRTUAL_PORT, description: "Virtual SO-101" },
      { name: "/dev/ttyACM0", description: "USB Single Serial" },
    ],
    hwPort: VIRTUAL_PORT,
    hwCalibration: null,
    hwConnecting: false,
    hwBusy: false,
    hwError: null,
    hwFindings: null,
    loading: false,
    refreshHwPorts: vi.fn(async () => {}),
    setHwPort: vi.fn(),
    pickHwCalibration: vi.fn(async () => {}),
    connectHw: vi.fn(async () => {}),
    disconnectHw: vi.fn(async () => {}),
    hwTorque: vi.fn(async () => {}),
    hwStop: vi.fn(async () => {}),
    hwClearStop: vi.fn(async () => {}),
    hwDoctor: vi.fn(async () => {}),
    dismissHwFindings: vi.fn(),
    clearHwCalibration: vi.fn(),
    hwCalibrateStart: vi.fn(async () => {}),
    hwCalibrateMiddle: vi.fn(async () => {}),
    hwCalibrateFinish: vi.fn(async () => {}),
    hwCalibrateCancel: vi.fn(async () => {}),
    hwSaveCalibration: vi.fn(async () => {}),
    hwWriteCalibration: vi.fn(async () => {}),
    hwCheckStart: vi.fn(async () => {}),
    hwCheckDone: vi.fn(async () => {}),
    hwCheckEnd: vi.fn(async () => {}),
    hwHand: vi.fn(async () => {}),
    hwLetGo: vi.fn(async () => {}),
  });
}

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  reset();
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});
afterEach(() => {
  act(() => root.unmount());
  host.remove();
  vi.useRealTimers();
});

const render = (el: React.ReactElement) => act(() => root.render(el));
const button = (text: string) =>
  [...host.querySelectorAll<HTMLButtonElement>("button")].find((b) =>
    b.textContent?.includes(text),
  )!;

describe("the connect card", () => {
  it("is absent for a robot other than the SO-101, and outside Jog and Motion", () => {
    S.robot = { jointNames: ["a", "b"] };
    render(<HwCard />);
    expect(host.querySelector(".hw-card")).toBeNull();
    S.robot = { jointNames: SO101_JOINTS };
    S.mode = "simulate";
    render(<HwCard />);
    expect(host.querySelector(".hw-card")).toBeNull();
    // Motion keeps it: Go to / Go home move the arm there, Stop stays at hand
    S.mode = "motion";
    render(<HwCard />);
    expect(host.querySelector(".hw-card")).not.toBeNull();
  });

  it("looks for ports when it opens, and connects the virtual arm", () => {
    render(<HwCard />);
    expect(S.refreshHwPorts).toHaveBeenCalled();
    const connect = button("Connect");
    expect(connect.disabled).toBe(false);
    act(() => connect.click());
    expect(S.connectHw).toHaveBeenCalled();
  });

  it("connects a real port without its file too, saying it comes uncalibrated", () => {
    S.hwPort = "/dev/ttyACM0";
    render(<HwCard />);
    expect(button("Connect").disabled).toBe(false);
    expect(host.textContent).toContain("connects uncalibrated");
    act(() => button("Choose").click());
    expect(S.pickHwCalibration).toHaveBeenCalled();
    // no file to forget
    expect(host.querySelector('[aria-label="Forget the calibration file"]')).toBeNull();
  });

  it("forgets a remembered file, to connect uncalibrated", () => {
    S.hwPort = "/dev/ttyACM0";
    S.hwCalibration = "/c/arm.json";
    render(<HwCard />);
    expect(host.textContent).not.toContain("connects uncalibrated");
    act(() => host.querySelector<HTMLButtonElement>('[aria-label="Forget the calibration file"]')!.click());
    expect(S.clearHwCalibration).toHaveBeenCalled();
  });

  it("shows a refusal and the doctor's findings", () => {
    S.hwError = "the port is busy";
    S.hwFindings = [
      { code: "H001", severity: "error", motor: null, message: "busy", fixHint: "close LeRobot" },
    ];
    render(<HwCard />);
    expect(host.textContent).toContain("the port is busy");
    expect(host.querySelector(".df-code")?.textContent).toBe("H001");
    expect(host.querySelector(".df-fix")?.textContent).toBe("close LeRobot");
  });
});

describe("a connected arm", () => {
  it("lets a real arm go only on a second click", () => {
    S.hw = connected();
    render(<HwCard />);
    act(() => button("Torque off").click());
    expect(S.hwTorque).not.toHaveBeenCalled();
    act(() => button("Let go? Click again").click());
    expect(S.hwTorque).toHaveBeenCalledWith(false);
  });

  it("forgets a half-given let-go after a few seconds", () => {
    vi.useFakeTimers();
    S.hw = connected();
    render(<HwCard />);
    act(() => button("Torque off").click());
    act(() => {
      vi.advanceTimersByTime(3100);
    });
    expect(button("Torque off")).toBeDefined();
    act(() => button("Torque off").click());
    expect(S.hwTorque).not.toHaveBeenCalled();
  });

  it("withdraws the let-go question if the arm goes limp on its own", () => {
    S.hw = connected();
    render(<HwCard />);
    act(() => button("Torque off").click());
    expect(button("Let go? Click again")).toBeDefined();
    // the arm drops by itself (a brownout) before the second click
    S.hw = connected({ holding: false, enabled: false, motors: motors(false) });
    render(<HwCard />);
    expect(host.textContent).not.toContain("Let go?");
    expect(button("Torque on").className).not.toContain("danger");
    // and when it holds again, the question is not back on its own
    S.hw = connected();
    render(<HwCard />);
    expect(host.textContent).not.toContain("Let go?");
  });

  it("does not connect while a robot loads", () => {
    S.loading = true;
    render(<HwCard />);
    expect(button("Connect").disabled).toBe(true);
  });

  it("a hold kept from before is taken over by asking to keep it, never the torque cycle", () => {
    S.hw = connected({ enabled: false, keepsHold: true });
    render(<HwCard />);
    act(() => button("Torque on").click());
    expect(S.hwTorque).toHaveBeenCalledWith(true, true);
  });

  // a click counts only for what the button said when it was pressed: the
  // arm letting go while "Let go? Click again" is held down does not turn
  // into a torque on at the release, nor a lost hold into the torque cycle
  it("a torque click whose button changed meaning while pressed does nothing", () => {
    const fireOn = (el: HTMLElement, ev: Event) => act(() => void el.dispatchEvent(ev));
    const down = (el: HTMLElement) => fireOn(el, new MouseEvent("pointerdown", { bubbles: true }));
    // a pointer's click has a count; a key's (or assistive tech's) has none
    const up = (el: HTMLElement) => fireOn(el, new MouseEvent("click", { bubbles: true, detail: 1 }));
    const limp = () => connected({ holding: false, enabled: false, motors: motors(false) });
    S.hw = connected();
    render(<HwCard />);
    act(() => button("Torque off").click());
    down(button("Let go? Click again"));
    S.hw = limp();
    render(<HwCard />);
    up(button("Torque on"));
    expect(S.hwTorque).not.toHaveBeenCalled();
    // pressed again, now as it reads: it goes
    down(button("Torque on"));
    up(button("Torque on"));
    expect(S.hwTorque).toHaveBeenCalledWith(true);
    S.hwTorque = vi.fn(async () => {});
    // a kept hold lost mid-press: not the torque cycle instead
    S.hw = connected({ enabled: false, keepsHold: true });
    render(<HwCard />);
    down(button("Torque on"));
    S.hw = limp();
    render(<HwCard />);
    up(button("Torque on"));
    expect(S.hwTorque).not.toHaveBeenCalled();
    // the virtual arm's Torque off, the arm let go mid-press: no torque on
    S.hw = connected({ port: VIRTUAL_PORT });
    render(<HwCard />);
    down(button("Torque off"));
    S.hw = connected({ port: VIRTUAL_PORT, holding: false, enabled: false, motors: motors(false) });
    render(<HwCard />);
    up(button("Torque on"));
    expect(S.hwTorque).not.toHaveBeenCalled();
    // the focus gone mid-press: the pointer's press still counts as begun
    S.hw = connected();
    render(<HwCard />);
    act(() => button("Torque off").click());
    act(() => button("Let go? Click again").focus());
    down(button("Let go? Click again"));
    expect(document.activeElement).toBe(button("Let go? Click again"));
    act(() => button("Let go? Click again").blur());
    expect(document.activeElement).not.toBe(button("Let go? Click again"));
    S.hw = limp();
    render(<HwCard />);
    up(button("Torque on"));
    expect(S.hwTorque).not.toHaveBeenCalled();
  });

  it("a key let go after the question lapsed clicks nothing, and holds back no click after it", () => {
    // Codex 12 Dec: its release refused, its press was left to refuse the
    // next click by assistive tech as well
    vi.useFakeTimers();
    const fireOn = (el: HTMLElement, ev: Event) => act(() => void el.dispatchEvent(ev));
    S.hw = connected();
    render(<HwCard />);
    act(() => button("Torque off").click());
    fireOn(button("Let go? Click again"), new KeyboardEvent("keydown", { bubbles: true, key: " " }));
    act(() => vi.advanceTimersByTime(3100));
    const lapsedUp = new KeyboardEvent("keyup", { bubbles: true, cancelable: true, key: " " });
    fireOn(button("Torque off"), lapsedUp);
    expect(lapsedUp.defaultPrevented).toBe(true);
    // assistive tech's click (no count): it asks, as any first click does
    act(() => button("Torque off").click());
    expect(button("Let go? Click again")).toBeDefined();
    expect(S.hwTorque).not.toHaveBeenCalled();
  });

  it("a key held over another key's click does not answer the question that click asked", () => {
    const fireOn = (el: HTMLElement, ev: Event) => act(() => void el.dispatchEvent(ev));
    // Gemini 12 Dec: Space held on "Torque off", Enter clicks (it asks): the
    // Space let go would answer the question it was not pressed for
    S.hw = connected();
    render(<HwCard />);
    fireOn(button("Torque off"), new KeyboardEvent("keydown", { bubbles: true, key: " " }));
    fireOn(button("Torque off"), new KeyboardEvent("keydown", { bubbles: true, key: "Enter" }));
    act(() => button("Torque off").click());
    const chordUp = new KeyboardEvent("keyup", { bubbles: true, cancelable: true, key: " " });
    fireOn(button("Let go? Click again"), chordUp);
    expect(chordUp.defaultPrevented).toBe(true);
    // a key let go as the button still means what it did: it clicks
    const enterDown = new KeyboardEvent("keydown", { bubbles: true, key: "Enter" });
    fireOn(button("Let go? Click again"), new KeyboardEvent("keyup", { bubbles: true, key: "Enter" }));
    fireOn(button("Let go? Click again"), enterDown);
    const sameUp = new KeyboardEvent("keyup", { bubbles: true, cancelable: true, key: "Enter" });
    fireOn(button("Let go? Click again"), sameUp);
    expect(sameUp.defaultPrevented).toBe(false);
    expect(S.hwTorque).not.toHaveBeenCalled();
  });

  it("a key's press and a pointer's do not answer for each other, and a held key clicks once", () => {
    const fireOn = (el: HTMLElement, ev: Event) => act(() => void el.dispatchEvent(ev));
    S.hw = connected();
    render(<HwCard />);
    // the mouse down on "Torque off", Enter asks, the mouse let go: the
    // pointer's press began before the question, so it is not the answer
    fireOn(button("Torque off"), new MouseEvent("pointerdown", { bubbles: true }));
    fireOn(button("Torque off"), new KeyboardEvent("keydown", { bubbles: true, key: "Enter" }));
    act(() => button("Torque off").click());
    expect(button("Let go? Click again")).toBeTruthy();
    fireOn(button("Let go? Click again"), new MouseEvent("click", { bubbles: true, detail: 1 }));
    expect(S.hwTorque).not.toHaveBeenCalled();
    // Enter held: its repeats click nothing
    const repeat = new KeyboardEvent("keydown", { bubbles: true, cancelable: true, key: "Enter", repeat: true });
    fireOn(button("Let go? Click again"), repeat);
    expect(repeat.defaultPrevented).toBe(true);
    // Enter still held, though an event says no repeat: nothing
    const again = new KeyboardEvent("keydown", { bubbles: true, cancelable: true, key: "Enter" });
    fireOn(button("Let go? Click again"), new KeyboardEvent("keyup", { bubbles: true, key: "Enter" }));
    fireOn(button("Let go? Click again"), new KeyboardEvent("keydown", { bubbles: true, key: "Enter" }));
    fireOn(button("Let go? Click again"), again);
    expect(again.defaultPrevented).toBe(true);
    // a Space gone down elsewhere is not let go as a click here
    const spaceUp = new KeyboardEvent("keyup", { bubbles: true, cancelable: true, key: " " });
    fireOn(button("Let go? Click again"), spaceUp);
    expect(spaceUp.defaultPrevented).toBe(true);
    // (jsdom clicks on no key: the focus leaving ends the key's press)
    act(() => button("Let go? Click again").focus());
    act(() => button("Let go? Click again").blur());
    // an abandoned pointer press does not hold back a click by assistive tech
    S.hw = connected({ enabled: false, keepsHold: true });
    render(<HwCard />);
    fireOn(button("Torque on"), new MouseEvent("pointerdown", { bubbles: true }));
    S.hw = connected({ holding: false, enabled: false, motors: motors(false) });
    render(<HwCard />);
    act(() => button("Torque on").click());
    expect(S.hwTorque).toHaveBeenCalledWith(true);
  });

  it("lets the virtual arm go at once", () => {
    S.hw = connected({ port: VIRTUAL_PORT });
    render(<HwCard />);
    act(() => button("Torque off").click());
    expect(S.hwTorque).toHaveBeenCalledWith(false);
  });

  it("Stop stops, even while a request is out; a latched stop offers Clear", () => {
    S.hw = connected();
    S.hwBusy = true;
    render(<HwCard />);
    expect(button("Stop").disabled).toBe(false);
    act(() => button("Stop").click());
    expect(S.hwStop).toHaveBeenCalled();
    S.hw = connected({ estopped: true, enabled: false });
    S.hwBusy = false;
    render(<HwCard />);
    expect(host.textContent).toContain("Stopped · holding");
    act(() => button("Clear stop").click());
    expect(S.hwClearStop).toHaveBeenCalled();
  });

  it("a Space or Enter held since another button does not clear a Stop; one pressed on it, or a click, does", () => {
    S.hw = connected({ estopped: true, enabled: false });
    render(<HwCard />);
    const clear = button("Clear stop");
    const key = (type: string, k: string, repeat = false) => {
      const e = new KeyboardEvent(type, { key: k, repeat, bubbles: true, cancelable: true });
      act(() => {
        clear.dispatchEvent(e);
      });
      return e.defaultPrevented;
    };
    // repeats of a key held elsewhere, then its release: nothing to activate
    expect(key("keydown", " ", true)).toBe(true);
    expect(key("keyup", " ")).toBe(true);
    expect(key("keydown", "Enter", true)).toBe(true);
    // pressed here: the button's own, but never its repeats (an Enter held on
    // Stop would Stop, then Clear)
    expect(key("keydown", "Enter")).toBe(false);
    expect(key("keydown", "Enter", true)).toBe(true);
    expect(key("keyup", "Enter")).toBe(false);
    expect(key("keydown", " ")).toBe(false);
    expect(key("keyup", " ")).toBe(false);
    act(() => clear.click());
    expect(S.hwClearStop).toHaveBeenCalledTimes(1);
  });

  it("offers the doctor only on a limp arm", () => {
    S.hw = connected();
    render(<HwCard />);
    expect(button("Doctor").disabled).toBe(true);
    S.hw = connected({ holding: false, enabled: false, motors: motors(false) });
    render(<HwCard />);
    expect(button("Doctor").disabled).toBe(false);
    act(() => button("Doctor").click());
    expect(S.hwDoctor).toHaveBeenCalled();
  });

  it("says when the check found nothing, until dismissed", () => {
    S.hw = connected({ holding: false, enabled: false, motors: motors(false) });
    S.hwFindings = [];
    render(<HwCard />);
    expect(host.textContent).toContain("No problems found");
    act(() => host.querySelector<HTMLButtonElement>(".hw-clean button")!.click());
    expect(S.dismissHwFindings).toHaveBeenCalled();
  });
});

describe("the motors card", () => {
  it("lists the six motors and names an alarm", () => {
    S.hw = connected({ motors: motors(true).map((m, i) => (i === 2 ? { ...m, alarms: ["overload"] } : m)) });
    render(<HwMotorsCard />);
    expect(host.querySelectorAll(".hw-table tbody tr")).toHaveLength(6);
    expect(host.querySelector(".hw-table tbody tr:nth-child(3)")?.className).toBe("tone-danger");
    expect(host.textContent).toContain("elbow_flex: overload");
    expect(host.querySelector(".hw-table tbody td:nth-child(4)")?.textContent).toBe("12%");
  });

  it("folds to one line, keeping the alarms out", () => {
    S.hw = connected({ motors: motors(true).map((m, i) => (i === 2 ? { ...m, alarms: ["overload"] } : m)) });
    render(<HwMotorsCard />);
    const card = host.querySelector(".hw-motors")!;
    expect(card.hasAttribute("data-open")).toBe(false);
    expect(host.querySelector(".hw-sum")?.className).toContain("tone-danger");
    act(() => host.querySelector<HTMLButtonElement>(".h-toggle")!.click());
    expect(card.hasAttribute("data-open")).toBe(true);
    // the alarm line is outside what folds
    expect(host.querySelector(".hw-table + .hint, .hint.warn")?.textContent).toContain("overload");
  });

  it("is absent until the first state", () => {
    S.hw = connected({ seen: false });
    render(<HwMotorsCard />);
    expect(host.querySelector(".hw-motors")).toBeNull();
  });
});

const limp = { holding: false, enabled: false, motors: motors(false) };
const still = { min: 2047, present: 2047, max: 2047 };
const swept = { min: 800, present: 3200, max: 3300 };
const reached = { reached: true as const, errorDeg: 0.4 };

describe("the calibration wizard", () => {
  it("on a real arm, calibrating asks twice (the arm goes limp)", () => {
    vi.useFakeTimers();
    S.hw = connected();
    render(<HwCard />);
    act(() => button("Calibrate").click());
    expect(S.hwCalibrateStart).not.toHaveBeenCalled();
    expect(button("Goes limp")).toBeTruthy();
    // the question lapses
    act(() => vi.advanceTimersByTime(3100));
    expect(host.textContent).not.toContain("Goes limp");
    act(() => button("Calibrate").click());
    act(() => button("Goes limp").click());
    expect(S.hwCalibrateStart).toHaveBeenCalledTimes(1);
  });

  it("on the virtual arm, calibrating starts at once; Stop latched refuses it", () => {
    S.hw = connected({ port: VIRTUAL_PORT, ...limp });
    render(<HwCard />);
    act(() => button("Calibrate").click());
    expect(S.hwCalibrateStart).toHaveBeenCalledTimes(1);
    S.hw = connected({ port: VIRTUAL_PORT, ...limp, estopped: true });
    render(<HwCard />);
    expect(button("Calibrate").disabled).toBe(true);
    expect(button("Check calibration").disabled).toBe(true);
  });

  it("asks for the middle first, with the error that sent it back there", () => {
    S.hw = connected({
      ...limp,
      link: "calibrating",
      calib: { middleSet: false, rows: null, error: "elbow_flex jumped: set the middle again" },
    });
    render(<HwCard />);
    expect(host.textContent).toContain("middle of its travel");
    expect(host.textContent).toContain("elbow_flex jumped");
    // a real arm has no hand
    expect(host.textContent).not.toContain("All to the middle");
    // calibrating: the torque stays off, and the doctor waits
    expect(button("Torque on").disabled).toBe(true);
    expect(button("Doctor").disabled).toBe(true);
    act(() => button("Set the middle").click());
    expect(S.hwCalibrateMiddle).toHaveBeenCalled();
    act(() => button("Cancel").click());
    expect(S.hwCalibrateCancel).toHaveBeenCalled();
  });

  it("records each joint's stops, and offers finishing once every joint moved", () => {
    const rows = [swept, still, swept, swept, still, swept];
    S.hw = connected({ ...limp, link: "calibrating", calib: { middleSet: true, rows, error: null } });
    render(<HwCard />);
    expect(host.querySelectorAll(".cal-row")).toHaveLength(6);
    expect(host.textContent).toContain("1 joint to go");
    expect(host.textContent).toContain("whole turn");
    expect(button("Finish").disabled).toBe(true);
    S.hw = connected({
      ...limp,
      link: "calibrating",
      calib: { middleSet: true, rows: rows.map((_, i) => (i === 4 ? still : swept)), error: null },
    });
    render(<HwCard />);
    expect(button("Finish").disabled).toBe(false);
    act(() => button("Finish").click());
    expect(S.hwCalibrateFinish).toHaveBeenCalled();
  });

  it("gives the virtual arm a hand: low, mid, high per joint, none at the wrist roll's stops", () => {
    S.hw = connected({
      port: VIRTUAL_PORT,
      ...limp,
      link: "calibrating",
      calib: { middleSet: true, rows: Array(6).fill(still), error: null },
    });
    render(<HwCard />);
    act(() => host.querySelector<HTMLButtonElement>('[aria-label="elbow_flex low"]')!.click());
    expect(S.hwHand).toHaveBeenCalledWith(2, "low");
    expect(host.querySelector('[aria-label="wrist_roll low"]')).toBeNull();
    expect(host.querySelector('[aria-label="wrist_roll mid"]')).not.toBeNull();
    act(() => button("All high").click());
    expect(S.hwHand).toHaveBeenCalledWith("all", "high");
  });

  it("an uncalibrated arm offers calibrating or writing its file, and holds nothing", () => {
    S.hw = connected({ ...limp, link: "uncalibrated", notice: "the arm is left uncalibrated: calibrate it again" });
    render(<HwCard />);
    expect(host.textContent).toContain("left uncalibrated");
    expect(host.textContent).toContain("No pose without a calibration");
    expect(button("Torque on").disabled).toBe(true);
    act(() => button("Write a file").click());
    expect(S.hwWriteCalibration).toHaveBeenCalled();
    // latched: the backend refuses a write, so it is not offered
    S.hw = connected({ ...limp, link: "uncalibrated", estopped: true });
    render(<HwCard />);
    expect(button("Write a file").disabled).toBe(true);
    expect(button("Write a file").title).toContain("clear the stop");
  });

  it("asks to save a calibration kept only in the app's folder, and before losing one in no file", () => {
    vi.useFakeTimers();
    S.hw = connected({ unsaved: true, file: "/data/calibrations/so101-20261207-2300.json" });
    render(<HwCard />);
    expect(host.textContent).toContain("app's data folder");
    // a caution, not an error: nothing failed
    expect(host.querySelector(".cal-save .hint")?.className).toContain("tone-warn");
    act(() => button("Save as").click());
    expect(S.hwSaveCalibration).toHaveBeenCalled();
    // in a file: disconnecting asks nothing
    act(() => button("Disconnect").click());
    expect(S.disconnectHw).toHaveBeenCalledTimes(1);
    S.hw = connected({ unsaved: true, file: null });
    render(<HwCard />);
    act(() => button("Disconnect").click());
    expect(S.disconnectHw).toHaveBeenCalledTimes(1);
    act(() => button("Not saved").click());
    expect(S.disconnectHw).toHaveBeenCalledTimes(2);
  });

  // a calibration started on an uncalibrated arm has nothing to give back:
  // the tooltip promises only what a cancel does in both cases
  it("Disconnect mid-calibration says what is undone, true with or without an old calibration", () => {
    S.hw = connected({ link: "calibrating" });
    render(<HwCard />);
    const t = button("Disconnect").title;
    expect(t).toContain("an uncalibrated one stays uncalibrated");
    expect(t).not.toContain("get back what they held");
  });

  it("checks the calibration: live rows, then the final ones", () => {
    const row = (high: { reached: true; errorDeg: number } | { reached: false; shortDeg: number }) => ({
      low: reached,
      high,
      shiftDeg: null,
    });
    const rows = Array.from({ length: 6 }, (_, i) => row(i === 2 ? { reached: false, shortDeg: 30 } : reached));
    S.hw = connected({ ...limp, check: { final: false, rows, error: null } });
    render(<HwCard />);
    expect(host.textContent).toContain("1 joint to go");
    expect(button("Torque on").disabled).toBe(true);
    act(() => button("Done").click());
    expect(S.hwCheckDone).toHaveBeenCalled();
    expect(button("End check").className).not.toContain("primary");
    S.hw = connected({ ...limp, check: { final: true, rows: rows.map(() => row(reached)), error: null } });
    render(<HwCard />);
    expect(host.textContent).toContain("checks out");
    expect(host.textContent).not.toContain("Done");
    // measured: ending it is what is left
    expect(button("End check").className).toContain("primary");
    act(() => button("End check").click());
    expect(S.hwCheckEnd).toHaveBeenCalled();
  });

  it("a check that failed part-way offers only to end it", () => {
    // every stop reached before it failed: its frozen rows must not pass
    const rows = Array.from({ length: 6 }, () => ({ low: reached, high: reached, shiftDeg: null }));
    S.hw = connected({
      port: VIRTUAL_PORT,
      ...limp,
      check: { final: false, rows, error: "a reading failed: start the check again" },
    });
    render(<HwCard />);
    expect(host.textContent).toContain("start the check again");
    expect(host.textContent).toContain("stopped part-way");
    expect(host.textContent).not.toContain("checks out");
    expect(host.textContent).not.toContain("Done");
    // nothing more to measure: no hands, and ending it is the action
    expect(button("All low")).toBeUndefined();
    expect(host.querySelector('[aria-label="shoulder_pan low"]')).toBeNull();
    expect(button("End check").className).toContain("primary");
  });

  it("a first click made in another state does not count as the second", () => {
    vi.useFakeTimers();
    // armed on a holding arm, then Stop: cleared, the check asks twice again
    S.hw = connected();
    render(<HwCard />);
    act(() => button("Check calibration").click());
    expect(button("Goes limp")).toBeTruthy();
    S.hw = connected({ estopped: true });
    render(<HwCard />);
    expect(button("Goes limp")).toBeUndefined();
    S.hw = connected();
    render(<HwCard />);
    act(() => button("Check calibration").click());
    expect(S.hwCheckStart).not.toHaveBeenCalled();
    // armed to calibrate an uncalibrated arm, which a written file calibrates
    S.hw = connected({ ...limp, link: "uncalibrated" });
    render(<HwCard />);
    act(() => button("Calibrate").click());
    expect(button("Goes limp")).toBeTruthy();
    S.hw = connected(limp);
    render(<HwCard />);
    act(() => button("Calibrate").click());
    expect(S.hwCalibrateStart).not.toHaveBeenCalled();
  });

  it("a disconnect that asked about an unsaved calibration stops asking once it is saved", () => {
    vi.useFakeTimers();
    S.hw = connected({ unsaved: true, file: null });
    render(<HwCard />);
    act(() => button("Disconnect").click());
    expect(button("Not saved")).toBeTruthy();
    S.hw = connected({ unsaved: true, file: "/arms/left.json" });
    render(<HwCard />);
    expect(button("Not saved")).toBeUndefined();
    expect(button("Disconnect").className).not.toContain("danger");
  });

  it("on a real arm that holds, the check asks twice; limp, it starts at once", () => {
    S.hw = connected();
    render(<HwCard />);
    act(() => button("Check calibration").click());
    expect(S.hwCheckStart).not.toHaveBeenCalled();
    act(() => button("Goes limp").click());
    expect(S.hwCheckStart).toHaveBeenCalledTimes(1);
    S.hw = connected(limp);
    render(<HwCard />);
    act(() => button("Check calibration").click());
    expect(S.hwCheckStart).toHaveBeenCalledTimes(2);
  });
});
