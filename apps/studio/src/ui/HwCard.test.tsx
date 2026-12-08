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
  file: null,
  unsaved: false,
  notice: null,
  sessionId: 1,
  port: "/dev/ttyACM0",
  seen: true,
  holding: true,
  enabled: true,
  estopped: false,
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
  it("is absent for a robot other than the SO-101, and outside Jog", () => {
    S.robot = { jointNames: ["a", "b"] };
    render(<HwCard />);
    expect(host.querySelector(".hw-card")).toBeNull();
    S.robot = { jointNames: SO101_JOINTS };
    S.mode = "motion";
    render(<HwCard />);
    expect(host.querySelector(".hw-card")).toBeNull();
  });

  it("looks for ports when it opens, and connects the virtual arm", () => {
    render(<HwCard />);
    expect(S.refreshHwPorts).toHaveBeenCalled();
    const connect = button("Connect");
    expect(connect.disabled).toBe(false);
    act(() => connect.click());
    expect(S.connectHw).toHaveBeenCalled();
  });

  it("asks a real port for its calibration file first", () => {
    S.hwPort = "/dev/ttyACM0";
    render(<HwCard />);
    expect(button("Connect").disabled).toBe(true);
    expect(host.textContent).toContain("calibration file");
    act(() => button("Choose").click());
    expect(S.pickHwCalibration).toHaveBeenCalled();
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

  it("offers the check only on a limp arm", () => {
    S.hw = connected();
    render(<HwCard />);
    expect(button("Check").disabled).toBe(true);
    S.hw = connected({ holding: false, enabled: false, motors: motors(false) });
    render(<HwCard />);
    expect(button("Check").disabled).toBe(false);
    act(() => button("Check").click());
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
