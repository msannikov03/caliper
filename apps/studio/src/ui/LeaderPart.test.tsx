import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { hwInfoFromConnect, VIRTUAL_PORT, type HwInfo } from "../hw/hw";
import { VIRTUAL_LEADER, type HwLeader } from "../hw/leader";

const S: Record<string, unknown> = {};
vi.mock("../store", () => ({
  useStore: (sel: (s: Record<string, unknown>) => unknown) => sel(S),
}));

import { LeaderPart } from "./LeaderPart";

const leader = (p: Partial<HwLeader> = {}): HwLeader => ({
  port: VIRTUAL_LEADER,
  readHz: 99.4,
  problem: null,
  follow: null,
  ended: null,
  ...p,
});
const arm = (p: Partial<HwInfo> = {}): HwInfo => ({
  ...hwInfoFromConnect(7, VIRTUAL_PORT),
  seen: true,
  holding: true,
  enabled: true,
  link: "arm",
  jog: { speedDeg: 30, latched: null, joint: null, target: null, run: null },
  ...p,
});

let host: HTMLDivElement;
let root: Root;
beforeEach(() => {
  (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
  Object.assign(S, {
    hw: arm(),
    hwBusy: false,
    hwPorts: [
      { name: VIRTUAL_PORT, description: "Virtual SO-101" },
      { name: "/dev/ttyACM1", description: null },
    ],
    hwLeaderPort: null,
    hwLeaderCalibration: null,
    hwFollowOn: false,
    hwFollowSpeed: 120,
    hwFollowGrip: 5,
    refreshHwLeader: vi.fn(async () => {}),
    setHwLeaderPort: vi.fn(),
    pickHwLeaderCalibration: vi.fn(async () => {}),
    connectHwLeader: vi.fn(async () => {}),
    disconnectHwLeader: vi.fn(async () => {}),
    hwFollowToggle: vi.fn(),
    hwSetFollowSpeed: vi.fn(),
    hwSetFollowGrip: vi.fn(),
  });
  host = document.createElement("div");
  document.body.append(host);
  root = createRoot(host);
});
afterEach(() => {
  act(() => root.unmount());
  host.remove();
});
const render = () => act(() => root.render(<LeaderPart />));
const button = (text: string) =>
  [...host.querySelectorAll<HTMLButtonElement>("button")].find((b) => b.textContent?.includes(text))!;
const press = (key: string, on: EventTarget = window) =>
  act(() => void on.dispatchEvent(new KeyboardEvent("keydown", { key, bubbles: true })));

describe("the leader in the Arm card", () => {
  it("is there only once the arm is calibrated and read", () => {
    for (const hw of [null, arm({ link: "uncalibrated" }), arm({ jog: null })]) {
      S.hw = hw;
      render();
      expect(host.textContent).toBe("");
    }
  });

  it("asks for a port, and a file for a real one, before it connects", () => {
    render();
    const offered = [...host.querySelectorAll("option")].map((o) => o.getAttribute("value"));
    expect(offered).toEqual(["", VIRTUAL_LEADER, "/dev/ttyACM1"]);
    expect(button("Connect leader").disabled).toBe(true);
    S.hwLeaderPort = "/dev/ttyACM1";
    render();
    expect(host.textContent).toContain("no calibration file");
    expect(button("Connect leader").disabled).toBe(true);
    S.hwLeaderCalibration = "/c/leader.json";
    render();
    act(() => button("Connect leader").click());
    expect(S.connectHwLeader).toHaveBeenCalledOnce();
    // F is nobody's yet
    press("f");
    expect(S.hwFollowToggle).not.toHaveBeenCalled();
  });

  it("follows by the switch or F, not while typing, and says how it goes", () => {
    S.hw = arm({ leader: leader({ follow: { matched: false, joint: 2, toGoDeg: 34.2 } }) });
    S.hwFollowOn = true;
    render();
    expect(host.querySelector("[role=status]")!.textContent).toBe("matching: 34° to go (elbow_flex)");
    expect(button("Switch Follow off").getAttribute("aria-pressed")).toBe("true");
    // the arm's other controls are off meanwhile: this one never is
    expect(button("Switch Follow off").disabled).toBe(false);
    act(() => button("Switch Follow off").click());
    press("F");
    expect(S.hwFollowToggle).toHaveBeenCalledTimes(2);
    const field = document.createElement("input");
    host.append(field);
    press("f", field);
    expect(S.hwFollowToggle).toHaveBeenCalledTimes(2);
    press("f", host.querySelector("input[type=range]")!);
    expect(S.hwFollowToggle).toHaveBeenCalledTimes(3);
    // behind a palette, F still switches it off, never on
    const palette = document.createElement("div");
    palette.className = "cmdk-backdrop";
    host.append(palette);
    press("f");
    expect(S.hwFollowToggle).toHaveBeenCalledTimes(4);
    S.hwFollowOn = false;
    render();
    press("f");
    expect(S.hwFollowToggle).toHaveBeenCalledTimes(4);
    palette.remove();
    press("f");
    expect(S.hwFollowToggle).toHaveBeenCalledTimes(5);
  });

  it("offers no Follow while the leader cannot be moved, and says why", () => {
    S.hw = arm({ leader: leader({ problem: "its torque is on (elbow_flex)" }) });
    render();
    expect(button("Follow").disabled).toBe(true);
    expect(button("Follow").title).toContain("its torque is on");
    expect(host.querySelector("[role=status]")!.textContent).toContain("its torque is on");
  });
});
