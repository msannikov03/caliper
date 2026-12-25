import { describe, expect, it } from "vitest";
import { hwInfoFromConnect, VIRTUAL_PORT, type HwInfo, type HwJog } from "./hw";
import {
  FOLLOW_GRIP,
  FOLLOW_SPEED,
  followBlocked,
  followLine,
  leaderBlocker,
  leaderPorts,
  onSlider,
  VIRTUAL_LEADER,
  type HwLeader,
} from "./leader";

const leader = (p: Partial<HwLeader> = {}): HwLeader => ({
  port: VIRTUAL_LEADER,
  readHz: 99,
  problem: null,
  follow: null,
  ended: null,
  ...p,
});
const jog = (p: Partial<HwJog> = {}): HwJog => ({
  speedDeg: 30,
  latched: null,
  joint: null,
  target: null,
  run: null,
  ...p,
});
const arm = (p: Partial<HwInfo> = {}): HwInfo => ({
  ...hwInfoFromConnect(1, VIRTUAL_PORT),
  jog: jog(),
  leader: leader(),
  ...p,
});

describe("the leader's port", () => {
  const ports = [
    { name: VIRTUAL_PORT, description: "Virtual SO-101" },
    { name: "/dev/a", description: null },
    { name: "/dev/b", description: null },
  ];
  it("is not the arm's, and virtual for the virtual arm only", () => {
    expect(leaderPorts(ports, "/dev/a").map((p) => p.name)).toEqual(["/dev/b"]);
    expect(leaderPorts(ports, VIRTUAL_PORT).map((p) => p.name)).toEqual([VIRTUAL_LEADER, "/dev/a", "/dev/b"]);
  });
  it("needs its calibration file, but for the virtual one", () => {
    expect(leaderBlocker(null, "/c.json")).toMatch(/port/);
    expect(leaderBlocker("/dev/b", null)).toMatch(/calibration file/);
    expect(leaderBlocker("/dev/b", "/c.json")).toBeNull();
    expect(leaderBlocker(VIRTUAL_LEADER, null)).toBeNull();
  });
});

describe("Follow", () => {
  it("says how far it has to go, that it follows, or why it stopped", () => {
    const line = (p: Partial<HwLeader>) => followLine(leader(p)).text;
    expect(line({ follow: { matched: false, joint: 2, toGoDeg: 34.2 } })).toBe("matching: 34° to go (elbow_flex)");
    expect(line({ follow: { matched: true, joint: 2, toGoDeg: 1 } })).toBe("following");
    expect(line({ ended: "leader: nothing came from it for 0.16 s", problem: "x" })).toBe(
      "stopped: leader: nothing came from it for 0.16 s",
    );
    expect(line({ problem: "its torque is on" })).toBe("its torque is on");
    expect(line({})).toMatch(/^ready/);
  });
  it("is refused with the first reason", () => {
    expect(followBlocked(arm(), null)).toBeNull();
    expect(followBlocked(arm(), "Stop is latched")).toBe("Stop is latched");
    expect(followBlocked(arm({ leader: null }), null)).toMatch(/connect the leader/);
    expect(followBlocked(arm({ leader: leader({ problem: "its torque is on" }) }), null)).toBe("leader: its torque is on");
    for (const j of [jog({ joint: 0 }), jog({ target: { arrived: false, short: [] } })])
      expect(followBlocked(arm({ jog: j }), null)).toMatch(/let go/);
  });
  it("keeps its sliders in the ranges the session takes", () => {
    expect([10, 124, 999, NaN].map((v) => onSlider(FOLLOW_SPEED, v))).toEqual([30, 120, 240, 120]);
    expect([0, 7.4, 99].map((v) => onSlider(FOLLOW_GRIP, v))).toEqual([3, 7, 30]);
  });
});
