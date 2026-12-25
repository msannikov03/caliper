import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));
vi.mock("@tauri-apps/api/event", () => ({ listen: vi.fn(async () => () => {}) }));
vi.mock("@tauri-apps/plugin-dialog", () => ({ save: vi.fn(), open: vi.fn() }));
vi.mock("@xyflow/react", () => ({
  applyNodeChanges: (_c: unknown, n: unknown[]) => n,
  applyEdgeChanges: (_c: unknown, e: unknown[]) => e,
  addEdge: (e: unknown, es: unknown[]) => [...es, e],
}));

import { invoke } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { useStore } from "../store";
import { _resetHw, endHwNow, hwCanJog, hwMoveBlocked } from "./hwSlice";
import { hwInfoFromConnect, VIRTUAL_PORT, type HwInfo } from "./hw";
import { leaderSlice } from "./leaderSlice";
import { GRIP, FOLLOW_SPEED, FOLLOWING, VIRTUAL_LEADER, type HwLeader } from "./leader";
import wire from "./wire.fixture.json";

const mockInvoke = vi.mocked(invoke);
const sent = (cmd: string) => mockInvoke.mock.calls.filter(([c]) => c === cmd).map(([, a]) => a);
const S = () => useStore.getState();

const leader = (p: Partial<HwLeader> = {}): HwLeader => ({
  port: VIRTUAL_LEADER,
  readHz: 99,
  problem: null,
  follow: null,
  ended: null,
  ...p,
});
/** An arm that can move, with a leader that can be followed. */
const ready = (p: Partial<HwInfo> = {}): HwInfo => ({
  ...hwInfoFromConnect(7, VIRTUAL_PORT),
  seen: true,
  holding: true,
  enabled: true,
  link: "arm",
  jog: { speedDeg: 30, latched: null, joint: null, target: null, run: null },
  leader: leader(),
  ...p,
});

let answer: (cmd: string) => unknown;
beforeEach(() => {
  vi.useFakeTimers();
  mockInvoke.mockReset();
  answer = (cmd) => (cmd === "hw_follow" ? true : undefined);
  mockInvoke.mockImplementation(async (cmd: string) => answer(cmd));
  useStore.setState({
    mode: "jog",
    hw: ready(),
    hwBusy: false,
    hwError: null,
    hwPorts: [],
    hwLeaderPort: null,
    hwLeaderCalibration: null,
    hwLeaderFolder: null,
    hwFollowOn: false,
    hwFollowSpeed: FOLLOW_SPEED.default,
    hwGrip: GRIP.default,
  });
});
afterEach(() => {
  _resetHw();
  vi.useRealTimers();
});

const later = (ms: number) => vi.advanceTimersByTimeAsync(ms);

describe("Follow", () => {
  it("keeps pressing one hold at the speed the slider has, until switched off", async () => {
    S().hwFollowToggle();
    expect(S().hwFollowOn).toBe(true);
    await later(250);
    const first = sent("hw_follow");
    expect(first).toHaveLength(3);
    S().hwSetFollowSpeed(60);
    await later(100);
    const last = sent("hw_follow").slice(-1)[0]!;
    const { hold } = first[0] as { hold: number };
    expect(first[0]).toEqual({ sessionId: 7, hold, speedDeg: 120 });
    expect(last).toEqual({ sessionId: 7, hold, speedDeg: 60 });
    expect(Object.keys(last).sort()).toEqual(Object.keys(wire.followReq).sort());
    S().hwFollowToggle();
    expect(S().hwFollowOn).toBe(false);
    expect(sent("hw_jog_release")).toEqual([{ sessionId: 7, hold }]);
    const n = sent("hw_follow").length;
    await later(500);
    expect(sent("hw_follow")).toHaveLength(n);
  });

  it("the session is told the grip, one value at a time, the slider's last one last", async () => {
    const go: (() => void)[] = [];
    answer = () => new Promise<void>((r) => go.push(r));
    S().hwSetGrip(10);
    expect(sent("hw_grip")).toEqual([wire.gripReq]);
    // dragged on while that one is on its way
    for (const v of [11, 12, 13]) S().hwSetGrip(v);
    expect(sent("hw_grip")).toHaveLength(1);
    go[0]();
    await later(1);
    expect(sent("hw_grip").slice(1)).toEqual([{ sessionId: 7, deg: 13 }]);
    // another arm meanwhile: it is told too
    useStore.setState({ hw: { ...ready(), sessionId: 8 } });
    void S().hwTellGrip();
    go[1]();
    await later(1);
    expect(sent("hw_grip").slice(2)).toEqual([{ sessionId: 8, deg: 13 }]);
    go[2]();
    await later(1);
    expect(sent("hw_grip")).toHaveLength(3);
    // with no arm it is only remembered
    useStore.setState({ hw: null });
    S().hwSetGrip(5);
    await later(1);
    expect(sent("hw_grip")).toHaveLength(3);
  });

  it("the grip is remembered", () => {
    const kept: Record<string, string | null> = {};
    vi.stubGlobal("localStorage", {
      getItem: (k: string) => kept[k] ?? null,
      setItem: (k: string, v: string) => void (kept[k] = v),
    });
    try {
      S().hwSetGrip(12);
      expect(kept).toEqual({ "caliper.hw.grip": "12" });
      const next = () => leaderSlice(vi.fn(), S as never, { remembered: (k: string) => kept[k] ?? null } as never);
      expect(next().hwGrip).toBe(12);
      // what is there is off the slider, or no number
      kept["caliper.hw.grip"] = "400";
      expect(next().hwGrip).toBe(GRIP.max);
      kept["caliper.hw.grip"] = "tight";
      expect(next().hwGrip).toBe(GRIP.default);
      delete kept["caliper.hw.grip"];
      expect(next().hwGrip).toBe(GRIP.default);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("over in the session, is off and stays off; refused, says why", async () => {
    S().hwFollowToggle();
    await later(100);
    answer = () => false;
    await later(100);
    expect(S().hwFollowOn).toBe(false);
    const n = sent("hw_follow").length;
    answer = () => true;
    await later(1000);
    expect(sent("hw_follow")).toHaveLength(n);
    answer = (cmd) => (cmd === "hw_follow" ? Promise.reject("leader: its torque is on") : undefined);
    S().hwFollowToggle();
    await later(1);
    expect(S().hwFollowOn).toBe(false);
    expect(S().hwError).toBe("leader: its torque is on");
  });

  it("is not begun when it cannot be, with the reason", () => {
    useStore.setState({ hw: ready({ estopped: true }) });
    S().hwFollowToggle();
    expect(S().hwError).toMatch(/Stop is latched/);
    useStore.setState({ hw: ready({ leader: leader({ problem: "its torque is on" }) }) });
    S().hwFollowToggle();
    expect(S().hwError).toBe("leader: its torque is on");
    expect(S().hwFollowOn).toBe(false);
    expect(sent("hw_follow")).toEqual([]);
  });

  it("refuses the arm's other controls while it is on, with the reason", () => {
    const following = ready({ leader: leader({ follow: { matched: true, joint: 0, toGoDeg: 0 } }) });
    expect(hwCanJog(ready())).toBe(true);
    expect(hwCanJog(following)).toBe(false);
    expect(hwMoveBlocked(following)).toBe(FOLLOWING);
  });

  it("ends when the mode is left, the arm or the leader disconnected", async () => {
    const ends = [
      () => endHwNow(useStore.getState, useStore.setState),
      () => void S().disconnectHw(),
      () => void S().disconnectHwLeader(),
    ];
    for (const end of ends) {
      useStore.setState({ hw: ready(), hwBusy: false });
      S().hwFollowToggle();
      expect(S().hwFollowOn).toBe(true);
      mockInvoke.mockClear();
      end();
      expect(S().hwFollowOn).toBe(false);
      await later(500);
      expect(sent("hw_follow")).toEqual([]);
    }
  });
});

describe("connecting the leader", () => {
  const files = (list: string[]) => ({ folder: "/lerobot/so_leader", files: list });
  const ports = [
    { name: VIRTUAL_PORT, description: "Virtual SO-101" },
    { name: "/dev/ttyACM1", description: null },
  ];
  const found = (list: string[]) => (answer = (cmd) => (cmd === "hw_ports" ? ports : files(list)));

  it("takes the only calibration LeRobot has, never one of several, nor over a choice", async () => {
    found(["/l/a.json", "/l/b.json"]);
    await S().refreshHwLeader();
    expect(S().hwLeaderCalibration).toBeNull();
    expect(S().hwLeaderFolder).toBe("/lerobot/so_leader");
    found(["/l/a.json"]);
    await S().refreshHwLeader();
    expect(S().hwLeaderCalibration).toBe("/l/a.json");
    found(["/l/c.json"]);
    await S().refreshHwLeader();
    expect(S().hwLeaderCalibration).toBe("/l/a.json");
  });

  it("forgets a port that is not there, and never offers the arm's own", async () => {
    found([]);
    for (const [port, kept] of [
      ["/dev/ttyACM1", "/dev/ttyACM1"],
      ["/dev/gone", null],
      [VIRTUAL_PORT, null],
    ] as const) {
      useStore.setState({ hwLeaderPort: port });
      await S().refreshHwLeader();
      expect(S().hwLeaderPort).toBe(kept);
    }
  });

  it("sends the port and the file; the virtual one has none; nothing half chosen", async () => {
    await S().connectHwLeader();
    S().setHwLeaderPort("/dev/ttyACM1");
    await S().connectHwLeader();
    expect(sent("hw_leader_connect")).toEqual([]);
    vi.mocked(open).mockResolvedValueOnce("/c/leader.json");
    useStore.setState({ hwLeaderFolder: "/lerobot/so_leader" });
    await S().pickHwLeaderCalibration();
    expect(vi.mocked(open).mock.calls.slice(-1)[0][0]).toMatchObject({ defaultPath: "/lerobot/so_leader" });
    await S().connectHwLeader();
    expect(sent("hw_leader_connect")).toEqual([{ sessionId: 7, req: wire.leaderConnectReq }]);
    S().setHwLeaderPort(VIRTUAL_LEADER);
    await S().connectHwLeader();
    expect(sent("hw_leader_connect")[1]).toEqual({
      sessionId: 7,
      req: { port: VIRTUAL_LEADER, calibration: null },
    });
  });
});
