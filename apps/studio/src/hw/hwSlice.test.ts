import { vi, describe, it, expect, beforeEach } from "vitest";

vi.mock("@tauri-apps/api/core", () => ({ invoke: vi.fn() }));

const { handlers } = vi.hoisted(() => ({
  handlers: {} as Record<string, (e: { payload: unknown }) => void>,
}));
vi.mock("@tauri-apps/api/event", () => ({
  listen: vi.fn(async (name: string, cb: (e: { payload: unknown }) => void) => {
    handlers[name] = cb;
    return () => delete handlers[name];
  }),
}));
vi.mock("@tauri-apps/plugin-dialog", () => ({ save: vi.fn(), open: vi.fn() }));
vi.mock("@xyflow/react", () => ({
  applyNodeChanges: (_c: unknown, n: unknown[]) => n,
  applyEdgeChanges: (_c: unknown, e: unknown[]) => e,
  addEdge: (e: unknown, es: unknown[]) => [...es, e],
}));

import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { useStore, type RobotInfo } from "../store";
import { _flushHw, _resetHw } from "./hwSlice";
import { SO101_JOINTS, VIRTUAL_PORT, type HwConnectDto, type HwStateEvent } from "./hw";

const mockInvoke = vi.mocked(invoke);
const mockListen = vi.mocked(listen);

const ROBOT = {
  name: "so101",
  ndof: 6,
  jointNames: SO101_JOINTS,
  jointKinds: Array(6).fill("revolute"),
  limits: Array(6).fill([-2, 2]),
  frames: [],
  tip: 0,
  hasInertia: true,
} as unknown as RobotInfo;

const Q0 = [0, 0, 0, 0, 0, 0];

const state = (p: Partial<HwStateEvent> = {}): HwStateEvent => ({
  sessionId: 7,
  tick: 1,
  t: 0.01,
  q: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
  qd: Q0,
  frames: [[1, 0, 0, 0]],
  motors: SO101_JOINTS.map((name, i) => ({
    id: i + 1,
    name,
    position: 2048,
    load: 0,
    voltage: 7.4,
    temperatureC: 30,
    alarms: [],
    torqueOn: false,
  })),
  holding: false,
  enabled: false,
  estopped: false,
  readHz: 99,
  readErrors: 0,
  ...p,
});

const flush = () => _flushHw(useStore.getState, useStore.setState);
const emit = (name: string, payload: unknown) => handlers[name]?.({ payload });

/** A deferred hw_connect reply, so a test can act while the connect is in flight. */
function deferConnect() {
  let resolve!: (d: HwConnectDto) => void;
  const reply = new Promise<HwConnectDto>((r) => (resolve = r));
  mockInvoke.mockImplementation(async (cmd: string) => (cmd === "hw_connect" ? reply : undefined));
  return resolve;
}

function replyWith(dto: HwConnectDto) {
  mockInvoke.mockImplementation(async (cmd: string) => (cmd === "hw_connect" ? dto : undefined));
}

const ok7: HwConnectDto = { sessionId: 7, error: null, findings: [] };

beforeEach(() => {
  _resetHw();
  mockInvoke.mockReset();
  mockListen.mockClear();
  for (const k of Object.keys(handlers)) delete handlers[k];
  useStore.setState({
    robot: ROBOT,
    mode: "jog",
    q: Q0,
    frames: [],
    hw: null,
    hwPort: VIRTUAL_PORT,
    hwCalibration: null,
    hwConnecting: false,
    hwBusy: false,
    hwError: null,
    hwFindings: null,
    playing: false,
  });
});

const invoked = (cmd: string) => mockInvoke.mock.calls.filter(([c]) => c === cmd);

describe("connecting", () => {
  it("listens before it connects: the first events can beat the reply", async () => {
    replyWith(ok7);
    await useStore.getState().connectHw();
    const listenAt = mockListen.mock.invocationCallOrder[0];
    const connectAt = mockInvoke.mock.invocationCallOrder[
      mockInvoke.mock.calls.findIndex(([c]) => c === "hw_connect")
    ];
    expect(listenAt).toBeLessThan(connectAt);
    expect(invoked("hw_connect")[0][1]).toEqual({ req: { port: VIRTUAL_PORT, calibration: null } });
    expect(useStore.getState().hw).toMatchObject({ sessionId: 7, port: VIRTUAL_PORT, seen: false });
  });

  it("sends a real port's calibration file", async () => {
    useStore.setState({ hwPort: "/dev/ttyACM0", hwCalibration: "/c/arm.json" });
    replyWith(ok7);
    await useStore.getState().connectHw();
    expect(invoked("hw_connect")[0][1]).toEqual({
      req: { port: "/dev/ttyACM0", calibration: "/c/arm.json" },
    });
  });

  it("does not connect a robot other than the SO-101", async () => {
    useStore.setState({ robot: { ...ROBOT, jointNames: ["a", "b"] } as RobotInfo });
    await useStore.getState().connectHw();
    expect(invoked("hw_connect")).toHaveLength(0);
  });

  it("a refused connect shows why and stops listening", async () => {
    const f = { code: "H001", severity: "error" as const, motor: null, message: "busy", fixHint: null };
    replyWith({ sessionId: null, error: "the port is busy", findings: [f] });
    await useStore.getState().connectHw();
    const s = useStore.getState();
    expect(s.hw).toBeNull();
    expect(s.hwError).toBe("the port is busy");
    expect(s.hwFindings).toEqual([f]);
    expect(handlers["hw://state"]).toBeUndefined();
  });

  it("a connect overtaken by leaving Jog is not adopted, and is disconnected", async () => {
    const resolve = deferConnect();
    const p = useStore.getState().connectHw();
    await Promise.resolve();
    useStore.getState().setMode("motion");
    resolve(ok7);
    await p;
    expect(useStore.getState().hw).toBeNull();
    expect(invoked("hw_disconnect").length).toBeGreaterThan(0);
  });

  it("an end that beats the connect reply is applied to it", async () => {
    const resolve = deferConnect();
    const p = useStore.getState().connectHw();
    await vi.waitFor(() => expect(handlers["hw://ended"]).toBeDefined());
    emit("hw://ended", { sessionId: 7, reason: "error: motor 3 timed out", findings: [] });
    resolve(ok7);
    await p;
    const s = useStore.getState();
    expect(s.hw).toBeNull();
    expect(s.hwError).toContain("motor 3 timed out");
  });
});

describe("a connected arm", () => {
  beforeEach(async () => {
    replyWith(ok7);
    await useStore.getState().connectHw();
  });

  it("is mirrored: its q and frames land, once per frame", () => {
    const ev = state();
    emit("hw://state", ev);
    flush();
    const s = useStore.getState();
    expect(s.q).toEqual(ev.q);
    expect(s.frames).toEqual(ev.frames);
    expect(s.hw).toMatchObject({ seen: true, readHz: 99 });
  });

  it("drops another session's events", () => {
    emit("hw://state", state({ sessionId: 6, q: [9, 9, 9, 9, 9, 9] }));
    flush();
    expect(useStore.getState().q).toEqual(Q0);
  });

  it("owns the pose: joint edits, frame refreshes and playback stand down", async () => {
    emit("hw://state", state());
    flush();
    const q = useStore.getState().q;
    useStore.getState().setJoint(0, 1.5);
    expect(useStore.getState().q).toEqual(q);
    mockInvoke.mockClear();
    await useStore.getState().refreshFrames();
    await useStore.getState().planMoveJ(Q0);
    expect(invoked("get_frames")).toHaveLength(0);
    expect(invoked("plan_move_j")).toHaveLength(0);
  });

  it("an error end says so, with the doctor's findings, and stops listening", () => {
    const f = { code: "H003", severity: "error" as const, motor: "elbow_flex (id 3)", message: "silent", fixHint: null };
    emit("hw://ended", { sessionId: 7, reason: "error: timed out", findings: [f] });
    const s = useStore.getState();
    expect(s.hw).toBeNull();
    expect(s.hwError).toContain("timed out");
    expect(s.hwFindings).toEqual([f]);
    expect(handlers["hw://state"]).toBeUndefined();
  });

  it("leaving Jog ends it (the arm is left as it is)", () => {
    useStore.getState().setMode("simulate");
    expect(useStore.getState().hw).toBeNull();
    expect(invoked("hw_disconnect").length).toBeGreaterThan(0);
  });

  it("Stop goes out while another request waits, and leaves its busy flag alone", async () => {
    let release!: () => void;
    mockInvoke.mockImplementation(async (cmd: string) => {
      if (cmd === "hw_torque") await new Promise<void>((r) => (release = r));
      return undefined;
    });
    const torque = useStore.getState().hwTorque(true);
    expect(useStore.getState().hwBusy).toBe(true);
    await useStore.getState().hwStop();
    expect(invoked("hw_stop")).toHaveLength(1);
    expect(useStore.getState().hwBusy).toBe(true);
    release();
    await torque;
    expect(useStore.getState().hwBusy).toBe(false);
  });

  it("the doctor's clean bill shows as an empty list, not as nothing", async () => {
    mockInvoke.mockImplementation(async (cmd: string) => (cmd === "hw_doctor" ? [] : undefined));
    await useStore.getState().hwDoctor();
    expect(useStore.getState().hwFindings).toEqual([]);
  });
});
