import { vi, describe, it, expect, beforeEach, afterEach } from "vitest";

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
import { open, save } from "@tauri-apps/plugin-dialog";
import { listen } from "@tauri-apps/api/event";
import { useStore, type RobotInfo } from "../store";
import { _flushHw, _resetHw, goToNote, hwCanJog, hwGhostFrames, hwOwnsPose, hwRunExportBlocked, hwRunView } from "./hwSlice";
import type { TrajectoryDto } from "../store";
import { SO101_JOINTS, VIRTUAL_PORT, type HwConnectDto, type HwInfo, type HwStateEvent } from "./hw";
import wire from "./wire.fixture.json";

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
  link: "arm",
  calib: null,
  check: null,
  jog: null,
  file: null,
  unsaved: false,
  notice: null,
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
  keepsHold: false,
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
  // each test's dialogs are its own
  vi.mocked(save).mockClear();
  vi.mocked(open).mockClear();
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
    loading: false,
    traj: null,
    simTraj: null,
    hwRunPlan: null,
    hwRunReport: null,
    hwRunSaved: null,
  });
});

const invoked = (cmd: string) => mockInvoke.mock.calls.filter(([c]) => c === cmd);

describe("ports", () => {
  it("only the latest refresh lands", async () => {
    const replies: Array<(v: unknown) => void> = [];
    mockInvoke.mockImplementation((cmd: string) =>
      cmd === "hw_ports" ? new Promise((r) => replies.push(r)) : Promise.resolve(undefined),
    );
    const a = useStore.getState().refreshHwPorts();
    const b = useStore.getState().refreshHwPorts();
    replies[1]([
      { name: VIRTUAL_PORT, description: null },
      { name: "/dev/b", description: null },
    ]);
    await b;
    replies[0]([{ name: VIRTUAL_PORT, description: null }]);
    await a;
    expect(useStore.getState().hwPorts.map((p) => p.name)).toEqual([VIRTUAL_PORT, "/dev/b"]);
  });

  it("an older refresh failing late does not undo a newer one", async () => {
    const replies: Array<[(v: unknown) => void, (e: unknown) => void]> = [];
    mockInvoke.mockImplementation((cmd: string) =>
      cmd === "hw_ports"
        ? new Promise((res, rej) => replies.push([res, rej]))
        : Promise.resolve(undefined),
    );
    const a = useStore.getState().refreshHwPorts();
    const b = useStore.getState().refreshHwPorts();
    replies[1][0]([{ name: VIRTUAL_PORT, description: null }]);
    await b;
    replies[0][1]("the ports could not be listed");
    await a;
    expect(useStore.getState().hwError).toBeNull();
  });

  it("a failed refresh shows on the connect form", async () => {
    mockInvoke.mockImplementation(async (cmd: string) => {
      if (cmd === "hw_ports") throw "the ports could not be listed";
      return undefined;
    });
    await useStore.getState().refreshHwPorts();
    expect(useStore.getState().hwError).toContain("could not be listed");
  });
});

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
    // a new session has the default grip: it is told the slider's
    const { hwGrip: deg, hw } = useStore.getState();
    expect(invoked("hw_grip")).toEqual([["hw_grip", { sessionId: hw!.sessionId, deg }]]);
    expect(useStore.getState().hw).toMatchObject({ sessionId: 7, port: VIRTUAL_PORT, seen: false });
  });

  it("sends a real port's calibration file, as the backend reads it", async () => {
    // wire.connectReq is checked to deserialize in the Rust wire test
    useStore.setState({ hwPort: wire.connectReq.port, hwCalibration: wire.connectReq.calibration });
    replyWith(ok7);
    await useStore.getState().connectHw();
    expect(invoked("hw_connect")[0][1]).toEqual({ req: wire.connectReq });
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

  it("a connect overtaken by leaving Jog and Motion is not adopted, and disconnects what it opened", async () => {
    const resolve = deferConnect();
    const p = useStore.getState().connectHw();
    await vi.waitFor(() => expect(invoked("hw_connect")).toHaveLength(1));
    useStore.getState().setMode("simulate");
    // the pose is free at once: the abandoned connect owns nothing
    expect(useStore.getState().hwConnecting).toBe(false);
    mockInvoke.mockClear();
    resolve(ok7);
    await p;
    expect(useStore.getState().hw).toBeNull();
    expect(invoked("hw_disconnect")).toHaveLength(1);
    expect(handlers["hw://state"]).toBeUndefined();
    expect(handlers["hw://ended"]).toBeUndefined();
  });

  it("a connect overtaken while it registers its listeners leaves none behind", async () => {
    let releaseListen!: () => void;
    const gate = new Promise<void>((r) => (releaseListen = r));
    mockListen.mockImplementationOnce(async (name, cb) => {
      await gate;
      handlers[name as string] = cb as (e: { payload: unknown }) => void;
      return () => delete handlers[name as string];
    });
    replyWith(ok7);
    const p = useStore.getState().connectHw();
    useStore.getState().setMode("simulate");
    releaseListen();
    await p;
    expect(handlers["hw://state"]).toBeUndefined();
    expect(handlers["hw://ended"]).toBeUndefined();
    expect(invoked("hw_connect")).toHaveLength(0);
  });

  it("a new connect waits for an abandoned one to disconnect first", async () => {
    const resolveFirst = deferConnect();
    const first = useStore.getState().connectHw();
    await vi.waitFor(() => expect(invoked("hw_connect")).toHaveLength(1));
    useStore.getState().setMode("simulate");
    useStore.getState().setMode("jog");
    const order: string[] = [];
    let disconnected!: () => void;
    mockInvoke.mockImplementation(async (cmd: string) => {
      order.push(cmd);
      if (cmd === "hw_disconnect") {
        await new Promise<void>((r) => (disconnected = r));
        order.push("hw_disconnect:done");
      }
      return cmd === "hw_connect" ? { sessionId: 8, error: null, findings: [] } : undefined;
    });
    const second = useStore.getState().connectHw();
    expect(useStore.getState().hwConnecting).toBe(true);
    // give the second every chance to run ahead before the first's reply
    await new Promise((r) => setTimeout(r, 20));
    expect(order).not.toContain("hw_connect");
    resolveFirst(ok7);
    // the first disconnects what it opened; the second still waits for that
    await new Promise((r) => setTimeout(r, 20));
    expect(order).toEqual(["hw_disconnect"]);
    disconnected();
    await first;
    await second;
    expect(order).toEqual(["hw_disconnect", "hw_disconnect:done", "hw_connect", "hw_grip"]);
    expect(useStore.getState().hw).toMatchObject({ sessionId: 8 });
  });

  it("a connect right after a forced end waits for its disconnect", async () => {
    replyWith(ok7);
    await useStore.getState().connectHw();
    let disconnected!: () => void;
    const order: string[] = [];
    mockInvoke.mockImplementation(async (cmd: string) => {
      order.push(cmd);
      if (cmd === "hw_disconnect") await new Promise<void>((r) => (disconnected = r));
      return cmd === "hw_connect" ? { sessionId: 8, error: null, findings: [] } : undefined;
    });
    useStore.getState().setMode("simulate");
    useStore.getState().setMode("jog");
    const again = useStore.getState().connectHw();
    await new Promise((r) => setTimeout(r, 20));
    expect(order).not.toContain("hw_connect");
    disconnected();
    await again;
    expect(order.filter((c) => c.startsWith("hw_c") || c === "hw_disconnect")).toEqual([
      "hw_disconnect",
      "hw_connect",
    ]);
    expect(useStore.getState().hw).toMatchObject({ sessionId: 8 });
  });

  it("does not connect while a robot loads", async () => {
    useStore.setState({ loading: true });
    replyWith(ok7);
    await useStore.getState().connectHw();
    expect(invoked("hw_connect")).toHaveLength(0);
  });

  it("stops a clip and supersedes replies in flight when it starts", async () => {
    const resolve = deferConnect();
    useStore.setState({ playing: true, _reqId: 4 });
    const p = useStore.getState().connectHw();
    expect(useStore.getState().playing).toBe(false);
    expect(useStore.getState()._reqId).toBeGreaterThan(4);
    resolve(ok7);
    await p;
  });

  it("a plan that lands after the connect started is dropped", async () => {
    let planReply!: (t: unknown) => void;
    const connectReply = new Promise<HwConnectDto>(() => {}); // stays connecting
    mockInvoke.mockImplementation(async (cmd: string) => {
      if (cmd === "plan_move_j") return new Promise((r) => (planReply = r));
      if (cmd === "hw_connect") return connectReply;
      return undefined;
    });
    const plan = useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    await vi.waitFor(() => expect(invoked("plan_move_j")).toHaveLength(1));
    void useStore.getState().connectHw();
    planReply({ t: [0], q: [Q0], frames: [[]] });
    await plan;
    expect(useStore.getState().traj).toBeNull();
  });

  it("an earlier session's end does not hide this one's", async () => {
    const resolve = deferConnect();
    const p = useStore.getState().connectHw();
    await vi.waitFor(() => expect(handlers["hw://ended"]).toBeDefined());
    emit("hw://ended", { sessionId: 7, reason: "error: motor 3 timed out", findings: [] });
    emit("hw://ended", { sessionId: 6, reason: "stopped", findings: [] });
    resolve(ok7);
    await p;
    expect(useStore.getState().hw).toBeNull();
    expect(useStore.getState().hwError).toContain("motor 3 timed out");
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

  it("every request names the session it is for; Stop names none", async () => {
    mockInvoke.mockImplementation(async (cmd: string) => (cmd === "hw_doctor" ? [] : undefined));
    await useStore.getState().hwTorque(true);
    await useStore.getState().hwClearStop();
    await useStore.getState().hwDoctor();
    await useStore.getState().hwStop();
    expect(invoked("hw_torque")[0][1]).toEqual({ on: true, sessionId: 7 });
    await useStore.getState().hwTorque(true, true);
    expect(invoked("hw_torque")[1][1]).toEqual({ on: true, keep: true, sessionId: 7 });
    expect(invoked("hw_clear_stop")[0][1]).toEqual({ sessionId: 7 });
    expect(invoked("hw_doctor")[0][1]).toEqual({ sessionId: 7 });
    expect(invoked("hw_stop")[0][1]).toBeUndefined();
  });

  it("a port refresh that fails leaves the session's error alone", async () => {
    mockInvoke.mockImplementation(async (cmd: string) => {
      if (cmd === "hw_ports") throw "the ports could not be listed";
      return undefined;
    });
    await useStore.getState().refreshHwPorts();
    expect(useStore.getState().hwError).toBeNull();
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

  it("a reply that comes back after the arm was lost keeps the loss on screen", async () => {
    let fail!: (e: unknown) => void;
    mockInvoke.mockImplementation(async (cmd: string) =>
      cmd === "hw_doctor" ? new Promise((_, rej) => (fail = rej)) : undefined,
    );
    const doc = useStore.getState().hwDoctor();
    emit("hw://ended", { sessionId: 7, reason: "error: timed out", findings: [] });
    fail("the arm is not connected");
    await doc;
    const s = useStore.getState();
    expect(s.hwError).toContain("The arm was lost");
    expect(s.hwBusy).toBe(false);
  });

  // An event and a command's reply are not ordered: the end can land after
  // the disconnect's reply, and it may say the arm is left uncalibrated.
  it("a disconnect's end that lands after its reply still says what it says", async () => {
    vi.useFakeTimers();
    try {
      let done = false;
      const d = useStore
        .getState()
        .disconnectHw()
        .then(() => (done = true));
      await vi.advanceTimersByTimeAsync(0);
      expect(useStore.getState().hw).not.toBeNull();
      emit("hw://ended", {
        sessionId: 7,
        reason: "error: the arm is left uncalibrated: write a saved file to its motors",
        findings: [],
      });
      // the end ends the wait: no time passes
      await vi.advanceTimersByTimeAsync(0);
      expect(done).toBe(true);
      await d;
      const s = useStore.getState();
      expect(s.hw).toBeNull();
      expect(s.hwError).toContain("left uncalibrated");
    } finally {
      vi.useRealTimers();
    }
  });

  it("two disconnects in one wait share it: the end lets both go at once", async () => {
    vi.useFakeTimers();
    try {
      const done = [false, false];
      const d1 = useStore
        .getState()
        .disconnectHw()
        .then(() => (done[0] = true));
      await vi.advanceTimersByTimeAsync(0);
      const d2 = useStore
        .getState()
        .disconnectHw()
        .then(() => (done[1] = true));
      await vi.advanceTimersByTimeAsync(0);
      emit("hw://ended", { sessionId: 7, reason: "stopped", findings: [] });
      await vi.advanceTimersByTimeAsync(0);
      expect(done).toEqual([true, true]);
      await Promise.all([d1, d2]);
    } finally {
      vi.useRealTimers();
    }
  });

  // a wait cut short by a reset (between tests) tears nothing down: the
  // session there may be a new one under the same id
  it("a wait ended by a reset tears nothing down", async () => {
    vi.useFakeTimers();
    try {
      const d = useStore.getState().disconnectHw();
      await vi.advanceTimersByTimeAsync(0);
      const hw = useStore.getState().hw;
      _resetHw();
      useStore.setState({ hw });
      await d;
      expect(useStore.getState().hw).not.toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it("a disconnect whose end never lands tears down by itself", async () => {
    vi.useFakeTimers();
    try {
      const d = useStore.getState().disconnectHw();
      await vi.advanceTimersByTimeAsync(600);
      await d;
      expect(useStore.getState().hw).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it("a disconnect clears the old session's findings and error", async () => {
    useStore.setState({ hwFindings: [], hwError: "stale" });
    await useStore.getState().disconnectHw();
    const s = useStore.getState();
    expect(s.hw).toBeNull();
    expect(s.hwFindings).toBeNull();
    expect(s.hwError).toBeNull();
  });

  it("a doctor asked for while a request is out is not sent and clears nothing", async () => {
    let release!: () => void;
    mockInvoke.mockImplementation(async (cmd: string) => {
      if (cmd === "hw_torque") await new Promise<void>((r) => (release = r));
      return undefined;
    });
    useStore.setState({ hwFindings: [] });
    const t = useStore.getState().hwTorque(false);
    await useStore.getState().hwDoctor();
    expect(invoked("hw_doctor")).toHaveLength(0);
    expect(useStore.getState().hwFindings).toEqual([]);
    release();
    await t;
  });

  it("one request at a time", async () => {
    let release!: () => void;
    mockInvoke.mockImplementation(async (cmd: string) => {
      if (cmd === "hw_torque") await new Promise<void>((r) => (release = r));
      return undefined;
    });
    const a = useStore.getState().hwTorque(true);
    await useStore.getState().hwTorque(false);
    expect(invoked("hw_torque")).toHaveLength(1);
    release();
    await a;
  });

  it("the doctor's clean bill shows as an empty list, not as nothing", async () => {
    mockInvoke.mockImplementation(async (cmd: string) => (cmd === "hw_doctor" ? [] : undefined));
    await useStore.getState().hwDoctor();
    expect(useStore.getState().hwFindings).toEqual([]);
  });
});

describe("what a held go-to says", () => {
  const names = ["shoulder_pan", "shoulder_lift", "elbow_flex"];
  it("going, there, and the joints that stop short", () => {
    expect(goToNote({ arrived: false, short: [] }, names)).toBe("going…");
    expect(goToNote({ arrived: true, short: [] }, names)).toBe("there · let go");
    expect(goToNote({ arrived: false, short: [1] }, names)).toBe("shoulder_lift stops short: past the arm's range");
    expect(goToNote({ arrived: true, short: [0, 2] }, names)).toBe(
      "shoulder_pan, elbow_flex stop short: past the arm's range · there",
    );
    expect(goToNote({ arrived: false, short: [7] }, names)).toMatch(/^joint 8 stops short/);
  });
});

describe("Motion keeps the arm", () => {
  // reached the way a user does: connect in Jog, then click Motion
  beforeEach(async () => {
    replyWith(ok7);
    await useStore.getState().connectHw();
  });

  it("switching to Motion keeps the session, Go reaches the arm, Simulate then disconnects", async () => {
    expect(useStore.getState().hw).not.toBeNull();
    useStore.getState().setMode("motion");
    expect(useStore.getState().mode).toBe("motion");
    expect(useStore.getState().hw).not.toBeNull();
    // the Poses deck's Go buttons show while the arm owns the pose
    expect(hwOwnsPose(useStore.getState())).toBe(true);
    expect(invoked("hw_disconnect")).toHaveLength(0);
    mockInvoke.mockImplementation(async (cmd: string) => (cmd === "hw_move_to" ? true : undefined));
    expect(await useStore.getState().hwMovePress(1, [0, 0, 0, 0, 0, 0])).toBe(true);
    expect(invoked("hw_move_to")).toHaveLength(1);
    useStore.getState().setMode("simulate");
    expect(useStore.getState().hw).toBeNull();
    await vi.waitFor(() => expect(invoked("hw_disconnect")).toHaveLength(1));
  });

  it("an arm can be connected from Motion", async () => {
    useStore.getState().setMode("simulate");
    await vi.waitFor(() => expect(invoked("hw_disconnect")).toHaveLength(1));
    useStore.getState().setMode("motion");
    replyWith(ok7);
    await useStore.getState().connectHw();
    expect(useStore.getState().hw).not.toBeNull();
  });
});

describe("a plan run on the arm", () => {
  // reached the way a user does: connect, the arm read, Motion, then plan
  const READ = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
  const JOG = { speedDeg: 30, latched: null, joint: null, target: null, run: null };
  const traj = (ok = true): TrajectoryDto =>
    ({
      kind: "move_j",
      duration: 0.04,
      ndof: 6,
      dt: 0.02,
      times: [0, 0.02, 0.04],
      q: [READ, READ.map((v, i) => (i < 5 ? v + 0.1 : v)), READ.map((v, i) => (i < 5 ? v + 0.2 : v))],
      qd: [Q0, Q0, Q0],
      tipPath: [[0, 0, 0], [0, 0, 0.1], [0, 0, 0.2]],
      frames: [[[9, 0, 0, 0]], [[8, 0, 0, 0]], [[7, 0, 0, 0]]],
      ok,
      reached: ok ? 1 : 0.5,
      maxJerkRatio: 0.5,
      report: null,
    }) as unknown as TrajectoryDto;
  let T: TrajectoryDto;
  const answers = (more: Record<string, (args: unknown) => unknown> = {}) =>
    mockInvoke.mockImplementation(async (cmd: string, args?: unknown) => {
      if (more[cmd]) return more[cmd](args);
      if (cmd === "plan_for_arm") return T;
      if (cmd === "hw_run") return true;
      return undefined;
    });
  const loads = () => invoked("hw_run_load").map(([, a]) => a as { id: number; samples: number[][]; dt: number; drive: boolean[] });
  const view = () => hwRunView(useStore.getState());
  const onArm = (run: Record<string, unknown> | null) => {
    emit("hw://state", state({ jog: { ...JOG, run } as HwStateEvent["jog"], holding: true, enabled: true, q: READ }));
    flush();
  };
  beforeEach(async () => {
    T = traj();
    replyWith(ok7);
    await useStore.getState().connectHw();
    onArm(null);
    useStore.getState().setMode("motion");
    answers();
  });

  // an episode of the open dataset: read once, shown in Motion, loaded once
  const episode = () => ({ ...traj(), kind: "replay", episode: { index: 4, task: "pick" } }) as TrajectoryDto;
  it("an episode is read, shown as a plan in Motion and loaded, once", async () => {
    const E = episode();
    answers({ rec_replay: () => E });
    useStore.getState().setMode("jog");
    const both = [useStore.getState().loadEpisode(5, 4), useStore.getState().loadEpisode(5, 4)];
    await Promise.all(both);
    const s = useStore.getState();
    expect(invoked("rec_replay").map(([, a]) => a)).toEqual([{ dataset: 5, episode: 4 }]);
    expect(s.mode).toBe("motion");
    expect(s.hwArmPlanning).toBeNull();
    expect(s.traj?.episode).toEqual({ index: 4, task: "pick", dataset: 5 });
    expect(s.playing).toBe(true);
    expect(s.q).toEqual(READ); // the 3D arm stays the reading
    expect(loads()).toHaveLength(1);
    expect(loads()[0]).toMatchObject({ samples: E.q, dt: E.dt, drive: [true, true, true, true, true, false] });
    expect(s.hwRunPlan).toMatchObject({ traj: s.traj, status: "ready" });
  });

  it("an episode's gripper is driven if it moved; one that stood still stays where the arm's is", async () => {
    const moved = episode();
    moved.q = moved.q.map((q, k) => q.map((v, i) => (i === 5 ? v - 0.1 * k : v)));
    answers({ rec_replay: () => moved });
    await useStore.getState().loadEpisode(5, 4);
    expect(loads()[0].drive).toEqual([true, true, true, true, true, true]);
    const still = episode();
    still.q = still.q.map((q) => q.map((v, i) => (i === 5 ? 1.1 : v)));
    const frames = [[[1]], [[2]], [[3]]];
    answers({ rec_replay: () => still, trajectory_frames: () => frames });
    await useStore.getState().loadEpisode(5, 3);
    expect(loads()[1].drive[5]).toBe(false);
    expect(loads()[1].samples.map((q) => q[5])).toEqual([READ[5], READ[5], READ[5]]);
    expect(useStore.getState().traj?.frames).toEqual(frames);
    expect(useStore.getState().traj?.episode?.index).toBe(4);
  });

  // a program or an episode starts where it starts: the way there is a plan
  describe("the way to a plan's start", () => {
    const START = READ.map((v, i) => (i < 5 ? v - 0.3 : v));
    const way = () => ({ ...traj(), q: [READ, START] }) as TrajectoryDto;
    const st = () => useStore.getState();
    const plans = () => invoked("plan_for_arm").map(([, a]) => (a as { req: { qStart: number[]; qGoal: number[] } }).req);
    const run = (more: object) => onArm({ id: st().hwRunPlan!.id, t: 0, duration: 0.04, running: false, peak: 1, off: null, ...more });
    beforeEach(async () => {
      const E = { ...episode(), q: [START, READ, READ] };
      answers({ rec_replay: () => E, plan_for_arm: way });
      await st().loadEpisode(5, 4);
    });
    it("is planned from the arm, and the plan it leads to loads itself once there and let go of", async () => {
      const program = st().traj!;
      await st().planToStart();
      expect(plans()).toMatchObject([{ qStart: READ, qGoal: START }]);
      expect(loads()).toHaveLength(2);
      expect(st().hwRunPlan!.traj.then).toEqual(program);
      // on its way, stopped, there but still held: not yet
      run({ t: 0.02, running: true });
      run({ t: 0.02 });
      run({ t: 0.04, running: true });
      expect(loads()).toHaveLength(2);
      run({ t: 0.04 });
      run({ t: 0.04 });
      await vi.waitFor(() => expect(loads()).toHaveLength(3));
      expect(loads()[2].samples).toEqual(program.q);
      expect(st().traj).toEqual(program);
      expect(st().hwRunPlan).toMatchObject({ status: "ready" });
      expect(st().hwRunPlan!.traj.then).toBeUndefined();
    });
    it("moves the gripper too if the plan does, and leaves it if not", async () => {
      const drives = () => invoked("plan_for_arm").map(([, a]) => (a as { req: { drive: boolean[] } }).req.drive[5]);
      await st().planToStart();
      const open = [...START.slice(0, 5), 1.2];
      const E = { ...episode(), q: [open, READ, READ] };
      answers({ rec_replay: () => E, plan_for_arm: () => ({ ...way(), q: [READ, open] }) });
      await st().loadEpisode(5, 4);
      await st().planToStart();
      expect(plans()[1].qGoal).toEqual(open);
      expect(drives()).toEqual([false, true]);
      expect(loads().map((l) => l.drive[5])).toEqual([false, false, true, true]);
    });
    it("planned again on the way leads to the same plan, and Back loads that one", async () => {
      const program = st().traj!;
      await st().planToStart();
      run({ t: 0.02 });
      await st().planToStart();
      expect(plans()).toHaveLength(2);
      expect(plans()[1].qGoal).toEqual(START);
      expect(st().hwRunPlan!.traj.then).toEqual(program);
      await st().loadPlanAgain();
      expect(st().traj).toEqual(program);
    });
    it("that cannot be made is said on the plan, which stays on the arm", async () => {
      const before = st().hwRunPlan!;
      answers({
        rec_replay: () => before.traj,
        plan_for_arm: () => {
          throw "no way round the table";
        },
      });
      await st().planToStart();
      expect(st().hwRunPlan).toEqual({ ...before, refusal: "no way to its start: no way round the table" });
      expect([st().hwArmPlanning, loads().length]).toEqual([null, 1]);
    });
    it("an episode is read anew each time, as its dataset and the calibration are now", async () => {
      const [moved, reads] = [START.map((v) => v - 0.1), () => invoked("rec_replay").length];
      const now = { ...episode(), q: [moved, READ, READ] };
      answers({ rec_replay: () => now, plan_for_arm: () => ({ ...way(), q: [READ, moved] }) });
      await st().planToStart();
      expect([reads(), plans()[0].qGoal]).toEqual([2, moved]);
      run({ t: 0.04 });
      await vi.waitFor(() => expect(loads()).toHaveLength(3));
      expect([reads(), loads()[2].samples]).toEqual([3, now.q]);
      await st().loadPlanAgain();
      expect([reads(), loads().length]).toEqual([4, 4]);
    });
    it("an episode of a dataset closed since goes nowhere, and says why: once", async () => {
      const closed = {
        rec_replay: () => {
          throw "no dataset is open";
        },
        plan_for_arm: way,
      };
      const reads = () => invoked("rec_replay").length;
      const says = () => hwRunView(st());
      await st().planToStart();
      answers(closed);
      // there: it would load by itself
      run({ t: 0.04 });
      await vi.waitFor(() => expect(says()).toEqual({ state: "refused", why: "no dataset is open" }));
      const asked = reads();
      run({ t: 0.04 });
      run({ t: 0.04 });
      expect([reads(), loads().length, st().hwArmPlanning]).toEqual([asked, 2, null]);
      expect(await st().hwRunPress(1)).toBe(false);
      await st().planToStart();
      await st().loadPlanAgain();
      expect([plans().length, loads().length]).toEqual([1, 2]);
      // opened again: it is loaded
      answers({ rec_replay: () => ({ ...episode(), q: [START, READ, READ] }) });
      await st().loadPlanAgain();
      expect([loads().length, says().state]).toEqual([3, "checking"]);
    });
    it("of a run that is over: the same plan loaded once more", async () => {
      const program = st().traj!;
      run({ t: 0.04 });
      expect(loads()).toHaveLength(1);
      await st().loadPlanAgain();
      expect(loads()).toHaveLength(2);
      expect(loads()[1].samples).toEqual(program.q);
    });
  });

  it("an episode that is refused says so on the card and loads nothing; the plan there stays", async () => {
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    const before = useStore.getState().hwRunPlan;
    answers({
      rec_replay: () => {
        throw "episode 4: it takes joint 2 (shoulder_lift) to 105.0°";
      },
    });
    await useStore.getState().loadEpisode(5, 4);
    const s = useStore.getState();
    expect(s.recError).toBe("episode 4: it takes joint 2 (shoulder_lift) to 105.0°");
    expect(s.hwArmPlanning).toBeNull();
    expect(s.hwRunPlan).toBe(before);
    expect(loads()).toHaveLength(1);
  });

  it("an episode is not loaded on an arm that has gone, or no longer in Motion", async () => {
    for (const leave of [() => useStore.getState().setMode("jog"), () => onArm(null) ?? useStore.setState({ hw: null })]) {
      let give!: (t: TrajectoryDto) => void;
      answers({ rec_replay: () => new Promise((r) => (give = r)) });
      useStore.getState().setMode("motion");
      const loading = useStore.getState().loadEpisode(5, 4);
      await Promise.resolve();
      leave();
      give(episode());
      await loading;
      expect(loads()).toHaveLength(0);
      expect(useStore.getState().hwArmPlanning).toBeNull();
      expect(useStore.getState().traj?.episode).toBeUndefined();
    }
  });

  // a graph's program: previewed and loaded from its own start; the gripper
  // driven only when the program moves it (the session refuses a plan moving
  // a joint it does not drive)
  it("a graph's program loads as it ran, the gripper driven only if it moves; a stale one does not", async () => {
    const { graphKey } = await import("../graph/program");
    const s0 = useStore.getState();
    const key = graphKey(s0.graphNodes, s0.graphEdges, s0.robot?.name);
    const G = { ...traj(), kind: "graph" } as TrajectoryDto;
    useStore.setState({ graphProgram: { traj: G, key, views: 1 } });
    await useStore.getState().loadGraphProgram();
    let s = useStore.getState();
    expect(s.traj).toBe(G);
    expect(s.playing).toBe(true);
    expect(s.q).toEqual(READ); // the 3D arm stays the reading
    expect(loads()).toHaveLength(1);
    expect(loads()[0]).toMatchObject({ samples: G.q, drive: [true, true, true, true, true, false] });
    expect(s.hwRunPlan).toMatchObject({ traj: G, status: "ready", drive: [true, true, true, true, true, false] });
    // a program closing the gripper drives it
    const grip = { ...G, q: G.q.map((q, k) => q.map((v, i) => (i === 5 ? v - 0.1 * k : v))) } as TrajectoryDto;
    useStore.setState({ graphProgram: { traj: grip, key, views: 1 } });
    await useStore.getState().loadGraphProgram();
    expect(loads()[1].drive).toEqual([true, true, true, true, true, true]);
    expect(useStore.getState().hwRunPlan?.drive).toEqual([true, true, true, true, true, true]);
    // a program not moving the gripper, set where the arm's is not: the
    // gripper stays (no goal), so it loads at the arm's, the start not refused
    const elsewhere = { ...G, q: G.q.map((q) => q.map((v, i) => (i === 5 ? 0 : v))) } as TrajectoryDto;
    useStore.setState({ graphProgram: { traj: elsewhere, key, views: 1 } });
    // its preview's frames made again from the samples that load (the jaw)
    const remade = [[[1, 0, 0, 0]], [[2, 0, 0, 0]], [[3, 0, 0, 0]]];
    answers({ trajectory_frames: () => remade });
    await useStore.getState().loadGraphProgram();
    expect(loads()[2].drive[5]).toBe(false);
    expect(loads()[2].samples.map((q) => q[5])).toEqual(G.q.map(() => READ[5]));
    expect(loads()[2].samples.map((q) => q.slice(0, 5))).toEqual(G.q.map((q) => q.slice(0, 5)));
    expect(useStore.getState().traj?.q).toEqual(loads()[2].samples); // the preview is what loads
    const asked = invoked("trajectory_frames");
    expect(asked[asked.length - 1][1]).toEqual({ qs: loads()[2].samples });
    expect(useStore.getState().traj?.frames).toEqual(remade);
    // frames not made: the program's kept (only the jaw differs), still loaded
    answers({
      trajectory_frames: () => {
        throw new Error("no robot loaded");
      },
    });
    await useStore.getState().loadGraphProgram();
    expect(loads()).toHaveLength(4);
    expect(useStore.getState().traj?.frames).toEqual(G.frames);
    expect(loads()[3].samples).toEqual(loads()[2].samples);
    answers();
    // edited since it ran, two Views, or not Motion: nothing loaded
    useStore.setState({ graphProgram: { traj: G, key: key + " ", views: 1 } });
    await useStore.getState().loadGraphProgram();
    useStore.setState({ graphProgram: { traj: G, key, views: 2 } });
    await useStore.getState().loadGraphProgram();
    useStore.setState({ graphProgram: { traj: G, key, views: 1 }, mode: "jog" });
    await useStore.getState().loadGraphProgram();
    expect(loads()).toHaveLength(4);
  });

  it("a program whose frames are still being made is not shown over a plan asked for meanwhile", async () => {
    const { graphKey } = await import("../graph/program");
    const s0 = useStore.getState();
    const G = { ...traj(), kind: "graph" } as TrajectoryDto;
    const elsewhere = { ...G, q: G.q.map((q) => q.map((v, i) => (i === 5 ? 0 : v))) } as TrajectoryDto;
    useStore.setState({ graphProgram: { traj: elsewhere, key: graphKey(s0.graphNodes, s0.graphEdges, s0.robot?.name), views: 1 } });
    let made: (f: unknown) => void = () => {};
    answers({ trajectory_frames: () => new Promise((r) => (made = r)) });
    const loading = useStore.getState().loadGraphProgram();
    await Promise.resolve();
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    made([[[1]], [[2]], [[3]]]);
    await loading;
    expect(useStore.getState().traj).toBe(T);
    expect(loads().map((l) => l.samples)).toEqual([T.q]);
  });

  it("a program whose frames were being made when the session changed is not loaded on the new one", async () => {
    const { graphKey } = await import("../graph/program");
    const s0 = useStore.getState();
    const G = { ...traj(), kind: "graph" } as TrajectoryDto;
    const elsewhere = { ...G, q: G.q.map((q) => q.map((v, i) => (i === 5 ? 0 : v))) } as TrajectoryDto;
    useStore.setState({ graphProgram: { traj: elsewhere, key: graphKey(s0.graphNodes, s0.graphEdges, s0.robot?.name), views: 1 } });
    let made: (f: unknown) => void = () => {};
    answers({ trajectory_frames: () => new Promise((r) => (made = r)) });
    const loading = useStore.getState().loadGraphProgram();
    await Promise.resolve();
    const hw = useStore.getState().hw!;
    useStore.setState({ hw: { ...hw, sessionId: hw.sessionId + 1 } });
    made([[[1]], [[2]], [[3]]]);
    await loading;
    expect(loads()).toHaveLength(0);
  });

  it("a plan asked for before a program is loaded is not shown over it", async () => {
    const { graphKey } = await import("../graph/program");
    const s0 = useStore.getState();
    const G = { ...traj(), kind: "graph" } as TrajectoryDto;
    useStore.setState({ graphProgram: { traj: G, key: graphKey(s0.graphNodes, s0.graphEdges, s0.robot?.name), views: 1 } });
    let reply: (t: TrajectoryDto) => void = () => {};
    answers({ plan_for_arm: () => new Promise<TrajectoryDto>((r) => (reply = r)) });
    const planning = useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    await useStore.getState().loadGraphProgram();
    reply(T);
    await planning;
    expect(useStore.getState().traj).toBe(G);
    expect(loads()).toHaveLength(1);
    expect(useStore.getState().hwRunPlan?.traj).toBe(G);
  });

  it("starts at the reading with the gripper held, never moves the 3D arm, previews, loads, and runs", async () => {
    const frames = [[1, 0, 0, 0]]; // the reading's
    expect(useStore.getState().frames).toEqual(frames);
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    const req = (invoked("plan_for_arm")[0][1] as { req: { qStart: number[]; qGoal: number[]; drive: boolean[]; sessionId: number } }).req;
    // planned within the session's soft limits: it is named
    expect(req.sessionId).toBe(7);
    expect(req.qStart).toEqual(READ);
    expect(req.qGoal).toEqual([1, 1, 1, 1, 1, 0.6]);
    expect(req.drive).toEqual([true, true, true, true, true, false]);
    expect(invoked("plan_move_j")).toHaveLength(0);
    let s = useStore.getState();
    expect(s.traj).toBe(T);
    expect(s.q).toEqual(READ);
    expect(s.frames).toEqual(frames);
    expect(s.playing).toBe(true); // the preview plays
    const [load] = loads();
    expect(load).toEqual({ sessionId: 7, id: load.id, samples: T.q, dt: 0.02, drive: [true, true, true, true, true, false] });
    expect(s.hwRunPlan).toEqual({ id: load.id, traj: T, status: "ready", why: null, seen: false, refusal: null, drive: load.drive });
    // loaded, but no state has carried it yet: still on its way, not "dropped"
    expect(view().state).toBe("checking");
    onArm({ id: load.id, t: 0, duration: 0.04, running: false, peak: 1 });
    expect(view().state).toBe("ready");
    expect(useStore.getState().hwRunPlan!.seen).toBe(true);
    expect(await useStore.getState().hwRunPress(5)).toBe(true);
    expect(invoked("hw_run")[0][1]).toEqual({ sessionId: 7, hold: 5, id: load.id });
    // the preview goes where the plan goes; the 3D arm stays the reading
    useStore.getState().seek(0.04);
    s = useStore.getState();
    expect(hwGhostFrames(s)).toBe(T.frames[2]);
    expect(s.q).toEqual(READ);
    expect(s.frames).toEqual(frames);
    // run to its end: the arm is where the plan ends, the preview goes
    onArm({ id: load.id, t: 0.04, duration: 0.04, running: false, peak: 1 });
    expect(view().state).toBe("done");
    expect(hwGhostFrames(useStore.getState())).toBeNull();
    // a state without it (a new calibration: a new gate): the arm let it go
    onArm(null);
    expect(view().state).toBe("dropped");
  });

  it("a run let go of, or refused, ends the take it began, and no other", async () => {
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    onArm({ id: loads()[0].id, t: 0, duration: 0.04, running: false, peak: 1 });
    const was = useStore.getState();
    const begins = vi.fn(async (hold: number) => (hold === 24 ? "over" : "go") as "go" | "over");
    const ended = vi.fn(async (_hold: number) => {});
    useStore.setState({ recRuns: true, recRunBegins: begins, recRunEnded: ended });
    try {
      // let go of while the take began: the arm answers that the hold is over
      answers({ hw_run: () => false });
      expect(await useStore.getState().hwRunPress(21)).toBe(false);
      expect(ended.mock.calls).toEqual([[21]]);
      answers({ hw_run: () => Promise.reject("clear the stop first") });
      expect(await useStore.getState().hwRunPress(22)).toBe(false);
      expect(ended.mock.calls).toEqual([[21], [22]]);
      answers({ hw_run: () => true });
      expect(await useStore.getState().hwRunPress(23)).toBe(true);
      expect(await useStore.getState().hwRunPress(23)).toBe(true);
      expect(begins.mock.calls).toEqual([[21], [22], [23]]);
      expect(ended.mock.calls).toHaveLength(2);
      useStore.getState().hwJogRelease(23);
      expect(ended.mock.calls[2]).toEqual([23]);
      // let go of before its take began: the arm is not asked, and nothing is wrong
      const asked = invoked("hw_run").length;
      expect(await useStore.getState().hwRunPress(24)).toBe(false);
      expect(invoked("hw_run")).toHaveLength(asked);
      expect(useStore.getState().hwRunPlan?.refusal ?? null).toBeNull();
    } finally {
      useStore.setState({ recRuns: false, recRunBegins: was.recRunBegins, recRunEnded: was.recRunEnded });
    }
  });

  it("a plan asked for takes the last one off Run until it lands; its refusal is said on it", async () => {
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    const id = loads()[0].id;
    onArm({ id, t: 0, duration: 0.04, running: false, peak: 1 });
    expect(view().state).toBe("ready");
    let fail!: (e: unknown) => void;
    answers({ plan_for_arm: () => new Promise((_, no) => (fail = no)) });
    const p = useStore.getState().planMoveJ([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
    await vi.waitFor(() => expect(invoked("plan_for_arm")).toHaveLength(2));
    expect(view().state).toBe("checking");
    expect(await useStore.getState().hwRunPress(1)).toBe(false);
    const why = "the plan takes gripper_link below the surface the arm stands on (at its end): pick another goal";
    fail(why);
    await p;
    expect(view()).toEqual({ state: "refused", why });
    expect(useStore.getState().error).toBe(why);
    expect(await useStore.getState().hwRunPress(2)).toBe(false);
    expect(invoked("hw_run")).toHaveLength(0);
    useStore.setState({ error: null });
  });

  it("a plan failing after the arm stopped taking plans is not said, and the last one is as it was", async () => {
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    const id = loads()[0].id;
    onArm({ id, t: 0, duration: 0.04, running: false, peak: 1 });
    const before = useStore.getState().hwRunPlan;
    let fail!: (e: unknown) => void;
    answers({ plan_for_arm: () => new Promise((_, no) => (fail = no)) });
    const p = useStore.getState().planMoveJ([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
    await vi.waitFor(() => expect(invoked("plan_for_arm")).toHaveLength(2));
    useStore.setState((st) => ({ hw: { ...st.hw!, jog: null } }));
    fail("no way around it was found");
    await p;
    expect(useStore.getState().error).toBeNull();
    expect(useStore.getState().hwRunPlan).toBe(before);
  });

  // Codex 12 Dec: the last one's load landing while another is asked for
  // put it back on Run; the one asked for failing then left it runnable
  it("a plan asked for while the last one still loads keeps it off Run, and refused with it", async () => {
    for (const landsFirst of [true, false]) {
      let loaded!: () => void;
      let fail!: (e: unknown) => void;
      answers({ hw_run_load: () => new Promise<void>((r) => (loaded = r)) });
      const n = loads().length;
      const a = useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
      await vi.waitFor(() => expect(loads()).toHaveLength(n + 1));
      const id = loads()[n].id;
      answers({ plan_for_arm: () => new Promise((_, no) => (fail = no)) });
      const b = useStore.getState().planMoveJ([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
      await vi.waitFor(() => expect(useStore.getState().hwArmPlanning).not.toBeNull());
      if (landsFirst) {
        loaded();
        await a;
        onArm({ id, t: 0, duration: 0.04, running: false, peak: 1 });
        expect(view().state).toBe("checking");
        expect(await useStore.getState().hwRunPress(1)).toBe(false);
      }
      fail("no way around it was found");
      await b;
      if (!landsFirst) {
        loaded();
        await a;
        onArm({ id, t: 0, duration: 0.04, running: false, peak: 1 });
      }
      expect(view()).toEqual({ state: "refused", why: "no way around it was found" });
      expect(await useStore.getState().hwRunPress(2)).toBe(false);
      expect(invoked("hw_run")).toHaveLength(0);
    }
    // the next one landing: the refusal said for the last goes with it
    expect(useStore.getState().error).toBe("no way around it was found");
    answers();
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    expect(useStore.getState().error).toBeNull();
  });

  // Codex 12 Dec: two asked for, then a calibration began: the last one stayed
  // "checking" for good; and one made for the limits before a calibration
  // must not land after it
  it("plans asked for when a calibration begins are dropped, and the last one is as it was", async () => {
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    const id = loads()[0].id;
    onArm({ id, t: 0, duration: 0.04, running: false, peak: 1 });
    const before = useStore.getState().hwRunPlan;
    const replies: ((t: TrajectoryDto) => void)[] = [];
    answers({ plan_for_arm: () => new Promise<TrajectoryDto>((r) => replies.push(r)) });
    const b = useStore.getState().planMoveJ([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
    const c = useStore.getState().planMoveJ([0.2, 0.2, 0.2, 0.2, 0.2, 0.2]);
    await vi.waitFor(() => expect(replies).toHaveLength(2));
    expect(view().state).toBe("checking");
    // calibrating: the session has no jog; the replies land before the
    // state's frame is drawn
    emit("hw://state", state({ jog: null, holding: true, enabled: true, q: READ }));
    expect(useStore.getState().hwArmPlanning).toBeNull();
    replies.forEach((r) => r(traj()));
    await Promise.all([b, c]);
    expect(loads()).toHaveLength(1);
    flush();
    // the calibration done
    onArm({ id, t: 0, duration: 0.04, running: false, peak: 1 });
    expect(useStore.getState().hwRunPlan).toBe(before);
    expect(view().state).toBe("ready");
  });

  // Codex 12 Dec: a program whose frames are made first left the last plan
  // runnable meanwhile
  it("a graph's program keeps the last plan off Run while its frames are made", async () => {
    const { graphKey } = await import("../graph/program");
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    const id = loads()[0].id;
    onArm({ id, t: 0, duration: 0.04, running: false, peak: 1 });
    expect(view().state).toBe("ready");
    let framed!: (f: unknown) => void;
    answers({ trajectory_frames: () => new Promise((r) => (framed = r)) });
    const s0 = useStore.getState();
    // the program's gripper, which it does not move, is not where the arm's is
    const G = { ...traj(), kind: "graph" } as TrajectoryDto;
    const P = { ...G, q: G.q.map((q) => q.map((v, i) => (i === 5 ? v + 0.3 : v))) } as TrajectoryDto;
    useStore.setState({ graphProgram: { traj: P, key: graphKey(s0.graphNodes, s0.graphEdges, s0.robot?.name), views: 1 } });
    const g = useStore.getState().loadGraphProgram();
    await vi.waitFor(() => expect(invoked("trajectory_frames")).toHaveLength(1));
    expect(view().state).toBe("checking");
    expect(await useStore.getState().hwRunPress(1)).toBe(false);
    framed(G.frames);
    await g;
    expect(useStore.getState().hwArmPlanning).toBeNull();
    expect(loads()).toHaveLength(2);
  });

  // Codex 12 Dec: one asked for after a jog-less state arrived but before it
  // was drawn saw the jog from before
  it("a plan asked for as a calibration begins is dropped when its state is drawn", async () => {
    let reply!: (t: TrajectoryDto) => void;
    answers({ plan_for_arm: () => new Promise<TrajectoryDto>((r) => (reply = r)) });
    emit("hw://state", state({ jog: null, holding: true, enabled: true, q: READ }));
    const p = useStore.getState().planMoveJ([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
    await vi.waitFor(() => expect(useStore.getState().hwArmPlanning).not.toBeNull());
    flush();
    expect(useStore.getState().hwArmPlanning).toBeNull();
    onArm(null);
    reply(traj());
    await p;
    expect(loads()).toHaveLength(0);
  });

  it("a graph's program whose frames were made across a calibration is not loaded", async () => {
    const { graphKey } = await import("../graph/program");
    let framed!: (f: unknown) => void;
    answers({ trajectory_frames: () => new Promise((r) => (framed = r)) });
    const s0 = useStore.getState();
    const G = { ...traj(), kind: "graph" } as TrajectoryDto;
    // its gripper set to the arm's reading, under the calibration then
    const P = { ...G, q: G.q.map((q) => q.map((v, i) => (i === 5 ? v + 0.3 : v))) } as TrajectoryDto;
    useStore.setState({ graphProgram: { traj: P, key: graphKey(s0.graphNodes, s0.graphEdges, s0.robot?.name), views: 1 } });
    const g = useStore.getState().loadGraphProgram();
    await vi.waitFor(() => expect(invoked("trajectory_frames")).toHaveLength(1));
    emit("hw://state", state({ jog: null, holding: true, enabled: true, q: READ }));
    flush();
    onArm(null);
    framed(G.frames);
    await g;
    expect(loads()).toHaveLength(0);
    expect(useStore.getState().hwArmPlanning).toBeNull();
  });

  it("a graph's program loaded while a plan is made: the plan is not shown over it", async () => {
    const { graphKey } = await import("../graph/program");
    let reply!: (t: TrajectoryDto) => void;
    answers({ plan_for_arm: () => new Promise<TrajectoryDto>((r) => (reply = r)) });
    const p = useStore.getState().planMoveJ([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
    await vi.waitFor(() => expect(useStore.getState().hwArmPlanning).not.toBeNull());
    const s0 = useStore.getState();
    const G = { ...traj(), kind: "graph" } as TrajectoryDto;
    useStore.setState({ graphProgram: { traj: G, key: graphKey(s0.graphNodes, s0.graphEdges, s0.robot?.name), views: 1 } });
    await useStore.getState().loadGraphProgram();
    expect(useStore.getState().hwArmPlanning).toBeNull();
    reply(traj());
    await p;
    expect(useStore.getState().traj).toBe(G);
    expect(loads()).toHaveLength(1);
    onArm({ id: loads()[0].id, t: 0, duration: 0.04, running: false, peak: 1 });
    expect(view().state).toBe("ready");
  });

  it("a press refused is said in the Run bar until one goes through", async () => {
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    const id = loads()[0].id;
    onArm({ id, t: 0, duration: 0.04, running: false, peak: 1 });
    const why = "the arm is not at the plan's start (joint 2 is 5.0° off): plan from where it is";
    answers({
      hw_run: () => {
        throw why;
      },
    });
    expect(await useStore.getState().hwRunPress(1)).toBe(false);
    expect(view()).toMatchObject({ state: "ready", refusal: why });
    expect(useStore.getState().hwError).toBe(why);
    answers();
    expect(await useStore.getState().hwRunPress(2)).toBe(true);
    expect(view()).toMatchObject({ state: "ready", refusal: null });
    // the Arm card said it too: gone with it (it stayed 9 min, driven 11 Dec)
    expect(useStore.getState().hwError).toBeNull();
  });

  it("a press refused for a Stop is not said once the Stop is cleared", async () => {
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    const id = loads()[0].id;
    onArm({ id, t: 0.01, duration: 0.04, running: false, peak: 1 });
    const latched = "Stop is latched: clear it first";
    answers({
      hw_run: () => {
        throw latched;
      },
    });
    useStore.setState({ hw: { ...useStore.getState().hw!, estopped: true } });
    expect(await useStore.getState().hwRunPress(1)).toBe(false);
    expect(view()).toMatchObject({ state: "ready", refusal: latched });
    useStore.setState({ hw: { ...useStore.getState().hw!, estopped: false } });
    expect(view()).toMatchObject({ state: "ready", refusal: null });
  });

  it("a refusal for an older hold, answered after a newer hold went through, is not said", async () => {
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    const id = loads()[0].id;
    onArm({ id, t: 0, duration: 0.04, running: false, peak: 1 });
    const why = "the arm is not at the plan's start (joint 2 is 5.0° off): plan from where it is";
    let refuse: (e: unknown) => void = () => {};
    answers({ hw_run: () => new Promise<boolean>((_, no) => (refuse = no)) });
    const older = useStore.getState().hwRunPress(1);
    answers();
    expect(await useStore.getState().hwRunPress(2)).toBe(true);
    refuse(why);
    expect(await older).toBe(false);
    expect(view()).toMatchObject({ state: "ready", refusal: null });
    expect(useStore.getState().hwError).toBeNull();
  });

  it("an error that is not the run's own stays when a press goes through; a new plan takes the old refusal away", async () => {
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    const id = loads()[0].id;
    onArm({ id, t: 0, duration: 0.04, running: false, peak: 1 });
    const why = "the arm left the plan's path (joint 1 is 35.1° off it): plan again";
    answers({
      hw_run: () => {
        throw why;
      },
    });
    await useStore.getState().hwRunPress(1);
    expect(useStore.getState().hwError).toBe(why);
    // another error since: the card's, not the run's
    useStore.setState({ hwError: "motor 3 timed out" });
    answers();
    await useStore.getState().hwRunPress(2);
    expect(useStore.getState().hwError).toBe("motor 3 timed out");
    // refused again, then planned again: the refusal goes with its plan
    answers({
      hw_run: () => {
        throw why;
      },
    });
    await useStore.getState().hwRunPress(3);
    expect(useStore.getState().hwError).toBe(why);
    answers();
    await useStore.getState().planMoveJ([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
    expect(useStore.getState().hwError).toBeNull();
  });

  it("ready, a hold the session would refuse from where the arm is is said before a press, in its words", async () => {
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    const id = loads()[0].id;
    const why = "the arm left the plan's path (joint 1 is 35.0° off it): plan again";
    onArm({ id, t: 0.02, duration: 0.04, running: false, peak: 1, off: why });
    expect(view()).toMatchObject({ state: "ready", off: why });
    // nothing said (or held, or not sent): nothing
    onArm({ id, t: 0.02, duration: 0.04, running: false, peak: 1, off: null });
    expect(view()).toMatchObject({ state: "ready", off: null });
    onArm({ id, t: 0.02, duration: 0.04, running: false, peak: 1 });
    expect(view()).toMatchObject({ state: "ready", off: null });
    onArm({ id, t: 0.02, duration: 0.04, running: true, peak: 1, off: why });
    expect(view()).toMatchObject({ state: "running" });
  });

  // a refusal landing after its plan was replaced: nothing would clear it
  it("a press refused for a plan since replaced is not said in the Arm card", async () => {
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    const id = loads()[0].id;
    onArm({ id, t: 0, duration: 0.04, running: false, peak: 1 });
    let refuse: (e: string) => void = () => {};
    answers({ hw_run: () => new Promise((_, no) => (refuse = no)) });
    const pressed = useStore.getState().hwRunPress(1);
    answers();
    await useStore.getState().planMoveJ([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
    refuse("the arm is not at the plan's start (joint 2 is 3.0° off it): plan from where it is");
    expect(await pressed).toBe(false);
    expect(useStore.getState().hwError).toBeNull();
  });

  it("the load and a press go as the backend reads them (pinned in the wire fixture)", async () => {
    T = { ...traj(), q: wire.runLoadReq.samples, dt: wire.runLoadReq.dt };
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    const [load] = loads();
    expect(load).toEqual({ ...wire.runLoadReq, id: load.id });
    onArm({ id: load.id, t: 0, duration: 0.02, running: false, peak: 1 });
    await useStore.getState().hwRunPress(wire.runReq.hold);
    expect(invoked("hw_run")[0][1]).toEqual({ ...wire.runReq, id: load.id });
  });

  it("the see-through arm is the arm's plan in Motion only: no arm, the solid robot plays it", () => {
    const at = {
      mode: "motion" as const,
      hw: useStore.getState().hw,
      hwConnecting: false,
      traj: T,
      playhead: 0.02,
      hwRunPlan: null,
      hwJogSpeed: 30,
    };
    expect(hwGhostFrames(at)).toBe(T.frames[1]);
    expect(hwGhostFrames({ ...at, hw: null })).toBeNull();
    expect(hwGhostFrames({ ...at, mode: "jog" })).toBeNull();
  });

  // a graph's program: steps not all dt (a Sequence keeps a move's short last
  // step inside); the ghost goes by its times, to its last pose at the end
  it("the see-through arm of a program goes by its times, to its last pose", () => {
    const G = { ...T, kind: "graph", dt: 0.02, times: [0, 0.02, 0.024], duration: 0.024 } as TrajectoryDto;
    const at = (playhead: number) =>
      hwGhostFrames({ mode: "motion", hw: useStore.getState().hw, hwConnecting: false, traj: G, playhead, hwRunPlan: null, hwJogSpeed: 30 });
    expect(at(0.023)).toBe(G.frames[2]);
    expect(at(0.024)).toBe(G.frames[2]);
    expect(at(0.019)).toBe(G.frames[1]);
  });

  it("to a saved pose: a joint move from the reading, the gripper held", async () => {
    useStore.setState({ poses: [{ name: "pick", q: [0.5, 0.5, 0.5, 0.5, 0.5, 0.9] }] });
    await useStore.getState().planMoveToPose("pick");
    expect(invoked("plan_move_to_pose")).toHaveLength(0);
    const req = (invoked("plan_for_arm")[0][1] as { req: { qStart: number[]; qGoal: number[] } }).req;
    expect(req.qGoal).toEqual([0.5, 0.5, 0.5, 0.5, 0.5, 0.6]);
    expect(loads()).toHaveLength(1);
  });

  it("nothing is planned in Jog, or before the arm is read as one", async () => {
    useStore.getState().setMode("jog");
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    useStore.getState().setMode("motion");
    useStore.setState((st) => ({ hw: { ...st.hw!, jog: null } }));
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    expect(invoked("plan_for_arm")).toHaveLength(0);
    expect(hwGhostFrames(useStore.getState())).toBeNull();
  });

  it("a plan that lands after the arm stopped taking plans is dropped", async () => {
    let reply!: (t: TrajectoryDto) => void;
    answers({ plan_for_arm: () => new Promise((r) => (reply = r)) });
    const p = useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    await vi.waitFor(() => expect(invoked("plan_for_arm")).toHaveLength(1));
    useStore.getState().setMode("jog");
    reply(T);
    await p;
    expect(useStore.getState().traj).toBeNull();
    expect(loads()).toHaveLength(0);
  });

  it("a refused load keeps its reason; a plan stopped short is not loaded", async () => {
    const why = "the plan takes the arm into itself (a and b, between its poses 0 and 1)";
    answers({
      hw_run_load: () => {
        throw why;
      },
    });
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    expect(view()).toEqual({ state: "refused", why });
    T = traj(false);
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    expect(loads()).toHaveLength(1);
    expect(view()).toMatchObject({ state: "refused", why: expect.stringMatching(/stopped short/) });
  });

  it("a load that lands late is not taken for a newer one; Stop and other requests go meanwhile", async () => {
    let first!: () => void;
    answers({ hw_run_load: () => new Promise<void>((r) => (first = r)) });
    const p1 = useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    await vi.waitFor(() => expect(loads()).toHaveLength(1));
    expect(view().state).toBe("checking");
    expect(useStore.getState().hwBusy).toBe(false);
    await useStore.getState().hwStop();
    expect(invoked("hw_stop")).toHaveLength(1);
    const T1 = T;
    T = traj();
    answers();
    await useStore.getState().planMoveJ([0, 0, 0, 0, 0, 0]);
    first();
    await p1;
    const plan = useStore.getState().hwRunPlan!;
    expect(plan.traj).toBe(T);
    expect(plan.traj).not.toBe(T1);
    expect(plan.id).toBe(loads()[1].id);
  });

  it("Run presses nothing for a plan still checked, or one no longer on screen", async () => {
    answers({ hw_run_load: () => new Promise<void>(() => {}) });
    void useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    await vi.waitFor(() => expect(loads()).toHaveLength(1));
    expect(await useStore.getState().hwRunPress(1)).toBe(false);
    answers();
    await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    onArm({ id: loads()[1].id, t: 0, duration: 0.04, running: false, peak: 1 });
    useStore.getState().clearTraj();
    expect(view().state).toBe("none");
    expect(await useStore.getState().hwRunPress(2)).toBe(false);
    expect(invoked("hw_run")).toHaveLength(0);
  });

  // what the arm did while Run was held: fetched as each hold ends
  describe("its report", () => {
    const REP = (id: number, rows = 3) => ({ id, rows, held: 0.03, truncated: false, drive: [], joints: [], series: { held: [], t: [], goal: [], measured: [], starts: [] } });
    const reports = () => invoked("hw_run_report").map(([, a]) => a);
    const planned = async () => {
      await useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
      const all = loads();
      return all[all.length - 1].id;
    };
    const run = (id: number, p: Record<string, unknown> = {}) => ({ id, t: 0, duration: 0.04, running: false, peak: 1, ...p });

    it("a hold that ends is reported: once, for this plan, from the session's state (not the button)", async () => {
      answers({ hw_run_report: (a) => REP((a as { id: number }).id) });
      const id = await planned();
      onArm(run(id));
      onArm(run(id, { running: true, t: 0.01 }));
      expect(reports()).toEqual([]);
      onArm(run(id, { running: false, t: 0.02 }));
      expect(reports()).toEqual([{ sessionId: 7, id }]);
      await vi.waitFor(() => expect(useStore.getState().hwRunReport).toEqual(REP(id)));
      // nothing new: no fetch
      onArm(run(id, { running: false, t: 0.02 }));
      expect(reports()).toHaveLength(1);
      // a hold begun and ended between two frames shows as the clock moved
      onArm(run(id, { running: false, t: 0.03 }));
      expect(reports()).toHaveLength(2);
      // a hold at the end, where the clock no longer moves: still what the arm did
      onArm(run(id, { running: true, t: 0.03 }));
      onArm(run(id, { running: false, t: 0.03 }));
      expect(reports()).toHaveLength(3);
    });

    it("another plan's run ending, or the plan dropped, fetches nothing", async () => {
      answers({ hw_run_report: (a) => REP((a as { id: number }).id) });
      const id = await planned();
      onArm(run(id + 1, { running: true }));
      onArm(run(id + 1, { running: false, t: 0.02 }));
      onArm(run(id, { running: true }));
      onArm(null);
      expect(reports()).toEqual([]);
    });

    it("only the newest reply is shown; a plan gone meanwhile is not an error, and the report shown stays", async () => {
      const replies: ((r: unknown) => void)[] = [];
      answers({ hw_run_report: () => new Promise((ok) => replies.push(ok)) });
      const id = await planned();
      onArm(run(id, { running: true }));
      onArm(run(id, { t: 0.01 }));
      onArm(run(id, { running: true, t: 0.01 }));
      onArm(run(id, { t: 0.02 }));
      expect(replies).toHaveLength(2);
      replies[1](REP(id, 2));
      await vi.waitFor(() => expect(useStore.getState().hwRunReport).toEqual(REP(id, 2)));
      replies[0](REP(id, 1));
      await Promise.resolve();
      await Promise.resolve();
      expect(useStore.getState().hwRunReport).toEqual(REP(id, 2));
      // the plan left the arm: refused, quietly
      answers({ hw_run_report: async () => Promise.reject("this plan is no longer on the arm: plan again") });
      onArm(run(id, { running: true, t: 0.02 }));
      onArm(run(id, { t: 0.03 }));
      expect(reports()).toHaveLength(3);
      // the same, awaited: settled, and still no error
      await useStore.getState().hwRunReportFetch(id);
      expect(reports()).toHaveLength(4);
      expect(useStore.getState().hwError).toBeNull();
      expect(useStore.getState().hwRunReport).toEqual(REP(id, 2));
    });

    it("a reply for a plan replaced meanwhile is not shown", async () => {
      let reply: (r: unknown) => void = () => {};
      answers({ hw_run_report: () => new Promise((ok) => (reply = ok)) });
      const id = await planned();
      onArm(run(id, { running: true }));
      onArm(run(id, { t: 0.01 }));
      const next = await planned();
      expect(next).not.toBe(id);
      reply(REP(id));
      await Promise.resolve();
      await Promise.resolve();
      expect(useStore.getState().hwRunReport).toBeNull();
    });

    it("Export: a save dialog (a .csv table or .json); the session writes it; cancelled, nothing; another plan on the arm, no dialog", async () => {
      answers({ hw_run_report: (a) => REP((a as { id: number }).id) });
      const id = await planned();
      onArm(run(id, { running: true }));
      onArm(run(id, { t: 0.02 }));
      await vi.waitFor(() => expect(useStore.getState().hwRunReport).toEqual(REP(id)));
      expect(hwRunExportBlocked(useStore.getState())).toBeNull();
      vi.mocked(save).mockResolvedValueOnce("/runs/a.csv");
      await useStore.getState().hwRunExport();
      const opts = vi.mocked(save).mock.calls[0][0]!;
      expect(opts.defaultPath).toBe(`run-${id}.csv`);
      expect(opts.filters!.map((f: { extensions: string[] }) => f.extensions)).toEqual([["csv"], ["json"]]);
      expect(invoked("hw_run_export").map(([, a]) => a)).toEqual([{ sessionId: 7, id, path: "/runs/a.csv" }]);
      // the backend's own names for it
      expect(Object.keys(invoked("hw_run_export")[0][1] as object).sort()).toEqual(Object.keys(wire.runExportReq).sort());
      expect(Object.keys(reports()[0] as object).sort()).toEqual(["id", "sessionId"]);
      // said beside Export: the file's name, for this report
      expect(useStore.getState().hwRunSaved).toEqual({ id, rows: REP(id).rows, name: "a.csv" });
      vi.mocked(save).mockResolvedValueOnce(null);
      await useStore.getState().hwRunExport();
      expect(invoked("hw_run_export")).toHaveLength(1);
      // another plan loaded: the report stays, its rows are gone
      const dialogs = vi.mocked(save).mock.calls.length;
      const next = await planned();
      onArm(run(next));
      expect(useStore.getState().hwRunReport).toEqual(REP(id));
      expect(hwRunExportBlocked(useStore.getState())).toMatch(/no longer on the arm/);
      await useStore.getState().hwRunExport();
      expect(vi.mocked(save).mock.calls.length).toBe(dialogs);
      expect(invoked("hw_run_export")).toHaveLength(1);
    });

    it("an export the session refused is not said saved", async () => {
      answers({
        hw_run_report: (a) => REP((a as { id: number }).id),
        hw_run_export: () => {
          throw "could not write /runs/b.csv: denied";
        },
      });
      const id = await planned();
      onArm(run(id, { running: true }));
      onArm(run(id, { t: 0.02 }));
      await vi.waitFor(() => expect(useStore.getState().hwRunReport).toEqual(REP(id)));
      vi.mocked(save).mockResolvedValueOnce("/runs/b.csv");
      await useStore.getState().hwRunExport();
      expect(useStore.getState().hwRunSaved).toBeNull();
      expect(useStore.getState().hwError).toMatch(/denied/);
    });

    it("why an export cannot be made", () => {
      const s = useStore.getState();
      expect(hwRunExportBlocked({ ...s, hwRunReport: null })).toBe("no run yet");
      const r = REP(3) as never;
      expect(hwRunExportBlocked({ ...s, hw: null, hwRunReport: r })).toMatch(/not connected/);
      const hw = { ...s.hw!, jog: { ...JOG, run: run(3) } } as HwInfo;
      expect(hwRunExportBlocked({ hw, hwRunReport: r })).toBeNull();
      // judged by the plan the session holds, not the one asked for last
      expect(hwRunExportBlocked({ hw: { ...hw, jog: { ...JOG, run: run(4) } } as HwInfo, hwRunReport: r })).toMatch(/no longer on the arm/);
      expect(hwRunExportBlocked({ hw: { ...hw, jog: { ...JOG, run: null } } as HwInfo, hwRunReport: r })).toMatch(/no longer on the arm/);
    });

    // the next plan refused at its load (a collision): the session never
    // took it, and still holds this one and its rows (Codex 11 Dec)
    it("a next plan the session refused leaves the run's rows to save", async () => {
      answers({ hw_run_report: (a) => REP((a as { id: number }).id) });
      const id = await planned();
      onArm(run(id));
      await useStore.getState().hwRunReportFetch(id);
      expect(useStore.getState().hwRunReport).toEqual(REP(id));
      answers({
        hw_run_load: () => {
          throw "the plan takes the arm into itself (2 and 4, 0.30 s into the plan)";
        },
      });
      await planned();
      expect(useStore.getState().hwRunPlan?.status).toBe("refused");
      onArm(run(id));
      expect(hwRunExportBlocked(useStore.getState())).toBeNull();
    });
  });

  // two Plans asked for: replies can land out of order (one goal takes the
  // planner longer); the screen and the arm get the one asked for last
  it("only the newest Plan's reply is shown and loaded; an older one landing after it, or failing, is dropped", async () => {
    const replies: ((t: unknown) => void)[] = [];
    const fails: ((e: unknown) => void)[] = [];
    mockInvoke.mockImplementation(async (cmd: string) => {
      if (cmd === "plan_for_arm") return new Promise((ok, no) => (replies.push(ok), fails.push(no)));
      return undefined;
    });
    const A = { ...traj(), duration: 0.04 } as TrajectoryDto;
    const B = { ...traj(), duration: 0.06 } as TrajectoryDto;
    const first = useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    const second = useStore.getState().planMoveJ([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
    replies[1](B);
    await second;
    expect(useStore.getState().traj).toBe(B);
    replies[0](A);
    await first;
    expect(useStore.getState().traj).toBe(B);
    expect(loads()).toHaveLength(1);
    expect(useStore.getState().hwRunPlan!.traj).toBe(B);
    // an older one failing after a newer one asked for: no error said
    const third = useStore.getState().planMoveJ([1, 1, 1, 1, 1, 1]);
    const fourth = useStore.getState().planMoveJ([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
    fails[2]("no path");
    await third;
    expect(useStore.getState().error).toBeNull();
    replies[3](A);
    await fourth;
    expect(useStore.getState().traj).toBe(A);
  });
});

describe("dragging the tip of a real arm", () => {
  const AT = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
  const POSE = Array.from({ length: 16 }, (_, i) => (i % 5 === 0 ? 1 : 0));
  let solution = AT;
  beforeEach(async () => {
    vi.useFakeTimers();
    replyWith(ok7);
    await useStore.getState().connectHw();
    solution = AT;
    mockInvoke.mockImplementation(async (cmd: string) => {
      if (cmd === "hw_move_to") return true;
      if (cmd === "solve_ik_governed") return { q: solution, success: true, residual: 0 };
      return undefined;
    });
    useStore.setState((st) => ({
      robot: { ...ROBOT, frames: [{ name: "moving_jaw" }], tip: 0 } as unknown as RobotInfo,
      q: AT,
      hw: {
        ...st.hw!,
        seen: true,
        link: "arm",
        holding: true,
        enabled: true,
        estopped: false,
        check: null,
        jog: { speedDeg: 30, latched: null, joint: null, target: null, run: null },
      },
    }));
  });
  afterEach(() => {
    useStore.getState().hwDragEnd();
    vi.useRealTimers();
  });
  const moves = () => invoked("hw_move_to").map(([, a]) => a as { hold: number; target: number[] });

  it("starts only when the arm can move now", () => {
    useStore.setState((st) => ({ hw: { ...st.hw!, enabled: false } }));
    useStore.getState().hwDragStart();
    expect(moves()).toHaveLength(0);
  });

  it("holds where the arm is, solves with the gripper locked off the last target, then follows", async () => {
    useStore.getState().hwDragStart();
    expect(moves()[0]).toEqual({ sessionId: 7, hold: moves()[0].hold, target: AT });
    solution = AT.map((x, i) => (i === 5 ? 1.2 : x + 0.05));
    useStore.getState().hwDragTo(POSE);
    await vi.advanceTimersByTimeAsync(0);
    expect(invoked("solve_ik_governed")[0][1]).toEqual({
      req: { target: POSE, seed: AT, frame: "moving_jaw", locked: [5], positionFirst: true },
    });
    await vi.advanceTimersByTimeAsync(100);
    const last = moves()[moves().length - 1];
    expect(last.target).toEqual(AT.map((x, i) => (i === 5 ? x : x + 0.05)));
    expect(new Set(moves().map((m) => m.hold)).size).toBe(1);
    useStore.getState().hwDragEnd();
    expect(invoked("hw_jog_release")).toEqual([["hw_jog_release", { sessionId: 7, hold: last.hold }]]);
    const n = moves().length;
    await vi.advanceTimersByTimeAsync(500);
    expect(moves()).toHaveLength(n);
  });

  it("a pointer let go anywhere, the window's focus or a hidden tab end the drag", () => {
    const ends: (() => void)[] = [
      () => window.dispatchEvent(new Event("pointerup")),
      () => window.dispatchEvent(new Event("pointercancel")),
      () => window.dispatchEvent(new Event("blur")),
      () => {
        Object.defineProperty(document, "hidden", { configurable: true, get: () => true });
        document.dispatchEvent(new Event("visibilitychange"));
        Object.defineProperty(document, "hidden", { configurable: true, get: () => false });
      },
    ];
    for (const [k, end] of ends.entries()) {
      useStore.getState().hwDragStart();
      end();
      expect(invoked("hw_jog_release"), `way ${k}`).toHaveLength(k + 1);
    }
  });

  it("listens for a let go in the capture phase, and takes every listener away when it ends", () => {
    const on = vi.spyOn(window, "addEventListener");
    const off = vi.spyOn(window, "removeEventListener");
    const docOff = vi.spyOn(document, "removeEventListener");
    useStore.getState().hwDragStart();
    const up = on.mock.calls.find(([t]) => t === "pointerup")!;
    expect(up[2]).toBe(true);
    expect(on.mock.calls.find(([t]) => t === "pointercancel")![2]).toBe(true);
    useStore.getState().hwDragEnd();
    // removed as added: the same function, the same phase
    expect(off.mock.calls).toContainEqual(["pointerup", up[1], true]);
    expect(docOff.mock.calls.map(([t]) => t)).toContain("visibilitychange");
    on.mockRestore();
    off.mockRestore();
    docOff.mockRestore();
  });

  it("onEnd runs once, however the drag ends: let go, blur, the session ending, the hold dying; at once if it cannot start", async () => {
    const ends: [string, () => Promise<unknown> | void][] = [
      ["drag end", () => useStore.getState().hwDragEnd()],
      ["blur", () => void window.dispatchEvent(new Event("blur"))],
      ["a second start", () => useStore.getState().hwDragStart()],
      [
        "the hold dying",
        () => {
          mockInvoke.mockImplementation(async (cmd: string) => (cmd === "hw_move_to" ? false : undefined));
          return vi.advanceTimersByTimeAsync(100);
        },
      ],
    ];
    for (const [way, end] of ends) {
      const onEnd = vi.fn();
      useStore.getState().hwDragStart(onEnd);
      await end();
      expect(onEnd, way).toHaveBeenCalledTimes(1);
      useStore.getState().hwDragEnd();
      window.dispatchEvent(new Event("pointerup"));
      expect(onEnd, way).toHaveBeenCalledTimes(1);
      useStore.getState().hwDragEnd();
    }
    const onEnd = vi.fn();
    useStore.setState((st) => ({ hw: { ...st.hw!, enabled: false } }));
    useStore.getState().hwDragStart(onEnd);
    expect(onEnd).toHaveBeenCalledTimes(1);
  });

  it("the hold dying on its own takes the listeners away (no let go needed)", async () => {
    const off = vi.spyOn(window, "removeEventListener");
    useStore.getState().hwDragStart();
    mockInvoke.mockImplementation(async (cmd: string) => (cmd === "hw_move_to" ? false : undefined));
    await vi.advanceTimersByTimeAsync(100);
    expect(off.mock.calls.map(([t]) => t)).toEqual(expect.arrayContaining(["pointerup", "pointercancel", "blur"]));
    expect(invoked("hw_jog_release")).toHaveLength(1);
    off.mockRestore();
  });

  it("the leash is against the arm as it is now: a frame held back goes once the arm has caught up", async () => {
    const d = (x: number) => (x * Math.PI) / 180;
    const s1 = AT.map((x, i) => (i === 1 ? x + d(15) : x));
    const s2 = s1.map((x, i) => (i === 1 ? x + d(18) : x)); // 33° ahead of AT
    useStore.getState().hwDragStart();
    solution = s1;
    useStore.getState().hwDragTo(POSE);
    await vi.advanceTimersByTimeAsync(0);
    solution = s2;
    useStore.getState().hwDragTo(POSE);
    await vi.advanceTimersByTimeAsync(100);
    expect(moves()[moves().length - 1].target).toEqual(s1);
    useStore.setState({ q: s1 }); // the arm read where s1 is
    await vi.advanceTimersByTimeAsync(200);
    expect(moves()[moves().length - 1].target).toEqual(s2);
  });

  describe("a Cartesian jog (the tool along a base axis, hold-to-run)", () => {
    const TOOL = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0.2, 0, 0.1, 1];
    const solves = () =>
      invoked("solve_ik_governed").map(([, a]) => (a as { req: { target: number[] } }).req.target);
    beforeEach(() => useStore.setState({ frames: [TOOL] }));

    it("holds where the arm is at once, then asks for the tool moved along the axis at the tool speed", async () => {
      useStore.getState().hwCartStart(2, 1);
      expect(moves()[0].target).toEqual(AT);
      expect(solves()).toHaveLength(0);
      await vi.advanceTimersByTimeAsync(200);
      // 30°/s → 50 mm/s: 4 ticks of 50 ms = 10 mm up
      expect(solves()).toHaveLength(4);
      expect(solves()[3][14]).toBeCloseTo(0.11, 12);
      expect(solves()[3].slice(0, 14)).toEqual(TOOL.slice(0, 14));
      expect(new Set(moves().map((m) => m.hold)).size).toBe(1);
      useStore.getState().hwDragEnd();
      expect(invoked("hw_jog_release")).toHaveLength(1);
      await vi.advanceTimersByTimeAsync(300);
      expect(solves(), "the timer stopped").toHaveLength(4);
    });

    it("at the jog speed set, the other way", async () => {
      useStore.setState({ hwJogSpeed: 90 });
      useStore.getState().hwCartStart(0, -1);
      await vi.advanceTimersByTimeAsync(100);
      // 90°/s → 150 mm/s: 2 ticks = 15 mm along −x
      expect(solves()[1][12]).toBeCloseTo(0.2 - 0.015, 12);
    });

    it("a let go anywhere stops it, as a drag", async () => {
      const onEnd = vi.fn();
      useStore.getState().hwCartStart(1, 1, onEnd);
      await vi.advanceTimersByTimeAsync(100);
      window.dispatchEvent(new Event("pointerup"));
      expect(onEnd).toHaveBeenCalledTimes(1);
      const n = solves().length;
      await vi.advanceTimersByTimeAsync(300);
      expect(solves()).toHaveLength(n);
    });

    it("ended, its timer is gone: a tip drag started after gets none of its frames", async () => {
      useStore.getState().hwCartStart(2, 1);
      await vi.advanceTimersByTimeAsync(100);
      useStore.getState().hwDragEnd();
      useStore.getState().hwDragStart();
      const n = solves().length;
      await vi.advanceTimersByTimeAsync(300);
      expect(solves()).toHaveLength(n);
      // and a second jog's timer replaces the first's
      useStore.getState().hwCartStart(0, 1);
      useStore.getState().hwCartStart(1, 1);
      await vi.advanceTimersByTimeAsync(100);
      const after = solves().slice(n);
      expect(after.length).toBeGreaterThan(0);
      expect(after.every((t) => t[12] === TOOL[12] && t[13] > TOOL[13])).toBe(true);
    });

    it("nothing without the tool's pose or an arm that can move; onEnd at once", async () => {
      for (const p of [{ frames: [] }, { hw: { ...useStore.getState().hw!, enabled: false } }]) {
        const before = useStore.getState();
        useStore.setState(p as never);
        const onEnd = vi.fn();
        useStore.getState().hwCartStart(2, 1, onEnd);
        expect(onEnd).toHaveBeenCalledTimes(1);
        await vi.advanceTimersByTimeAsync(200);
        expect(moves()).toHaveLength(0);
        expect(solves()).toHaveLength(0);
        useStore.setState({ frames: before.frames, hw: before.hw });
      }
    });
  });

  it("the session ending ends the drag", async () => {
    const onEnd = vi.fn();
    useStore.getState().hwDragStart(onEnd);
    // no end event here: the disconnect tears down once its wait for one runs out
    const d = useStore.getState().disconnectHw();
    await vi.advanceTimersByTimeAsync(600);
    await d;
    expect(onEnd).toHaveBeenCalledTimes(1);
    useStore.getState().hwDragTo([1]);
    await vi.advanceTimersByTimeAsync(0);
    expect(invoked("solve_ik_governed")).toHaveLength(0);
  });

  it("a second start lets the first drag go; an end takes its listeners away", async () => {
    const off = vi.spyOn(window, "removeEventListener");
    useStore.getState().hwDragStart();
    const first = moves()[0].hold;
    useStore.getState().hwDragStart();
    expect(invoked("hw_jog_release")).toEqual([["hw_jog_release", { sessionId: 7, hold: first }]]);
    expect(off.mock.calls.map(([t]) => t)).toEqual(expect.arrayContaining(["pointerup", "pointercancel", "blur"]));
    const n = moves().length;
    await vi.advanceTimersByTimeAsync(300);
    // only the second hold presses on
    expect(new Set(moves().slice(n).map((m) => m.hold))).toEqual(new Set([moves()[n - 1].hold]));
    expect(moves()[n - 1].hold).not.toBe(first);
    off.mockRestore();
  });

  it("a frame that would swing the arm far is not followed, and says why", async () => {
    useStore.getState().hwDragStart();
    solution = AT.map((x, i) => (i === 1 ? x + 1.0 : x));
    useStore.getState().hwDragTo(POSE);
    await vi.advanceTimersByTimeAsync(100);
    expect(useStore.getState().hwError).toMatch(/big swing/);
    expect(moves()[moves().length - 1].target).toEqual(AT);
  });
});

describe("jogging", () => {
  beforeEach(async () => {
    replyWith(ok7);
    await useStore.getState().connectHw();
  });

  it("a press names its session and hold, goes out while a request is, and leaves busy alone", async () => {
    mockInvoke.mockImplementation(async (cmd: string) => (cmd === "hw_jog" ? true : undefined));
    useStore.setState({ hwBusy: true });
    expect(await useStore.getState().hwJogPress(3, 2, -1)).toBe(true);
    // as the backend reads it (pinned in the wire fixture)
    expect(invoked("hw_jog")[0][1]).toEqual(wire.jogReq);
    expect(useStore.getState().hwBusy).toBe(true);
    useStore.getState().hwJogRelease(3);
    expect(invoked("hw_jog_release")[0][1]).toEqual({ sessionId: 7, hold: 3 });
  });

  it("a go-to press names its session, hold and pose, and leaves busy alone; refused, it is not on", async () => {
    mockInvoke.mockImplementation(async (cmd: string) => (cmd === "hw_move_to" ? true : undefined));
    useStore.setState({ hwBusy: true });
    expect(await useStore.getState().hwMovePress(4, [0, 0.5, -0.25, 0, 0, 0])).toBe(true);
    // as the backend reads it (pinned in the wire fixture)
    expect(invoked("hw_move_to")[0][1]).toEqual(wire.moveReq);
    expect(useStore.getState().hwBusy).toBe(true);
    mockInvoke.mockImplementation(async (cmd: string) => {
      if (cmd === "hw_move_to") throw "turn the torque on first";
      return undefined;
    });
    expect(await useStore.getState().hwMovePress(5, [0, 0, 0, 0, 0, 0])).toBe(false);
    expect(useStore.getState().hwError).toContain("torque on");
  });

  it("a press answered false, refused, or for a session that ended is not on", async () => {
    mockInvoke.mockImplementation(async (cmd: string) => (cmd === "hw_jog" ? false : undefined));
    expect(await useStore.getState().hwJogPress(1, 0, 1)).toBe(false);
    expect(useStore.getState().hwError).toBeNull();
    mockInvoke.mockImplementation(async (cmd: string) => {
      if (cmd === "hw_jog") throw "joint 2 is 8.6° from where it was sent; clear it first";
      return undefined;
    });
    expect(await useStore.getState().hwJogPress(2, 0, 1)).toBe(false);
    expect(useStore.getState().hwError).toContain("clear it first");
    // the session ends while the press is out: not on, and no error for whatever comes next
    let answer!: (on: boolean) => void;
    mockInvoke.mockImplementation((cmd: string) =>
      cmd === "hw_jog" ? new Promise((r) => (answer = r as (on: boolean) => void)) : Promise.resolve(undefined),
    );
    useStore.setState({ hwError: null });
    const out = useStore.getState().hwJogPress(4, 0, 1);
    useStore.setState({ hw: null });
    answer(true);
    expect(await out).toBe(false);
  });

  it("without a session nothing is sent", async () => {
    useStore.setState({ hw: null });
    expect(await useStore.getState().hwJogPress(1, 0, 1)).toBe(false);
    useStore.getState().hwJogRelease(1);
    await useStore.getState().hwSetJogSpeed(60);
    expect(mockInvoke.mock.calls.filter(([c]) => String(c).startsWith("hw_jog"))).toHaveLength(0);
  });

  it("a release lost on the way is no error", async () => {
    mockInvoke.mockImplementation(async (cmd: string) => {
      if (cmd === "hw_jog_release") throw "gone";
      return undefined;
    });
    useStore.getState().hwJogRelease(1);
    await Promise.resolve();
    await Promise.resolve();
    expect(useStore.getState().hwError).toBeNull();
  });

  it("the speed is clamped and stepped, and kept only once the session took it", async () => {
    expect(useStore.getState().hwJogSpeed).toBe(30);
    // not a speed: the default, which it already is, so nothing goes out
    await useStore.getState().hwSetJogSpeed(Number.NaN);
    expect(invoked("hw_jog_speed")).toHaveLength(0);
    await useStore.getState().hwSetJogSpeed(47);
    expect(invoked("hw_jog_speed")[0][1]).toEqual(wire.jogSpeedReq);
    expect(useStore.getState().hwJogSpeed).toBe(45);
    await useStore.getState().hwSetJogSpeed(1000);
    expect(useStore.getState().hwJogSpeed).toBe(90);
    await useStore.getState().hwSetJogSpeed(1);
    expect(useStore.getState().hwJogSpeed).toBe(5);
    // the same speed again: not sent
    await useStore.getState().hwSetJogSpeed(5);
    expect(invoked("hw_jog_speed")).toHaveLength(3);
    // refused, or busy: the speed on screen stays the session's
    mockInvoke.mockImplementation(async (cmd: string) => {
      if (cmd === "hw_jog_speed") throw "not while calibrating";
      return undefined;
    });
    await useStore.getState().hwSetJogSpeed(60);
    expect(useStore.getState().hwJogSpeed).toBe(5);
    useStore.setState({ hwBusy: true });
    await useStore.getState().hwSetJogSpeed(70);
    expect(useStore.getState().hwJogSpeed).toBe(5);
    expect(invoked("hw_jog_speed")).toHaveLength(4);
  });

  it("a new connect starts at the default speed", async () => {
    useStore.setState({ hwJogSpeed: 80 });
    await useStore.getState().disconnectHw();
    replyWith(ok7);
    await useStore.getState().connectHw();
    expect(useStore.getState().hwJogSpeed).toBe(30);
  });

  it("clearing a jog latch names the session", async () => {
    await useStore.getState().hwJogClear();
    expect(invoked("hw_jog_clear")[0][1]).toEqual({ sessionId: 7 });
  });
});

describe("calibrating and checking", () => {
  beforeEach(async () => {
    replyWith(ok7);
    await useStore.getState().connectHw();
    emit("hw://state", state());
    flush();
  });

  it("every wizard request names the session, with what the backend reads", async () => {
    mockInvoke.mockImplementation(async () => null);
    const s = useStore.getState();
    await s.hwCalibrateStart();
    await s.hwCalibrateMiddle();
    await s.hwCalibrateFinish();
    await s.hwCalibrateCancel();
    await s.hwCheckStart();
    await s.hwCheckDone();
    await s.hwCheckEnd();
    await s.hwHand(2, "low");
    await s.hwLetGo(2);
    for (const cmd of [
      "hw_calibrate_start",
      "hw_calibrate_middle",
      "hw_calibrate_cancel",
      "hw_check_start",
      "hw_check_done",
      "hw_check_end",
    ]) {
      expect(invoked(cmd)[0][1]).toEqual({ sessionId: 7 });
    }
    // as the backend reads it (pinned in the wire fixture)
    expect(invoked("hw_hand")[0][1]).toEqual(wire.handReq);
    expect(invoked("hw_let_go")[0][1]).toEqual({ slot: 2, sessionId: 7 });
    // the file is named with the local time, minutes
    const fin = invoked("hw_calibrate_finish")[0][1] as { stamp: string; sessionId: number };
    expect(fin.sessionId).toBe(7);
    expect(fin.stamp).toMatch(/^\d{8}-\d{4}$/);
  });

  it("every joint by hand goes one at a time, the wrist roll only to its middle", async () => {
    mockInvoke.mockImplementation(async () => null);
    await useStore.getState().hwHand("all", "low");
    expect(invoked("hw_hand").map(([, a]) => (a as { slot: number }).slot)).toEqual([0, 1, 2, 3, 5]);
    mockInvoke.mockClear();
    await useStore.getState().hwHand("all", "middle");
    expect(invoked("hw_hand").map(([, a]) => (a as { slot: number }).slot)).toEqual([0, 1, 2, 3, 4, 5]);
  });

  it("a command that answers nothing counts as done, whatever the bridge hands back for it", async () => {
    mockInvoke.mockImplementation(async () => undefined);
    await useStore.getState().hwHand("all", "high");
    expect(invoked("hw_hand")).toHaveLength(5);
  });

  it("every joint by hand stops at the first refusal, and shows it", async () => {
    mockInvoke.mockImplementation(async (cmd: string, a?: unknown) => {
      if (cmd === "hw_hand" && (a as { slot: number }).slot === 1) throw "that arm session has ended";
      return null;
    });
    await useStore.getState().hwHand("all", "high");
    expect(invoked("hw_hand")).toHaveLength(2);
    expect(useStore.getState().hwError).toContain("ended");
  });

  it("saves where the user chooses, offering the kept file's name", async () => {
    emit("hw://state", state({ file: "/data/calibrations/so101-20261207-2300.json", unsaved: true }));
    flush();
    vi.mocked(save).mockResolvedValueOnce("/arms/left.json");
    mockInvoke.mockImplementation(async () => null);
    await useStore.getState().hwSaveCalibration();
    expect(vi.mocked(save).mock.calls[0][0]).toMatchObject({ defaultPath: "so101-20261207-2300.json" });
    expect(invoked("hw_calibration_save")[0][1]).toEqual({ path: "/arms/left.json", sessionId: 7 });
    // cancelled: nothing is sent
    vi.mocked(save).mockResolvedValueOnce(null);
    await useStore.getState().hwSaveCalibration();
    expect(invoked("hw_calibration_save")).toHaveLength(1);
  });

  it("one file dialog at a time; Stop still goes out while it is open", async () => {
    vi.mocked(save).mockClear();
    vi.mocked(open).mockClear();
    let choose: (p: string | null) => void = () => {};
    vi.mocked(save).mockImplementationOnce(() => new Promise((r) => (choose = r)));
    mockInvoke.mockImplementation(async () => null);
    const first = useStore.getState().hwSaveCalibration();
    expect(useStore.getState().hwBusy).toBe(true);
    // a second click (or Enter on the focused button) opens nothing
    await useStore.getState().hwSaveCalibration();
    await useStore.getState().hwWriteCalibration();
    expect(vi.mocked(save)).toHaveBeenCalledTimes(1);
    expect(vi.mocked(open)).not.toHaveBeenCalled();
    await useStore.getState().hwStop();
    expect(invoked("hw_stop")).toHaveLength(1);
    choose(null); // cancelled
    await first;
    expect(useStore.getState().hwBusy).toBe(false);
    expect(invoked("hw_calibration_save")).toHaveLength(0);
  });

  it("a dialog that fails lets go of the busy flag", async () => {
    vi.mocked(open).mockRejectedValueOnce(new Error("no portal"));
    await expect(useStore.getState().hwWriteCalibration()).rejects.toThrow("no portal");
    expect(useStore.getState().hwBusy).toBe(false);
  });

  it("writes a chosen file to an uncalibrated arm", async () => {
    vi.mocked(open).mockResolvedValueOnce("/arms/left.json");
    mockInvoke.mockImplementation(async () => null);
    await useStore.getState().hwWriteCalibration();
    expect(invoked("hw_calibration_write")[0][1]).toEqual({ path: "/arms/left.json", sessionId: 7 });
  });

  it("no pose without a calibration: the model keeps where it was", () => {
    emit("hw://state", state({ link: "calibrating", q: null, qd: null, frames: null }));
    flush();
    const s = useStore.getState();
    expect(s.q).toEqual(state().q);
    expect(s.hw?.link).toBe("calibrating");
  });

  it("forgets a remembered file", () => {
    useStore.setState({ hwCalibration: "/c/arm.json" });
    useStore.getState().clearHwCalibration();
    expect(useStore.getState().hwCalibration).toBeNull();
  });
});

describe("a real arm's calibration file", () => {
  beforeEach(async () => {
    useStore.setState({ hwPort: "/dev/ttyACM0", hwCalibration: "/c/old.json" });
    replyWith(ok7);
    await useStore.getState().connectHw();
  });

  it("is the new one once the session keeps it in a file: the next connect uses it", () => {
    emit("hw://state", state({ file: "/c/old.json" }));
    flush();
    expect(useStore.getState().hwCalibration).toBe("/c/old.json");
    emit("hw://state", state({ file: "/data/calibrations/so101-x.json", unsaved: true }));
    flush();
    expect(useStore.getState().hwCalibration).toBe("/data/calibrations/so101-x.json");
  });
});

describe("the virtual arm's calibration", () => {
  it("is never remembered as a file to connect a real arm with", async () => {
    replyWith(ok7);
    await useStore.getState().connectHw();
    emit("hw://state", state({ file: "/data/calibrations/so101-x.json", unsaved: true }));
    flush();
    expect(useStore.getState().hwCalibration).toBeNull();
  });
});

describe("hwCanJog", () => {
  const info = (p: Partial<HwStateEvent> = {}): HwInfo => {
    const e = state({
      holding: true,
      enabled: true,
      jog: { speedDeg: 30, latched: null, joint: null, target: null, run: null },
      ...p,
    });
    return { ...e, port: VIRTUAL_PORT, seen: true } as unknown as HwInfo;
  };
  const motors = (on: Array<boolean | null>) =>
    state().motors.map((m, i) => ({ ...m, torqueOn: on[i] }));

  it("jogs under torque on", () => {
    expect(hwCanJog(info({ motors: motors(Array(6).fill(true)) }))).toBe(true);
  });

  // the session refuses a press once a motor's torque is read off: the
  // buttons say so rather than answer with an error
  it("not with a motor that let go by itself", () => {
    expect(hwCanJog(info({ motors: motors([true, true, false, true, true, true]) }))).toBe(false);
  });

  it("an unread flag is not a motor that let go", () => {
    expect(hwCanJog(info({ motors: motors([true, true, null, true, true, true]) }))).toBe(true);
  });
});
