// ============================================================
// hw/leaderSlice.ts — the store's part for the leader arm: which port and
// calibration, connect, and the Follow switch. Part of the hardware slice
// (hwSlice.ts spreads it in and hands it its ways to ask the session).
//
// Follow is a hold like a jog button's (holdToRun): the switch keeps pressing
// it, so the arm stops when the window does.
// ============================================================

import { invoke } from "@tauri-apps/api/core";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import type { StudioState } from "../store";
import type { HwPort } from "./hw";
import { holdToRun, type HoldToRun } from "./holdToRun";
import {
  GRIP,
  FOLLOW_SPEED,
  followBlocked,
  leaderBlocker,
  leaderPorts,
  onSlider,
  VIRTUAL_LEADER,
  type HwLeaderFiles,
} from "./leader";

type Get = () => StudioState;
type Set = (p: Partial<StudioState>) => void;

const PORT_KEY = "caliper.hw.leader.port";
const CAL_KEY = "caliper.hw.leader.calibration";
const GRIP_KEY = "caliper.hw.grip";

export interface LeaderSlice {
  /** the leader's port picked (remembered across launches) */
  hwLeaderPort: string | null;
  /** its LeRobot calibration file (remembered across launches) */
  hwLeaderCalibration: string | null;
  /** LeRobot's folder of leaders' calibrations, where choosing begins */
  hwLeaderFolder: string | null;
  /** Follow is switched on: its presses go out */
  hwFollowOn: boolean;
  /** the most a joint turns while following, °/s */
  hwFollowSpeed: number;
  /** how far past the measured gripper it may be sent to close, degrees,
   *  whatever closes it: the session's one number, as the jog speed is
   *  (remembered across launches) */
  hwGrip: number;
  /** Look for ports again, and for the leader's calibration where LeRobot
   *  keeps it: the only one there is taken, if none was chosen. */
  refreshHwLeader: () => Promise<void>;
  setHwLeaderPort: (port: string | null) => void;
  pickHwLeaderCalibration: () => Promise<void>;
  /** Connect the leader: it is only read. Nothing moves. */
  connectHwLeader: () => Promise<void>;
  disconnectHwLeader: () => Promise<void>;
  /** Switch Follow on, or off. On, the arm goes to the leader's pose at the
   *  jog speed, then follows it. */
  hwFollowToggle: () => void;
  hwSetFollowSpeed: (degPerS: number) => void;
  hwSetGrip: (deg: number) => void;
  /** Tell the session the grip: a new one has the default. */
  hwTellGrip: () => Promise<void>;
}

/** What hwSlice.ts lends: its ways to ask the session and to remember. */
export interface SessionIo {
  request: <T>(cmd: string, args?: Record<string, unknown>) => Promise<T | undefined>;
  pressOut: (cmd: string, args: Record<string, unknown>) => Promise<boolean>;
  whileBusy: <T>(open: () => Promise<T>) => Promise<T | undefined>;
  moveBlocked: () => string | null;
  remembered: (key: string) => string | null;
  remember: (key: string, v: string | null) => void;
}

/** the Follow hold, while its switch is on */
let follow: HoldToRun | null = null;

/** Switch Follow off, if it is on: the arm stops where it is. */
export function dropFollow(): void {
  const f = follow;
  follow = null;
  f?.stop();
}

export function leaderSlice(set: Set, get: Get, io: SessionIo): LeaderSlice {
  /** a grip is on its way to the session */
  let telling = false;
  return {
    hwLeaderPort: io.remembered(PORT_KEY),
    hwLeaderCalibration: io.remembered(CAL_KEY),
    hwLeaderFolder: null,
    hwFollowOn: false,
    hwFollowSpeed: FOLLOW_SPEED.default,
    hwGrip: onSlider(GRIP, Number(io.remembered(GRIP_KEY) ?? NaN)),

    async refreshHwLeader() {
      const sid = get().hw?.sessionId;
      if (sid === undefined) return;
      try {
        const [hwPorts, found] = await Promise.all([
          invoke<HwPort[]>("hw_ports"),
          invoke<HwLeaderFiles>("hw_leader_files"),
        ]);
        const hw = get().hw;
        if (hw?.sessionId !== sid) return;
        const cur = get().hwLeaderPort;
        const offered = leaderPorts(hwPorts, hw.port);
        set({
          hwPorts,
          // one remembered that is not there now is not offered
          hwLeaderPort: offered.some((p) => p.name === cur) ? cur : null,
          hwLeaderFolder: found.folder,
          hwLeaderCalibration:
            get().hwLeaderCalibration ?? (found.files.length === 1 ? found.files[0] : null),
        });
      } catch (e) {
        if (get().hw?.sessionId === sid) set({ hwError: String(e) });
      }
    },

    setHwLeaderPort(port) {
      io.remember(PORT_KEY, port);
      set({ hwLeaderPort: port, hwError: null });
    },

    async pickHwLeaderCalibration() {
      const at = get().hwLeaderCalibration ?? get().hwLeaderFolder;
      const picked = await io.whileBusy(() =>
        openDialog({
          multiple: false,
          ...(at ? { defaultPath: at } : {}),
          filters: [{ name: "LeRobot calibration (*.json)", extensions: ["json"] }],
        }),
      );
      if (typeof picked !== "string") return; // cancelled, or busy
      io.remember(CAL_KEY, picked);
      set({ hwLeaderCalibration: picked, hwError: null });
    },

    async connectHwLeader() {
      const { hwLeaderPort: port, hwLeaderCalibration: file } = get();
      if (leaderBlocker(port, file)) return;
      const calibration = port === VIRTUAL_LEADER ? null : file;
      await io.request("hw_leader_connect", { req: { port, calibration } });
    },

    async disconnectHwLeader() {
      dropFollow();
      await io.request("hw_leader_disconnect");
    },

    hwFollowToggle() {
      if (follow) {
        dropFollow();
        return;
      }
      const why = followBlocked(get().hw, io.moveBlocked());
      if (why) {
        // said, for a press of F: the switch itself shows it
        if (get().hw) set({ hwError: why });
        return;
      }
      follow = holdToRun(
        // the speed as its slider is now: a press carries it
        (hold) => io.pressOut("hw_follow", { hold, speedDeg: get().hwFollowSpeed }),
        // let go, or over there (a latch, a silent leader): off, and it stays
        // off until switched on again
        (hold) => {
          follow = null;
          set({ hwFollowOn: false });
          get().hwJogRelease(hold);
        },
      );
      // It goes on when another window has the focus, unlike the other holds: no
      // key or button is held down here, the arm goes after the person's own hand on
      // the leader. When this window's timers stop, the presses do, and the
      // session's heartbeat ends it.
      set({ hwFollowOn: true, hwError: null });
      follow.start();
    },

    hwSetFollowSpeed(v) {
      set({ hwFollowSpeed: onSlider(FOLLOW_SPEED, v) });
    },

    hwSetGrip(v) {
      const grip = onSlider(GRIP, v);
      io.remember(GRIP_KEY, String(grip));
      set({ hwGrip: grip });
      void get().hwTellGrip();
    },

    async hwTellGrip() {
      // one at a time, so that the slider's last value is the last to arrive
      if (telling) return;
      telling = true;
      try {
        let told = "";
        for (;;) {
          const { hw, hwGrip: deg } = get();
          const now = `${hw?.sessionId} ${deg}`;
          if (!hw || now === told) return;
          told = now;
          await io.pressOut("hw_grip", { deg });
        }
      } finally {
        telling = false;
      }
    },
  };
}
