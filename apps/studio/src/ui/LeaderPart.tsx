// LeaderPart.tsx — the leader arm, in the Arm card under the arm that follows
// it: connect it, then the Follow switch (F), its state, speed and grip. What to
// show and offer is decided in hw/leader.ts.

import { useEffect } from "react";
import { useStore } from "../store";
import { baseName } from "../commands";
import { behindDialog, plainKey } from "../keys";
import { portLabel } from "../hw/hw";
import { hwMoveBlocked } from "../hw/hwSlice";
import {
  FOLLOW_GRIP,
  FOLLOW_SPEED,
  followBlocked,
  followLine,
  leaderBlocker,
  leaderPorts,
  VIRTUAL_LEADER,
  type HwLeader,
} from "../hw/leader";
import { Icon } from "./icons";

function LeaderForm() {
  const armPort = useStore((s) => s.hw!.port);
  const ports = useStore((s) => s.hwPorts);
  const port = useStore((s) => s.hwLeaderPort);
  const calibration = useStore((s) => s.hwLeaderCalibration);
  const busy = useStore((s) => s.hwBusy);
  const refresh = useStore((s) => s.refreshHwLeader);
  const setPort = useStore((s) => s.setHwLeaderPort);
  const pick = useStore((s) => s.pickHwLeaderCalibration);
  const connect = useStore((s) => s.connectHwLeader);
  useEffect(() => void refresh(), [refresh]);
  const offered = leaderPorts(ports, armPort);
  const picked = offered.some((p) => p.name === port) ? port : null;
  const blocker = leaderBlocker(picked, calibration);
  return (
    <>
      <div className="card-head">
        <span className="card-title">Leader</span>
        <span className="sp" />
        <button
          className="icon-btn small"
          title="look for serial ports again"
          aria-label="Refresh the leader's ports"
          onClick={() => void refresh()}
        >
          <Icon name="reload" size={14} />
        </button>
      </div>
      <select
        aria-label="Leader port"
        value={picked ?? ""}
        disabled={busy}
        onChange={(e) => setPort(e.target.value || null)}
      >
        <option value="">Choose a port…</option>
        {offered.map((p) => (
          <option key={p.name} value={p.name}>
            {portLabel(p)}
          </option>
        ))}
      </select>
      {picked && picked !== VIRTUAL_LEADER && (
        <div className="hw-file">
          <span className="mono" title={calibration ?? undefined}>
            {calibration ? baseName(calibration) : "no calibration file"}
          </span>
          <span className="sp" />
          <button
            className="btn small ghost"
            disabled={busy}
            title="the leader's LeRobot calibration (.json)"
            onClick={() => void pick()}
          >
            Choose…
          </button>
        </div>
      )}
      <button
        className="btn wide"
        disabled={!!blocker || busy}
        title={blocker ?? "connect: the leader is only read, and nothing moves"}
        onClick={() => void connect()}
      >
        <Icon name="plug" size={14} />
        Connect leader
      </button>
    </>
  );
}

function Follow({ leader }: { leader: HwLeader }) {
  const on = useStore((s) => s.hwFollowOn);
  const blocked = useStore((s) => followBlocked(s.hw, hwMoveBlocked(s.hw)));
  const busy = useStore((s) => s.hwBusy);
  const speed = useStore((s) => s.hwFollowSpeed);
  const grip = useStore((s) => s.hwFollowGrip);
  const toggle = useStore((s) => s.hwFollowToggle);
  const setSpeed = useStore((s) => s.hwSetFollowSpeed);
  const setGrip = useStore((s) => s.hwSetFollowGrip);
  const disconnect = useStore((s) => s.disconnectHwLeader);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (plainKey(e) !== "f") return;
      // (switched off by it from anywhere)
      if (!on && behindDialog()) return;
      e.preventDefault();
      toggle();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [toggle, on]);
  const line = followLine(leader);
  return (
    <>
      <div className="card-head">
        <span className="card-title" title={leader.port}>
          Leader · {leader.port === VIRTUAL_LEADER ? "virtual" : baseName(leader.port)}
        </span>
        <span className="sp" />
        <span className="hw-link mono">{Math.round(leader.readHz)} reads/s</span>
      </div>
      <button
        className={`btn wide${on ? " primary" : ""}`}
        aria-pressed={on}
        // on, it can always be switched off
        disabled={!on && blocked !== null}
        title={on ? "stop following: the arm stops where it is (F)" : (blocked ?? "the arm follows the leader (F)")}
        onClick={() => toggle()}
      >
        {on ? "Switch Follow off" : "Follow"}
      </button>
      <p className={`hw-follow-line tone-${line.tone}`} role="status">
        {line.text}
      </p>
      <label className="deck-speed" title="the most a joint turns while following">
        <span className="deck-label">Speed</span>
        <input
          type="range"
          min={FOLLOW_SPEED.min}
          max={FOLLOW_SPEED.max}
          step={FOLLOW_SPEED.step}
          value={speed}
          aria-label="follow speed, degrees per second"
          onChange={(e) => setSpeed(Number(e.target.value))}
        />
        <span className="mono">{speed}°/s</span>
      </label>
      <label
        className="deck-speed"
        title="how hard the gripper squeezes: how far past where it is it may be sent to close. Too much, and its motor's overload alarm stops the arm"
      >
        <span className="deck-label">Grip</span>
        <input
          type="range"
          min={FOLLOW_GRIP.min}
          max={FOLLOW_GRIP.max}
          step={FOLLOW_GRIP.step}
          value={grip}
          aria-label="grip, degrees"
          onChange={(e) => setGrip(Number(e.target.value))}
        />
        <span className="mono">{grip}°</span>
      </label>
      <button className="btn small ghost" disabled={busy} onClick={() => void disconnect()}>
        Disconnect leader
      </button>
    </>
  );
}

/** Shown once the arm is calibrated and read: before that it cannot follow. */
export function LeaderPart() {
  const hw = useStore((s) => s.hw);
  if (hw?.link !== "arm" || !hw.jog) return null;
  return <div className="hw-leader">{hw.leader ? <Follow leader={hw.leader} /> : <LeaderForm />}</div>;
}
