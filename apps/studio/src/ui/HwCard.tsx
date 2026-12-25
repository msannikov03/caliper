// ============================================================
// HwCard.tsx — the arm: connect an SO-101 (real or virtual), see whether it
// holds, Stop, torque, the hardware doctor (left column); and its motors
// (right column). Jog mode only, and only for the SO-101 or a connected arm.
// Pure renderers: what to show and offer is decided in hw/hw.ts.
// ============================================================

import { useEffect, useRef, useState } from "react";
import { useStore } from "../store";
import { baseName } from "../commands";
import { sevClass, sevLabel } from "../doctor/doctor";
import { CalWizard, CONFIRM_MS } from "./CalWizard";
import {
  connectBlocker,
  connectNote,
  hwControls,
  isSo101,
  motorTone,
  motorsSummary,
  portLabel,
  VIRTUAL_PORT,
} from "../hw/hw";
import { armMode } from "../hw/hwSlice";
import { Icon } from "./icons";
import { LeaderPart } from "./LeaderPart";
import "./hw.css";

/** How long a real arm's Torque off waits for its second click. */
const LET_GO_CONFIRM_MS = 3000;

function HwFindings() {
  const findings = useStore((s) => s.hwFindings);
  const dismiss = useStore((s) => s.dismissHwFindings);
  if (!findings) return null;
  if (findings.length === 0)
    return (
      <div className="hw-clean">
        <span className="hint">
          <Icon name="check" size={13} /> No problems found
        </span>
        <button className="icon-btn small" title="dismiss" aria-label="dismiss" onClick={dismiss}>
          <Icon name="close" size={12} />
        </button>
      </div>
    );
  return (
    <div className="doctor-findings hw-findings">
      {findings.map((f, i) => (
        <div className="df-row" key={`${f.code}-${f.motor ?? ""}-${i}`}>
          <span className={`sev-chip ${sevClass(f.severity)}`}>{sevLabel(f.severity)}</span>
          <span className="df-code">{f.code}</span>
          <span className="df-msg">
            {f.motor && <b>{f.motor}: </b>}
            {f.message}
            {f.fixHint && <span className="df-fix">{f.fixHint}</span>}
          </span>
        </div>
      ))}
      <button className="btn small ghost hw-dismiss" onClick={dismiss}>
        Dismiss
      </button>
    </div>
  );
}

function ConnectForm() {
  const robot = useStore((s) => s.robot);
  const ports = useStore((s) => s.hwPorts);
  const port = useStore((s) => s.hwPort);
  const calibration = useStore((s) => s.hwCalibration);
  const connecting = useStore((s) => s.hwConnecting);
  const loading = useStore((s) => s.loading);
  const error = useStore((s) => s.hwError);
  const refreshPorts = useStore((s) => s.refreshHwPorts);
  const setPort = useStore((s) => s.setHwPort);
  const pickCalibration = useStore((s) => s.pickHwCalibration);
  const clearCalibration = useStore((s) => s.clearHwCalibration);
  const connect = useStore((s) => s.connectHw);
  const blocker = connectBlocker(port, isSo101(robot?.jointNames));
  return (
    <div className="card hw-card" data-tour="hw-card">
      <div className="card-head">
        <span className="card-title">Arm</span>
        <span className="sp" />
        <button
          className="icon-btn small"
          title="look for serial ports again"
          aria-label="Refresh ports"
          onClick={() => void refreshPorts()}
        >
          <Icon name="reload" size={14} />
        </button>
      </div>
      <select
        aria-label="Port"
        value={port ?? ""}
        disabled={connecting}
        onChange={(e) => setPort(e.target.value || null)}
      >
        <option value="">Choose a port…</option>
        {ports.map((p) => (
          <option key={p.name} value={p.name}>
            {portLabel(p)}
          </option>
        ))}
      </select>
      {port && port !== VIRTUAL_PORT && (
        <div className="hw-file">
          <span className="mono" title={calibration ?? undefined}>
            {calibration ? baseName(calibration) : "no calibration file"}
          </span>
          <span className="sp" />
          {calibration && (
            <button
              className="icon-btn small"
              disabled={connecting}
              title="connect without a file: uncalibrated, to calibrate the arm or write a file to it"
              aria-label="Forget the calibration file"
              onClick={() => clearCalibration()}
            >
              <Icon name="close" size={12} />
            </button>
          )}
          <button
            className="btn small ghost"
            disabled={connecting}
            title="the arm's LeRobot calibration (.json)"
            onClick={() => void pickCalibration()}
          >
            Choose…
          </button>
        </div>
      )}
      <button
        className="btn primary wide"
        disabled={!!blocker || connecting || loading}
        title={blocker ?? "connect: reads the arm, moves nothing"}
        onClick={() => void connect()}
      >
        <Icon name="plug" size={14} />
        {connecting ? "Connecting…" : "Connect"}
      </button>
      {blocker && port && <p className="hint">{blocker}</p>}
      {!blocker && connectNote(port, calibration) && <p className="hint">{connectNote(port, calibration)}</p>}
      {error && <p className="hint warn">{error}</p>}
      <HwFindings />
    </div>
  );
}

function Connected() {
  const hw = useStore((s) => s.hw)!;
  const busy = useStore((s) => s.hwBusy);
  const error = useStore((s) => s.hwError);
  const stop = useStore((s) => s.hwStop);
  const clearStop = useStore((s) => s.hwClearStop);
  const torque = useStore((s) => s.hwTorque);
  const doctor = useStore((s) => s.hwDoctor);
  const disconnect = useStore((s) => s.disconnectHw);
  const c = hwControls(hw);
  // Clear stop by the keyboard only from a key pressed on it: a Space or
  // Enter held since another button (a hold, with Stop clicked meanwhile)
  // repeats onto it and is let go on it, which pressed it. Those key events
  // do nothing here; a click (mouse, assistive tech) is a click. No repeat
  // presses it either: an Enter held on Stop would Stop, then Clear.
  const keyed = useRef(false);
  const isKey = (k: string) => k === " " || k === "Enter";
  // a real arm drops when let go: Torque off asks twice
  const real = hw.port !== VIRTUAL_PORT;
  const [confirming, setConfirming] = useState(false);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(timer.current), []);
  // a calibration in no file at all is lost with the session: asks twice
  const [leaving, setLeaving] = useState(false);
  const leaveTimer = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(leaveTimer.current), []);
  const unsavedNowhere = hw.unsaved && !hw.file;
  // saved meanwhile: nothing left to ask about
  useEffect(() => {
    if (unsavedNowhere) return;
    window.clearTimeout(leaveTimer.current);
    setLeaving(false);
  }, [unsavedNowhere]);
  const onDisconnect = () => {
    if (unsavedNowhere && !leaving) {
      setLeaving(true);
      leaveTimer.current = window.setTimeout(() => setLeaving(false), CONFIRM_MS);
      return;
    }
    window.clearTimeout(leaveTimer.current);
    setLeaving(false);
    void disconnect();
  };
  const letGo = !c.torque.on;
  // the question is about letting go of a holding arm: if the arm lets go on
  // its own meanwhile (or the button goes out), it is withdrawn, never turned
  // into "Torque on"
  const askAgain = confirming && letGo && !c.torque.disabled;
  useEffect(() => {
    if (!letGo || c.torque.disabled) {
      window.clearTimeout(timer.current);
      setConfirming(false);
    }
  }, [letGo, c.torque.disabled]);
  // what a click on the torque button does now. A press that began while it
  // meant something else (the arm let go, or its hold was lost, while the
  // button was held down; the question asked, or withdrawn) does nothing:
  // released on "Torque on", a press begun on "Let go? Click again" would
  // turn the torque on. A pointer's press and a key's are told apart (a
  // click with a count is a pointer's), so neither answers for the other.
  const torqueMeans = `${askAgain ? "confirm " : ""}${c.torque.keep ? "keep" : c.torque.on ? "on" : "off"}`;
  const pointerAs = useRef<string | null>(null);
  const keyAs = useRef<string | null>(null);
  // the activation keys gone down on this button and not up yet, each with
  // what the button meant as it went down
  const keysDown = useRef(new Map<string, string>());
  const onTorque = (e: React.MouseEvent) => {
    const from = e.detail > 0 ? pointerAs : keyAs;
    const began = from.current;
    from.current = null;
    if (began !== null && began !== torqueMeans) return;
    if (letGo && real && !askAgain) {
      setConfirming(true);
      timer.current = window.setTimeout(() => setConfirming(false), LET_GO_CONFIRM_MS);
      return;
    }
    window.clearTimeout(timer.current);
    setConfirming(false);
    void (c.torque.keep ? torque(true, true) : torque(c.torque.on));
  };
  return (
    <div className="card hw-card" data-tour="hw-card">
      <div className="card-head">
        <span className="card-title" title={hw.port}>
          Arm · {real ? baseName(hw.port) : "virtual"}
        </span>
        <span className="sp" />
        <span className={`hw-pill tone-${c.tone}`}>
          <i />
          {c.label}
        </span>
      </div>
      {c.detail && <p className="hint">{c.detail}</p>}
      <div className="btn-row">
        <button
          className="btn danger"
          // Stop is never held back by another request
          disabled={c.stop.clear && busy}
          title={c.stop.clear ? "clear the latch (the arm keeps holding)" : "hold the arm where it is, and latch"}
          onKeyDown={(e) => {
            if (!isKey(e.key)) return;
            if (e.repeat) e.preventDefault();
            else keyed.current = true;
          }}
          onKeyUp={(e) => {
            if (isKey(e.key) && !keyed.current) e.preventDefault();
            keyed.current = false;
          }}
          onBlur={() => (keyed.current = false)}
          onClick={() => void (c.stop.clear ? clearStop() : stop())}
        >
          <Icon name="stop" size={14} />
          {c.stop.label}
        </button>
        <button
          className={`btn${askAgain ? " danger" : ""}`}
          disabled={c.torque.disabled || busy}
          title={c.torque.title}
          onPointerDown={() => (pointerAs.current = torqueMeans)}
          onPointerCancel={() => (pointerAs.current = null)}
          onKeyDown={(e) => {
            if (!isKey(e.key)) return;
            // a held key clicks once: its repeats would answer the question
            // it asked, then turn the torque back on (one still held is a
            // repeat too, whatever the event says: WebKitGTK loses track of
            // repeats when another key is let go)
            if (e.repeat || keysDown.current.has(e.key)) {
              e.preventDefault();
              return;
            }
            keysDown.current.set(e.key, torqueMeans);
            keyAs.current = torqueMeans;
          }}
          onKeyUp={(e) => {
            if (!isKey(e.key)) return;
            // a key that went down elsewhere does not click here (Space
            // clicks at its release in WebView2), nor one that went down
            // when the button meant something else (Space held over another
            // key's click: the first click asked, so its release would answer)
            const began = keysDown.current.get(e.key);
            keysDown.current.delete(e.key);
            if (began === undefined || began !== torqueMeans) {
              e.preventDefault();
              // its press is over, with no click to end it: not left to hold
              // back the next click, which may be assistive tech's (no count)
              if (began !== undefined) keyAs.current = null;
            }
          }}
          // a key press ends with the focus; a pointer's does not (it clicks
          // where it is let go)
          onBlur={() => {
            keyAs.current = null;
            keysDown.current.clear();
          }}
          onClick={onTorque}
        >
          {askAgain ? "Let go? Click again" : c.torque.label}
        </button>
        <button
          className="btn ghost"
          disabled={c.doctor.disabled || busy}
          title={c.doctor.title}
          onClick={() => void doctor()}
        >
          Doctor
        </button>
      </div>
      {hw.notice && <p className="hint warn">{hw.notice}</p>}
      <CalWizard />
      <LeaderPart />
      <div className="hw-foot">
        <span className="hw-link mono">
          {hw.seen ? `${Math.round(hw.readHz)} reads/s` : "first read…"}
          {hw.readErrors > 0 && ` · ${hw.readErrors} failed`}
        </span>
        <button
          className={`btn small ${leaving ? "danger" : "ghost"}`}
          title={
            hw.link === "calibrating"
              ? "the calibration under way is undone: a calibrated arm gets its calibration back, an uncalibrated one stays uncalibrated"
              : "the arm is left as it is: holding if the torque is on"
          }
          onClick={onDisconnect}
        >
          {leaving ? "Not saved: click again" : "Disconnect"}
        </button>
      </div>
      {error && <p className="hint warn">{error}</p>}
      <HwFindings />
    </div>
  );
}

/** Left column: connect, or the connected arm's controls. */
export function HwCard() {
  const mode = useStore((s) => s.mode);
  const robot = useStore((s) => s.robot);
  const hw = useStore((s) => s.hw);
  const refreshPorts = useStore((s) => s.refreshHwPorts);
  const so101 = isSo101(robot?.jointNames);
  const show = armMode(mode) && !!robot && (so101 || hw !== null);
  const connected = hw !== null;
  useEffect(() => {
    if (show && !connected) void refreshPorts();
  }, [show, connected, refreshPorts]);
  if (!show) return null;
  return connected ? <Connected /> : <ConnectForm />;
}

/** Right column: the connected arm's motors. */
export function HwMotorsCard() {
  const mode = useStore((s) => s.mode);
  const hw = useStore((s) => s.hw);
  const [open, setOpen] = useState(false);
  if (!armMode(mode) || !hw || !hw.seen) return null;
  const alarms = hw.motors.filter((m) => m.alarms.length > 0);
  const sum = motorsSummary(hw.motors);
  return (
    <div className="card hw-motors" data-open={open || undefined}>
      <div className="card-head">
        <span className="card-title">Motors</span>
        {/* shown folded only (hw.css): the worst of the six, in one line */}
        <span className={`hw-sum mono tone-${sum.tone}`}>{sum.label}</span>
        <button
          className="icon-btn h-toggle"
          aria-expanded={open}
          aria-label={open ? "hide the motors" : "show the motors"}
          title={open ? "hide the motors" : "show the motors"}
          onClick={() => setOpen((o) => !o)}
        >
          <Icon name="chevron" size={13} />
        </button>
      </div>
      <table className="hw-table">
        <thead>
          <tr>
            <th>Joint</th>
            <th title="temperature">°C</th>
            <th title="supply voltage">V</th>
            <th title="load, % of the servo's torque limit">Load</th>
            <th title="torque on: the motor holds">Hold</th>
          </tr>
        </thead>
        <tbody>
          {hw.motors.map((m) => (
            <tr key={m.id} className={`tone-${motorTone(m)}`}>
              <td>
                {m.name} <small>{m.id}</small>
              </td>
              <td className="mono">{m.temperatureC}</td>
              <td className="mono">{m.voltage.toFixed(1)}</td>
              <td className="mono">{Math.round(m.load / 10)}%</td>
              <td>
                <i
                  className={`hold-dot${m.torqueOn === null ? " unknown" : m.torqueOn ? " on" : ""}`}
                  title={m.torqueOn === null ? "not read yet" : m.torqueOn ? "holding" : "limp"}
                />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {alarms.map((m) => (
        <p key={m.id} className="hint warn">
          <Icon name="alert" size={12} /> {m.name}: {m.alarms.join(", ")}
        </p>
      ))}
    </div>
  );
}
