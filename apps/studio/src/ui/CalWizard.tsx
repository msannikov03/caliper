// ============================================================
// CalWizard.tsx — calibrating and checking the arm, inside the Arm card
// (0.5, PR4c). LeRobot's steps: the arm goes limp, every joint to the middle
// of its travel, each joint to both of its stops, finish. Then the check:
// each joint to both stops again, measured against the calibration.
//
// The step comes from the session's state alone (hw/calflow.ts): Stop, a
// joint that wraps, a lost arm all move it in the backend. What the rows say
// is decided in hw/calrecord.ts and hw/calcheck.ts. The virtual arm has a
// hand (low · mid · high per joint); a real arm is moved by yours.
// ============================================================

import { useEffect, useRef, useState } from "react";
import { useStore } from "../store";
import { SO101_JOINTS, VIRTUAL_PORT } from "../hw/hw";
import { calStep, handTargets, saveNote, type HandTo } from "../hw/calflow";
import { recordRowView, recordVerdict, type HwRangeRow } from "../hw/calrecord";
import { checkRowView, checkVerdict } from "../hw/calcheck";
import type { HwCheck } from "../hw/hw";

/** How long a two-click action waits for its second click. */
export const CONFIRM_MS = 3000;

/** Two-click confirms: `tap(key, ask)` is true when the action runs now. An
 *  armed confirm is withdrawn when anything in `reset` changes: a first click
 *  made in another state does not stand for a second one made in this one. */
function useConfirm(reset: readonly unknown[]) {
  const [armed, setArmed] = useState<string | null>(null);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(timer.current), []);
  useEffect(() => {
    window.clearTimeout(timer.current);
    setArmed(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, reset);
  const tap = (key: string, ask: boolean): boolean => {
    window.clearTimeout(timer.current);
    if (!ask || armed === key) {
      setArmed(null);
      return true;
    }
    setArmed(key);
    timer.current = window.setTimeout(() => setArmed(null), CONFIRM_MS);
    return false;
  };
  return { armed, tap };
}

const HAND_LABEL: Record<HandTo, string> = { low: "low", middle: "mid", high: "high" };

function HandButtons({ slot, disabled }: { slot: number; disabled: boolean }) {
  const hand = useStore((s) => s.hwHand);
  const name = SO101_JOINTS[slot];
  return (
    <span className="cal-hand">
      {(["low", "middle", "high"] as const).map((to) =>
        handTargets(slot).includes(to) ? (
          <button
            key={to}
            className="btn small ghost"
            disabled={disabled}
            title={`take ${name} to ${to === "middle" ? "the middle of its travel" : `its ${to} stop`}`}
            aria-label={`${name} ${HAND_LABEL[to]}`}
            onClick={() => void hand(slot, to)}
          >
            {HAND_LABEL[to]}
          </button>
        ) : (
          // keeps the column: the wrist roll's "mid" under the others'
          <span key={to} className="btn small ghost cal-hand-gap" aria-hidden>
            {HAND_LABEL[to]}
          </span>
        ),
      )}
    </span>
  );
}

/** The virtual arm's hand for every joint at once. */
function HandAll({ to, disabled }: { to: HandTo[]; disabled: boolean }) {
  const hand = useStore((s) => s.hwHand);
  const label = { low: "All low", middle: "All to the middle", high: "All high" };
  return (
    <div className="btn-row cal-all">
      {to.map((t) => (
        <button key={t} className="btn small ghost" disabled={disabled} onClick={() => void hand("all", t)}>
          {label[t]}
        </button>
      ))}
    </div>
  );
}

function Gauge({ g }: { g: { min: number; present: number; max: number } }) {
  return (
    <span className="cal-gauge" aria-hidden>
      <i className="band" style={{ left: `${g.min * 100}%`, width: `${(g.max - g.min) * 100}%` }} />
      <i className="tick" style={{ left: `${g.present * 100}%` }} />
    </span>
  );
}

function RecordRows({ rows, hand, busy }: { rows: HwRangeRow[]; hand: boolean; busy: boolean }) {
  return (
    <div className="cal-rows">
      {rows.map((r, i) => {
        const v = recordRowView(i, r);
        return (
          <div className={`cal-row tone-${v.tone}`} key={SO101_JOINTS[i]}>
            <span className="cal-name">{SO101_JOINTS[i]}</span>
            {/* the wrist roll has none: its label takes the column */}
            {v.gauge && <Gauge g={v.gauge} />}
            {/* short: the card is narrow, and the hint above says what to do */}
            <span className="cal-val mono" title={v.label}>
              {v.travelDeg === null ? "whole turn" : `${Math.round(v.travelDeg)}°`}
            </span>
            {hand && <HandButtons slot={i} disabled={busy} />}
          </div>
        );
      })}
    </div>
  );
}

function CheckRows({ check, hand, busy }: { check: HwCheck; hand: boolean; busy: boolean }) {
  return (
    <div className="cal-rows">
      {check.rows.map((r, i) => {
        const v = checkRowView(i, r);
        return (
          <div className={`cal-row tone-${v.tone}`} key={SO101_JOINTS[i]}>
            <span className="cal-name">{SO101_JOINTS[i]}</span>
            <span className="cal-val">
              {v.label}
              {v.detail && <small>{v.detail}</small>}
            </span>
            {hand && <HandButtons slot={i} disabled={busy} />}
          </div>
        );
      })}
    </div>
  );
}

/** Calibrate, check, save: what the arm's state offers, in the Arm card. */
export function CalWizard() {
  const hw = useStore((s) => s.hw)!;
  const busy = useStore((s) => s.hwBusy);
  const start = useStore((s) => s.hwCalibrateStart);
  const middle = useStore((s) => s.hwCalibrateMiddle);
  const finish = useStore((s) => s.hwCalibrateFinish);
  const cancel = useStore((s) => s.hwCalibrateCancel);
  const save = useStore((s) => s.hwSaveCalibration);
  const write = useStore((s) => s.hwWriteCalibration);
  const checkStart = useStore((s) => s.hwCheckStart);
  const checkDone = useStore((s) => s.hwCheckDone);
  const checkEnd = useStore((s) => s.hwCheckEnd);
  const step = calStep(hw);
  // what the confirms ask about: the step, the latch, the arm holding
  const confirm = useConfirm([step?.kind, hw.estopped, hw.holding]);
  if (!step) return null;
  const real = hw.port !== VIRTUAL_PORT;
  const hand = !real;
  const latched = hw.estopped ? "clear the stop first" : null;

  // calibrating rewrites the motors' calibration (it is given back unless
  // finished) and lets the arm go: a real arm asks twice
  const calibrate = (
    <button
      className={`btn${confirm.armed === "cal" ? " danger" : ""}`}
      disabled={busy || !!latched}
      title={latched ?? "LeRobot's steps: the arm goes limp (support it), every joint to its middle, then to both stops"}
      onClick={() => {
        if (confirm.tap("cal", real)) void start();
      }}
    >
      {confirm.armed === "cal" ? "Goes limp: click again" : "Calibrate…"}
    </button>
  );

  switch (step.kind) {
    case "arm": {
      const note = saveNote(hw);
      return (
        <div className="cal">
          {note && (
            <div className="cal-save">
              {/* caution, not danger: nothing failed, it only is not where the user keeps files */}
              <span className="hint tone-warn">{note}</span>
              <button className="btn small" disabled={busy} onClick={() => void save()}>
                Save as…
              </button>
            </div>
          )}
          <div className="btn-row">
            {calibrate}
            <button
              className={`btn ghost${confirm.armed === "check" ? " danger" : ""}`}
              disabled={busy || !!latched}
              title={latched ?? "the arm goes limp; take each joint to both stops: each is measured against the calibration"}
              onClick={() => {
                if (confirm.tap("check", real && hw.holding)) void checkStart();
              }}
            >
              {confirm.armed === "check" ? "Goes limp: click again" : "Check calibration"}
            </button>
          </div>
        </div>
      );
    }
    case "uncalibrated":
      return (
        <div className="cal">
          <p className="hint">Calibrate the arm, or write its saved calibration file to its motors.</p>
          <div className="btn-row">
            {calibrate}
            <button
              className="btn ghost"
              disabled={busy || !!latched || hw.holding}
              title={
                latched ??
                (hw.holding ? "turn the torque off first (support the arm)" : "write a LeRobot calibration file to the motors")
              }
              onClick={() => void write()}
            >
              Write a file…
            </button>
          </div>
        </div>
      );
    case "middle":
      return (
        <div className="cal">
          <ol className="cal-steps">
            <li>The arm is limp: support it.</li>
            <li>Move every joint to the middle of its travel, then set the middle.</li>
          </ol>
          {step.error && <p className="hint warn">{step.error}</p>}
          {hand && <HandAll to={["middle"]} disabled={busy} />}
          <div className="btn-row">
            <button className="btn primary" disabled={busy} onClick={() => void middle()}>
              Set the middle
            </button>
            <span className="sp" />
            <button
              className="btn ghost"
              disabled={busy}
              title="the motors get back the calibration they held"
              onClick={() => void cancel()}
            >
              Cancel
            </button>
          </div>
        </div>
      );
    case "record": {
      const v = recordVerdict(step.rows);
      return (
        <div className="cal">
          <p className="hint">
            Take each joint to both of its stops. The wrist roll needs nothing: it gets the whole turn.
          </p>
          <RecordRows rows={step.rows} hand={hand} busy={busy} />
          {hand && <HandAll to={["low", "high"]} disabled={busy} />}
          <p className={`cal-verdict tone-${v.tone}`}>{v.label}</p>
          <div className="btn-row">
            <button
              className="btn primary"
              disabled={busy || !v.canFinish}
              title="write the calibration to the motors and keep it in a new file"
              onClick={() => void finish()}
            >
              Finish
            </button>
            <span className="sp" />
            <button
              className="btn ghost"
              disabled={busy}
              title="every joint back in the middle first: the recording starts over"
              onClick={() => void middle()}
            >
              Middle again
            </button>
            <button
              className="btn ghost"
              disabled={busy}
              title="the motors get back the calibration they held"
              onClick={() => void cancel()}
            >
              Cancel
            </button>
          </div>
        </div>
      );
    }
    case "check": {
      const { check } = step;
      // failed part-way: the rows stopped where it failed, they measure
      // nothing more, and ending it is all that is left
      const live = !check.final && !check.error;
      const v = checkVerdict(check.rows);
      return (
        <div className="cal">
          <p className="hint">
            {check.final
              ? "Measured at both stops, against the calibration:"
              : check.error
                ? "The check stopped part-way; its last readings:"
                : "Take each joint to both of its stops; each is measured against the calibration."}
          </p>
          {check.error && <p className="hint warn">{check.error}</p>}
          <CheckRows check={check} hand={hand && live} busy={busy} />
          {hand && live && <HandAll to={["low", "high"]} disabled={busy} />}
          {!check.error && <p className={`cal-verdict tone-${v.tone}`}>{v.label}</p>}
          <div className="btn-row">
            {live && (
              <button
                className="btn primary"
                disabled={busy}
                title="every joint has been to both stops: measure them"
                onClick={() => void checkDone()}
              >
                Done
              </button>
            )}
            <span className="sp" />
            <button
              // once measured, or failed, ending it is what is left to do
              className={`btn ${live ? "ghost" : "primary"}`}
              disabled={busy}
              onClick={() => void checkEnd()}
            >
              End check
            </button>
          </div>
        </div>
      );
    }
  }
}
