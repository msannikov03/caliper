// ============================================================
// Deck.tsx — the bottom deck under the 3D view.
//   Jog / Simulate: one jog bar per joint (− / + nudges, a long track over
//     the joint's range, a typed value). In a live session the bars edit the
//     PD hold target: the thumb is the target, ▲ is the measured joint.
//     A real arm that holds is moved only by holding − / + (hold-to-run): the
//     track and the typed value stay locked.
//   Motion: saved poses and the last plan's report. A real arm that can move
//     goes to a pose (or home) only while its Go button is held.
// ============================================================
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type MouseEvent,
  type PointerEvent,
  type ReactNode,
} from "react";
import { useStore } from "../store";
import { clampJoint } from "../sim/input";
import { gripperControl } from "../sim/live";
import { kbd } from "../keys";
import {
  JOG_SPEED,
  goToNote,
  hwArmPlans,
  hwCanJog,
  hwJogLatch,
  hwMoveBlocked,
  hwOwnsPose,
  hwRunExportBlocked,
  hwRunView,
  hwTarget,
} from "../hw/hwSlice";
import type { HwRunReport } from "../hw/hw";
import { GRIPPER } from "../hw/tipDrag";
import { graphProgramFor } from "../graph/program";
import { EpisodeChart } from "../data/EpisodeChart";
import { seriesColor } from "../data/episodes";
import { holdToRun } from "../hw/holdToRun";
import { replayPace } from "../rec/rec";
import { GripSlider } from "./GripSlider";
import { Icon } from "./icons";
import {
  STEPS,
  altUnit,
  atLimit,
  jointRange,
  parseJointInput,
  signed,
  trackGeometry,
  useDeck,
  type Kind,
} from "./deckMath";
import "./deck.css";

/** The deck's view of the arm: what the bars show and whether they edit. */
function useJointSource() {
  const robot = useStore((s) => s.robot);
  const q = useStore((s) => s.q);
  const mode = useStore((s) => s.mode);
  const playing = useStore((s) => s.playing);
  const live = useStore((s) => s.live);
  const liveTarget = useStore((s) => s.liveTarget);
  // an arm connected, or being connected, owns the pose (hwOwnsPose)
  const armOwns = useStore((s) => s.hw !== null || s.hwConnecting);
  // A live session hands the bars back: they stop being the pose (physics
  // owns that) and become editors of the hold target the arm is pulled
  // toward. Baked playback owns everything, and so does a connected arm: the
  // bars show where the real joints are.
  const driving = !!robot && !!live && mode === "simulate" && liveTarget.length === robot.ndof;
  const locked = playing || armOwns || (mode === "simulate" && !driving);
  return { robot, q, driving, locked, liveTarget, live, mode, playing, armOwns };
}

/** Set joint `i`, clamped into its range, on whichever thing the bars edit.
 *  Never while an arm owns the pose: the deck locks then, and this is the
 *  floor under every way in (bars, typed values, Home, keys, a held nudge). */
export function setJointValue(i: number, v: number): void {
  const st = useStore.getState();
  const r = st.robot;
  if (!r || i < 0 || i >= r.ndof || hwOwnsPose(st)) return;
  const c = clampJoint(v, r.limits[i], r.jointKinds[i]);
  const driving = !!st.live && st.mode === "simulate" && st.liveTarget.length === r.ndof;
  if (driving) st.setLiveTargetJoint(i, c);
  else st.setJoint(i, c);
}

/** Nudge joint `i` by `dir` deck steps, reading the value at call time (a
 *  held button repeats faster than React re-renders). */
export function nudgeJoint(i: number, dir: number): void {
  const st = useStore.getState();
  const r = st.robot;
  if (!r) return;
  const driving = !!st.live && st.mode === "simulate" && st.liveTarget.length === r.ndof;
  const cur = (driving ? st.liveTarget[i] : st.q[i]) ?? 0;
  setJointValue(i, cur + dir * useDeck.getState().step);
  st.selectLiveJoint(i);
}

/** Press-and-hold repeat for the nudge buttons. The repeat also stops when
 *  the button disables mid-hold (a disabled button gets no pointerup), when
 *  the pointer is released anywhere, and when the window loses focus. */
function useHold(fn: () => void, disabled: boolean) {
  const ref = useRef(fn);
  ref.current = fn;
  const timer = useRef<number | undefined>(undefined);
  // one identity for the hook's life, so the window listeners it adds are
  // the ones it removes
  const stop = useCallback(function stop() {
    window.clearTimeout(timer.current);
    window.clearInterval(timer.current);
    timer.current = undefined;
    window.removeEventListener("pointerup", stop);
    window.removeEventListener("blur", stop);
  }, []);
  useEffect(() => stop, [stop]);
  useEffect(() => {
    if (disabled) stop();
  }, [disabled, stop]);
  return {
    onPointerDown: (e: PointerEvent) => {
      if (e.button !== 0) return;
      e.preventDefault();
      stop();
      ref.current();
      window.addEventListener("pointerup", stop);
      window.addEventListener("blur", stop);
      timer.current = window.setTimeout(() => {
        timer.current = window.setInterval(() => ref.current(), 50);
      }, 380);
    },
    onPointerUp: stop,
    onPointerLeave: stop,
    onPointerCancel: stop,
    // Enter/Space and assistive tech activate a button with a click whose
    // detail is 0; a mouse press already nudged on pointerdown (detail >= 1)
    onClick: (e: MouseEvent) => {
      if (e.detail === 0) ref.current();
    },
    // keep Enter/Space on the button: the app keymap must not also see them
    // (Space would toggle playback / freeze)
    onKeyDown: (e: KeyboardEvent) => {
      if (e.key === "Enter" || e.key === " ") e.stopPropagation();
    },
  };
}

function Nudge({ dir, i, disabled, label }: { dir: -1 | 1; i: number; disabled: boolean; label: string }) {
  const hold = useHold(() => nudgeJoint(i, dir), disabled);
  return (
    <button className="jb-nudge" disabled={disabled} aria-label={label} title={label} {...hold}>
      <Icon name={dir < 0 ? "minus" : "plus"} size={15} stroke={2.1} />
    </button>
  );
}

/** Hold-to-run on the real arm: pressed, joint `i` turns while the button is
 *  held and stops when it is let go, the pointer leaves it, the window loses
 *  focus or the tab is hidden, or the button goes away (Stop, torque off).
 *  Space or Enter held does the same. */
function HwNudge({ dir, i, label }: { dir: -1 | 1; i: number; label: string }) {
  return (
    <HoldButton className="jb-nudge" label={label} press={(h) => useStore.getState().hwJogPress(h, i, dir)}>
      <Icon name={dir < 0 ? "minus" : "plus"} size={15} stroke={2.1} />
    </HoldButton>
  );
}

/** A hold-to-run control for the real arm: it moves while held (press,
 *  Space or Enter), and stops on let go, on leaving it, on another button
 *  (a context menu can swallow the main one's release), on a lost window or
 *  a hidden tab. `press` sends one heartbeat of hold `h`. */
function HoldButton({
  press,
  label,
  className,
  disabled = false,
  title,
  children,
}: {
  press: (h: number) => Promise<boolean>;
  label: string;
  className: string;
  disabled?: boolean;
  title?: string;
  children: ReactNode;
}) {
  // the newest press, so a hold keeps one controller while what it sends may change
  const pressRef = useRef(press);
  pressRef.current = press;
  const hold = useMemo(
    () =>
      holdToRun(
        (h) => pressRef.current(h),
        (h) => useStore.getState().hwJogRelease(h),
      ),
    [],
  );
  useEffect(() => {
    if (disabled) hold.stop();
  }, [disabled, hold]);
  // A key hold's release, and its repeats, wherever the focus is by then:
  // Stop clicked mid-hold takes the focus, and a button with the focus is
  // pressed by a Space let go on it (or by an Enter repeating on it), which
  // cleared the Stop just latched (WebKitGTK, driven 11 Dec). Taken at the
  // window before any button sees it; the release ends the hold.
  // A release that never comes here (the window lost the focus meanwhile)
  // must not leave it armed: the next Space let go would be swallowed, a
  // keyboard Stop among them. So it also ends on the window's blur, on a
  // fresh press of its key (proof the release was missed; that press is let
  // through), and when the button goes.
  const keyCatch = useRef<(() => void) | null>(null);
  const catchKey = (key: string) => {
    if (keyCatch.current) return;
    const done = () => {
      window.removeEventListener("keyup", on, true);
      window.removeEventListener("keydown", on, true);
      window.removeEventListener("blur", done);
      keyCatch.current = null;
    };
    const on = (ev: globalThis.KeyboardEvent) => {
      if (ev.key !== key) return;
      if (ev.type === "keydown" && !ev.repeat) return done();
      ev.preventDefault();
      ev.stopPropagation();
      if (ev.type !== "keyup") return;
      done();
      hold.stop();
    };
    keyCatch.current = done;
    window.addEventListener("keyup", on, true);
    window.addEventListener("keydown", on, true);
    window.addEventListener("blur", done);
  };
  useEffect(() => () => keyCatch.current?.(), []);
  useEffect(() => {
    const stop = () => hold.stop();
    const hidden = () => {
      if (document.hidden) hold.stop();
    };
    window.addEventListener("blur", stop);
    window.addEventListener("pointerup", stop);
    window.addEventListener("pointercancel", stop);
    document.addEventListener("visibilitychange", hidden);
    return () => {
      window.removeEventListener("blur", stop);
      window.removeEventListener("pointerup", stop);
      window.removeEventListener("pointercancel", stop);
      document.removeEventListener("visibilitychange", hidden);
      hold.stop();
    };
  }, [hold]);
  const stop = () => hold.stop();
  const isKey = (e: KeyboardEvent) => e.key === " " || e.key === "Enter";
  return (
    <button
      className={className}
      aria-label={label}
      disabled={disabled}
      title={title ?? `${label} (hold)`}
      onPointerDown={(e: PointerEvent) => {
        // WebKitGTK delivers pointerdown to a disabled button: nothing here
        if (disabled) return;
        // another button (a context menu can swallow the main one's release)
        if (e.button !== 0) {
          hold.stop();
          return;
        }
        e.preventDefault();
        hold.start();
      }}
      onPointerUp={stop}
      onPointerLeave={stop}
      onPointerCancel={stop}
      onBlur={stop}
      onContextMenu={(e: MouseEvent) => {
        e.preventDefault();
        hold.stop();
      }}
      // the app keymap must not see Space/Enter (Space would toggle playback)
      onKeyDown={(e: KeyboardEvent) => {
        if (!isKey(e)) return;
        e.preventDefault();
        e.stopPropagation();
        if (e.repeat || disabled) return;
        catchKey(e.key);
        hold.start();
      }}
      onKeyUp={(e: KeyboardEvent) => {
        if (!isKey(e)) return;
        e.preventDefault();
        e.stopPropagation();
        hold.stop();
      }}
    >
      {children}
    </button>
  );
}

/** How fast a held − / + turns its joint. The slider's value goes to the
 *  session when it is let go, wherever the pointer is then; the speed shown is
 *  otherwise always the session's (a drag the slider was disabled in is
 *  dropped, never left on screen unsent). */
function JogSpeed({ title = "how fast a held − / + turns its joint" }: { title?: string }) {
  const speed = useStore((s) => s.hwJogSpeed);
  const busy = useStore((s) => s.hwBusy);
  const [draft, setDraft] = useState<number | null>(null);
  const draftRef = useRef<number | null>(null);
  draftRef.current = draft;
  const committing = useRef(false);
  const again = useRef(false);
  const commit = useCallback(async () => {
    const v = draftRef.current;
    if (v === null) return;
    if (committing.current) {
      // let go (or a key) while one goes out: sent after it, as it is then
      again.current = true;
      return;
    }
    committing.current = true;
    again.current = false;
    try {
      await useStore.getState().hwSetJogSpeed(v);
    } finally {
      committing.current = false;
      setDraft((cur) => (cur === v ? null : cur));
    }
    // only a commit asked for meanwhile: a drag still on is sent when let go
    // (one mid-drag would set a speed passed over on the way)
    if (again.current) {
      again.current = false;
      if (draftRef.current !== null && draftRef.current !== v) void commit();
    }
  }, []);
  const dragging = draft !== null;
  // let go anywhere, on the slider or off it
  useEffect(() => {
    if (!dragging) return;
    const up = () => void commit();
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
    return () => {
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
    };
  }, [dragging, commit]);
  useEffect(() => {
    if (busy && !committing.current) setDraft(null);
  }, [busy]);
  const shown = draft ?? speed;
  return (
    <label className="deck-speed" title={title}>
      <span className="deck-label">Speed</span>
      <input
        type="range"
        min={JOG_SPEED.min}
        max={JOG_SPEED.max}
        step={JOG_SPEED.step}
        value={shown}
        // not by its own request: a disabled slider loses the focus, and
        // the arrow keys with it (one step per click, driven 11 Dec)
        disabled={busy && !committing.current}
        aria-label="jog speed, degrees per second"
        onChange={(e) => setDraft(Number(e.target.value))}
        onKeyUp={() => void commit()}
        onBlur={() => void commit()}
      />
      <span className="mono">{shown}°/s</span>
    </label>
  );
}

/** The typed value: Enter (or leaving the field) commits, Esc reverts. Takes
 *  a unit too: 45° / 45 deg on a revolute joint, 12 mm on a prismatic one. */
function ValueField({
  i,
  v,
  kind,
  disabled,
  name,
}: {
  i: number;
  v: number;
  kind: Kind;
  disabled: boolean;
  name: string;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const [bad, setBad] = useState(false);
  const cancel = useRef(false);
  // locked while being edited (playback starts, the session ends): drop the
  // draft, so the field shows the live value and never commits stale text
  useEffect(() => {
    if (disabled) setDraft(null);
  }, [disabled]);
  const commit = () => {
    if (draft === null) return;
    if (cancel.current) {
      cancel.current = false;
    } else if (draft.trim() !== "") {
      const x = parseJointInput(draft, kind);
      if (x === null) {
        setBad(true);
        window.setTimeout(() => setBad(false), 700);
      } else {
        setJointValue(i, x);
      }
    }
    setDraft(null);
  };
  const unit = kind === "prismatic" ? "m" : "rad";
  return (
    <label className="jb-field" data-bad={bad || undefined}>
      <input
        className="mono"
        value={draft ?? signed(v, 3)}
        disabled={disabled}
        inputMode="decimal"
        spellCheck={false}
        aria-label={`${name} value in ${unit}`}
        title={kind === "prismatic" ? "metres, or e.g. 12 mm" : "radians, or e.g. 45°"}
        onFocus={(e) => {
          setDraft(v.toFixed(3));
          useStore.getState().selectLiveJoint(i);
          const el = e.currentTarget;
          requestAnimationFrame(() => el.select());
        }}
        onChange={(e) => setDraft(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") {
            e.currentTarget.blur();
          } else if (e.key === "Escape") {
            cancel.current = true;
            e.currentTarget.blur();
          }
        }}
        onBlur={commit}
      />
      <small>{unit}</small>
    </label>
  );
}

function JogBar({
  i,
  name,
  kind,
  lim,
  v,
  measured,
  selected,
  locked,
  jogs,
}: {
  i: number;
  name: string;
  kind: Kind;
  lim: [number, number] | null;
  v: number;
  measured: number | null;
  selected: boolean;
  locked: boolean;
  /** a real arm moved by holding − / + */
  jogs: boolean;
}) {
  const [lo, hi] = jointRange(lim, kind);
  const g = trackGeometry(v, lo, hi);
  const warn = atLimit(v, lim);
  const delta = measured === null ? null : v - measured;
  const side = warn
    ? "at limit"
    : delta !== null
      ? `Δ ${delta >= 0 ? "+" : "−"}${Math.abs(delta).toFixed(3)}`
      : altUnit(v, kind);
  const limTitle = lim ? undefined : "no limit in the URDF: the track spans one turn";
  return (
    <div
      className="jog-bar"
      data-sel={selected || undefined}
      data-warn={warn || undefined}
      data-locked={locked || undefined}
      onPointerDown={() => useStore.getState().selectLiveJoint(i)}
    >
      <div className="jb-name">
        <div>
          <b className="mono">j{i + 1}</b>
          <span title={name}>{name}</span>
        </div>
        <small className="mono">{side}</small>
      </div>
      {jogs ? (
        <HwNudge dir={-1} i={i} label={`${name}: turn down`} />
      ) : (
        <Nudge dir={-1} i={i} disabled={locked} label={`${name}: step down`} />
      )}
      <div className="jb-track">
        <span className="jb-lim mono" title={limTitle}>
          {signed(lo, 2)}
        </span>
        <div className="jb-rail">
          <i className="jb-fill" style={{ left: `${g.fillLeft}%`, width: `${g.fillWidth}%` }} />
          {g.zero !== null && <i className="jb-zero" style={{ left: `${g.zero}%` }} />}
          {measured !== null && (
            <i
              className="jb-meas"
              style={{ left: `${g.pct(measured)}%` }}
              title={`measured ${signed(measured, 3)}`}
            />
          )}
          <i className="jb-thumb" style={{ left: `${g.thumb}%` }} />
          <input
            type="range"
            min={lo}
            max={hi}
            step={0.001}
            value={Math.min(Math.max(v, lo), hi)}
            disabled={locked}
            aria-label={name}
            onChange={(e) => setJointValue(i, parseFloat(e.target.value))}
          />
        </div>
        <span className="jb-lim mono" title={limTitle}>
          {signed(hi, 2)}
        </span>
      </div>
      {jogs ? (
        <HwNudge dir={1} i={i} label={`${name}: turn up`} />
      ) : (
        <Nudge dir={1} i={i} disabled={locked} label={`${name}: step up`} />
      )}
      <ValueField i={i} v={v} kind={kind} disabled={locked} name={name} />
    </div>
  );
}

function StepPicker() {
  const step = useDeck((s) => s.step);
  return (
    <div className="seg" role="group" aria-label="Nudge step">
      {STEPS.map((s) => (
        <button key={s} aria-pressed={step === s} onClick={() => useDeck.setState({ step: s })}>
          {s}
        </button>
      ))}
    </div>
  );
}

/** Save the current pose under a name typed in place. */
function SavePose() {
  const savePose = useStore((s) => s.savePose);
  const poses = useStore((s) => s.poses);
  const [name, setName] = useState<string | null>(null);
  if (name === null)
    return (
      <button
        className="btn primary"
        title="save the current joint values as a named pose"
        onClick={() => setName(`pose ${poses.length + 1}`)}
      >
        <Icon name="save" size={15} />
        Save pose
      </button>
    );
  const done = (keep: boolean) => {
    if (keep && name.trim()) void savePose(name.trim());
    setName(null);
  };
  return (
    <span className="save-inline">
      <input
        autoFocus
        value={name}
        aria-label="pose name"
        onFocus={(e) => e.currentTarget.select()}
        onChange={(e) => setName(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter") done(true);
          else if (e.key === "Escape") done(false);
        }}
      />
      <button className="btn primary" disabled={!name.trim()} onClick={() => done(true)}>
        Save
      </button>
      <button className="icon-btn" aria-label="cancel" onClick={() => done(false)}>
        <Icon name="close" size={14} />
      </button>
    </span>
  );
}

function Kbd({ k }: { k: string }) {
  return <kbd>{k}</kbd>;
}

function JointDeck() {
  const { robot, q, driving, locked, liveTarget, live, mode, playing, armOwns } = useJointSource();
  const liveJoint = useStore((s) => s.liveJoint);
  const toggleGripper = useStore((s) => s.toggleGripper);
  const jogs = useStore((s) => hwCanJog(s.hw));
  const latch = useStore((s) => hwJogLatch(s.hw));
  const latchHeld = useStore((s) => s.hw?.jog?.held !== false);
  const limp = useStore((s) => s.hw?.holding === false);
  const busy = useStore((s) => s.hwBusy);
  if (!robot) return null;
  const n = robot.ndof;
  const home = () => robot.jointNames.forEach((_, i) => setJointValue(i, 0));
  const grip = driving ? gripperControl(live?.gripper ?? null, live?.gripperState ?? null) : null;

  let title = "Joints";
  let hint: React.ReactNode = (
    <>
      <Kbd k="[" />
      <Kbd k="]" /> select · <Kbd k="−" />
      <Kbd k="=" /> nudge · type a value or 45°
    </>
  );
  if (driving) {
    title = "Driving live target";
    hint = (
      <>
        thumb = target · ▲ = measured · <Kbd k="[" />
        <Kbd k="]" /> select · <Kbd k="−" />
        <Kbd k="=" /> jog · <Kbd k="G" /> gripper · <Kbd k="Space" /> freeze
      </>
    );
  } else if (latch) {
    title = "Jogging stopped";
    // a hold still tried again says so in the latch's own words
    const tail = limp
      ? " · the torque is off"
      : latchHeld
        ? " · held where it is"
        : latch.includes("trying again")
          ? ""
          : " · a motor let go";
    hint = <span className="deck-latch">{latch + tail}</span>;
  } else if (jogs) {
    title = "Jogging the arm";
    hint = "hold − or + to turn a joint · let go to stop";
  } else if (playing) {
    hint = "playing back · pause the transport to edit";
  } else if (mode === "simulate") {
    hint = "start a live session to drive the arm";
  }

  return (
    <section className="deck" aria-label="Joints">
      <header className="deck-head">
        <span className="deck-title">{title}</span>
        <span className="deck-sub mono">
          {robot.name} · {n} DOF
        </span>
        <span className="deck-hint">{hint}</span>
        <span className="sp" />
        {jogs && <JogSpeed />}
        {jogs && <GripSlider title="how hard the gripper squeezes what it closes on" />}
        {latch && (
          <button
            className="btn"
            disabled={busy}
            title="go on jogging from where the arm is held now"
            onClick={() => void useStore.getState().hwJogClear()}
          >
            Clear
          </button>
        )}
        {!locked && (
          <>
            <span className="deck-label">Step</span>
            <StepPicker />
          </>
        )}
        {mode === "jog" && !playing && (
          <>
            {/* a connected arm is not moved from here; its pose can still be saved */}
            {!armOwns && (
              <button className="btn" title="all joints to zero (clamped into their limits)" onClick={home}>
                <Icon name="home" size={15} />
                Home
              </button>
            )}
            <SavePose />
          </>
        )}
        {grip && (
          <button
            className={grip.closed ? "btn primary" : "btn"}
            disabled={grip.disabled}
            title={grip.title}
            onClick={() => void toggleGripper()}
          >
            <Icon name="grip" size={15} />
            {grip.disabled ? "No gripper" : grip.closed ? "Open gripper" : "Close gripper"}
          </button>
        )}
      </header>
      <div className="deck-bars" data-cols={n >= 2 ? 2 : 1} style={{ ["--rows" as string]: Math.ceil(n / (n >= 2 ? 2 : 1)) }}>
        {robot.jointNames.map((name, i) => {
          const measured = q[i] ?? 0;
          const v = driving ? (liveTarget[i] ?? measured) : measured;
          return (
            <JogBar
              key={i}
              i={i}
              name={name}
              kind={robot.jointKinds[i]}
              lim={robot.limits[i]}
              v={v}
              measured={driving ? measured : null}
              selected={!locked && liveJoint === i}
              locked={locked}
              jogs={jogs}
            />
          );
        })}
      </div>
    </section>
  );
}

/** "62.1%" for a utilization fraction; "∞" survives a degenerate limit. */
function pct(x: number): string {
  return Number.isFinite(x) ? `${(x * 100).toFixed(1)}%` : "∞";
}

/** Cycle time / conditioning / utilization of the last plan (rides on
 *  TrajectoryDto.report; sim rollouts and graph clips carry none). */
function PlanReport() {
  const robot = useStore((s) => s.robot);
  const report = useStore((s) => s.traj?.report ?? null);
  if (!robot) return null;
  if (!report) return <p>Plan a move to a pose (or home) to see its cycle time, conditioning and limit use.</p>;
  const jointName = (i: number) => (i >= 0 ? robot.jointNames[i] : "—");
  return (
    <>
      <dl>
        <dt>cycle time</dt>
        <dd className="mono">{report.cycleTime.toFixed(3)} s</dd>
        <dt>min σ_min</dt>
        <dd className="mono">{report.minSigmaMin.toExponential(2)}</dd>
        <dt title={`worst joint velocity vs limit: ${jointName(report.velUtilJoint)}`}>vel util</dt>
        <dd className={report.velUtil > 1 ? "mono bad" : "mono"}>
          {pct(report.velUtil)} <span>{jointName(report.velUtilJoint)}</span>
        </dd>
        <dt title={`worst joint acceleration vs limit: ${jointName(report.accUtilJoint)}`}>acc util</dt>
        <dd className={report.accUtil > 1 ? "mono bad" : "mono"}>
          {pct(report.accUtil)} <span>{jointName(report.accUtilJoint)}</span>
        </dd>
        {report.limitMargin !== null && (
          <>
            <dt title={`tightest distance to a position limit: ${jointName(report.limitMarginJoint)}`}>
              limit margin
            </dt>
            <dd className={report.limitMargin < 0 ? "mono bad" : "mono"}>
              {report.limitMargin.toFixed(3)} <span>{jointName(report.limitMarginJoint)}</span>
            </dd>
          </>
        )}
      </dl>
    </>
  );
}

const deg = (rad: number) => ((rad * 180) / Math.PI).toFixed(2);

/** The joint a run's report opens on: the one that lagged most. Not a gripper
 *  that held something: it was to be short of its goal. */
export function worstJoint(r: HwRunReport): number {
  let at = r.gripped === 0 ? 1 : 0;
  r.joints.forEach((j, i) => {
    if (i !== r.gripped && j.max > r.joints[at].max) at = i;
  });
  return at;
}

/** The last plan's numbers, or (once a plan ran on the arm) the last run's:
 *  a switch between the two, the run's shown as each report lands. */
function ReportCard({
  view,
  onView,
  onJoint,
  chart,
  onChart,
}: {
  view: "plan" | "run";
  onView: (v: "plan" | "run") => void;
  onJoint: (i: number) => void;
  chart: boolean;
  onChart: () => void;
}) {
  const robot = useStore((s) => s.robot);
  const run = useStore((s) => s.hwRunReport);
  const empty = useStore((s) => !s.traj?.report);
  const blocked = useStore(hwRunExportBlocked);
  const busy = useStore((s) => s.hwBusy);
  const save = useStore((s) => s.hwRunExport);
  const saved = useStore((s) => s.hwRunSaved);
  const body = useRef<HTMLDivElement>(null);
  const showRun = view === "run" && run !== null;
  // a new report (or the other tab) is read from its top
  useEffect(() => {
    if (body.current) body.current.scrollTop = 0;
  }, [run, showRun]);
  if (!robot) return null;
  // one height whatever it shows (the deck sits on the window's foot: a card
  // growing as a report lands moved Run up under a still pointer), its
  // buttons on top (below, a short window cut them off)
  return (
    <div className={`plan-report${!showRun && empty ? " empty" : ""}`}>
      <div className="report-head">
        {run ? (
          <div className="report-tabs" role="tablist" aria-label="report">
            <button role="tab" aria-selected={!showRun} onClick={() => onView("plan")}>
              Last plan
            </button>
            <button role="tab" aria-selected={showRun} onClick={() => onView("run")}>
              Last run
            </button>
          </div>
        ) : (
          <span className="deck-label">Last plan</span>
        )}
        {showRun && (
          <>
            <span className="sp" />
            <button
              className="btn small"
              aria-pressed={chart}
              title={chart ? "back to the saved poses" : "every joint, and one over time: sent against read"}
              onClick={onChart}
            >
              {chart ? "Poses" : "Details"}
            </button>
            <button
              className="btn small"
              disabled={blocked !== null || busy}
              title={blocked ?? "save every read: a .csv table, or .json"}
              onClick={() => void save()}
            >
              Export…
            </button>
            {saved && saved.id === run.id && saved.rows === run.rows && <span className="deck-label report-saved">saved {saved.name}</span>}
          </>
        )}
      </div>
      <div className="report-body" ref={body}>
        {showRun ? <RunReport report={run} onJoint={onJoint} /> : <PlanReport />}
      </div>
    </div>
  );
}

/** The run in two lines (a short window leaves the card about that): the
 *  joint that fell farthest behind where it was sent (the goal against the
 *  reading, the arm's lag), then how long Run was held. Every joint is in
 *  Details. */
function RunReport({ report: r, onJoint }: { report: HwRunReport; onJoint: (i: number) => void }) {
  const robot = useStore((s) => s.robot)!;
  const w = worstJoint(r);
  const j = r.joints[w];
  // one short line each, the name first: a long one beside the numbers was
  // cut to "…" at the card's width (driven 11 Dec)
  return (
    <>
      {j && (
        <p className="run-worst">
          <button className="run-joint" title="every joint, and this one over time" onClick={() => onJoint(w)}>
            {robot.jointNames[w] ?? `joint ${w + 1}`}
          </button>{" "}
          lagged most: <span className="mono">{deg(j.max)}°</span>
        </p>
      )}
      <p className={`run-sum${r.truncated ? " bad" : ""}`}>
        {j && <>rms {deg(j.rms)}° · </>}
        held {r.held.toFixed(1)} s · {r.truncated ? `the log is full: its first ${r.rows} reads` : `${r.rows} reads`}
      </p>
    </>
  );
}

/** Every joint's gap from where it was sent, over the run's holds: the
 *  largest, the RMS, and when the largest was; the one picked charted. */
function RunDetail({
  report: r,
  joint,
  onJoint,
}: {
  report: HwRunReport;
  joint: number;
  onJoint: (i: number) => void;
}) {
  const robot = useStore((s) => s.robot)!;
  return (
    <div className="run-detail">
      <table className="run-errors">
        <thead>
          <tr>
            <th>gap</th>
            <th>max</th>
            <th>rms</th>
            <th title="when the largest was, s held">at</th>
          </tr>
        </thead>
        <tbody>
          {r.joints.map((j, i) => (
            <tr key={i} className={i === joint ? "sel" : undefined}>
              <td>
                <button
                  className="run-joint"
                  aria-pressed={i === joint}
                  title={r.drive[i] === false ? "not driven by this plan: held where it was" : "show it in the chart"}
                  onClick={() => onJoint(i)}
                >
                  {robot.jointNames[i] ?? `joint ${i + 1}`}
                  {r.drive[i] === false && " · held"}
                  {r.gripped === i && " · gripping"}
                </button>
              </td>
              <td className="mono">{deg(j.max)}°</td>
              <td className="mono">{deg(j.rms)}°</td>
              <td className="mono">{j.atHeld.toFixed(2)} s</td>
            </tr>
          ))}
        </tbody>
      </table>
      <RunChart report={r} joint={joint} />
    </div>
  );
}

/** One joint over the run's holds: where it was sent against where it read,
 *  in degrees, against the time held; the largest gap marked. */
function RunChart({ report: r, joint }: { report: HwRunReport; joint: number }) {
  const robot = useStore((s) => s.robot)!;
  const { held, goal, measured } = r.series;
  const series = useMemo(
    () => [goal.map((g) => (g[joint] * 180) / Math.PI), measured.map((m) => (m[joint] * 180) / Math.PI)],
    [goal, measured, joint],
  );
  const name = robot.jointNames[joint] ?? `joint ${joint + 1}`;
  return (
    <div className="run-chart" aria-label={`${name}: sent against read`}>
      <p className="run-chart-key">
        <i style={{ background: seriesColor(0) }} />
        sent
        <i style={{ background: seriesColor(1) }} />
        read · {name}, ° over the time held, s · dashed: its largest gap
      </p>
      <EpisodeChart
        times={held}
        series={series}
        labels={[`${name} sent °`, `${name} read °`]}
        cursorT={r.joints[joint]?.atHeld ?? null}
      />
    </div>
  );
}

/** The session's words for a plan whose start the arm is not at, and the
 *  hint they end with (for a plan made from where the arm is). */
const NOT_AT_START = "the arm is not at the plan's start";
const NO_WAY = "no way to its start: ";
const PLAN_FROM_HERE = ": plan from where it is";
const PAST_AT_START = /^joint (\d+) reads (\S+), past its soft limit at (\S+): jog it inward \(or Go to a pose\), then plan again$/;

/** The session's words for a plan made from where the arm is, said for a
 *  graph program (which starts where the graph says), or for an episode
 *  replayed (`again`: how it is loaded once more): its start is its own, so
 *  the way out is that start, not a new plan. The words are the session's
 *  (jog.rs `Run::off`, `Jog::load`; hw_link tests pin them). A gripper that is
 *  off is more closed than the start: more open, it closes to it. */
export function programWords(text: string, again = "Load"): string {
  if (text.startsWith(NOT_AT_START) && text.endsWith(PLAN_FROM_HERE)) {
    const way = text.includes(`(joint ${GRIPPER + 1} `)
      ? `: open the gripper that far in Jog, then ${again} it again`
      : ": plan to its start first";
    return text.slice(0, -PLAN_FROM_HERE.length) + way;
  }
  const m = PAST_AT_START.exec(text);
  if (m) {
    return `the program starts joint ${m[1]} at ${m[2]}, past its soft limit at ${m[3]}: set its start inside it in Graph, then run the graph again`;
  }
  return text;
}

/** Run the plan on screen on the arm, hold-to-run: how far along it is and
 *  how long is left at the jog speed, or why it does not run. Nothing without
 *  a plan made for this arm. */
function RunBar() {
  const hw = useStore((s) => s.hw);
  const hwRunPlan = useStore((s) => s.hwRunPlan);
  const hwArmPlanning = useStore((s) => s.hwArmPlanning);
  const traj = useStore((s) => s.traj);
  const hwJogSpeed = useStore((s) => s.hwJogSpeed);
  const v = hwRunView({ hw, hwRunPlan, traj, hwJogSpeed, hwArmPlanning });
  if (v.state === "none") return null;
  // a graph program starts where the graph says, not where the arm is: the
  // session's words for a plan made from the arm, said for it
  const then = hwRunPlan?.traj.then;
  const episode = hwRunPlan?.traj.episode;
  const program = hwRunPlan?.traj.kind === "graph" || !!episode;
  const words = (t: string) => (program ? programWords(t, episode ? "Replay" : "Load") : t);
  // a hold the session would refuse from where the arm is: said before a press
  const off = v.state === "ready" ? v.off : null;
  const blocked = hwMoveBlocked(hw) ?? (off === null ? null : words(off));
  // off its start, the way there is planned as any is: straight there, the arm
  // may go through what the plan went around (a plan leaves the gripper: one
  // off at the gripper is moved in Jog)
  const toStart =
    hwMoveBlocked(hw) === null &&
    !!off?.startsWith(NOT_AT_START) &&
    !off.includes(`(joint ${GRIPPER + 1} `);
  // the plan the one shown leads to
  const next = then && (then.episode ? `episode ${then.episode.index}` : then.kind === "graph" ? "the program" : "the plan");
  // run no faster than its own timing: a slow plan peaks below the speed
  const peak = Math.min(hwJogSpeed, ((hw?.jog?.run?.peak ?? Infinity) * 180) / Math.PI);
  let note: string;
  let bad = false;
  let pct = 0;
  switch (v.state) {
    case "checking":
      note = "checking its path for collisions…";
      break;
    case "refused":
      note = (next ? `the way to the start of ${next}: ` : episode ? `episode ${episode.index}: ` : "") + words(v.why);
      bad = true;
      break;
    case "dropped":
      note = "this plan is no longer on the arm (its calibration changed): plan again";
      bad = true;
      break;
    default: {
      pct = v.pct;
      const at = Math.round(pct * 100);
      if (v.state === "done")
        note = next ? `there · loading ${next}` : `done · ${episode ? "Replay it" : "plan"} again for another run`;
      else if (v.state === "running") note = `${at}% · ${v.secs.toFixed(1)} s left`;
      // (said of a way to its start: not once the arm is there)
      else if (v.refusal && !(off === null && v.refusal.startsWith(NO_WAY))) {
        note = words(v.refusal);
        bad = true;
      } else if (blocked !== null) {
        // Run is off: why, not "hold Run"
        note = at > 0 ? `stopped at ${at}% · ${blocked}` : blocked;
        if (toStart && !program) note += ", or plan to its start";
      } else if (at > 0) note = `stopped at ${at}% · hold Run to go on`;
      else if (next) note = `about ${v.secs.toFixed(1)} s to the start of ${next} · hold Run, let go to stop`;
      else if (episode) note = `episode ${episode.index}: ${replayPace(v.secs, v.rate)} · hold Run, let go to stop`;
      // the fastest joint peaks at the speed: a smooth move averages less
      else note = `about ${v.secs.toFixed(1)} s, its fastest joint peaking at ${Number(peak.toFixed(1))}°/s · hold Run, let go to stop`;
    }
  }
  const can = (v.state === "ready" || v.state === "running") && blocked === null;
  return (
    <div className="run-bar">
      <div className="run-head">
        <span className="deck-label">{toStart || next ? "On the arm" : "Run on the arm"}</span>
        {/* (before Run, which stays where it is when they come and go: it is held) */}
        {toStart && (
          <button
            className="btn small"
            title="plan a move there, checked for collisions, to Run; then this one is loaded again"
            onClick={() => void useStore.getState().planToStart()}
          >
            Plan to its start
          </button>
        )}
        {next && v.state !== "running" && v.state !== "checking" && (
          <button
            className="btn small ghost"
            title={`load ${next} again: nothing moves`}
            onClick={() => void useStore.getState().loadPlanAgain()}
          >
            Back to {next}
          </button>
        )}
        <HoldButton
          className="btn primary small"
          label="run the plan"
          disabled={!can}
          // no tooltip while it can run: it covered the note under it
          title={blocked ?? ""}
          press={(h) => useStore.getState().hwRunPress(h)}
        >
          <Icon name="play" size={13} />
          Run
        </HoldButton>
      </div>
      {/* the run's speed, here too: going to Jog for it would drop the plan */}
      {/* no tooltip: it covered the estimate the slider changes (the note says what the speed is) */}
      {/* (side by side: a row more, and the note under them was cut off at the deck's foot) */}
      <div className="run-sliders">
        <JogSpeed title="" />
        {hwRunPlan?.drive[GRIPPER] && <GripSlider />}
      </div>
      <div
        className="run-track"
        role="progressbar"
        aria-label="run progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(pct * 100)}
      >
        <span style={{ width: `${pct * 100}%` }} />
      </div>
      <p className={bad ? "run-note bad" : "run-note"}>{note}</p>
    </div>
  );
}

/** The graph's program for the arm, or why not; null when no graph ran. */
function useGraphProgram() {
  const graphProgram = useStore((s) => s.graphProgram);
  const graphNodes = useStore((s) => s.graphNodes);
  const graphEdges = useStore((s) => s.graphEdges);
  const robot = useStore((s) => s.robot);
  return useMemo(
    () => (graphProgram ? graphProgramFor({ graphProgram, graphNodes, graphEdges, robot }) : null),
    [graphProgram, graphNodes, graphEdges, robot],
  );
}

function MotionDeck() {
  const robot = useStore((s) => s.robot);
  // (a hook: before any return)
  const program = useGraphProgram();
  const poses = useStore((s) => s.poses);
  const deletePose = useStore((s) => s.deletePose);
  const planMoveToPose = useStore((s) => s.planMoveToPose);
  const planMoveJ = useStore((s) => s.planMoveJ);
  // a connected arm owns the pose: Go buttons move it, hold-to-run
  const arm = useStore((s) => hwOwnsPose(s));
  const blocked = useStore((s) => hwMoveBlocked(s.hw));
  const moves = blocked === null;
  const target = useStore((s) => hwTarget(s.hw));
  const plans = useStore(hwArmPlans);
  const run = useStore((s) => s.hwRunReport);
  // a report landing (a hold of Run ended) is shown, on its worst joint
  const [view, setView] = useState<"plan" | "run">("plan");
  const [picked, setPicked] = useState<number | null>(null);
  const [chart, setChart] = useState(false);
  const runId = run?.id;
  useEffect(() => {
    if (run) setView("run");
  }, [run]);
  useEffect(() => setPicked(null), [runId]);
  if (!robot) return null;
  const joint = picked ?? (run ? worstJoint(run) : 0);
  const charted = chart && view === "run" && run !== null;
  const go = (q: number[]) => (h: number) => useStore.getState().hwMovePress(h, q);
  const home = new Array(robot.ndof).fill(0);
  let hint: ReactNode = <>plan a jerk-limited move to any of them · {kbd("1")} to jog the joints</>;
  if (arm && target) {
    hint = goToNote(target, robot.jointNames);
  } else if (arm && moves) {
    hint =
      "hold Go to move the arm straight there, unchecked · Plan makes a move checked for collisions, to Run · Go and Plan leave the gripper as it is";
  } else if (arm) {
    hint = blocked;
  }
  return (
    <section className="deck" aria-label="Poses">
      <header className="deck-head">
        <span className="deck-title">Poses</span>
        <span className="deck-sub mono">
          {poses.length} saved
        </span>
        <span className="deck-hint">{hint}</span>
        <span className="sp" />
        {arm ? (
          <>
            <HoldButton className="btn" label="go home" disabled={!moves} press={go(home)}>
              <Icon name="home" size={15} />
              Go home
            </HoldButton>
            <button
              className="btn"
              disabled={!plans}
              title="plan a move home from where the arm is, checked for collisions, to Run"
              onClick={() => void planMoveJ(home)}
            >
              <Icon name="motion" size={15} />
              Plan home
            </button>
          </>
        ) : (
          <button
            className="btn"
            title="plan a jerk-limited MOVE_J to all-zero"
            onClick={() => void planMoveJ(home)}
          >
            <Icon name="home" size={15} />
            Plan to home
          </button>
        )}
        <SavePose />
      </header>
      <div className="motion-body">
        {charted ? (
          <RunDetail report={run} joint={joint} onJoint={setPicked} />
        ) : (
        <div className="pose-grid">
          {arm && program && (
            <div className="pose-card program-card">
              <span
                className="pose-name"
                title={"why" in program ? program.why : "the clip the graph's View showed, to run on the arm"}
              >
                graph program
                <span className="program-state">
                  {"why" in program ? program.short : `${program.traj.duration.toFixed(1)} s`}
                </span>
              </span>
              <button
                className="btn small"
                disabled={!plans || "why" in program}
                onClick={() => void useStore.getState().loadGraphProgram()}
                title={"why" in program ? program.why : "show it as the plan and load it to Run (from its own start)"}
              >
                Load
              </button>
            </div>
          )}
          {poses.length === 0 && (
            <p className="pose-empty">No saved poses yet. Jog the arm somewhere, then Save pose.</p>
          )}
          {poses.map((p) => (
            <div className="pose-card" key={p.name}>
              <span className="pose-name" title={p.name}>
                {p.name}
              </span>
              {arm ? (
                <>
                  <HoldButton className="btn small" label={`go to ${p.name}`} disabled={!moves} press={go(p.q)}>
                    <Icon name="motion" size={14} />
                    Go to
                  </HoldButton>
                  <button
                    className="btn small"
                    disabled={!plans}
                    onClick={() => void planMoveToPose(p.name)}
                    title={`plan a move to ${p.name} from where the arm is, checked for collisions, to Run`}
                  >
                    Plan
                  </button>
                </>
              ) : (
                <button className="btn small" onClick={() => void planMoveToPose(p.name)} title={`plan a move to ${p.name}`}>
                  <Icon name="motion" size={14} />
                  Move to
                </button>
              )}
              <button
                className="icon-btn small"
                aria-label={`delete ${p.name}`}
                title={`delete ${p.name}`}
                onClick={() => void deletePose(p.name)}
              >
                <Icon name="trash" size={14} />
              </button>
            </div>
          ))}
        </div>
        )}
        <div className="motion-side">
          {arm && <RunBar />}
          <ReportCard
            view={view}
            onView={(v) => {
              setView(v);
              // the plan's numbers close Details: a report landing then (its
              // tab comes back) never puts it over the poses, and a held Go
              // button with them (Codex 11 Dec)
              if (v === "plan") setChart(false);
            }}
            onJoint={(i) => {
              setPicked(i);
              setChart(true);
            }}
            chart={charted}
            onChart={() => setChart(!charted)}
          />
        </div>
      </div>
    </section>
  );
}

export function Deck() {
  const mode = useStore((s) => s.mode);
  const robot = useStore((s) => s.robot);
  if (!robot) return null;
  return mode === "motion" ? <MotionDeck /> : <JointDeck />;
}
