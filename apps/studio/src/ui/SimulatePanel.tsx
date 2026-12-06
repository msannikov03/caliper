import { Fragment, useEffect, useState } from "react";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import { REC_FPS_CHOICES, useStore } from "../store";
import { frameIndexAt, hasContactEngine, MAX_PROPS } from "../sim/props";
import { gripperSeated, policyBadge, policyFormError } from "../sim/live";
import { recFpsChoices, successBadge } from "../sim/task";
import { baseName } from "../commands";
import "./panels.css";
import { Icon } from "./icons";

/** Kind glyphs for the compact prop list rows. */
const KIND_GLYPH: Record<string, string> = { box: "▢", sphere: "◯", cylinder: "◫" };

/** Torch devices the connect form offers. "" = let the backend pick, which is
 *  the right answer on every machine that has exactly one sensible option. */
const POLICY_DEVICES: readonly [string, string][] = [
  ["", "device: auto"],
  ["cpu", "cpu"],
  ["mps", "mps"],
];

/** The policy row of the Live block: connect form → loading → driving badge.
 *  Split out because it owns the one piece of LOCAL state on this panel (is
 *  the form open) — everything else here reads straight off the store. */
function PolicyRow() {
  const policy = useStore((s) => s.livePolicy);
  const python = useStore((s) => s.policyPython);
  const ckpt = useStore((s) => s.policyCkpt);
  const device = useStore((s) => s.policyDevice);
  const connectPolicy = useStore((s) => s.connectPolicy);
  const stopPolicy = useStore((s) => s.stopPolicy);
  const loadPolicyForm = useStore((s) => s.loadPolicyForm);
  const [open, setOpen] = useState(false);

  // bring back the last environment + checkpoint (once per process): re-typing
  // two absolute paths per app start is the friction this exists to remove
  useEffect(() => {
    loadPolicyForm();
  }, [loadPolicyForm]);

  if (policy) {
    const badge = policyBadge(policy);
    const loading = policy.state === "loading";
    return (
      <div className="policy-block">
        <div className="policy-row">
          <span className={loading ? "badge policy loading" : "badge policy"} title={badge.title}>
            {badge.label}
          </span>
          <button
            className="btn small"
            title={loading ? "give up on this handshake" : "hand the arm back to the human"}
            onClick={() => void stopPolicy()}
          >
            {loading ? "Cancel" : "Stop policy"}
          </button>
        </div>
        <p className="hint">
          {loading
            ? "loading policy… (torch import can take a minute)"
            : "human inputs still nudge; space pauses"}
        </p>
      </div>
    );
  }
  if (!open) {
    return (
      <div className="policy-row">
        <button
          className="btn policy-connect"
          title="drive this session with a trained policy from your own python environment"
          onClick={() => setOpen(true)}
        >
          <Icon name="plug" size={14} />
          Connect policy…
        </button>
      </div>
    );
  }
  // the same validation the store applies, so the button says why it is off
  // before the click rather than after it
  const bad = policyFormError(python, ckpt);
  /** Native picker for one of the two paths; a cancel leaves the field alone. */
  const browse = async (title: string, field: "policyPython" | "policyCkpt") => {
    const picked = await openDialog({ directory: true, multiple: false, title });
    if (typeof picked === "string") useStore.setState({ [field]: picked });
  };
  return (
    <div className="policy-block">
      <div className="policy-row">
        <input
          value={python}
          placeholder="python binary or venv dir"
          title="the environment the policy loads in — a python binary, or a venv directory"
          onChange={(e) => useStore.setState({ policyPython: e.target.value })}
        />
        <button
          className="icon-btn"
          title="pick the venv directory"
          onClick={() => void browse("Policy python environment", "policyPython")}
        >
          …
        </button>
      </div>
      <div className="policy-row">
        <input
          value={ckpt}
          placeholder="checkpoint dir"
          title="the trained policy directory to load"
          onChange={(e) => useStore.setState({ policyCkpt: e.target.value })}
        />
        <button
          className="icon-btn"
          title="pick the checkpoint directory"
          onClick={() => void browse("Policy checkpoint", "policyCkpt")}
        >
          …
        </button>
      </div>
      <div className="policy-row">
        <select
          value={device}
          title="torch device the policy loads onto"
          onChange={(e) => useStore.setState({ policyDevice: e.target.value })}
        >
          {POLICY_DEVICES.map(([v, label]) => (
            <option key={v} value={v}>
              {label}
            </option>
          ))}
        </select>
        <button
          className="btn primary policy-connect"
          disabled={bad !== null}
          title={bad ?? "load the policy and hand it the hold target"}
          onClick={() => {
            setOpen(false);
            void connectPolicy(python, ckpt, device);
          }}
        >
          Connect
        </button>
        <button className="btn" title="leave the session driving by hand" onClick={() => setOpen(false)}>
          Cancel
        </button>
      </div>
    </div>
  );
}

/** Everything the three Simulate cards read, in one place. */
function useSim() {
  const mode = useStore((s) => s.mode);
  const robot = useStore((s) => s.robot);
  const simEngines = useStore((s) => s.simEngines);
  const simEngine = useStore((s) => s.simEngine);
  const live = useStore((s) => s.live);
  // the engine segmented control is the ONE engine choice: it picks the
  // contact-bake view AND the engine a live session starts on. Without mujoco
  // in the build the Contact half is inert, so the contact UI never appears
  // (the same flag the palette gating tests pin).
  const mujoco = hasContactEngine(simEngines);
  const contactView = mujoco && simEngine === "mujoco";
  const liveEngine = contactView ? "mujoco" : "builtin";
  const show = mode === "simulate" && !!robot;
  return { robot, live, mujoco, contactView, liveEngine, show };
}

/** Top-left card: the engine, the task, and the live session. */
export function SimSessionCard() {
  const { robot, live, mujoco, contactView, liveEngine, show } = useSim();
  const setSimEngine = useStore((s) => s.setSimEngine);
  const liveDriving = useStore((s) => s.liveDriving);
  const startLive = useStore((s) => s.startLive);
  const stopLive = useStore((s) => s.stopLive);
  const pauseLive = useStore((s) => s.pauseLive);
  const resetLive = useStore((s) => s.resetLive);
  const rec = useStore((s) => s.liveRec);
  const task = useStore((s) => s.task);
  if (!show || !robot) return null;
  const noInertia = !robot.hasInertia;
  // the jaw readout appears only when the measurement disagrees with the
  // command — a jaw stopped short is either still travelling or holding
  // something, and saying which would be a guess the sim cannot make
  const gripState = live?.gripperState ?? null;
  const jaw =
    live?.gripper && gripState && !gripperSeated(live.gripper, gripState) ? gripState : null;
  const jawTitle =
    jaw && live?.gripper
      ? `commanded ${jaw.closed ? "closed" : "open"} — the jaw is at ${jaw.q.toFixed(3)}, ` +
        `target ${(jaw.closed ? live.gripper.closedTarget : live.gripper.openTarget).toFixed(3)}`
      : "";
  // the streamed verdict of the task's success predicate — per instant, never
  // latched, and absent entirely when nothing is scoring the session
  const verdict = successBadge(live?.success, task?.successDescription ?? null);
  return (
    <div className="card sim-session" data-tour="sim-session">
      <div className="card-head">
        <span className="card-title">Session</span>
        <span className="sp" />
        {live && (
          <span className={live.paused ? "live-pill paused" : "live-pill"}>
            <i />
            {live.paused ? "Paused" : "Live"}
          </span>
        )}
      </div>
      <div className="seg seg-wide" role="group" aria-label="Physics engine">
        <button
          aria-pressed={!contactView}
          disabled={live !== null}
          title={live ? "stop the live session to switch engine" : "rigid-body engine"}
          onClick={() => setSimEngine("builtin")}
        >
          Rigid body
        </button>
        <button
          aria-pressed={contactView}
          disabled={!mujoco || live !== null}
          title={
            !mujoco
              ? "this build has no mujoco contact engine"
              : live
                ? "stop the live session to switch engine"
                : "MuJoCo contacts + free props"
          }
          onClick={() => setSimEngine("mujoco")}
        >
          Contact
        </button>
      </div>
      {/* the loaded task, so the card never looks like a hand-built scene */}
      {task && (
        <div className="task-line" title={task.path}>
          <Icon name="task" size={14} />
          <b>{task.name}</b>
          {task.horizonS !== null && <span className="mono">{task.horizonS} s</span>}
        </div>
      )}
      {task?.successDescription && <p className="hint">{task.successDescription}</p>}
      {/* a task IS its scene and its verdict, and both are contact-engine
          features — a build without one would otherwise just look empty */}
      {task && !mujoco && (
        <p className="hint warn">
          this build has no mujoco contact engine — the task's props and verdict are inert
        </p>
      )}
      {live ? (
        <>
          <dl className="kv">
            <dt>Engine</dt>
            <dd className="mono">{live.engine}</dd>
            <dt>Time</dt>
            <dd className="mono">{live.t.toFixed(1)} s</dd>
            {live.engine === "mujoco" && (
              <>
                <dt>Contacts</dt>
                <dd className={live.ncon > 0 ? "mono hot" : "mono"}>
                  {live.ncon > 0 ? `${live.ncon}` : "none"}
                </dd>
              </>
            )}
            {(jaw || live.held) && (
              <>
                <dt>Gripper</dt>
                <dd className="mono">
                  {jaw && <span title={jawTitle}>jaw {jaw.q.toFixed(3)}</span>}
                  {live.held && (
                    <span
                      className="acc"
                      title={`${live.held} is welded while the gripper stays closed (heuristic)`}
                    >
                      {jaw ? " · " : ""}holding {live.held}
                    </span>
                  )}
                </dd>
              </>
            )}
          </dl>
          <div className="chips">
            {liveDriving && (
              <span className="chip accent" title="an input is moving the hold target">
                driving
              </span>
            )}
            {rec?.recording && (
              <span className="chip rec" title={`recording "${rec.task}" at ${rec.fps} fps`}>
                ● REC
              </span>
            )}
            {verdict && (
              <span
                className={verdict.className.includes("success") ? "chip ok" : "chip"}
                title={verdict.title}
              >
                {verdict.label}
              </span>
            )}
          </div>
          <div className="btn-row">
            <button
              className="btn"
              title={live.paused ? "resume integration (space)" : "freeze integration (space)"}
              onClick={() => void pauseLive(!live.paused)}
            >
              <Icon name={live.paused ? "play" : "pause"} size={13} />
              {live.paused ? "Resume" : "Freeze"}
            </button>
            <button
              className="btn"
              title={
                rec?.recording
                  ? "restart at the starting pose — DISCARDS the current take"
                  : "restart at the starting pose"
              }
              onClick={() => void resetLive()}
            >
              <Icon name="reset" size={14} />
              Reset
            </button>
            <button className="btn" title="end the session" onClick={() => void stopLive()}>
              <Icon name="stop" size={12} />
              Stop
            </button>
          </div>
          {/* a policy drives the SAME hold target the inputs write, so it
              belongs with the session rather than beside the rollouts */}
          <PolicyRow />
          <p className="hint pad-hint">
            {["Gamepad: sticks move the tip", "A freeze", "B reset", "X gripper"].map((t, i) => (
              <Fragment key={t}>
                {i > 0 && " · "}
                <span>{t}</span>
              </Fragment>
            ))}
          </p>
        </>
      ) : (
        <button
          className="btn primary wide"
          disabled={noInertia}
          title={
            noInertia
              ? "robot has no inertial data"
              : `stream physics live from this pose (${liveEngine})`
          }
          onClick={() => void startLive()}
        >
          <Icon name="simulate" size={15} />
          Start live session
        </button>
      )}
      {noInertia && (
        <p className="hint">load showcase6 or dyn_pendulum2 (they carry &lt;inertial&gt;)</p>
      )}
      {contactView && !live && <PropsBlock />}
    </div>
  );
}

/** Free props for the contact engine (bake and live both use them). */
function PropsBlock() {
  const simProps = useStore((s) => s.simProps);
  const addSimProp = useStore((s) => s.addSimProp);
  const removeSimProp = useStore((s) => s.removeSimProp);
  const full = simProps.length >= MAX_PROPS;
  return (
    <div className="props-block">
      <div className="sub-head">
        <span>Props</span>
        <span className="sp" />
        <button
          className="btn small"
          disabled={full}
          title={full ? `max ${MAX_PROPS} props` : "add a free box"}
          onClick={() => addSimProp("box")}
        >
          <Icon name="box" size={13} />
          Box
        </button>
        <button
          className="btn small"
          disabled={full}
          title={full ? `max ${MAX_PROPS} props` : "add a free sphere"}
          onClick={() => addSimProp("sphere")}
        >
          <Icon name="sphere" size={13} />
          Sphere
        </button>
      </div>
      {simProps.length > 0 && (
        <ul className="prop-list">
          {simProps.map((p, i) => (
            <li key={p.name}>
              <span className="p-kind">{KIND_GLYPH[p.kind] ?? "◇"}</span>
              <span className="p-name">{p.name}</span>
              <button
                className="icon-btn small"
                aria-label={`remove ${p.name}`}
                title="remove prop"
                onClick={() => removeSimProp(i)}
              >
                <Icon name="close" size={12} />
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

/** Top-right card: recording while a session runs, the baked rollouts
 *  otherwise. A finished dataset stays reachable from either. */
export function SimSideCard() {
  const { robot, live, show } = useSim();
  if (!show || !robot) return null;
  return live ? <RecordCard /> : <BakeCard />;
}

function DatasetDone() {
  const recHint = useStore((s) => s.liveRecHint);
  const recDone = useStore((s) => s.liveRecDone);
  const openRecordedDataset = useStore((s) => s.openRecordedDataset);
  return (
    <>
      {/* both outlive the session: a take can die with it, and a finished
          dataset is still worth opening after the session is gone */}
      {recHint && <p className="hint warn">{recHint}</p>}
      {recDone && (
        <div className="rec-done">
          <p className="hint" title={recDone.root}>
            {recDone.episodes} episode{recDone.episodes === 1 ? "" : "s"} → {baseName(recDone.root)}
          </p>
          <button
            className="btn small"
            title="browse the dataset in Data mode"
            onClick={() => void openRecordedDataset()}
          >
            <Icon name="data" size={13} />
            Open in Data
          </button>
        </div>
      )}
    </>
  );
}

function RecordCard() {
  const rec = useStore((s) => s.liveRec);
  const recTask = useStore((s) => s.liveRecTask);
  const recFps = useStore((s) => s.liveRecFps);
  const recordStart = useStore((s) => s.recordStart);
  const recordStop = useStore((s) => s.recordStop);
  const recordFinish = useStore((s) => s.recordFinish);
  const task = useStore((s) => s.task);
  return (
    <div className="card sim-record">
      <div className="card-head">
        <span className="card-title">Recording</span>
        <span className="sp" />
        {rec?.recording && (
          <span className="rec-dot mono">
            <i />
            {rec.frames} frames
          </span>
        )}
      </div>
      <div className="rec-row">
        <input
          value={recTask}
          disabled={rec?.recording}
          placeholder="task label, e.g. pick the cube"
          title="what this demonstration does — each episode carries its own"
          onChange={(e) => useStore.setState({ liveRecTask: e.target.value })}
        />
        <select
          value={recFps}
          disabled={rec !== null}
          title={
            rec ? "the open dataset's rate — finish it to record at another" : "recorded frames per second"
          }
          onChange={(e) => useStore.setState({ liveRecFps: Number(e.target.value) })}
        >
          {recFpsChoices(REC_FPS_CHOICES, task?.fps).map((f) => (
            <option key={f} value={f}>
              {f} fps
            </option>
          ))}
        </select>
      </div>
      {rec && <p className="hint mono" title={rec.root}>{baseName(rec.root)} · {rec.episodesSaved} saved</p>}
      <div className="btn-row">
        {rec?.recording ? (
          <>
            <button
              className="btn danger"
              title="keep this take as an episode"
              onClick={() => void recordStop(true)}
            >
              <Icon name="stop" size={12} />
              Stop take
            </button>
            <button className="btn" title="throw this take away" onClick={() => void recordStop(false)}>
              <Icon name="trash" size={14} />
              Discard
            </button>
          </>
        ) : (
          <button
            className="btn danger"
            disabled={!recTask.trim()}
            title={
              recTask.trim()
                ? rec
                  ? `record another episode into ${rec.root}`
                  : "pick a dataset directory and record an episode"
                : "give the episode a task label first"
            }
            onClick={() => void recordStart(recTask, recFps)}
          >
            <Icon name="record" size={13} />
            Record
          </button>
        )}
        {rec && rec.episodesSaved > 0 && (
          <button
            className="btn"
            disabled={rec.recording}
            title={rec.recording ? "stop the take first" : "close the dataset (writes its meta/)"}
            onClick={() => void recordFinish()}
          >
            Finish dataset
          </button>
        )}
      </div>
      <DatasetDone />
    </div>
  );
}

function BakeCard() {
  const { robot, contactView } = useSim();
  const simGravity = useStore((s) => s.simGravity);
  const simDamping = useStore((s) => s.simDamping);
  const simTraj = useStore((s) => s.simTraj);
  const playhead = useStore((s) => s.playhead);
  const run = useStore((s) => s.runGravityDrop);
  const runControl = useStore((s) => s.runControl);
  const runPlan = useStore((s) => s.runPlan);
  const checkCollision = useStore((s) => s.checkCollision);
  const collision = useStore((s) => s.collision);
  const runContactSim = useStore((s) => s.runContactSim);
  if (!robot) return null;
  const noInertia = !robot.hasInertia;
  const bakeTitle = (ready: string) => (noInertia ? "robot has no inertial data" : ready);
  const home = () => new Array(robot.ndof).fill(0);
  // live contact readout: the count at the CURRENT playback instant, read from
  // the per-frame array with the same rounding the robot pose playback uses
  const contactClip = simTraj?.kind === "contact" && simTraj.contacts?.length ? simTraj : null;
  const ncon = contactClip
    ? contactClip.contacts![frameIndexAt(playhead, contactClip.dt, contactClip.contacts!.length)]
    : null;
  const energyOk = simTraj ? simTraj.energyDrift < 1e-3 : false;
  return (
    <div className="card sim-bake">
      <div className="card-head">
        <span className="card-title">{contactView ? "Contact rollouts" : "Rigid-body rollouts"}</span>
      </div>
      {contactView ? (
        <>
          <div className="action-list">
            <button className="btn" disabled={noInertia} title={bakeTitle("passive drop with contacts")} onClick={() => void runContactSim("drop")}>
              <Icon name="drop" size={14} />
              Gravity drop
            </button>
            <button className="btn" disabled={noInertia} title={bakeTitle("computed-torque hold at this pose")} onClick={() => void runContactSim("hold")}>
              <Icon name="hold" size={14} />
              Hold pose
            </button>
            <button className="btn" disabled={noInertia} title={bakeTitle("computed-torque drive to home")} onClick={() => void runContactSim("drive_to", home())}>
              <Icon name="target" size={14} />
              Drive to home
            </button>
          </div>
          {ncon !== null && (
            <div className="chips">
              <span className={ncon > 0 ? "chip bad" : "chip ok"}>
                {ncon > 0 ? `contact ×${ncon}` : "no contact"}
              </span>
              {contactClip!.settled && <span className="chip ok">Settled</span>}
              {contactClip!.lint?.length === 0 && (
                <span className="chip ok" title="contact stability lint C001–C003: no findings">
                  stable
                </span>
              )}
            </div>
          )}
          {simTraj?.kind === "contact" && simTraj.lint && simTraj.lint.length > 0 && (
            <ul className="lint-list">
              {simTraj.lint.map((f) => (
                <li key={f.code} title={f.message}>
                  <span className="chip bad">{f.code}</span>
                  <span className="lint-fix">{f.suggestion}</span>
                </li>
              ))}
            </ul>
          )}
        </>
      ) : (
        <>
          <div className="action-list">
            <button className="btn" disabled={noInertia} title={bakeTitle("passive drop under gravity")} onClick={() => void run()}>
              <Icon name="drop" size={14} />
              Gravity drop
            </button>
            <button className="btn" disabled={noInertia} title={bakeTitle("computed-torque control back to home")} onClick={() => void runControl(home())}>
              <Icon name="target" size={14} />
              Drive to home
            </button>
            <button className="btn" title="collision-free RRT plan back to home" onClick={() => void runPlan(home())}>
              <Icon name="motion" size={14} />
              Plan to home
            </button>
            <button className="btn" title="check this pose for self and world collisions" onClick={() => void checkCollision(null)}>
              <Icon name="collision" size={14} />
              Check collision
            </button>
          </div>
          {collision && (
            <div className="chips">
              <span className={collision.collision ? "chip bad" : "chip ok"}>
                {collision.collision ? "collision" : "clear"}
              </span>
              {collision.selfPairs.map(([a, b], i) => (
                <span className="chip bad" key={i}>
                  {a} ↔ {b}
                </span>
              ))}
              {collision.worldHits.map((f, i) => (
                <span className="chip bad" key={`w${i}`}>
                  {f} · world
                </span>
              ))}
            </div>
          )}
          <div className="sim-params">
            <label className="check">
              <input
                type="checkbox"
                checked={simGravity}
                onChange={(e) => useStore.setState({ simGravity: e.target.checked })}
              />
              Gravity
            </label>
            <label className="range">
              <span>Damping</span>
              <input
                type="range"
                min={0}
                max={2}
                step={0.05}
                value={simDamping}
                onChange={(e) => useStore.setState({ simDamping: parseFloat(e.target.value) })}
              />
              <b className="mono">{simDamping.toFixed(2)}</b>
            </label>
          </div>
          {simTraj && simTraj.kind !== "contact" && (
            <div className="chips">
              <span className={energyOk ? "chip ok" : "chip"}>
                energy drift {(simTraj.energyDrift * 100).toFixed(3)}%
              </span>
              {simTraj.settled && <span className="chip ok">Settled</span>}
            </div>
          )}
        </>
      )}
      <DatasetDone />
    </div>
  );
}
