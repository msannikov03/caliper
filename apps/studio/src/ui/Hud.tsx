import { useStore } from "../store";
import { baseName } from "../commands";
import { rpyFromColMajor } from "../coords";
import { canRepair, groupFindings, sevClass, sevLabel, visibleFindings } from "../doctor/doctor";
import { CartPad } from "./CartPad";
import "./hud.css";

/** Compact banner cap: the worst findings (engine pre-sorts) + a "+N more". */
const HUD_FINDINGS_CAP = 6;

/** Asset-doctor readout inside the error banner: severity-chipped findings
 *  plus "Repair & reload" when a mechanical fix exists. Pure renderer — the
 *  capping/gating logic lives in doctor.ts (vitest-covered). */
function DoctorFindings() {
  const doctor = useStore((s) => s.doctor);
  const repairing = useStore((s) => s.repairing);
  const repairAndReload = useStore((s) => s.repairAndReload);
  if (!doctor) return null;

  // one row per code: seven links missing <inertial> is one problem, said
  // once, with the other links named under it
  const groups = groupFindings(doctor.findings);
  const { shown, hidden } = visibleFindings(groups, HUD_FINDINGS_CAP);
  const hiddenFindings = groups
    .slice(shown.length)
    .reduce((n, g) => n + g.count, 0);
  return (
    <div className="doctor-findings">
      {shown.map(({ first: f, count, subjects }, i) => (
        <div className="df-row" key={`${f.code}-${i}`} title={f.fixHint ?? undefined}>
          <span className={`sev-chip ${sevClass(f.severity)}`}>{sevLabel(f.severity)}</span>
          <span className="df-code">{f.code}</span>
          <span className="df-msg">
            {f.message}
            {count > 1 && (
              <span className="df-same">
                {subjects.length === count
                  ? `Same for ${subjects.slice(1).join(" · ")}`
                  : `${count - 1} more like this`}
              </span>
            )}
          </span>
        </div>
      ))}
      {hidden > 0 && (
        <div className="df-more">
          +{hiddenFindings} more (see `caliper doctor`)
        </div>
      )}
      {canRepair(doctor) && (
        <button
          className="btn df-repair"
          disabled={repairing}
          onClick={() => void repairAndReload()}
        >
          {repairing ? "Repairing…" : "Repair & reload"}
        </button>
      )}
    </div>
  );
}

export function Hud() {
  const robot = useStore((s) => s.robot);
  const frames = useStore((s) => s.frames);
  const ikOk = useStore((s) => s.ikOk);
  const res = useStore((s) => s.ikResidual);
  const error = useStore((s) => s.error);
  const doctor = useStore((s) => s.doctor);
  const repairedFrom = useStore((s) => s.repairedFrom);

  // the doctor can have Error findings even when the robot LOADED (e.g. a
  // dropped collider) — both cases share this one banner
  if (error || doctor)
    return (
      <div className="hud err">
        <span className="eyebrow">{error ? "Error" : "Asset doctor"}</span>
        {error && <div className="mono">{error}</div>}
        <DoctorFindings />
      </div>
    );
  if (!robot)
    return (
      <div className="hud tcp">
        <span className="eyebrow">Loading robot…</span>
      </div>
    );

  const tip = frames[robot.tip];
  const pos = tip ? [tip[12], tip[13], tip[14]] : [0, 0, 0];
  const rpy = tip ? rpyFromColMajor(tip) : [0, 0, 0];
  const tipName = robot.frames[robot.tip]?.name ?? "—";
  const mm = (x: number) => (x * 1000).toFixed(1).replace("-", "−");
  const deg = (x: number) => ((x * 180) / Math.PI).toFixed(1).replace("-", "−");

  return (
    <div className="hud tcp">
      <span className="eyebrow" title="tool centre point, in the robot's base frame">
        Tool · {tipName}
      </span>
      <div className="tcp-xyz">
        <span>
          <small>x</small>
          {mm(pos[0])}
        </span>
        <span>
          <small>y</small>
          {mm(pos[1])}
        </span>
        <span>
          <small>z</small>
          {mm(pos[2])}
          <span className="u">mm</span>
        </span>
        <span>
          <small>r</small>
          {deg(rpy[0])}
        </span>
        <span>
          <small>p</small>
          {deg(rpy[1])}
        </span>
        <span>
          <small>y</small>
          {deg(rpy[2])}
          <span className="u">°</span>
        </span>
      </div>
      {repairedFrom && (
        <div className="mono repaired-note" title={repairedFrom}>
          repaired copy of {baseName(repairedFrom)}
        </div>
      )}
      <div className={`ik ${ikOk ? "ok" : ikOk === false ? "fail" : ""}`}>
        {ikOk == null
          ? "Drag the tip gizmo to solve IK"
          : ikOk
            ? `IK solved · residual ${res?.toExponential(1)}`
            : `IK did not converge · residual ${res?.toExponential(1)}`}
      </div>
      <CartPad />
    </div>
  );
}
