import { useState } from "react";
import { useStore } from "../store";
import { proximity, severity } from "../sevColor";
import "./hud.css";
import { Icon } from "./icons";

const TOKEN = { ok: "var(--good)", near: "var(--caution)", at: "var(--danger)" } as const;

const KIND_LABEL: Record<string, string> = {
  wrist: "Wrist singularity",
  elbow: "Elbow singularity",
  boundary: "Reach singularity",
};
const KIND_NOTE: Record<string, string> = {
  wrist: "The tool has lost a direction of rotation here. Jog the wrist joints away from this pose.",
  elbow: "The tool has lost a combined move-and-turn direction here. Bend the arm away from this pose.",
  boundary: "The tool cannot move one way from here, usually at full reach. Bring it closer to the base.",
};

export function SingularityHud() {
  const r = useStore((s) => s.report);
  // narrow windows (hud.css, <= 1100 px): the card folds to its header and
  // gauge so it covers less of the 3D view; the chevron unfolds it
  const [open, setOpen] = useState(false);
  if (!r) return null;

  const f = severity(r.sigmaMin, r.epsActivate); // 1 = well-conditioned, 0 = singular
  const near = proximity(f); // the same scale as the 3D ellipsoid
  const c = TOKEN[near];

  // the engine's kind names the lost direction; the proximity scale says how
  // close: "near" while the governor is on, "at" (red) when it is close
  const singular = r.kind !== "none";
  const kindLabel = KIND_LABEL[r.kind] ?? r.kind;
  const label = !singular ? "Well conditioned" : near === "at" ? kindLabel : `Near: ${kindLabel.toLowerCase()}`;

  const kappa = r.conditionNumber == null ? "∞" : r.conditionNumber.toExponential(2);
  const smax = Math.max(r.sigma[0], r.sigma[1], r.sigma[2]);

  // 2-D manipulability ellipse: rx ∝ σ_max, ry ∝ σ_min → flattens toward the
  // singular set. Axis-aligned so the coloured principal axes read cleanly.
  const RMAX = 44;
  const rx = RMAX;
  const ry = smax > 0 ? Math.max(2, (r.sigmaMin / smax) * RMAX) : 2;

  return (
    <div className="sing-hud hud-card" data-state={singular ? near : "ok"} data-open={open || undefined}>
      <div className="h-head">
        <span className="h-title">Conditioning</span>
        <span className="h-status">
          {singular ? <Icon name="alert" size={13} stroke={2.1} /> : <span className="led" />}
          {label}
        </span>
        <button
          className="icon-btn h-toggle"
          aria-expanded={open}
          aria-label={open ? "hide the conditioning details" : "show the conditioning details"}
          title={open ? "hide details" : "show details"}
          onClick={() => setOpen((o) => !o)}
        >
          <Icon name="chevron" size={13} />
        </button>
      </div>
      <div className="h-body ellipse-wrap">
        <div className="ellipse-box">
          <svg viewBox="0 0 104 104" width="84" height="84" aria-hidden="true">
            {/* reference rings */}
            <circle cx="52" cy="52" r="40" fill="none" stroke="rgb(var(--ink-rgb) / 0.07)" />
            <circle cx="52" cy="52" r="26" fill="none" stroke="rgb(var(--ink-rgb) / 0.06)" />
            <circle cx="52" cy="52" r="13" fill="none" stroke="rgb(var(--ink-rgb) / 0.05)" />
            {/* the manipulability ellipse — colour degrades good → caution → singular */}
            <ellipse
              cx="52"
              cy="52"
              rx={rx}
              ry={ry}
              fill={c}
              fillOpacity={0.16}
              stroke={c}
              strokeOpacity={0.85}
              strokeWidth={1.4}
            />
            {/* principal axes = singular values (robotics-true axis triad) */}
            <line x1={52 - rx} y1="52" x2={52 + rx} y2="52" stroke="var(--ax-x)" strokeWidth="1.3" strokeOpacity="0.85" />
            <line x1="52" y1={52 - ry} x2="52" y2={52 + ry} stroke="var(--ax-y)" strokeWidth="1.3" strokeOpacity="0.75" />
            <circle cx={52 + rx} cy="52" r="2.4" fill="var(--ax-x)" />
            <circle cx="52" cy={52 + ry} r="2.4" fill="var(--ax-y)" />
            <circle cx="52" cy="52" r="1.9" fill="var(--text)" />
          </svg>
        </div>
        <div className="ell-metrics">
          <div className="metric">
            <span className="m-key">w = √det JJᵀ</span>
            <span className="m-val" style={{ color: c }}>
              {r.manipulability.toExponential(2)}
            </span>
          </div>
          <div className="metric">
            <span className="m-key">κ</span>
            <span className="m-val">{kappa}</span>
          </div>
          <div className="metric">
            <span className="m-key">σ min</span>
            <span className={singular && near === "at" ? "m-val hot" : "m-val"}>{r.sigmaMin.toExponential(2)}</span>
          </div>
          <div className="metric">
            <span className="m-key">σ max</span>
            <span className="m-val">{smax.toExponential(2)}</span>
          </div>
        </div>
      </div>
      <div className="gauge" title="distance from the nearest singularity">
        <div className="needle" style={{ left: `${f * 100}%` }} />
      </div>
      <div className="gauge-legend">
        <span>singular</span>
        <span>well conditioned</span>
      </div>
      {singular && KIND_NOTE[r.kind] && <p className="note">{KIND_NOTE[r.kind]}</p>}
    </div>
  );
}
