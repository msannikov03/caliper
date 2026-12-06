import { useStore } from "../store";
import { MODE_TABS, modeNeedsRobot } from "../commands";
import { kbd } from "../keys";
import { Icon, type IconName } from "./icons";

const MODE_ICON: Record<string, IconName> = {
  jog: "jog",
  motion: "motion",
  simulate: "simulate",
  graph: "graph",
  data: "data",
};

/** The app mark: a vernier caliper's beam with its two jaws closing on a
 *  gap (amber = the fixed jaw and beam, ink = the sliding jaw). */
function Mark() {
  return (
    <svg width="28" height="28" viewBox="0 0 28 28" aria-hidden="true">
      <path d="M4 6.5h20a1 1 0 0 1 1 1v2a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1v-2a1 1 0 0 1 1-1z" fill="var(--accent)" />
      <path d="M4 10.5h4.5v4.2L13 22H9.6L4 14.6z" fill="var(--accent)" />
      <path d="M15.5 10.5H20v4.1L15.9 22h-2.7l2.3-7.4z" fill="var(--text)" opacity="0.88" />
      <path d="M17 6.5v4M19.5 6.5v2.4M22 6.5v2.4" stroke="var(--on-accent)" strokeWidth="0.9" opacity="0.5" />
    </svg>
  );
}

/** Left mode rail. MODE_TABS is shared with the ⌘K palette and ⌘1…⌘5, so the
 *  order here always matches the shortcuts. Robot-bound modes disable with no
 *  robot loaded (Data browses datasets robot-free); Simulate also needs
 *  inertial data. */
export function Rail({ version }: { version: string }) {
  const mode = useStore((s) => s.mode);
  const setMode = useStore((s) => s.setMode);
  const robot = useStore((s) => s.robot);
  return (
    <nav className="rail" aria-label="Modes">
      <div className="rail-mark" title="Caliper Studio">
        <Mark />
      </div>
      {MODE_TABS.map((t, i) => {
        const noRobot = modeNeedsRobot(t.id) && !robot;
        const noInertia = t.id === "simulate" && !!robot && !robot.hasInertia;
        const disabled = noRobot || noInertia;
        const on = mode === t.id;
        return (
          <button
            key={t.id}
            className="rail-item"
            data-tour={`tab-${t.id}`}
            data-on={on || undefined}
            aria-current={on ? "page" : undefined}
            disabled={disabled}
            title={
              noRobot
                ? "no robot loaded"
                : noInertia
                  ? "this robot has no inertial data"
                  : `${t.label} (${kbd(String(i + 1))})`
            }
            onClick={() => setMode(t.id)}
          >
            <span className="rail-icon">
              <Icon name={MODE_ICON[t.id] ?? "dot"} size={19} />
            </span>
            <span className="rail-label">{t.label}</span>
          </button>
        );
      })}
      <span className="rail-sp" />
      <span className="rail-version mono" title={`Caliper engine v${version}`}>
        v{version}
      </span>
    </nav>
  );
}
