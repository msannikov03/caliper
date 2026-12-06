import { useEffect, useRef, useState } from "react";
import { ask, open } from "@tauri-apps/plugin-dialog";
import { flushSession, useStore } from "../store";
import { installPendingUpdate, UpdateCancelled, updateErrorText, type UpdateOffer } from "../update";
import { baseName } from "../commands";
import "./panels.css";
import { kbd } from "../keys";
import { Icon } from "./icons";
import { setThemePref, useTheme, useThemePref } from "../theme";

// Load `path`, recording/pruning it in the recents list. `record` re-adds a
// successfully-loaded path to the top (used by Open… and reselecting a recent);
// a failed load of a recent path prunes it (the file likely moved/vanished).
// Module-scope on purpose: the toolbar, the ⌘K palette and the ⌘O shortcut all
// share this ONE implementation.
export async function selectRobot(path: string, record: boolean): Promise<void> {
  const wasRecent = useStore.getState().recentUrdfs.includes(path);
  await useStore.getState().loadRobot(path); // surfaces any CompileError in the shared error UI
  const st = useStore.getState();
  if (st.robot && !st.error) {
    if (record) st.addRecent(path);
  } else if (wasRecent) {
    st.removeRecent(path);
  }
}

/** Native URDF picker → load + record. The Open… button, ⌘O and the palette. */
export async function openUrdf(): Promise<void> {
  const picked = await open({
    multiple: false,
    directory: false,
    // only what the backend loads: an .xml pick was refused AFTER the current
    // robot and live session were already dropped
    filters: [{ name: "URDF / xacro", extensions: ["urdf", "xacro"] }],
  });
  if (typeof picked !== "string") return; // dialog cancelled
  await selectRobot(picked, true);
}

export function Toolbar({
  update,
  onPalette,
}: {
  update: UpdateOffer | null;
  onPalette: () => void;
}) {
  const [installing, setInstalling] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  // taken synchronously on click, before anything is awaited: a double click
  // must not queue a second dialog or start a second install
  const busy = useRef(false);
  const robot = useStore((s) => s.robot);
  const loading = useStore((s) => s.loading);
  const recentUrdfs = useStore((s) => s.recentUrdfs);
  const loadRecent = useStore((s) => s.loadRecent);
  const fixtures = useStore((s) => s.fixtures);
  const loadFixtures = useStore((s) => s.loadFixtures);
  const openTask = useStore((s) => s.openTask);
  // the select mirrors whatever the store last (attempted to) load
  const sel = useStore((s) => s.urdfPath) ?? "";

  // hydrate persisted recents once on mount (prunes missing files async)
  useEffect(() => {
    loadRecent();
  }, [loadRecent]);

  useEffect(() => {
    void loadFixtures().then(() => {
      if (!useStore.getState().urdfPath) {
        // resume the previous session (robot + pose + mode) when one restores
        // cleanly; otherwise this falls back to auto-loading the first sample.
        void useStore.getState().restoreSession(selectRobot);
      }
    });
  }, [loadFixtures]);

  const listed = fixtures.some(([, p]) => p === sel) || recentUrdfs.includes(sel);
  return (
    <header className="topbar" data-tauri-drag-region>
      <div className="tb-robot">
        <select
          className="robot-select"
          value={sel}
          aria-label="Robot"
          title={sel || "pick a robot"}
          disabled={loading || (fixtures.length === 0 && recentUrdfs.length === 0)}
          onChange={(e) => {
            // reselecting a recent re-adds (bumps) it; samples are not recorded.
            const isRecent = recentUrdfs.includes(e.target.value);
            void selectRobot(e.target.value, isRecent);
          }}
        >
          {/* a robot a task brought in is neither a sample nor a recent */}
          {sel && !listed && (
            <optgroup label="Loaded">
              <option value={sel} title={sel}>
                {robot?.name ?? baseName(sel)}
              </option>
            </optgroup>
          )}
          <optgroup label="Samples">
            {fixtures.map(([name, path]) => (
              <option key={path} value={path} title={path}>
                {name}
              </option>
            ))}
          </optgroup>
          {recentUrdfs.length > 0 && (
            <optgroup label="Recent">
              {recentUrdfs.map((path) => (
                <option key={path} value={path} title={path}>
                  {baseName(path)}
                </option>
              ))}
            </optgroup>
          )}
        </select>
        <Icon name="chevron" size={14} className="robot-chev" />
      </div>
      <button
        className="icon-btn"
        aria-label="Reload robot"
        title="Reload robot from disk"
        disabled={loading || !sel}
        onClick={() => sel && void selectRobot(sel, recentUrdfs.includes(sel))}
      >
        <Icon name="reload" size={15} />
      </button>
      <span className="tb-div" />
      <button
        className="btn ghost"
        data-tour="open"
        disabled={loading}
        title={`Open a URDF or xacro (${kbd("O")})`}
        onClick={() => void openUrdf()}
      >
        <Icon name="open" size={15} />
        Open URDF…
      </button>
      {/* a task brings its own robot, so this needs nothing loaded either */}
      <button
        className="btn ghost"
        disabled={loading}
        title="open a *.caliper-task.json — robot, scene and success predicate"
        onClick={() => void openTask()}
      >
        <Icon name="task" size={15} />
        Open task…
      </button>
      <span className="tb-sp" data-tauri-drag-region />
      <SessionChips />
      {update && (
        <button
          className="btn primary update-chip"
          disabled={installing}
          title={update.notes ?? `update to v${update.version} and relaunch`}
          onClick={async () => {
            if (busy.current) return;
            busy.current = true;
            // The relaunch ends this process: a running live session stops and
            // a take still being recorded is lost (finished takes are on disk).
            const liveOk = () =>
              ask(
                "Updating relaunches Caliper Studio. The live session stops, and a take that " +
                  "is still recording is lost (finished takes are already saved). Update now?",
                { title: `Update to v${update.version}`, kind: "warning" },
              );
            try {
              let asked = false;
              if (useStore.getState().live) {
                if (!(await liveOk())) return;
                asked = true;
              }
              setInstalling(true);
              await installPendingUpdate({
                onProgress: setProgress,
                beforeInstall: async () => {
                  // a session started DURING the download gets the same question
                  if (!asked && useStore.getState().live && !(await liveOk()))
                    throw new UpdateCancelled();
                  flushSession(); // robot, mode, pose and open task come back after the relaunch
                },
              });
            } catch (e) {
              setInstalling(false);
              setProgress(null);
              if (!(e instanceof UpdateCancelled))
                useStore.setState({ error: updateErrorText(e, update.version) });
            } finally {
              busy.current = false;
            }
          }}
        >
          <Icon name="download" size={14} />
          {installing
            ? progress === null
              ? "Updating…"
              : `Updating ${Math.round(progress * 100)}%`
            : `Update to v${update.version}`}
        </button>
      )}
      <button
        className="search-chip"
        data-tour="palette"
        title={`Command palette (${kbd("K")})`}
        onClick={onPalette}
      >
        <Icon name="search" size={14} />
        <span>Commands</span>
        <kbd>{kbd("K")}</kbd>
      </button>
      <ThemeSwitch />
    </header>
  );
}

/** Live-session state, visible from every mode: the session and its take. */
function SessionChips() {
  const live = useStore((s) => s.live);
  const rec = useStore((s) => s.liveRec);
  if (!live) return null;
  return (
    <>
      <span className="status-chip" title="a live physics session is running">
        <i className={live.paused ? "dot paused" : "dot ok"} />
        {live.paused ? "Paused" : "Live"} · {live.engine}
        <span className="mono">t {live.t.toFixed(1)} s</span>
      </span>
      {rec?.recording && (
        <span className="status-chip rec" title={`recording "${rec.task}" at ${rec.fps} fps`}>
          <i className="dot rec" />
          Recording
          <span className="mono">{rec.frames} fr</span>
        </span>
      )}
    </>
  );
}

/** ☀ / ☾ — an explicit choice, remembered. ⌘K → "Theme: follow system"
 *  hands it back to the OS. */
export function ThemeSwitch() {
  const theme = useTheme();
  const pref = useThemePref();
  const hint = pref === "system" ? " (following the system)" : "";
  return (
    <div className="theme-switch" role="group" aria-label="Theme">
      <button
        aria-pressed={theme === "light"}
        title={`Light theme${theme === "light" ? hint : ""}`}
        onClick={() => setThemePref("light")}
      >
        <Icon name="sun" size={15} />
      </button>
      <button
        aria-pressed={theme === "dark"}
        title={`Dark theme${theme === "dark" ? hint : ""}`}
        onClick={() => setThemePref("dark")}
      >
        <Icon name="moon" size={14} />
      </button>
    </div>
  );
}
