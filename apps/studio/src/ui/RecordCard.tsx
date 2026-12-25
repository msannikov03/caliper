// ============================================================
// RecordCard.tsx — recording demonstrations with the connected arm (right
// column): pick the cameras and see them, choose the dataset, then take after
// take: record, look at what is wrong with it, keep or redo. Pure renderer:
// what is possible, and why not, is decided in rec/rec.ts.
// ============================================================

import { useEffect, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { useStore } from "../store";
import { baseName } from "../commands";
import { armMode, hwRunView } from "../hw/hwSlice";
import { isFollowing } from "../hw/leader";
import { behindDialog } from "../keys";
import {
  faultLines,
  formatKey,
  formatLabel,
  lostPictures,
  repeatedPictures,
  nameProblem,
  newestNotes,
  openBlocker,
  recKey,
  recordingTake,
  replayBlocker,
  replayPace,
  startBlocker,
  takeLabel,
  takeTone,
  waitingTake,
  type RecDataset,
  type RecFeed,
  type RecTake,
} from "../rec/rec";
import { openHere, recPress } from "../rec/recSlice";
import { Icon } from "./icons";
import "./rec.css";

/** Between two pictures of the preview. */
const LOOK_MS = 80;

/** What a camera sees now. */
function Preview({ id, name, error }: { id: string; name: string; error: string | null }) {
  const img = useRef<HTMLImageElement>(null);
  useEffect(() => {
    let on = true;
    const urls: string[] = [];
    let timer: ReturnType<typeof setTimeout> | undefined;
    const look = async () => {
      try {
        const jpeg = await invoke<ArrayBuffer>("rec_picture", { id });
        if (on && img.current && jpeg.byteLength > 0) {
          const next = URL.createObjectURL(new Blob([jpeg], { type: "image/jpeg" }));
          urls.push(next);
          // those before it go once it is there (or cannot be shown)
          img.current.onload = img.current.onerror = () => {
            while (urls[0] !== next) URL.revokeObjectURL(urls.shift()!);
          };
          img.current.src = next;
        }
      } catch {
        // the feed has just ended: its error comes with the status
      }
      if (on) timer = setTimeout(() => void look(), LOOK_MS);
    };
    void look();
    return () => {
      on = false;
      clearTimeout(timer);
      urls.forEach((url) => URL.revokeObjectURL(url));
    };
  }, [id]);
  return (
    <div className={`rec-view${error ? " off" : ""}`} title={error ?? name}>
      <img ref={img} alt={`what ${name} sees`} />
    </div>
  );
}

function Cameras() {
  const cameras = useStore((s) => s.recCameras);
  const picks = useStore((s) => s.recPicks);
  const feeds = useStore((s) => s.recStatus.cameras);
  const busy = useStore((s) => s.recBusy);
  const pick = useStore((s) => s.recPickCamera);
  const setFormat = useStore((s) => s.recSetFormat);
  const setName = useStore((s) => s.recSetName);
  const look = useStore((s) => s.recLook);
  return (
    <>
      <div className="rec-line">
        <span className="rec-label">Cameras</span>
        <button
          className="icon-btn small"
          title="look for cameras again"
          aria-label="Refresh cameras"
          disabled={busy}
          onClick={() => void look()}
        >
          <Icon name="reload" size={13} />
        </button>
      </div>
      {cameras?.length === 0 && <p className="hint">No camera found. A dataset can do without.</p>}
      {cameras?.map((c) => {
        const mine = picks.find((p) => p.id === c.id);
        const feed = feeds.find((f) => f.id === c.id);
        const others = picks.filter((p) => p.id !== c.id).map((p) => p.name);
        const bad = mine ? nameProblem(mine.name, others) : null;
        return (
          <div className="rec-cam" key={c.id}>
            <label>
              <input
                type="checkbox"
                checked={!!mine}
                disabled={busy}
                onChange={(e) => void pick(c, e.target.checked)}
              />
              <span className="rec-cam-name" title={c.id}>
                {c.name}
              </span>
            </label>
            {mine && (
              <div className="rec-set">
                {feed && <Preview id={c.id} name={mine.name} error={feed.error} />}
                <div className="rec-fields">
                  <input
                    aria-label={`name of ${c.name} in the dataset`}
                    title="its name in the dataset: observation.images.<name>"
                    value={mine.name}
                    aria-invalid={!!bad}
                    onChange={(e) => setName(c.id, e.target.value.trim())}
                  />
                  <select
                    aria-label={`size of ${c.name}`}
                    value={formatKey(mine.format)}
                    disabled={busy}
                    onChange={(e) => {
                      const f = c.formats.find((x) => formatKey(x) === e.target.value);
                      if (f) void setFormat(c.id, f);
                    }}
                  >
                    {c.formats.map((f) => (
                      <option key={formatKey(f)} value={formatKey(f)}>
                        {formatLabel(f)}
                      </option>
                    ))}
                  </select>
                </div>
              </div>
            )}
            {(feed?.error || bad) && <p className="hint warn">{feed?.error ?? bad}</p>}
          </div>
        );
      })}
    </>
  );
}

function SetUp() {
  const hw = useStore((s) => s.hw);
  const root = useStore((s) => s.recRoot);
  const picks = useStore((s) => s.recPicks);
  const feeds = useStore((s) => s.recStatus.cameras);
  const busy = useStore((s) => s.recBusy);
  const choose = useStore((s) => s.recChoose);
  const open = useStore((s) => s.recOpen);
  // (one left by the session before is closed first)
  const left = useStore((s) => s.recStatus.dataset !== null);
  const why = openBlocker({ arm: hw?.link === "arm", root, picks, feeds });
  // for each arm anew: which cameras there are, and the ticked ones on (one that has
  // gone lets go of them), once what goes on for the arm before is done
  const session = hw?.sessionId;
  const looked = useRef<number | undefined>(undefined);
  useEffect(() => {
    if (busy || left || looked.current === session) return;
    looked.current = session;
    void useStore.getState().recLook(true);
  }, [busy, left, session]);
  return (
    <>
      <Cameras />
      <span className="rec-label">Dataset</span>
      {root && (
        <p className="hint mono rec-root" title={root}>
          {baseName(root)}
        </p>
      )}
      <div className="btn-row">
        <button className="btn small" disabled={busy} onClick={() => void choose(false)}>
          New…
        </button>
        <button
          className="btn small"
          title="add episodes to a dataset recorded before"
          disabled={busy}
          onClick={() => void choose(true)}
        >
          Go on with…
        </button>
        <button
          className="btn small primary"
          disabled={!!why || busy}
          title={why ?? "open the dataset; nothing is written before the first episode"}
          onClick={() => void open()}
        >
          Open
        </button>
      </div>
      {why && <p className="hint">{why}</p>}
    </>
  );
}

function Sources({ d, feeds }: { d: RecDataset; feeds: RecFeed[] }) {
  return (
    <>
      <div className="rec-sources">
        {d.sources.map((s) => (
          <span key={s.name} className={`hw-pill tone-${s.ok ? "ok" : "danger"}`}>
            <i />
            {s.name}
            <small className="mono">{s.ok ? `${Math.round(s.rate)}/s` : "silent"}</small>
          </span>
        ))}
      </div>
      {feeds.some((f) => f.name) && (
        <div className="rec-views">
          {feeds
            .filter((f) => f.name)
            .map((f) => (
              <Preview key={f.id} id={f.id} name={f.name!} error={f.error} />
            ))}
        </div>
      )}
      {feeds.map(
        (f) =>
          f.name &&
          f.error && (
            <p key={f.id} className="hint warn">
              {f.name}: {f.error}
            </p>
          ),
      )}
    </>
  );
}

/** A take that waits for a word. */
function Verdict({ take, cameras }: { take: RecTake; cameras: string[] }) {
  const busy = useStore((s) => s.recBusy);
  const keep = useStore((s) => s.recKeep);
  const discard = useStore((s) => s.recDiscard);
  const faults = faultLines(take);
  const lost = lostPictures(take, cameras);
  const again = repeatedPictures(take, cameras);
  const bad = take.faults.length > 0;
  return (
    <div className="rec-verdict" data-tone={takeTone(take)}>
      <div className="rec-line">
        <span className={`hw-pill tone-${takeTone(take)}`}>
          <i />
          Take {take.id}: {takeLabel(take)}
        </span>
        <span className="mono hint">{take.seconds.toFixed(1)} s</span>
      </div>
      {faults.map((f) => (
        <p key={f} className="hint warn">
          {f}
        </p>
      ))}
      {lost && <p className="hint">{lost}</p>}
      {again && <p className="hint">{again}</p>}
      <div className="btn-row">
        <button
          className={`btn small${bad ? "" : " primary"}`}
          disabled={busy || take.rows === 0}
          title={bad ? "make it an episode all the same" : "make it an episode (K)"}
          onClick={() => void keep(take, bad)}
        >
          {bad ? "Keep anyway" : "Keep"}
        </button>
        <button
          className={`btn small${bad ? " primary" : ""}`}
          disabled={busy}
          title="throw it away for good (X)"
          onClick={() => void discard(take)}
        >
          Throw away
        </button>
      </div>
    </div>
  );
}

function Takes({ d }: { d: RecDataset }) {
  const feeds = useStore((s) => s.recStatus.cameras);
  const task = useStore((s) => s.recTask);
  const setTask = useStore((s) => s.recSetTask);
  const runs = useStore((s) => s.recRuns);
  const setRuns = useStore((s) => s.recSetRuns);
  const busy = useStore((s) => s.recBusy);
  const closing = useStore((s) => s.recClosing);
  const start = useStore((s) => s.recStart);
  const stop = useStore((s) => s.recStop);
  const close = useStore((s) => s.recClose);
  const show = useStore((s) => s.recShow);
  const now = recordingTake(d);
  const why = startBlocker(d, task);
  const waiting = d.takes.filter((t) => t.state.is === "waiting" || t.state.is === "failed");
  const newest = waitingTake(d);
  const remarks = newestNotes(d);
  const saving = d.takes.filter((t) => t.state.is === "saving").length;
  const cameras = d.sources.slice(1).map((s) => s.name);
  return (
    <>
      <Sources d={d} feeds={feeds} />
      <input
        value={task}
        disabled={!!now}
        aria-label="Task"
        placeholder="the task, e.g. pick up the red cube"
        title="what this demonstration shows: each episode carries its own"
        onChange={(e) => setTask(e.target.value)}
      />
      {now ? (
        <>
          <button className="btn danger rec-main" disabled={busy} onClick={() => void stop()}>
            <Icon name="stop" size={12} />
            End the take
            <span className="mono">{now.seconds.toFixed(1)} s</span>
          </button>
          {now.faults.map((f) => (
            <p key={f.source} className="hint warn">
              {f.source}: {f.what}
            </p>
          ))}
        </>
      ) : (
        <button
          className="btn danger rec-main"
          disabled={!!why || busy}
          title={why ?? "begin a take (R)"}
          onClick={() => void start()}
        >
          <Icon name="record" size={13} />
          Record a take
        </button>
      )}
      {!now && why && <p className="hint">{why}</p>}
      {/* (its own buttons for each take: one held down or focused for this take never acts on the next) */}
      {!now && newest && <Verdict key={`${d.id} ${newest.id}`} take={newest} cameras={cameras} />}
      {!now && waiting.length > 1 && (
        <p className="hint">{waiting.length - 1} more waiting to be kept or thrown away</p>
      )}
      <label className="rec-check" title="Run, of a plan or of a policy: a take begins and ends with it">
        <input type="checkbox" checked={runs} onChange={(e) => setRuns(e.target.checked)} />
        Every run is a take
      </label>
      <div className="rec-line">
        <span className="hint" title={d.root}>
          {d.episodes} episode{d.episodes === 1 ? "" : "s"} in {baseName(d.root)}
          {saving > 0 && `, ${saving} being saved`}
        </span>
      </div>
      <Replay key={d.id} d={d} />
      <div className="btn-row">
        <button
          className="btn small"
          disabled={!!now || busy}
          title="takes not decided on stay in the folder beside the dataset"
          onClick={() => void close()}
        >
          {closing ? (saving > 0 ? "Saving, then closing" : "Closing") : "Close"}
        </button>
        <button
          className="btn small ghost"
          disabled={!!now || busy || d.episodes === 0}
          title="close it and look at it in Data (this ends the arm's session)"
          onClick={() => void show()}
        >
          Open in Data
        </button>
      </div>
      {remarks.notes.map((n) => (
        <p key={`${n.code} ${n.severity}`} className={`hint rec-note${n.severity === "error" ? " warn" : ""}`} title={n.message}>
          <span>{n.message}</span>
          {n.more > 0 && <small>and {n.more} more like it</small>}
        </p>
      ))}
      {remarks.rest > 0 && <p className="hint">{remarks.rest} more kinds of remarks: see Data</p>}
    </>
  );
}

/** Run an episode again: it becomes a plan for the arm, and Run does the rest. */
function Replay({ d }: { d: RecDataset }) {
  const hw = useStore((s) => s.hw);
  const followOn = useStore((s) => s.hwFollowOn);
  const plan = useStore((s) => s.hwRunPlan);
  const traj = useStore((s) => s.traj);
  const hwJogSpeed = useStore((s) => s.hwJogSpeed);
  const planning = useStore((s) => s.hwArmPlanning);
  const load = useStore((s) => s.loadEpisode);
  // (none picked: the newest, whichever that is by then)
  const [picked, setPicked] = useState<number | null>(null);
  const last = d.episodes - 1;
  if (last < 0) return null;
  const episode = Math.min(picked ?? last, last);
  const why = replayBlocker({
    d,
    arm: !!hw?.seen && !!hw.jog,
    following: followOn || isFollowing(hw),
    running: !!hw?.jog?.run?.running,
  });
  // (one of a dataset closed since is not this one's)
  const shown = plan?.traj.episode?.dataset === d.id ? plan.traj.episode : undefined;
  const v = hwRunView({ hw, hwRunPlan: plan, traj, hwJogSpeed, hwArmPlanning: planning });
  let said: string | null = null;
  if (why) said = `Replay is off: ${why}`;
  else if (shown && v.state === "refused") said = `episode ${shown.index}: ${v.why}`;
  else if (shown && v.state === "ready") {
    // (which joint is off, and what else is in the way, the Run bar says)
    const next = v.off === null ? "hold Run to replay it" : "plan the way to its start, then hold Run";
    said = `episode ${shown.index} is on the arm: ${replayPace(v.secs, v.rate)} · ${next}`;
  }
  return (
    <>
      <div className="rec-line rec-replay">
        <button
          className="btn small"
          disabled={!!why || !!planning}
          title={why ?? "make this episode a plan for the arm, to Run: nothing moves yet"}
          onClick={() => void load(d.id, episode)}
        >
          <Icon name="play" size={12} />
          Replay
        </button>
        <label className="hint">
          episode
          <input
            type="number"
            aria-label="episode to replay"
            min={0}
            max={last}
            value={episode}
            onChange={(e) => {
              const n = Math.round(Number(e.target.value));
              setPicked(e.target.value === "" || n >= last ? null : Math.max(0, n));
            }}
          />
        </label>
      </div>
      {said && <p className={`hint${!why && v.state === "refused" ? " warn" : ""}`}>{said}</p>}
    </>
  );
}

export function RecordCard() {
  const mode = useStore((s) => s.mode);
  const hw = useStore((s) => s.hw);
  const d = useStore(openHere);
  const error = useStore((s) => s.recError);
  const [open, setOpen] = useState(false);
  const shown = armMode(mode) && hw?.link === "arm";
  useEffect(() => {
    if (!shown || !d) return;
    const onKey = (e: KeyboardEvent) => {
      const key = recKey(e);
      if (!key || behindDialog()) return;
      e.preventDefault();
      recPress(useStore.getState, key);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [shown, !d]);
  if (!shown) return error ? <Said error={error} /> : null;
  const now = d && recordingTake(d);
  const unfolded = open || !!d;
  return (
    <div className="card rec-card" data-recording={!!now || undefined}>
      <div className="card-head">
        <span className="card-title">Record</span>
        <span className="sp" />
        {now && (
          <span className="rec-dot mono">
            <i />
            take {now.id}
          </span>
        )}
        {!d && (
          <button
            className="icon-btn h-toggle"
            aria-expanded={open}
            aria-label={open ? "hide recording" : "record demonstrations"}
            title={open ? "hide recording" : "record demonstrations"}
            onClick={() => setOpen(!open)}
          >
            <Icon name="chevron" size={13} />
          </button>
        )}
      </div>
      {unfolded && (d ? <Takes d={d} /> : <SetUp />)}
      {error && <p className="hint warn">{error}</p>}
    </div>
  );
}

/** Said though the card has gone with its arm. */
function Said({ error }: { error: string }) {
  return (
    <div className="card rec-card">
      <div className="card-head">
        <span className="card-title">Record</span>
        <span className="sp" />
        <button
          className="icon-btn small"
          title="dismiss"
          aria-label="dismiss"
          onClick={() => useStore.setState({ recError: null })}
        >
          <Icon name="close" size={12} />
        </button>
      </div>
      <p className="hint warn">{error}</p>
    </div>
  );
}
