// ============================================================
// TrialsCard.tsx — how often does it work? (right column, Motion with an arm):
// each run of a plan is a try, a person says whether it worked, and the card
// says what so many tries can tell. Pure renderer: see trials/trials.ts.
// ============================================================

import { useEffect, useState } from "react";
import { useStore } from "../store";
import { hwRunView } from "../hw/hwSlice";
import { behindDialog, plainKey } from "../keys";
import {
  compareLine,
  count,
  mixed,
  range,
  rateLines,
  unjudged,
  VERDICT_KEYS,
  type Series,
  type Try,
  type Verdict,
} from "../trials/trials";
import { trialsPress } from "../trials/trialsSlice";
import { Icon } from "./icons";
import "./trials.css";

const SAID: Record<string, string> = { worked: "worked", failed: "did not", void: "left out" };

const tryTitle = (t: Try, i: number) =>
  `try ${i + 1}: ${t.verdict === null ? "not said yet" : SAID[t.verdict]}, ${t.end ?? "under way"}` +
  `${t.seconds === null ? "" : `, ${t.seconds.toFixed(1)} s`}`;

function Rate({ s }: { s: Series }) {
  const c = count(s);
  const { rate, trust } = rateLines(c);
  const [lo, hi] = range(c.worked, c.judged);
  const odd = mixed(s);
  const rest = [
    c.open > 0 ? `${c.open} not judged` : null,
    c.left > 0 ? `${c.left} left out` : null,
  ].filter((t) => t !== null);
  return (
    <>
      {trust && (
        <>
          <p className="trials-rate">{rate}</p>
          <div className="trials-range" aria-hidden="true">
            <span style={{ left: `${lo * 100}%`, width: `${(hi - lo) * 100}%` }} />
            <i style={{ left: `${(c.worked / c.judged) * 100}%` }} />
          </div>
          <p className="hint">{trust}</p>
        </>
      )}
      {rest.length > 0 && <p className="hint">{rest.join(", ")}</p>}
      {odd && <p className="hint warn">{odd}</p>}
    </>
  );
}

/** The tries, and what is said of the one picked (the newest, until another is). */
function Tries({ s, picked, pick }: { s: Series; picked: number | null; pick: (i: number | null) => void }) {
  const judge = useStore((st) => st.trialsJudge);
  const n = s.tries.length;
  if (n === 0) return <p className="hint">no try yet: hold Run, and each run of a plan, or of a policy, is one</p>;
  const i = Math.min(picked ?? n - 1, n - 1);
  const t = s.tries[i];
  const say = (verdict: Verdict, text: string, title: string) => (
    <button
      className="btn small"
      aria-pressed={t.verdict === verdict}
      title={title}
      onClick={() => judge(i, verdict)}
    >
      {text}
    </button>
  );
  return (
    <>
      <div className="trials-tries" role="group" aria-label="tries">
        {s.tries.map((t, k) => (
          <button
            key={`${t.at} ${k}`}
            className={`trials-try ${t.verdict ?? "open"}${k === i ? " on" : ""}`}
            aria-label={tryTitle(t, k)}
            aria-pressed={k === i}
            title={tryTitle(t, k)}
            onClick={() => pick(k === n - 1 ? null : k)}
          />
        ))}
      </div>
      <p className="hint">{tryTitle(t, i)}</p>
      <div className="btn-row">
        {say("worked", "Worked", "it did what it should (Y)")}
        {say("failed", "Did not", "it did not (N)")}
        {say("void", "Leave out", "not a fair try, e.g. the thing was not in its place: it stays in the list, and is not counted")}
      </div>
    </>
  );
}

function Compare({ s, all }: { s: Series; all: Series[] }) {
  const [id, setId] = useState("");
  const others = all.filter((o) => o.id !== s.id && count(o).judged > 0);
  if (others.length === 0 || count(s).judged === 0) return null;
  const other = others.find((o) => o.id === id);
  return (
    <>
      <select value={other?.id ?? ""} aria-label="compare with" onChange={(e) => setId(e.target.value)}>
        <option value="">Compare with…</option>
        {others.map((o) => (
          <option key={o.id} value={o.id}>
            {seriesLabel(o)}
          </option>
        ))}
      </select>
      {other && <p className="hint">{compareLine(s, other)}</p>}
    </>
  );
}

const seriesLabel = (s: Series) => `${s.name} (${count(s).worked} of ${count(s).judged})`;

/** The run is over, or was left on its way: the same plan again, without planning it
 *  anew. */
function Again() {
  const over = useStore((s) => {
    const v = hwRunView(s);
    return !s.hwRunPlan?.traj.then && (v.state === "done" || v.state === "dropped" || (v.state === "ready" && v.pct > 0));
  });
  // (the last one was a policy's: its Run is held again, there is nothing to load)
  const policy = useStore((s) => s.trials?.find((t) => t.id === s.trialsShown)?.tries.slice(-1)[0]?.with.how !== undefined);
  const again = useStore((s) => s.loadPlanAgain);
  if (!over || policy) return null;
  return (
    <button className="btn small" title="load the same plan again; nothing moves until Run is held" onClick={() => void again()}>
      <Icon name="reload" size={12} />
      Same plan again
    </button>
  );
}

function Begin({ all, shown }: { all: Series[]; shown: Series | null }) {
  const begin = useStore((s) => s.trialsBegin);
  const resume = useStore((s) => s.trialsResume);
  const show = useStore((s) => s.trialsShow);
  const [name, setName] = useState("");
  return (
    <>
      <form
        className="trials-new"
        onSubmit={(e) => {
          e.preventDefault();
          begin(name);
        }}
      >
        <input
          value={name}
          aria-label="What is tried"
          placeholder="what is tried, e.g. cube to bowl, slow"
          onChange={(e) => setName(e.target.value)}
        />
        <button className="btn small" disabled={!name.trim()}>
          Count
        </button>
      </form>
      {shown && (
        <div className="trials-new">
          <select value={shown.id} aria-label="earlier trials" onChange={(e) => show(e.target.value)}>
            {[...all].reverse().map((s) => (
              <option key={s.id} value={s.id}>
                {seriesLabel(s)}
              </option>
            ))}
          </select>
          <button className="btn small" title="count more tries into it" onClick={resume}>
            Go on
          </button>
        </div>
      )}
    </>
  );
}

export function TrialsCard() {
  const here = useStore((s) => s.mode === "motion" && s.hw?.link === "arm");
  const all = useStore((s) => s.trials);
  const shown = useStore((s) => s.trials?.find((t) => t.id === s.trialsShown) ?? null);
  const on = useStore((s) => s.trialsOn);
  const error = useStore((s) => s.trialsError);
  const read = useStore((s) => s.trialsRead);
  const unsaved = useStore((s) => s.trialsUnsaved);
  const stop = useStore((s) => s.trialsStop);
  const save = useStore((s) => s.trialsSave);
  const toCsv = useStore((s) => s.trialsExport);
  const [open, setOpen] = useState(false);
  const [picked, setPicked] = useState<number | null>(null);
  const n = shown?.tries.length ?? 0;
  useEffect(() => setPicked(null), [n, shown?.id]);
  useEffect(() => {
    // (an earlier one is on screen: its buttons are what is meant)
    if (!here || !on || picked !== null) return;
    const onKey = (e: KeyboardEvent) => {
      const verdict = VERDICT_KEYS[plainKey(e) ?? ""];
      if (!verdict || behindDialog()) return;
      if (trialsPress(useStore.getState, verdict)) e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [here, on, picked]);
  if (!here) return null;
  const unfolded = open || on;
  const asks = on && shown !== null && unjudged(shown) !== null;
  return (
    <div className="card trials-card" data-asks={asks || undefined}>
      <div className="card-head">
        <span className="card-title">Trials</span>
        <span className="sp" />
        {on && <span className="hint">counting</span>}
        {!on && (
          <button
            className="icon-btn h-toggle"
            aria-expanded={open}
            aria-label={open ? "hide trials" : "how often does it work?"}
            title={open ? "hide trials" : "how often does it work?"}
            onClick={() => {
              if (!open) void read();
              setOpen(!open);
            }}
          >
            <Icon name="chevron" size={13} />
          </button>
        )}
      </div>
      {unfolded && all && (
        <>
          {!on && <Begin all={all} shown={shown} />}
          {on && shown && <p className="trials-name">{shown.name}</p>}
          {shown && (
            <>
              <Tries s={shown} picked={picked} pick={setPicked} />
              <Rate s={shown} />
              <Compare key={shown.id} s={shown} all={all} />
              <div className="btn-row">
                {on && (
                  <button className="btn small" onClick={stop}>
                    Stop counting
                  </button>
                )}
                {on && <Again />}
                <button className="btn small ghost" disabled={shown.tries.length === 0} onClick={() => void toCsv()}>
                  Save CSV
                </button>
              </div>
            </>
          )}
        </>
      )}
      {error && <p className="hint warn">{error}</p>}
      {unsaved && (
        <div className="trials-new">
          <p className="hint warn">not saved: {unsaved}</p>
          <button className="btn small" onClick={() => void save()}>
            Save again
          </button>
        </div>
      )}
    </div>
  );
}
