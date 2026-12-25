// ============================================================
// PolicyCard.tsx — a trained policy on the arm (right column, Motion with an
// arm): choose its checkpoint, see whether it fits, say which camera is which,
// load it, ask what it would do, hold Run. What to show and offer is decided in
// pilot/pilot.ts; what goes out, in pilot/pilotSlice.ts.
// ============================================================

import { invoke } from "@tauri-apps/api/core";
import { useEffect, useMemo, useState } from "react";
import { useStore } from "../store";
import {
  FLOOR,
  FPS,
  isPiloted,
  kindLabel,
  lookLine,
  namedFeeds,
  PILOT_SPEED,
  pilotLine,
  pythonName,
  reportLines,
  slowLine,
  wholeNumber,
  type PilotFinding,
  type PilotLook,
  type PilotUnits,
} from "../pilot/pilot";
import { pilotBlocked, pilotCameras, pilotTerms, setUpLine } from "../pilot/pilotSlice";
import { CameraView } from "./CameraView";
import { HoldButton } from "./HoldButton";
import { Icon } from "./icons";
import "./policy.css";

const NONE = "none";

function Findings({ findings }: { findings: PilotFinding[] }) {
  const [all, setAll] = useState(false);
  const infos = findings.filter((f) => f.severity === "info");
  const shown = all ? findings : findings.filter((f) => f.severity !== "info");
  return (
    <>
      {shown.map((f) => (
        <p key={f.code + f.message} className={`hint${f.severity === "info" ? "" : ` ${f.severity}`}`} title={f.code}>
          {f.message}
        </p>
      ))}
      {infos.length > 0 && (
        <button className="pilot-setup" aria-expanded={all} onClick={() => setAll(!all)}>
          <span>{all ? "less" : `${infos.length} more to know`}</span>
          <Icon name="chevron" size={12} />
        </button>
      )}
    </>
  );
}

/** Which of the arm's cameras stands for each of the policy's. */
function Cameras({ look, disabled }: { look: PilotLook; disabled: boolean }) {
  const picks = useStore((s) => s.recPicks);
  const status = useStore((s) => s.recStatus);
  const said = useStore((s) => s.pilotSaid);
  const setCamera = useStore((s) => s.pilotSetCamera);
  const feeds = useMemo(() => namedFeeds(picks, status.cameras), [picks, status.cameras]);
  const map = pilotCameras({ pilotLook: look, pilotSaid: said, recPicks: picks, recStatus: status });
  if (look.cameras.length === 0) return <p className="hint">It uses no camera: only the arm's joints.</p>;
  return (
    <>
      <span className="pilot-label">Its cameras</span>
      {look.cameras.map((c) => (
        <label key={c.key} className="pilot-row" title={`${c.key}, ${c.width}×${c.height}`}>
          <span className="pilot-name">{c.robot}</span>
          <select
            aria-label={`the camera that is its ${c.robot}`}
            disabled={disabled}
            value={c.key in map ? (map[c.key] ?? NONE) : ""}
            onChange={(e) => e.target.value && setCamera(c.key, e.target.value === NONE ? null : e.target.value)}
          >
            {!(c.key in map) && <option value="">which one?</option>}
            {feeds.map((f) => (
              <option key={f.id} value={f.id}>
                {f.name} · {f.width}×{f.height}
              </option>
            ))}
            <option value={NONE}>none: it goes without</option>
          </select>
        </label>
      ))}
      {feeds.length === 0 && <p className="hint">Tick the arm's cameras in Record: they are offered here.</p>}
      {look.dataset !== null && <Moved look={look} map={map} />}
    </>
  );
}

/** What one camera saw first in training, laid over what it sees now. */
function Then({ look, camera, id, share }: { look: PilotLook; camera: string; id: string; share: number }) {
  const python = useStore((s) => s.pilotPython);
  const [url, setUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const { dir } = look;
  useEffect(() => {
    if (!python) return;
    let made: string | null = null;
    let on = true;
    setUrl(null);
    setError(null);
    invoke<ArrayBuffer>("pilot_then", { dir, dataset: useStore.getState().recRoot, key: camera, python }).then(
      (jpeg) => {
        if (!on) return;
        made = URL.createObjectURL(new Blob([jpeg], { type: "image/jpeg" }));
        setUrl(made);
      },
      (e) => on && setError(String(e)),
    );
    return () => {
      on = false;
      if (made) URL.revokeObjectURL(made);
    };
  }, [dir, camera, python]);
  const name = look.cameras.find((c) => c.key === camera)?.robot ?? camera;
  return (
    <>
      <CameraView id={id} name={name} error={null}>
        {url && <img className="pilot-then" src={url} alt={`what ${name} saw in training`} style={{ opacity: share / 100 }} />}
      </CameraView>
      {error && <p className="hint warning">{name}: {error}</p>}
      {!error && !url && <p className="hint">{python ? `reading what ${name} saw…` : "Pick a Python with LeRobot: it reads the dataset's videos."}</p>}
    </>
  );
}

/** Whether a camera still is where it was in training: a small move no number tells of. */
function Moved({ look, map }: { look: PilotLook; map: Record<string, string | null> }) {
  const [open, setOpen] = useState(false);
  const [share, setShare] = useState(50);
  const pairs = look.cameras.flatMap((c) => (map[c.key] ? [{ key: c.key, id: map[c.key]! }] : []));
  if (pairs.length === 0) return null;
  return (
    <>
      <button className="pilot-setup" aria-expanded={open} onClick={() => setOpen(!open)}>
        <span>Did a camera move since training?</span>
        <Icon name="chevron" size={12} />
      </button>
      {open && (
        <>
          <p className="hint">
            The first picture of “{look.dataset}” over what each camera sees now. Move the camera until what stands still (the table's edge,
            the arm's base) is not double. A camera on the arm sees the same only with the arm where it was then.
          </p>
          <Slider
            label="Training"
            title="how much of training's picture is seen"
            unit=" %"
            at={{ min: 0, max: 100, step: 5 }}
            value={share}
            set={setShare}
          />
          {pairs.map((p) => (
            <Then key={p.key + p.id} look={look} camera={p.key} id={p.id} share={share} />
          ))}
        </>
      )}
    </>
  );
}

/** A whole number; what is not one stays in the field, and nothing goes out. */
function Whole(p: { label: string; title: string; value: number | null; lo: number; hi: number; set: (v: number | null) => void; disabled: boolean }) {
  const [text, setText] = useState(p.value === null ? "" : String(p.value));
  useEffect(() => {
    if (p.value !== null) setText(String(p.value));
  }, [p.value]);
  return (
    <label className="pilot-row" title={p.title}>
      <span className="pilot-name">{p.label}</span>
      <input
        inputMode="numeric"
        className="mono"
        aria-label={p.label}
        aria-invalid={p.value === null}
        disabled={p.disabled}
        value={text}
        onChange={(e) => {
          setText(e.target.value);
          p.set(wholeNumber(e.target.value, p.lo, p.hi));
        }}
      />
    </label>
  );
}

function Slider(p: { label: string; title: string; unit: string; at: { min: number; max: number; step: number }; value: number; set: (v: number) => void; disabled?: boolean }) {
  return (
    <label className="deck-speed" title={p.title}>
      <span className="deck-label">{p.label}</span>
      <input
        type="range"
        min={p.at.min}
        max={p.at.max}
        step={p.at.step}
        value={p.value}
        disabled={p.disabled}
        aria-label={p.title}
        onChange={(e) => p.set(Number(e.target.value))}
      />
      <span className="mono">
        {p.value}
        {p.unit}
      </span>
    </label>
  );
}

function HowToRun({ look, running }: { look: PilotLook; running: boolean }) {
  const units = useStore((s) => s.pilotUnits);
  const fps = useStore((s) => s.pilotFps);
  const steps = useStore((s) => s.pilotSteps);
  const task = useStore((s) => s.pilotTask);
  const floorMm = useStore((s) => s.pilotFloorMm);
  const set = useStore((s) => s.pilotSet);
  return (
    <>
      {look.takesTask && (
        <input
          aria-label="the task it is given"
          placeholder="the task, in the words it was trained with"
          value={task}
          disabled={running}
          onChange={(e) => set({ pilotTask: e.target.value })}
        />
      )}
      {!look.unitsSure && (
        <label className="pilot-row" title="how the arm it was trained on counted its joints">
          <span className="pilot-name">Joints in</span>
          <select
            aria-label="how it counts its joints"
            disabled={running}
            value={units ?? look.units ?? ""}
            onChange={(e) => set({ pilotUnits: e.target.value as PilotUnits })}
          >
            {!(units ?? look.units) && <option value="">which?</option>}
            <option value="degrees">degrees</option>
            <option value="hundred">−100 to 100</option>
          </select>
        </label>
      )}
      <Whole
        label="Actions a second"
        title={
          look.dataset !== null
            ? `its dataset "${look.dataset}" was recorded at ${look.fps}`
            : look.fps !== null
              ? `it was trained at ${look.fps}`
              : "as the dataset it was trained on was recorded: the checkpoint does not say"
        }
        value={fps}
        lo={FPS.min}
        hi={FPS.max}
        disabled={running}
        set={(v) => set({ pilotFps: v })}
      />
      <Whole
        label="Looks again after"
        title={`how many of an answer's ${look.chunk} actions are done before it looks again: fewer, and it reacts sooner`}
        value={steps}
        lo={1}
        hi={look.chunk}
        disabled={running}
        set={(v) => set({ pilotSteps: v })}
      />
      <Slider
        label="Surface"
        title="how far below the surface it may send the arm: pressing on it is part of many tasks"
        unit=" mm"
        at={FLOOR}
        value={floorMm}
        disabled={running}
        set={(v) => set({ pilotFloorMm: v })}
      />
    </>
  );
}

/** The process that runs it: which Python, and Load. */
function Loading({ look }: { look: PilotLook }) {
  const python = useStore((s) => s.pilotPython);
  const pythons = useStore((s) => s.pilotPythons);
  const loading = useStore((s) => s.pilotLoading);
  const load = useStore((s) => s.pilotLoad);
  const unload = useStore((s) => s.pilotUnload);
  const choose = useStore((s) => s.pilotChoosePython);
  const setPython = useStore((s) => s.pilotSetPython);
  const all = python && !pythons.includes(python) ? [python, ...pythons] : pythons;
  return (
    <>
      <div className="pilot-row" title={python ?? "it runs in the Python that has LeRobot"}>
        <span className="pilot-name">Python</span>
        <select
          aria-label="the Python that has LeRobot"
          disabled={loading}
          value={python ?? ""}
          onChange={(e) => (e.target.value === NONE ? void choose() : setPython(e.target.value))}
        >
          {!python && <option value="">which one has LeRobot?</option>}
          {all.map((p) => (
            <option key={p} value={p}>
              {pythonName(p)}
            </option>
          ))}
          <option value={NONE}>another…</option>
        </select>
      </div>
      {loading ? (
        <button className="btn wide" title="stop loading it" onClick={() => void unload()}>
          Loading {kindLabel(look.kind)}… cancel
        </button>
      ) : (
        <button
          className="btn wide"
          disabled={!python}
          title={python ? "load it: seconds to minutes. Nothing moves" : "choose the Python that has LeRobot"}
          onClick={() => void load()}
        >
          Load
        </button>
      )}
    </>
  );
}

/** How it is run, on one line that unfolds. Open by itself while something is to be said. */
function SetUp({ look, running }: { look: PilotLook; running: boolean }) {
  const ready = useStore((s) => s.pilotReady)!;
  const missing = useStore((s) => typeof pilotTerms(s) === "string");
  const line = useStore(setUpLine);
  const [open, setOpen] = useState(false);
  // (it stays open when the last thing is said: the field is still being typed in)
  useEffect(() => {
    if (missing) setOpen(true);
  }, [missing]);
  return (
    <>
      <button className="pilot-setup" aria-expanded={open} title="its cameras, and how it is run" onClick={() => setOpen(!open)}>
        <span>{line}</span>
        <Icon name="chevron" size={12} />
      </button>
      {open && (
        <>
          <Cameras look={look} disabled={running} />
          <HowToRun look={look} running={running} />
          <p className="hint">
            {lookLine(look)}. On {ready.device}, {(ready.warmMs / 1000).toFixed(2)} s an answer; fingerprint{" "}
            <span className="mono">{ready.print.slice(0, 12)}</span>
          </p>
        </>
      )}
    </>
  );
}

function Run() {
  const hw = useStore((s) => s.hw);
  const blocked = useStore(pilotBlocked);
  const asking = useStore((s) => s.pilotAsking);
  const preview = useStore((s) => s.pilotPreview);
  const ask = useStore((s) => s.pilotAsk);
  const speed = useStore((s) => s.pilotSpeed);
  const set = useStore((s) => s.pilotSet);
  const running = isPiloted(hw);
  const p = hw?.policy;
  const line = pilotLine(p);
  const slow = useStore((s) => s.pilotLook && s.pilotReady && slowLine(s.pilotLook, s.pilotReady.warmMs, s.pilotFps, s.pilotSteps));
  return (
    <>
      <button
        className="btn wide"
        disabled={running || asking || blocked !== null}
        title={blocked ?? "it looks once, and the see-through arm shows what it would do. Nothing moves"}
        onClick={() => void ask()}
      >
        {asking ? "It thinks…" : "What would it do?"}
      </button>
      {preview?.cut && (
        <p className="hint warning">
          The arm would stop {preview.cut.at.toFixed(1)} s into it: {preview.cut.why}
        </p>
      )}
      <HoldButton
        className="btn wide primary"
        label="run the policy"
        disabled={!running && (blocked !== null || asking)}
        title={blocked ?? undefined} // (one shown while it is held would cover the line below)
        press={(h) => useStore.getState().pilotPress(h)}
      >
        <Icon name="play" size={13} />
        {running ? "Let go to stop" : "Hold to run"}
      </HoldButton>
      <p className={`hw-follow-line tone-${blocked ? "idle" : line.tone}`} role="status">
        {blocked ?? line.text}
      </p>
      {slow && !running && <p className="hint warning">{slow}</p>}
      {!running && p?.report && reportLines(p.report).map((l) => <p key={l} className="hint">{l}</p>)}
      <Slider
        label="Speed"
        title="the most a joint turns; a policy that asks for more goes the same way, slower"
        unit="°/s"
        at={PILOT_SPEED}
        value={speed}
        set={(v) => set({ pilotSpeed: v })}
      />
    </>
  );
}

function Policy() {
  const look = useStore((s) => s.pilotLook);
  const findings = useStore((s) => s.pilotFindings);
  const ready = useStore((s) => s.pilotReady);
  const loading = useStore((s) => s.pilotLoading);
  const choose = useStore((s) => s.pilotChoose);
  const check = useStore((s) => s.pilotCheck);
  const unload = useStore((s) => s.pilotUnload);
  const running = useStore((s) => isPiloted(s.hw));
  const session = useStore((s) => s.hw?.sessionId);
  // the cameras as they are read now: another one, or another size, and it is judged anew
  const eyes = useStore((s) =>
    namedFeeds(s.recPicks, s.recStatus.cameras)
      .map((f) => `${f.id} ${f.name} ${f.width}x${f.height}`)
      .join("\n"),
  );
  useEffect(() => {
    const s = useStore.getState();
    void s.pilotBegin();
    // the cameras ticked in Record are what it sees with
    if (!s.recStatus.dataset && s.recStatus.cameras.length === 0) void s.recLook(true);
  }, []);
  // and so is where the arm stands, which is always changing: looked at now and then
  useEffect(() => {
    void check();
    if (running || loading || session === undefined) return;
    const again = setInterval(() => void check(), 2000);
    return () => clearInterval(again);
  }, [check, eyes, session, running, loading]);
  return (
    <>
      <div className="pilot-row">
        <span className={`pilot-dir${look ? " mono" : ""}`} title={look?.dir}>
          {look ? look.name : "a trained LeRobot policy"}
        </span>
        {ready ? (
          <button className="btn small ghost" disabled={running} onClick={() => void unload()}>
            Take off
          </button>
        ) : (
          <button className="btn small" disabled={loading} onClick={() => void choose()}>
            Choose…
          </button>
        )}
      </div>
      {look && (
        <>
          {!ready && (
            <p className="hint">
              <b>{kindLabel(look.kind)}</b> · {lookLine(look)}
            </p>
          )}
          {/* (under Run, once there is one: it must not jump away from the pointer) */}
          {ready && <Run />}
          <Findings findings={running ? findings.filter((f) => f.code !== "F012") : findings} />
          {ready ? (
            <SetUp look={look} running={running} />
          ) : (
            <>
              <Cameras look={look} disabled={false} />
              <Loading look={look} />
            </>
          )}
        </>
      )}
    </>
  );
}

export function PolicyCard() {
  const here = useStore((s) => s.mode === "motion" && s.hw?.link === "arm");
  const running = useStore((s) => isPiloted(s.hw));
  const ready = useStore((s) => s.pilotReady !== null);
  const error = useStore((s) => s.pilotError);
  const [open, setOpen] = useState(false);
  if (!here) return null;
  const unfolded = open || ready;
  const title = open ? "hide the policy" : "run a trained policy";
  return (
    <div className="card policy-card" data-running={running || undefined}>
      <div className="card-head">
        <span className="card-title">Policy</span>
        <span className="sp" />
        {!ready && (
          <button className="icon-btn h-toggle" aria-expanded={open} aria-label={title} title={title} onClick={() => setOpen(!open)}>
            <Icon name="chevron" size={13} />
          </button>
        )}
      </div>
      {unfolded && <Policy />}
      {unfolded && error && <p className="hint warning">{error}</p>}
    </div>
  );
}
