// The store's part of Trials: which series is on screen, whether tries are
// being counted into it, and the file they are kept in.

import { invoke } from "@tauri-apps/api/core";
import { save as saveDialog } from "@tauri-apps/plugin-dialog";
import type { StudioState } from "../store";
import { pilotTerms } from "../pilot/pilotSlice";
import {
  csv,
  fingerprint,
  fromFile,
  policyStep,
  step,
  toFile,
  unjudged,
  type OnArm,
  type Series,
  type Try,
  type Verdict,
} from "./trials";

/** What a policy's tries have to share to be of one kind, besides its files. */
function howRun(s: StudioState): string {
  const terms = pilotTerms(s);
  if (typeof terms === "string") return "";
  const { units, fps, steps, task, floorMm } = terms;
  const parts = [`${fps} actions/s`, `${steps} steps`, units === "degrees" ? "degrees" : "-100 to 100", `${floorMm} mm`];
  return [...parts, ...(s.pilotLook?.takesTask ? [task] : [])].join(", ");
}

type Set = (p: Partial<StudioState>) => void;
type Get = () => StudioState;

/** What `trials_load` found: nothing, a file, or one that was damaged and has been
 *  set aside. */
export type TrialsFile = { is: "none" } | { is: "kept"; doc: unknown } | { is: "aside"; why: string };

export interface TrialsSlice {
  /** Every series kept, the newest last; null until read, and if what is there cannot
   *  be read (it is then not written over). */
  trials: Series[] | null;
  /** The one on screen. */
  trialsShown: string | null;
  /** Tries are counted into it. */
  trialsOn: boolean;
  trialsError: string | null;
  /** Why what is on screen is not in the file, until it is. */
  trialsUnsaved: string | null;
  trialsRead: () => Promise<void>;
  /** Try once more to save what is unsaved. */
  trialsSave: () => Promise<void>;
  trialsShow: (id: string) => void;
  /** Count into a new series, or go on with the one on screen. */
  trialsBegin: (name: string) => void;
  trialsResume: () => void;
  trialsStop: () => void;
  /** Say of try `i` (0-based) whether it worked. One still under way ends. */
  trialsJudge: (i: number, verdict: Verdict) => void;
  trialsExport: () => Promise<void>;
  /** The arm's state, or the plan on it or on screen, has changed. */
  trialsWatch: () => void;
}

export function trialsSlice(set: Set, get: Get): TrialsSlice {
  let on: OnArm | null = null;
  let spent = -1;
  /** The policy's last hold that had its try, and which policy that was: it stays loaded
   *  when its arm goes, and is no other one when the arm is back. */
  let held: { of: unknown; run: number } = { of: null, run: 0 };
  /** How far into the plan the arm was last seen. */
  let far = 0;
  let reading: Promise<void> | null = null;
  /** Saves are numbered: an older one that arrives late is not written. */
  let saves = 0;

  function keep(trials: Series[]): void {
    set({ trials });
    void get().trialsSave();
  }
  const shown = () => get().trials?.find((s) => s.id === get().trialsShown) ?? null;
  function change(f: (tries: Try[]) => Try[]): void {
    const id = get().trialsShown;
    keep((get().trials ?? []).map((s) => (s.id === id ? { ...s, tries: f(s.tries) } : s)));
  }
  const changeLast = (f: (t: Try) => Try) =>
    change((tries) => tries.map((t, i) => (i < tries.length - 1 ? t : f(t))));
  /** The try on the arm has ended. */
  function end(why: string, verdict?: Verdict): void {
    if (!on) return;
    const seconds = Math.round((Date.now() - on.began) / 100) / 10;
    if (on.policy) held.run = on.run;
    else spent = on.run;
    on = null;
    changeLast((t) => ({ ...t, seconds, end: why, verdict: verdict ?? t.verdict }));
  }

  /** The same for a policy: see `policyStep`. */
  function policyWatch(): void {
    if (on && !on.policy) return;
    const look = () => policyStep(on, held.run, get().hw);
    const over = look();
    if (over?.is === "ends") end(over.end);
    // (another one loaded: its holds are counted from the start again. None: nothing begins)
    const of = get().pilotReady;
    if (!of) return;
    if (held.of !== of) held = { of, run: 0 };
    const what = look();
    if (what?.is === "begins") {
      const s = get();
      // (one already under way when counting begins is not a whole try)
      if (!s.trialsOn) {
        held.run = what.run;
        return;
      }
      on = { policy: true, run: what.run, began: Date.now() };
      const made: Try = {
        at: new Date().toISOString(),
        seconds: null,
        end: null,
        verdict: null,
        with: {
          plan: `policy ${s.pilotLook?.name ?? ""}`.trim(),
          print: s.pilotReady?.print ?? "",
          how: howRun(s),
          speeds: [s.pilotSpeed],
        },
      };
      change((tries) => [...tries, made]);
    }
    const speed = get().pilotSpeed;
    const last = on?.policy ? shown()?.tries.slice(-1)[0] : undefined;
    if (last && last.with.speeds.slice(-1)[0] !== speed) {
      changeLast((t) => ({ ...t, with: { ...t.with, speeds: [...t.with.speeds, speed] } }));
    }
    // (a short one has ended by the time it is seen)
    const then = look();
    if (then?.is === "ends") end(then.end);
  }

  return {
    trials: null,
    trialsShown: null,
    trialsOn: false,
    trialsError: null,
    trialsUnsaved: null,

    trialsRead() {
      if (get().trials) return Promise.resolve();
      reading ??= (async () => {
        try {
          const file = await invoke<TrialsFile>("trials_load");
          const kept = file.is === "kept" ? fromFile(file.doc) : [];
          if (!kept) {
            set({ trialsError: "this Caliper cannot read the trials kept here (a newer one's?): they stay as they are, and nothing is counted" });
            return;
          }
          set({
            trials: kept,
            trialsShown: kept[kept.length - 1]?.id ?? null,
            trialsError: file.is === "aside" ? file.why : null,
          });
        } catch (e) {
          // what is there is not known: nothing is counted, and it is not written over
          set({ trialsError: String(e) });
        } finally {
          reading = null;
        }
      })();
      return reading;
    },

    async trialsSave() {
      const trials = get().trials;
      if (!trials) return;
      const seq = ++saves;
      try {
        await invoke("trials_save", { seq, doc: toFile(trials) });
        if (seq === saves) set({ trialsUnsaved: null });
      } catch (e) {
        if (seq === saves) set({ trialsUnsaved: String(e) });
      }
    },

    trialsShow(id) {
      if (!get().trialsOn) set({ trialsShown: id });
    },

    trialsBegin(name) {
      const all = get().trials;
      if (!name.trim() || get().trialsOn || !all) return;
      const series: Series = { id: crypto.randomUUID(), name: name.trim(), tries: [] };
      set({ trialsShown: series.id, trialsOn: true, trialsError: null });
      keep([...all, series]);
    },

    trialsResume() {
      if (shown()) set({ trialsOn: true, trialsError: null });
    },

    trialsStop() {
      end("counting was stopped");
      set({ trialsOn: false });
    },

    trialsJudge(i, verdict) {
      const tries = shown()?.tries;
      if (!tries?.[i]) return;
      if (on && i === tries.length - 1) {
        if (on.policy) {
          end("judged while it still ran", verdict);
          return;
        }
        const run = get().hw?.jog?.run;
        const at = run && run.duration > 0 ? Math.round((run.t / run.duration) * 100) : 0;
        end(`ended by hand at ${at} %`, verdict);
        return;
      }
      change((all) => all.map((t, k) => (k === i ? { ...t, verdict } : t)));
    },

    async trialsExport() {
      const s = shown();
      if (!s) return;
      const name = s.name.replace(/[^\p{L}\p{N} _-]+/gu, "").trim() || "trials";
      const path = await saveDialog({ defaultPath: `${name}.csv`, filters: [{ name: "CSV", extensions: ["csv"] }] });
      if (typeof path !== "string") return;
      try {
        await invoke("trials_export", { path, text: csv(s) });
        set({ trialsError: null });
      } catch (e) {
        set({ trialsError: String(e) });
      }
    },

    trialsWatch() {
      policyWatch();
      if (on?.policy) return;
      const s = get();
      const plan = s.hwRunPlan;
      const offered = plan && plan.traj === s.traj && plan.status !== "refused" ? plan.id : null;
      const look = () => step(on, spent, get().hw, offered);
      // (another run may have taken its place already: that one is looked at next)
      const over = look();
      if (over?.is === "ends") end(over.end);
      const what = look();
      if (what?.is === "begins") {
        // a run already under way when counting begins is not a whole try, and the
        // way to a plan's start is none
        if (!s.trialsOn || (plan?.id === what.run && plan.traj.then)) {
          spent = what.run;
          return;
        }
        on = { policy: false, run: what.run, began: Date.now() };
        const ran = plan?.id === what.run ? plan : null;
        const kind = ran?.traj.kind;
        const episode = ran?.traj.episode;
        const made: Try = {
          at: new Date().toISOString(),
          seconds: null,
          end: null,
          verdict: null,
          with: {
            plan: episode ? `episode ${episode.index}` : kind === "graph" ? s.graphName || kind : (kind ?? "plan"),
            print: ran ? fingerprint(ran.traj, ran.drive) : "",
            speeds: [s.hw?.jog?.speedDeg ?? s.hwJogSpeed],
          },
        };
        change((tries) => [...tries, made]);
      }
      const speed = s.hw?.jog?.speedDeg;
      const run = s.hw?.jog?.run;
      const moving = !!run && (run.running || run.t > far);
      far = run?.t ?? 0;
      const last = on && on.run === run?.id ? shown()?.tries.slice(-1)[0] : undefined;
      if (last && speed !== undefined && moving && last.with.speeds.slice(-1)[0] !== speed) {
        changeLast((t) => ({ ...t, with: { ...t.with, speeds: [...t.with.speeds, speed] } }));
      }
      // (a short one has ended by the time it is seen)
      const then = look();
      if (then?.is === "ends") end(then.end);
    },
  };
}

/** Y and N: of the newest try, if nobody has said yet. */
export function trialsPress(get: Get, verdict: Verdict): boolean {
  const s = get();
  const series = s.trialsOn ? s.trials?.find((t) => t.id === s.trialsShown) : null;
  const i = series ? unjudged(series) : null;
  if (i === null) return false;
  s.trialsJudge(i, verdict);
  return true;
}
