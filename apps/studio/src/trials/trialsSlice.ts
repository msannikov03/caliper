// The store's part of Trials: which series is on screen, whether tries are
// being counted into it, and the file they are kept in.

import { invoke } from "@tauri-apps/api/core";
import { save as saveDialog } from "@tauri-apps/plugin-dialog";
import type { StudioState } from "../store";
import {
  csv,
  fingerprint,
  fromFile,
  step,
  toFile,
  unjudged,
  type OnArm,
  type Series,
  type Try,
  type Verdict,
} from "./trials";

type Set = (p: Partial<StudioState>) => void;
type Get = () => StudioState;

export interface TrialsSlice {
  /** Every series kept, the newest last; null until read. */
  trials: Series[] | null;
  /** The one on screen. */
  trialsShown: string | null;
  /** Tries are counted into it. */
  trialsOn: boolean;
  trialsError: string | null;
  trialsRead: () => Promise<void>;
  trialsShow: (id: string) => void;
  /** Count into a new series, or go on with the one on screen. */
  trialsBegin: (name: string) => void;
  trialsResume: () => void;
  trialsStop: () => void;
  /** Say of try `i` (0-based) whether it worked. One still under way ends. */
  trialsJudge: (i: number, verdict: Verdict) => void;
  /** The same plan once more: loaded, not moved. */
  trialsAgain: () => Promise<void>;
  trialsExport: () => Promise<void>;
  /** The arm's state, or its plan, has changed. */
  trialsWatch: () => void;
}

export function trialsSlice(set: Set, get: Get): TrialsSlice {
  let on: OnArm | null = null;
  let spent = -1;
  /** What is in the file is not known yet, or not ours: it is not written over. */
  let locked = true;
  let writing: Promise<unknown> = Promise.resolve();

  function keep(trials: Series[]): void {
    set({ trials });
    if (locked) return;
    // one after another: the last one written is the last one said
    writing = writing
      .then(() => invoke("trials_save", { doc: toFile(trials) }))
      .catch((e) => set({ trialsError: `the trials could not be saved: ${e}` }));
  }
  const shown = () => get().trials?.find((s) => s.id === get().trialsShown) ?? null;
  function change(f: (tries: Try[]) => Try[]): void {
    const id = get().trialsShown;
    keep((get().trials ?? []).map((s) => (s.id === id ? { ...s, tries: f(s.tries) } : s)));
  }
  /** The try on the arm has ended. */
  function end(why: string, verdict?: Verdict): void {
    if (!on) return;
    const seconds = Math.round((Date.now() - on.began) / 100) / 10;
    spent = on.run;
    on = null;
    change((tries) => tries.map((t, i) => (i < tries.length - 1 ? t : { ...t, seconds, end: why, verdict: verdict ?? t.verdict })));
  }

  return {
    trials: null,
    trialsShown: null,
    trialsOn: false,
    trialsError: null,

    async trialsRead() {
      if (get().trials) return;
      try {
        const doc = await invoke<unknown>("trials_load");
        const kept = doc === null ? [] : fromFile(doc);
        if (get().trials) return; // (asked twice)
        locked = kept === null;
        set({
          trials: kept ?? [],
          trialsShown: kept?.[kept.length - 1]?.id ?? null,
          trialsError: kept ? null : "the trials kept are of a newer Caliper: what is counted now is not saved",
        });
      } catch (e) {
        // set aside, with its name in `e`: a new one may be begun
        locked = false;
        set({ trials: [], trialsError: String(e) });
      }
    },

    trialsShow(id) {
      if (!get().trialsOn) set({ trialsShown: id });
    },

    trialsBegin(name) {
      if (!name.trim() || get().trialsOn || !get().trials) return;
      const series: Series = { id: crypto.randomUUID(), name: name.trim(), tries: [] };
      set({ trialsShown: series.id, trialsOn: true, trialsError: null });
      keep([...get().trials!, series]);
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
        const run = get().hw?.jog?.run;
        const at = run && run.duration > 0 ? Math.round((run.t / run.duration) * 100) : 0;
        end(`ended by hand at ${at} %`, verdict);
        return;
      }
      change((all) => all.map((t, k) => (k === i ? { ...t, verdict } : t)));
    },

    async trialsAgain() {
      const plan = get().hwRunPlan;
      if (plan) await get().hwRunLoad(plan.traj, plan.drive);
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
      const s = get();
      const what = step(on, spent, s.hw);
      if (what?.is === "ends") {
        end(what.end);
        return;
      }
      if (what?.is !== "begins") return;
      if (!s.trialsOn) {
        // a run already under way when counting begins is not a whole try
        spent = what.run;
        return;
      }
      const plan = s.hwRunPlan?.id === what.run ? s.hwRunPlan : null;
      on = { run: what.run, began: Date.now() };
      const made: Try = {
        at: new Date().toISOString(),
        seconds: null,
        end: null,
        verdict: null,
        with: {
          plan: plan?.traj.kind === "graph" ? s.graphName || "graph" : (plan?.traj.kind ?? "plan"),
          print: plan ? fingerprint(plan.traj) : "",
          speedDeg: s.hwJogSpeed,
        },
      };
      change((tries) => [...tries, made]);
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
