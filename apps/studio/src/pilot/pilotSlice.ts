// ============================================================
// pilot/pilotSlice.ts — the store's part for a trained policy: the checkpoint,
// what was said of how to run it, the process that runs it, and Run.
//
// The process belongs to the app, not to the arm: it takes long to load, so it
// stays when the arm is disconnected, and `pilot_terms` gives it to the arm that
// is connected then. What was said is sent with the first press of every hold, and
// judged by the arm and the cameras as they are by then.
// ============================================================

import { invoke } from "@tauri-apps/api/core";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import type { StudioState } from "../store";
import { hwMoveBlocked } from "../hw/hwSlice";
import { onSlider } from "../hw/leader";
import {
  FLOOR,
  FPS,
  matchCameras,
  namedFeeds,
  PILOT_SPEED,
  runBlocker,
  termsOf,
  type CameraMap,
  type PilotFinding,
  type PilotLook,
  type PilotPreview,
  type PilotReady,
  type PilotTerms,
  type PilotUnits,
} from "./pilot";

type Set = (p: Partial<StudioState>) => void;
type Get = () => StudioState;

const DIR_KEY = "caliper.pilot.dir";
const PYTHON_KEY = "caliper.pilot.python";
const TASK_KEY = "caliper.pilot.task";

export interface PilotSlice {
  /** the checkpoint picked, as it says of itself */
  pilotLook: PilotLook | null;
  /** what speaks against it, or is worth knowing, at this arm */
  pilotFindings: PilotFinding[];
  /** what was said of its cameras; see `pilotCameras` for what holds */
  pilotSaid: CameraMap;
  /** said by the person, where the checkpoint does not tell */
  pilotUnits: PilotUnits | null;
  /** null: what is typed is no such number */
  pilotFps: number | null;
  pilotSteps: number | null;
  pilotTask: string;
  pilotFloorMm: number;
  pilotSpeed: number;
  /** the Python that has LeRobot (remembered), and the ones found */
  pilotPython: string | null;
  pilotPythons: string[];
  /** its process, once it is ready */
  pilotReady: PilotReady | null;
  /** it is loading, which takes from seconds to minutes */
  pilotLoading: boolean;
  /** it is being asked what it would do */
  pilotAsking: boolean;
  pilotPreview: PilotPreview | null;
  pilotError: string | null;
  /** Look at the last checkpoint again, and for Pythons, once. */
  pilotBegin: () => Promise<void>;
  /** Choose a checkpoint's folder. */
  pilotChoose: () => Promise<void>;
  pilotChoosePython: () => Promise<void>;
  pilotSetPython: (python: string) => void;
  pilotSetCamera: (key: string, id: string | null) => void;
  pilotSet: (
    p: Partial<
      Pick<StudioState, "pilotUnits" | "pilotFps" | "pilotSteps" | "pilotTask" | "pilotFloorMm" | "pilotSpeed">
    >,
  ) => void;
  /** Judge it for the arm, its pose and its cameras now. */
  pilotCheck: () => Promise<void>;
  pilotLoad: () => Promise<void>;
  /** Take it off; while it loads: do not. */
  pilotUnload: () => Promise<void>;
  /** Look once, and show what it would do. Nothing moves. */
  pilotAsk: () => Promise<void>;
  /** One press of a held Run. */
  pilotPress: (hold: number) => Promise<boolean>;
}

/** The parts of the store it is run by. */
type Now = Pick<
  StudioState,
  | "pilotLook"
  | "pilotSaid"
  | "pilotUnits"
  | "pilotFps"
  | "pilotSteps"
  | "pilotTask"
  | "pilotFloorMm"
  | "recPicks"
  | "recStatus"
  | "recRoot"
>;

export const pilotCameras = (s: Pick<Now, "pilotLook" | "pilotSaid" | "recPicks" | "recStatus">): CameraMap =>
  matchCameras(s.pilotLook?.cameras ?? [], namedFeeds(s.recPicks, s.recStatus.cameras), s.pilotSaid);

export function pilotTerms(s: Now): PilotTerms | string {
  const look = s.pilotLook;
  if (!look) return "choose a policy first";
  const terms = termsOf({
    look,
    units: s.pilotUnits ?? look.units,
    cameras: pilotCameras(s),
    fps: s.pilotFps,
    steps: s.pilotSteps,
    task: s.pilotTask,
    floorMm: s.pilotFloorMm,
  });
  return typeof terms === "string" ? terms : { ...terms, dataset: s.recRoot };
}

/** What it was trained at, if that is known and can be. */
const rateOf = (look: PilotLook): number =>
  look.fps !== null && look.fps >= FPS.min && look.fps <= FPS.max ? Math.round(look.fps) : FPS.default;

/** How it is run, on a line: "front, wrist · 30 a second · looks again after 50". */
export function setUpLine(s: Now): string {
  const terms = pilotTerms(s);
  if (typeof terms === "string") return "Set up";
  const eyes = terms.cameras.flatMap((c) => s.recPicks.find((p) => p.id === c.id)?.name ?? []);
  const task = s.pilotLook?.takesTask ? [`“${terms.task}”`] : [];
  return [...task, eyes.join(", ") || "no camera", `${terms.fps} a second`, `looks again after ${terms.steps}`].join(" · ");
}

export function pilotBlocked(s: Now & Pick<StudioState, "pilotReady" | "pilotFindings" | "hw">): string | null {
  return runBlocker({
    loaded: s.pilotReady !== null,
    terms: pilotTerms(s),
    findings: s.pilotFindings,
    // (its own run is no reason against it)
    moveBlocked: s.hw?.policy?.running ? null : hwMoveBlocked(s.hw),
  });
}

function remembered(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

function remember(key: string, v: string): void {
  try {
    localStorage.setItem(key, v);
  } catch {
    // no storage: it lasts this run only
  }
}

export function pilotSlice(set: Set, get: Get): PilotSlice {
  let begun = false;
  /** Looks and checks are numbered: only the newest one's answer counts. */
  let looks = 0;
  let checks = 0;
  /** The hold the arm's session was last told how to run it for; a look counts down. */
  let told = 0;
  let previews = 0;
  let telling: Promise<unknown> = Promise.resolve();
  let loads = 0;
  /** The last taking off: one that is late would stop the load after it. */
  let takenOff: Promise<unknown> = Promise.resolve();
  /** The hold a take was asked for. */
  let recorded = 0;

  /** On Linux a dialog does not keep the window from being used: one at a time. */
  let choosing = false;
  async function chosen(what: Parameters<typeof openDialog>[0]): Promise<unknown> {
    if (choosing) return null;
    choosing = true;
    try {
      return await openDialog(what);
    } finally {
      choosing = false;
    }
  }

  async function look(dir: string, quiet: boolean): Promise<void> {
    const mine = ++looks;
    try {
      const pilotLook = await invoke<PilotLook>("pilot_look", { dir, dataset: get().recRoot });
      // (loaded meanwhile: the card is of the one that runs)
      if (mine !== looks || get().pilotLoading || get().pilotReady) return;
      remember(DIR_KEY, dir);
      set({
        pilotLook,
        pilotSaid: {},
        pilotUnits: null,
        pilotFps: rateOf(pilotLook),
        pilotSteps: pilotLook.steps,
        pilotFindings: [],
        pilotPreview: null,
        pilotError: null,
      });
      await get().pilotCheck();
    } catch (e) {
      // (the one from last time may be gone: no news)
      if (mine === looks && !quiet) set({ pilotError: String(e) });
    }
  }

  /** Tell the arm's session how it is to be run in `hold`: once for each, as a camera may
   *  have been switched off and on, or the arm moved, with nothing said anew. */
  function tell(hold: number): Promise<boolean> {
    // (one after the other: what was said last is what counts at the arm)
    const mine = telling.then(() => tellNow(hold));
    telling = mine;
    return mine;
  }
  async function tellNow(hold: number): Promise<boolean> {
    if (told === hold) return true;
    const mine = loads;
    const s = get();
    const terms = pilotTerms(s);
    const sessionId = s.hw?.sessionId;
    if (typeof terms === "string" || sessionId === undefined) return false;
    try {
      const pilotFindings = await invoke<PilotFinding[]>("pilot_terms", { sessionId, terms });
      if (mine !== loads) return false; // (taken off meanwhile)
      told = hold;
      set({ pilotFindings });
      return true;
    } catch (e) {
      if (mine === loads) set({ pilotError: String(e) });
      return false;
    }
  }

  return {
    pilotLook: null,
    pilotFindings: [],
    pilotSaid: {},
    pilotUnits: null,
    pilotFps: FPS.default,
    pilotSteps: null,
    pilotTask: remembered(TASK_KEY) ?? "",
    pilotFloorMm: FLOOR.default,
    pilotSpeed: PILOT_SPEED.default,
    pilotPython: remembered(PYTHON_KEY),
    pilotPythons: [],
    pilotReady: null,
    pilotLoading: false,
    pilotAsking: false,
    pilotPreview: null,
    pilotError: null,

    async pilotBegin() {
      if (begun) return;
      begun = true;
      const dir = remembered(DIR_KEY);
      if (dir) void look(dir, true);
      try {
        const pilotPythons = await invoke<string[]>("pilot_pythons");
        set({ pilotPythons, pilotPython: get().pilotPython ?? pilotPythons[0] ?? null });
      } catch (e) {
        set({ pilotError: String(e) });
      }
    },

    async pilotChoose() {
      const dir = await chosen({ directory: true, title: "A trained policy: the folder with its config.json" });
      if (typeof dir === "string") await look(dir, false);
    },

    async pilotChoosePython() {
      const file = await chosen({ title: "The Python that has LeRobot" });
      if (typeof file === "string") get().pilotSetPython(file);
    },

    pilotSetPython(python) {
      remember(PYTHON_KEY, python);
      set({ pilotPython: python, pilotError: null });
    },

    pilotSetCamera(key, id) {
      set({ pilotSaid: { ...get().pilotSaid, [key]: id } });
      void get().pilotCheck();
    },

    pilotSet(p) {
      if (p.pilotFloorMm !== undefined) p = { ...p, pilotFloorMm: onSlider(FLOOR, p.pilotFloorMm) };
      if (p.pilotSpeed !== undefined) p = { ...p, pilotSpeed: onSlider(PILOT_SPEED, p.pilotSpeed) };
      if (p.pilotTask !== undefined) remember(TASK_KEY, p.pilotTask);
      set({ ...p, pilotError: null });
      if (p.pilotUnits !== undefined) void get().pilotCheck();
    },

    async pilotCheck() {
      const s = get();
      if (!s.pilotLook) return;
      const mine = ++checks;
      const cameras = pilotCameras(s);
      try {
        const pilotFindings = await invoke<PilotFinding[]>("pilot_check", {
          req: {
            dir: s.pilotLook.dir,
            sessionId: s.hw?.sessionId ?? null,
            units: s.pilotUnits ?? s.pilotLook.units,
            cameras: Object.entries(cameras).map(([key, id]) => ({ key, id })),
            dataset: s.recRoot,
          },
        });
        if (mine === checks) set({ pilotFindings });
      } catch (e) {
        if (mine === checks) set({ pilotError: String(e) });
      }
    },

    async pilotLoad() {
      const { pilotLook, pilotPython: python, pilotLoading } = get();
      if (!pilotLook || !python || pilotLoading) return;
      const mine = ++loads;
      set({ pilotLoading: true, pilotReady: null, pilotError: null });
      try {
        await takenOff;
        if (mine !== loads) return;
        const pilotReady = await invoke<PilotReady>("pilot_load", { dir: pilotLook.dir, python });
        if (mine === loads) set({ pilotReady });
      } catch (e) {
        if (mine === loads) set({ pilotError: String(e) });
      } finally {
        if (mine === loads) set({ pilotLoading: false });
      }
    },

    async pilotUnload() {
      loads += 1;
      // (what it would do is not shown any longer either)
      const { pilotPreview, traj } = get();
      if (pilotPreview && traj === pilotPreview.traj) get().clearTraj();
      set({ pilotLoading: false, pilotReady: null, pilotPreview: null });
      const done = invoke("pilot_unload").catch((e) => set({ pilotError: String(e) }));
      takenOff = done;
      await done;
    },

    async pilotAsk() {
      if (get().pilotAsking || pilotBlocked(get())) return;
      set({ pilotAsking: true, pilotError: null });
      const sid = get().hw?.sessionId;
      const mine = loads;
      const mode = get().mode;
      try {
        if (!(await tell(--previews))) return;
        const pilotPreview = await invoke<PilotPreview>("pilot_preview", { sessionId: sid });
        // (its arm, itself or the page it was asked on is gone)
        if (get().hw?.sessionId !== sid || mine !== loads || get().mode !== mode) return;
        get().clearTraj();
        set({ pilotPreview, traj: pilotPreview.traj });
        get().play();
      } catch (e) {
        if (mine === loads) set({ pilotError: String(e) });
      } finally {
        set({ pilotAsking: false });
      }
    },

    async pilotPress(hold) {
      const s = get();
      const sessionId = s.hw?.sessionId;
      if (sessionId === undefined || pilotBlocked(s)) return false;
      try {
        // (not by what the arm says: a hold right after another finds that one still on)
        if (told !== hold) {
          if (!(await tell(hold))) return false;
          // with every run a take, the take comes first
          if (get().recRuns && recorded !== hold) {
            recorded = hold;
            const task = get().pilotLook?.takesTask ? get().pilotTask : "";
            const take = await get().recRunBegins(hold, { task });
            if (take === "refused") set({ pilotError: get().recError ?? "the take could not begin" });
            if (take !== "go") return false;
          }
          if (get().pilotPreview) {
            get().clearTraj();
            set({ pilotPreview: null });
          }
        }
        const on = await invoke<boolean>("hw_run_policy", { sessionId, hold, speedDeg: get().pilotSpeed });
        const here = get().hw?.sessionId === sessionId && on === true;
        if (here && get().pilotError) set({ pilotError: null });
        if (!here) void get().recRunEnded(hold);
        return here;
      } catch (e) {
        if (get().hw?.sessionId === sessionId) set({ pilotError: String(e) });
        void get().recRunEnded(hold);
        return false;
      }
    },
  };
}
