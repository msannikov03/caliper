// ============================================================
// rec/recSlice.ts — the store's recording slice: the cameras being watched, the
// open dataset and its takes. The backend (rec.rs) is the truth: its status is
// asked for five times a second while a camera runs or a dataset is open, and
// nothing here guesses ahead of it.
//
// A dataset belongs to the arm session it was opened with: when that ends, it
// is closed (what was kept is saved first; takes not decided on stay in its
// folder) and the cameras are let go.
// ============================================================

import { invoke } from "@tauri-apps/api/core";
import { open as openDialog, save as saveDialog } from "@tauri-apps/plugin-dialog";
import type { StudioState } from "../store";
import {
  firstFormat,
  nextName,
  openBlocker,
  recordingTake,
  startBlocker,
  waitingTake,
  type RecCamera,
  type RecFormat,
  type RecPick,
  type RecStatus,
  type RecTake,
} from "./rec";
import { VIRTUAL_PORT } from "../hw/hw";

type Get = () => StudioState;
type Set = (p: Partial<StudioState>) => void;

const ROOT_KEY = "caliper.rec.root";
const TASK_KEY = "caliper.rec.task";
const PICKS_KEY = "caliper.rec.cameras";
const EVERY_MS = 200;
/** After a run's end, the arm comes to rest: that is part of the take. */
const REST_MS = 250;
export const REC_FPS = 30;

export interface RecSlice {
  /** the cameras there are, or null before the first look */
  recCameras: RecCamera[] | null;
  /** the ones picked, in the dataset's order (remembered across launches) */
  recPicks: RecPick[];
  /** the dataset's folder (remembered) */
  recRoot: string | null;
  recTask: string;
  recStatus: RecStatus;
  /** a request is out (starting and ending a take included) */
  recBusy: boolean;
  recError: string | null;
  /** every run of a plan on the arm is a take */
  recRuns: boolean;
  recLook: () => Promise<void>;
  recPickCamera: (camera: RecCamera, on: boolean) => Promise<void>;
  recSetFormat: (id: string, format: RecFormat) => Promise<void>;
  recSetName: (id: string, name: string) => void;
  recSetTask: (task: string) => void;
  recSetRuns: (on: boolean) => void;
  /** Choose where: a new dataset, or one to go on with. */
  recChoose: (existing: boolean) => Promise<void>;
  recOpen: () => Promise<void>;
  /** Close the dataset; what was kept is saved first. */
  recClose: () => Promise<void>;
  /** Close it and look at it in Data mode (which ends the arm's session). */
  recShow: () => Promise<void>;
  recStart: () => Promise<boolean>;
  recStop: () => Promise<void>;
  recKeep: (take: RecTake, evenIfBad: boolean) => Promise<void>;
  recDiscard: (take: RecTake) => Promise<void>;
  /** A run is about to begin: with `recRuns`, so is a take. False: it could
   *  not, and the arm should not move for nothing. */
  recRunBegins: () => Promise<boolean>;
  recRunEnded: () => Promise<void>;
  /** Ask once, now. */
  recPoll: () => Promise<void>;
}

const NOTHING: RecStatus = { cameras: [], dataset: null };

function remembered<T>(key: string, ok: (v: unknown) => v is T): T | null {
  try {
    const v: unknown = JSON.parse(localStorage.getItem(key) ?? "null");
    return ok(v) ? v : null;
  } catch {
    return null;
  }
}

function remember(key: string, v: unknown): void {
  try {
    localStorage.setItem(key, JSON.stringify(v));
  } catch {
    // no storage: it lasts this run only
  }
}

const isText = (v: unknown): v is string => typeof v === "string";
const isPicks = (v: unknown): v is RecPick[] =>
  Array.isArray(v) &&
  v.every((p) => isText(p?.id) && isText(p?.name) && typeof p?.format?.width === "number");

/** Answers can overtake each other: only the newest one asked for counts. */
let asked = 0;
let timer: ReturnType<typeof setTimeout> | undefined;
let lettingGo = false;
/** The take a run began, until it has ended. */
let runTake: Promise<void> | null = null;

export function recSlice(set: Set, get: Get): RecSlice {
  /** One request at a time; what goes wrong is said on the card. */
  async function request<T>(cmd: string, args: Record<string, unknown>): Promise<T | undefined> {
    set({ recBusy: true, recError: null });
    try {
      return await invoke<T>(cmd, args);
    } catch (e) {
      set({ recError: String(e) });
      return undefined;
    } finally {
      set({ recBusy: false });
      await get().recPoll();
    }
  }

  /** Go on asking while there is something to ask about. */
  function schedule(): void {
    clearTimeout(timer);
    const s = get().recStatus;
    if (s.cameras.length > 0 || s.dataset) timer = setTimeout(() => void get().recPoll(), EVERY_MS);
  }

  const run = (p: RecPick) => request("rec_camera_start", { id: p.id, format: p.format });
  const setPicks = (recPicks: RecPick[]) => {
    remember(PICKS_KEY, recPicks);
    set({ recPicks });
  };
  /** The arm has gone: close the dataset and let go of the cameras. */
  async function letGo(): Promise<void> {
    lettingGo = true; // (every request asks for the status, which leads here)
    try {
      const { dataset, cameras } = get().recStatus;
      if (dataset) await request("rec_close", {});
      const failed = get().recError;
      for (const c of cameras) await request("rec_camera_stop", { id: c.id });
      const said = "the arm's session ended, so the dataset was closed: nothing kept is lost";
      if (dataset) set({ recError: failed ?? said });
    } finally {
      lettingGo = false;
    }
  }

  return {
    recCameras: null,
    recPicks: remembered(PICKS_KEY, isPicks) ?? [],
    recRoot: remembered(ROOT_KEY, isText),
    recTask: remembered(TASK_KEY, isText) ?? "",
    recStatus: NOTHING,
    recBusy: false,
    recError: null,
    recRuns: false,

    async recLook() {
      const virtualToo = get().hw?.port === VIRTUAL_PORT;
      const found = await request<RecCamera[]>("rec_cameras", { virtualToo });
      if (!found) return;
      set({ recCameras: found });
      // the ones used last time are used again, if they are there
      const there = get().recPicks.filter((p) => found.some((c) => c.id === p.id));
      setPicks(there);
      for (const p of there) if (!get().recStatus.cameras.some((c) => c.id === p.id)) await run(p);
    },

    async recPickCamera(camera, on) {
      const others = get().recPicks.filter((p) => p.id !== camera.id);
      if (!on) {
        setPicks(others);
        await request("rec_camera_stop", { id: camera.id });
        return;
      }
      const format = firstFormat(camera.formats);
      if (!format) {
        set({ recError: `${camera.name} offers no size that can be recorded` });
        return;
      }
      const pick = { id: camera.id, name: nextName(others.map((p) => p.name)), format };
      setPicks([...others, pick]);
      await run(pick);
    },

    async recSetFormat(id, format) {
      setPicks(get().recPicks.map((p) => (p.id === id ? { ...p, format } : p)));
      const pick = get().recPicks.find((p) => p.id === id);
      if (pick) await run(pick);
    },

    recSetName(id, name) {
      setPicks(get().recPicks.map((p) => (p.id === id ? { ...p, name } : p)));
    },

    recSetTask(recTask) {
      remember(TASK_KEY, recTask);
      set({ recTask });
    },

    recSetRuns(recRuns) {
      set({ recRuns });
    },

    async recChoose(existing) {
      // one dialog at a time: not every desktop keeps the window behind it from being pressed
      if (get().recBusy) return;
      set({ recBusy: true });
      let picked: string | string[] | null;
      try {
        picked = existing
          ? await openDialog({ title: "Go on with a dataset", directory: true })
          : await saveDialog({ title: "Record a new dataset", defaultPath: "so101-demos" });
      } finally {
        set({ recBusy: false });
      }
      if (typeof picked !== "string") return;
      remember(ROOT_KEY, picked);
      set({ recRoot: picked, recError: null });
    },

    async recOpen() {
      const { hw, recRoot: root, recPicks: picks, recStatus } = get();
      const why = openBlocker({ arm: hw?.link === "arm", root, picks, feeds: recStatus.cameras });
      if (why || !hw) {
        set({ recError: why });
        return;
      }
      const cameras = picks.map(({ id, name }) => ({ id, name }));
      await request("rec_open", { req: { sessionId: hw.sessionId, root, fps: REC_FPS, cameras } });
    },

    async recClose() {
      await request("rec_close", {});
    },

    async recShow() {
      const root = get().recStatus.dataset?.root ?? get().recRoot;
      if (get().recStatus.dataset) await request("rec_close", {});
      if (!root || get().recError) return;
      get().setMode("data");
      await get().openDataset(root);
    },

    async recStart() {
      const { recStatus, recTask, recBusy } = get();
      if (!recStatus.dataset || recBusy) return false;
      const why = startBlocker(recStatus.dataset, recTask);
      if (why) {
        set({ recError: why });
        return false;
      }
      return (await request<number>("rec_start", { task: recTask.trim() })) !== undefined;
    },

    async recStop() {
      const d = get().recStatus.dataset;
      if (d && recordingTake(d)) await request<RecTake>("rec_stop", {});
    },

    async recKeep(take, evenIfBad) {
      await request("rec_keep", { id: take.id, evenIfBad });
    },

    async recDiscard(take) {
      await request("rec_discard", { id: take.id });
    },

    async recRunBegins() {
      // the end of the run before, if the arm is still coming to rest
      await runTake;
      const { recRuns, recStatus } = get();
      if (!recRuns || !recStatus.dataset || recordingTake(recStatus.dataset)) return true;
      return get().recStart();
    },

    async recRunEnded() {
      const { recRuns, recStatus } = get();
      if (!recRuns || !recStatus.dataset || runTake) return;
      runTake = new Promise((r) => setTimeout(r, REST_MS))
        .then(() => get().recStop())
        .finally(() => (runTake = null));
      await runTake;
    },

    async recPoll() {
      const mine = ++asked;
      try {
        const s = await invoke<RecStatus>("rec_status");
        if (mine !== asked) return;
        const { hw, hwConnecting } = get();
        set({ recStatus: s });
        const orphaned = s.dataset
          ? s.dataset.sessionId !== hw?.sessionId
          : s.cameras.length > 0 && !hw && !hwConnecting;
        if (orphaned && !lettingGo && !get().recBusy) await letGo();
      } catch (e) {
        set({ recError: String(e) });
      }
      if (mine === asked) schedule();
    },
  };
}

/** The key `k`: what it does depends on what is going on. */
export function recPress(get: Get, key: "record" | "keep" | "discard"): void {
  const s = get();
  const d = s.recStatus.dataset;
  if (!d || s.recBusy) return;
  if (key === "record") {
    void (recordingTake(d) ? s.recStop() : s.recStart());
    return;
  }
  const take = waitingTake(d);
  if (!take || recordingTake(d)) return;
  // a bad one is kept by saying so on the card, never by a key
  if (key === "keep" && take.faults.length === 0) void s.recKeep(take, false);
  if (key === "discard") void s.recDiscard(take);
}
