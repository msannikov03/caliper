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
  type RecDataset,
  type RecTake,
} from "./rec";
import { VIRTUAL_PORT } from "../hw/hw";

type Get = () => StudioState;
type Set = (p: Partial<StudioState>) => void;

const ROOT_KEY = "caliper.rec.root";
const TASK_KEY = "caliper.rec.task";
const PICKS_KEY = "caliper.rec.cameras";
const EVERY_MS = 200;
/** After an answer that did not come. */
const RETRY_MS = 1000;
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
  /** The dataset is being closed: what was kept is saved first. */
  recClosing: boolean;
  /** every run of a plan on the arm is a take */
  recRuns: boolean;
  /** Which cameras there are, and the ticked ones on. `keep`: not asked for by hand,
   *  so what the card says of an earlier failure stays. */
  recLook: (keep?: boolean) => Promise<void>;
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
  /** Begin a take of `task` (without one, the card's). The number of the take
   *  begun, or null. */
  recStart: (task?: string) => Promise<number | null>;
  recStop: () => Promise<void>;
  recKeep: (take: RecTake, evenIfBad: boolean) => Promise<void>;
  recDiscard: (take: RecTake) => Promise<void>;
  /** A run is about to begin: with `recRuns`, so is a take. "refused": it could
   *  not, and the arm should not move for nothing. "over": the button was let
   *  go of meanwhile. */
  recRunBegins: (hold: number, policy?: { task: string }) => Promise<"go" | "refused" | "over">;
  recRunEnded: (hold: number) => Promise<void>;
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
let newest: Promise<void> = Promise.resolve();
let timer: ReturnType<typeof setTimeout> | undefined;
let lettingGo = false;

export function recSlice(set: Set, get: Get): RecSlice {
  /** Requests that are out. */
  let out = 0;
  /** The take a run began, and the hold of the Run button it belongs to. */
  let auto: { hold: number; dataset: number; take: number; policy: boolean } | null = null;
  /** A person at the leader has taken over from the policy whose take it is: it goes on
   *  until Follow is off, as their corrections are what is worth training on. */
  let takenOver = false;
  /** The hold whose take is to begin, and whether it is over already. */
  let begun = { hold: 0, over: false };
  /** The hold let go of last. One let go of before its take was asked for has none. */
  let ended = 0;
  /** The runs' takes begin and end one after another. */
  let turn: Promise<unknown> = Promise.resolve();
  function inTurn<T>(f: () => Promise<T>): Promise<T> {
    const mine = turn.then(f);
    turn = mine.catch(() => {});
    return mine;
  }

  /** What goes wrong is said on the card. Busy until how things are after it is
   *  known too: a key pressed before that would act on how they were. */
  async function request<T>(cmd: string, args: Record<string, unknown>): Promise<T | undefined> {
    out += 1;
    set({ recBusy: true, recError: null });
    try {
      return await invoke<T>(cmd, args);
    } catch (e) {
      set({ recError: String(e) });
      return undefined;
    } finally {
      await get().recPoll();
      out -= 1;
      set({ recBusy: out > 0 });
    }
  }

  async function close(): Promise<void> {
    set({ recClosing: true });
    await request("rec_close", {});
    set({ recClosing: false });
  }

  /** Go on asking while there is something to ask about. */
  function schedule(failed: boolean): void {
    clearTimeout(timer);
    const s = get().recStatus;
    const again = () => void get().recPoll();
    // (unanswered, there may be more than is known here)
    if (failed) timer = setTimeout(again, RETRY_MS);
    else if (s.cameras.length > 0 || s.dataset) timer = setTimeout(again, EVERY_MS);
  }

  const run = (p: RecPick) => request("rec_camera_start", { id: p.id, format: p.format });
  const setPicks = (recPicks: RecPick[]) => {
    remember(PICKS_KEY, recPicks);
    set({ recPicks });
  };
  /** An arm the card is shown for (a calibrated one). */
  const armHere = () => get().hw?.link === "arm";
  /** The arm has gone: close the dataset, and let go of the cameras unless there is
   *  one again (its card shows them). */
  async function letGo(): Promise<void> {
    lettingGo = true; // (every request asks for the status, which leads here)
    out += 1; // (busy until all of it is done)
    try {
      const { dataset, cameras } = get().recStatus;
      if (dataset) await close();
      const failed = get().recError;
      for (const c of cameras) if (!armHere()) await request("rec_camera_stop", { id: c.id });
      const said = "the arm's session ended, so the dataset was closed: nothing kept is lost";
      if (dataset) set({ recError: failed ?? said });
    } finally {
      lettingGo = false;
      out -= 1;
      set({ recBusy: out > 0 });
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
    recClosing: false,
    recRuns: false,

    async recLook(keep = false) {
      const said = keep ? get().recError : null;
      const virtualToo = get().hw?.port === VIRTUAL_PORT;
      const found = await request<RecCamera[]>("rec_cameras", { virtualToo });
      if (found) {
        set({ recCameras: found });
        // the ones used last time are used again, if they are there; one that has
        // gone could not be let go of any more
        const there = get().recPicks.filter((p) => found.some((c) => c.id === p.id));
        setPicks(there);
        const { cameras, dataset } = get().recStatus;
        let failed: string | null = null;
        if (!dataset) {
          for (const c of cameras) {
            if (!found.some((f) => f.id === c.id)) await request("rec_camera_stop", { id: c.id });
          }
        }
        for (const p of there) {
          if (cameras.some((c) => c.id === p.id)) continue;
          await run(p);
          failed ??= get().recError;
        }
        if (failed) set({ recError: failed });
      }
      // (what fails now is newer: permission refused since it was asked for)
      if (said && !get().recError) set({ recError: said });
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
        set({ recBusy: out > 0 });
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

    recClose: close,

    async recShow() {
      const root = get().recStatus.dataset?.root ?? get().recRoot;
      if (get().recStatus.dataset) await close();
      if (!root || get().recError) return;
      get().setMode("data");
      await get().openDataset(root);
    },

    async recStart(given) {
      const { recStatus, recTask, recBusy } = get();
      if (!recStatus.dataset || recBusy) return null;
      const task = given?.trim() || recTask.trim();
      const why = startBlocker(recStatus.dataset, task);
      if (why) {
        set({ recError: why });
        return null;
      }
      const dataset = recStatus.dataset.id;
      return (await request<number>("rec_start", { dataset, task })) ?? null;
    },

    async recStop() {
      const d = get().recStatus.dataset;
      if (d && recordingTake(d)) await request<RecTake>("rec_stop", { dataset: d.id });
    },

    async recKeep(take, evenIfBad) {
      const d = get().recStatus.dataset;
      if (d) await request("rec_keep", { dataset: d.id, id: take.id, evenIfBad });
    },

    async recDiscard(take) {
      const d = get().recStatus.dataset;
      if (d) await request("rec_discard", { dataset: d.id, id: take.id });
    },

    recRunBegins(hold, policy) {
      const me = { hold, over: hold <= ended };
      begun = me;
      // (after the end of the run before, if the arm is still coming to rest)
      return inTurn(async () => {
        if (me.over) return "over";
        const d = openHere(get());
        // (a take begun by hand goes on through the run, and is ended by hand)
        if (!get().recRuns || !d || recordingTake(d)) return "go";
        const plan = policy ? null : get().hwRunPlan;
        // (the way to a plan's start is no part of it)
        if (plan?.traj.then) return "go";
        // (an episode run again shows what it showed, a policy that reads a task does that)
        const take = await get().recStart(policy ? policy.task.trim() || undefined : plan?.traj.episode?.task);
        if (take === null) return "refused";
        if (!me.over) {
          auto = { hold, dataset: d.id, take, policy: !!policy };
          takenOver = false;
          return "go";
        }
        await get().recStop();
        return "over";
      });
    },

    recRunEnded(hold) {
      ended = Math.max(ended, hold);
      if (begun.hold === hold) begun.over = true;
      return inTurn(async () => {
        if (!auto || (auto.hold !== hold && !takenOver)) return;
        if (auto.policy && get().hwFollowOn) {
          takenOver = true;
          return;
        }
        const mine = auto;
        auto = null;
        takenOver = false;
        await new Promise((r) => setTimeout(r, REST_MS));
        // only the take this run began: it may have been ended by hand, and
        // another begun
        const d = get().recStatus.dataset;
        if (d?.id === mine.dataset && recordingTake(d)?.id === mine.take) await get().recStop();
      });
    },

    recPoll() {
      clearTimeout(timer);
      const mine = ++asked;
      newest = (async () => {
        let failed = false;
        try {
          const s = await invoke<RecStatus>("rec_status");
          if (mine !== asked) return newest;
          const { hw, hwConnecting } = get();
          set({ recStatus: s });
          const orphaned = s.dataset
            ? s.dataset.sessionId !== hw?.sessionId
            : s.cameras.length > 0 && !armHere() && !hwConnecting;
          if (orphaned && !lettingGo && !get().recBusy) await letGo();
        } catch (e) {
          if (mine !== asked) return newest;
          failed = true;
          set({ recError: String(e) });
        }
        if (mine === asked) schedule(failed);
      })();
      return newest;
    },
  };
}

/** The open dataset, if it is the connected arm's. Another arm may be there
 *  before the dataset of the one that went is seen to be closed. */
export function openHere(s: Pick<StudioState, "hw" | "recStatus">): RecDataset | null {
  const d = s.recStatus.dataset;
  return d && d.sessionId === s.hw?.sessionId ? d : null;
}

/** The key `k`: what it does depends on what is going on. */
export function recPress(get: Get, key: "record" | "keep" | "discard"): void {
  const s = get();
  const d = openHere(s);
  if (!d || s.recBusy) return;
  if (key === "record") {
    void (recordingTake(d) ? s.recStop() : s.recStart());
    return;
  }
  const take = waitingTake(d);
  if (!take || recordingTake(d)) return;
  // a bad one is kept by saying so on the card, never by a key; and one that
  // was to be kept, but could not be saved, is not thrown away by one
  if (key === "keep" && take.faults.length === 0) void s.recKeep(take, false);
  if (key === "discard" && take.state.is === "waiting") void s.recDiscard(take);
}
