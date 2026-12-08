// Hold-to-run for the real arm. While a control is held, `press(hold)` goes out
// at once and then every `everyMs`: each press is the backend's heartbeat (a
// press it stops hearing dies there). Letting go sends `release(hold)` once.
//
// One press of a hold is out at a time: two would race on their way, and the
// older one (an older target) could land last. A press due while one is out
// goes as soon as that one is answered. So a press that takes longer than the
// backend's heartbeat to go and come back ends the hold (the arm stops): a link
// that slow is what the heartbeat is there to stop on.
//
// Each hold has its own id, rising for the app's life: requests can overtake
// each other on the way, and the backend ignores a press of a hold that is
// already over. A press answered false (the hold is over there: Stop, a latch,
// a lost heartbeat) or refused ends the hold here too; a new hold needs a new
// press of the control.

export interface Timers {
  setInterval: (fn: () => void, ms: number) => number;
  clearInterval: (id: number) => void;
}

const windowTimers: Timers = {
  setInterval: (fn, ms) => window.setInterval(fn, ms),
  clearInterval: (id) => window.clearInterval(id),
};

export interface HoldToRun {
  /** The control pressed: a no-op while already holding. */
  start: () => void;
  /** The control let go (or must be): a no-op when not holding. */
  stop: () => void;
  readonly holding: boolean;
}

let lastHold = 0;

/** How often a held control's press goes out, ms: well inside the backend's
 *  heartbeat, so one late press does not end a hold. */
export const PRESS_EVERY_MS = 100;

export function holdToRun(
  press: (hold: number) => Promise<boolean>,
  release: (hold: number) => void,
  everyMs = PRESS_EVERY_MS,
  timers: Timers = windowTimers,
): HoldToRun {
  /** the hold on, 0 for none */
  let hold = 0;
  let timer: number | undefined;
  /** the hold whose press is out, 0 for none; and whether one fell due meanwhile */
  let out = 0;
  let due = false;

  function stop() {
    if (hold === 0) return;
    const h = hold;
    hold = 0;
    if (timer !== undefined) timers.clearInterval(timer);
    timer = undefined;
    release(h);
  }

  function send(h: number) {
    if (out === h) {
      due = true;
      return;
    }
    out = h;
    due = false;
    let sent: Promise<boolean>;
    try {
      sent = press(h);
    } catch (e) {
      // thrown, not answered: a refusal
      sent = Promise.reject(e);
    }
    // an answer for a hold that is no longer on changes nothing
    sent.then(
      (on) => {
        if (out === h) out = 0;
        if (hold !== h) return;
        if (!on) stop();
        else if (due) send(h);
      },
      () => {
        if (out === h) out = 0;
        if (hold === h) stop();
      },
    );
  }

  return {
    start() {
      if (hold !== 0) return;
      lastHold += 1;
      const h = lastHold;
      hold = h;
      send(h);
      timer = timers.setInterval(() => send(h), everyMs);
    },
    stop,
    get holding() {
      return hold !== 0;
    },
  };
}
