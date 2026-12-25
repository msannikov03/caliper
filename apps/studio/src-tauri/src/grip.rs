//! A gripper that closes on things, pure and clock-free: one rule for whatever
//! closes it (a leader, a plan, its own button).
//!
//! Sent to close on a thing, a gripper stops at it. Its goal must not go on
//! without end (the servo would push into its overload alarm), and its lag is no
//! error. So its goal is never more than [`Grip::lead`] past where it was
//! measured, in the closing direction: the squeeze is bounded, and that much more
//! than its usual lag is no error. Opening is not limited, and watched as any
//! joint's way is.
//!
//! A grip lowered while it holds something lets go of the rest at the speed the arm
//! moves at (following, within 0.15 s), not at once: goals never jump. At rest too:
//! the goal comes nearer the gripper, never past it, so nothing opens.

use crate::follow::LAG_S;

/// A gripper that moved less than this in [`STOPPED_S`] with its goal well past it
/// ([`HOLDS`]) is stopped by something, rad (0.5°: the slowest jog speed covers more).
const STOPPED: f64 = 0.5 * std::f64::consts::PI / 180.0;

/// s: a servo as late as [`LAG_S`] has not begun to move before that, and has
/// moved by then.
const STOPPED_S: f64 = 2.0 * LAG_S;

/// A gripper at rest this far short of its goal holds something, rad (2°: more
/// than an empty one rests short of it).
pub(crate) const HOLDS: f64 = 2.0 * std::f64::consts::PI / 180.0;

/// Which joint is the gripper, and how hard it may squeeze.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grip {
    /// The gripper's joint: it closes towards smaller angles.
    pub joint: usize,
    /// How far past the measured gripper its goal may be when closing, rad.
    pub lead: f64,
}

impl Grip {
    /// The most closed the gripper, read at `measured`, may be sent.
    pub fn bound(&self, measured: f64) -> f64 {
        measured - self.lead
    }

    /// `goal`, the next after `last`, held to that; a goal already past it (the
    /// grip was lowered, or the thing is wider now) comes back by `reach` at most.
    pub fn hold(&self, goal: f64, last: f64, measured: f64, reach: f64) -> f64 {
        let bound = self.bound(measured);
        if goal < bound {
            bound.min(last + reach)
        } else {
            goal
        }
    }
}

/// What a hold knows of the gripper it closes.
#[derive(Clone, Debug, PartialEq)]
pub struct Hand {
    /// Where it has been, sent on past [`HOLDS`], for how long, rad and s.
    rests: (f64, f64),
    stopped: bool,
}

impl Default for Hand {
    fn default() -> Self {
        Self {
            rests: (f64::INFINITY, 0.0),
            stopped: false,
        }
    }
}

impl Hand {
    /// `dt` s on, with the gripper read at `measured`, its goal at `last`, and
    /// wanted at `aim`: where it may be sent.
    pub fn step(&mut self, grip: Grip, dt: f64, aim: f64, last: f64, measured: f64) -> f64 {
        // (one at rest where it was sent has nowhere to go: when it is closed, its
        // time begins, or a servo's delay would look like a thing in its way)
        let sent_on = measured - last > HOLDS;
        self.rests = if !sent_on || (measured - self.rests.0).abs() > STOPPED {
            (measured, 0.0)
        } else {
            (self.rests.0, self.rests.1 + dt)
        };
        let bound = grip.bound(measured);
        if aim >= bound {
            self.stopped = false;
        } else if (last - bound).abs() < STOPPED && self.rests.1 >= STOPPED_S {
            // (kept while it is limited: a thing that gives a little, or shifts
            // as the arm moves, is still held)
            self.stopped = true;
        }
        aim.max(bound)
    }

    /// Stopped by something, its goal as far past it as it may be: it is as near
    /// what is wanted as it gets.
    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// It holds something, held back (a wide lead may never be reached) or not.
    pub fn holds(&self, last: f64, measured: f64) -> bool {
        self.rests.1 >= STOPPED_S && measured - last > HOLDS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRIP: Grip = Grip {
        joint: 0,
        lead: 0.1,
    };
    const DT: f64 = 0.01;

    /// `secs` with the gripper read at `measured`, wanted at `aim`, its goal
    /// where the step before put it.
    fn hold(h: &mut Hand, secs: f64, aim: f64, last: &mut f64, measured: f64) {
        for _ in 0..(secs / DT).round() as usize {
            *last = h.step(GRIP, DT, aim, *last, measured);
        }
    }

    // A thing that gives, or shifts by more than the rest is judged by, is still
    // held: a run does not stop for it. Wanted open again, it is not.
    #[test]
    fn what_is_held_may_shift() {
        let (mut h, mut last) = (Hand::default(), 0.5);
        hold(&mut h, STOPPED_S - 0.05, 0.0, &mut last, 0.5);
        assert!(!h.stopped(), "too early to say");
        hold(&mut h, 0.15, 0.0, &mut last, 0.5);
        assert!(h.stopped() && (last - 0.4).abs() < 1e-9);
        hold(&mut h, DT, 0.0, &mut last, 0.5 - 3.0 * STOPPED);
        assert!(h.stopped());
        assert!(
            (last - (0.4 - 3.0 * STOPPED)).abs() < 1e-9,
            "it goes after it"
        );
        hold(&mut h, DT, 0.6, &mut last, 0.5);
        assert!(!h.stopped() && last == 0.6, "opening is not limited");
    }

    // An empty gripper at rest where it was sent, or a little short of it, holds
    // nothing; nor does one still on its way.
    #[test]
    fn an_empty_gripper_holds_nothing() {
        let (mut h, mut last) = (Hand::default(), 0.2);
        hold(&mut h, 1.0, 0.2, &mut last, 0.2 + 0.8 * HOLDS);
        assert!(!h.holds(last, 0.2 + 0.8 * HOLDS));
        hold(&mut h, 1.0, 0.2, &mut last, 0.2 + 1.2 * HOLDS);
        assert!(h.holds(last, 0.2 + 1.2 * HOLDS));
        let (mut h, mut last) = (Hand::default(), 0.2);
        hold(&mut h, DT, 0.1, &mut last, 0.2);
        assert!(!h.holds(last, 0.2), "it has only begun");
    }

    // Open and at rest while the arm goes to the thing, then closed fast: its servo is
    // late, and that is not a thing in its way, for as long as it is on its way.
    #[test]
    fn a_gripper_late_to_close_is_not_stopped() {
        for speed in [0.5, 2.0] {
            for late in [0.1, 0.9 * LAG_S] {
                let (mut h, mut last) = (Hand::default(), 1.0);
                let mut sent = vec![last; (late / DT).round() as usize];
                let (mut read, mut aim) = (1.0, 1.0);
                for k in 0..600 {
                    if k >= 100 {
                        aim = f64::max(aim - speed * DT, 0.0);
                    }
                    let to = h.step(GRIP, DT, aim, last, read);
                    assert!(!h.stopped(), "{speed} {late}: step {k}, at {read}");
                    assert!(!h.holds(last, read), "{speed} {late}: step {k}, at {read}");
                    last = to.max(last - speed * DT);
                    sent.push(last);
                    read = sent[sent.len() - 1 - (late / DT).round() as usize];
                }
                assert!(read < 1e-9, "closed: {read}");
            }
        }
    }
}
