//! A gripper that closes on things, pure and clock-free: the rule that following a
//! leader ([`Follow`](crate::follow::Follow)) and a run of a plan share.
//!
//! Sent to close on a thing, a gripper stops at it. Its goal must not go on
//! without end (the servo would push into its overload alarm), and its lag is no
//! error. So its goal is never more than [`Grip::lead`] past where it was
//! measured, in the closing direction: the squeeze is bounded. Opening is not
//! limited.

use crate::follow::LAG_S;

/// A gripper that moved less than this in [`STOPPED_S`] is stopped by something,
/// rad (0.5°: the slowest jog speed covers more).
const STOPPED: f64 = 0.5 * std::f64::consts::PI / 180.0;

/// s: a servo as late as [`LAG_S`] has not begun to move before that, and has
/// moved by then.
const STOPPED_S: f64 = 2.0 * LAG_S;

/// A gripper at rest this far short of its goal holds something, rad (2°: more
/// than an empty one rests short of it).
const HOLDS: f64 = 2.0 * std::f64::consts::PI / 180.0;

/// Which joint is the gripper, and how hard it may squeeze.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grip {
    /// The gripper's joint: it closes towards smaller angles.
    pub joint: usize,
    /// How far past the measured gripper its goal may be when closing, rad.
    pub lead: f64,
}

/// What a hold knows of the gripper it closes.
#[derive(Clone, Debug, PartialEq)]
pub struct Hand {
    /// Where it has been for how long, rad and s.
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
        self.rests = if (measured - self.rests.0).abs() > STOPPED {
            (measured, 0.0)
        } else {
            (self.rests.0, self.rests.1 + dt)
        };
        let bound = measured - grip.lead;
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
