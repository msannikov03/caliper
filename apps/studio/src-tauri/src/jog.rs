//! Hold-to-run jogging, pure and clock-free. The session thread owns one [`Jog`]:
//! the UI presses a joint's button and keeps pressing it (each press is a
//! heartbeat), and the session ticks it every loop with the time since the last
//! tick, the gate's last goal and the measured pose, and is told what to do.
//!
//! - A held button moves one joint at `speed`, from the gate's last goal: a goal
//!   the gate clamped is where the next one starts, so nothing runs ahead.
//! - The other joints keep their last goals, never the measured pose: a joint
//!   re-goaled to where it sags creeps.
//! - A press not renewed within the heartbeat dies, as does any press on
//!   [`stop`](Jog::stop) (Stop, torque off, a link change): the arm keeps its
//!   last goal.
//! - A joint that does not follow latches: its lag, against the goal clamped to
//!   its calibrated range (all its servo can reach), past its limit. The session
//!   then holds the arm where it is. Clearing the latch never resumes a jog; a
//!   new press does.
//! - A held "go to" button (a saved pose, home) moves every joint it names
//!   toward its target on one straight line in joint space: the joint with the
//!   farthest to go moves at `speed`, the others in proportion, and all arrive
//!   together. Joints it does not name keep their last goals. Arrived, it sends
//!   nothing more; let go anywhere on the way, the arm stops there.
//! - Each hold of a button has its own id, rising. However a press ends (let
//!   go, Stop, a latch, a lost heartbeat), its hold is over: a press of it that
//!   arrives late (requests can overtake each other on the way) is ignored, and
//!   answered `false` so the UI stops sending it.
//! - A plan [loaded](Jog::load) runs while its button is held: the arm follows
//!   the plan's path, retimed so its fastest joint goes no faster than `speed`.
//!   The plan's clock moves only while the gate's last goal is on the path, so
//!   nothing runs ahead of a goal the gate cut short. Let go, the arm stops on
//!   the path; held again, it goes on from there. A hold starts (or goes on) only
//!   within [`RUN_TOL`] of the plan, on every joint: anything that moved the arm
//!   off it in between (a jog, a hand while limp, a latch) means planning again.
//! - Following a leader arm ([`crate::follow`]) is a hold too, and no other press
//!   replaces it: they are refused until it ends. A joint that moves fast lags
//!   more while healthy, so its limit counts from anywhere its goals have been in
//!   the last [`LAG_S`](crate::follow::LAG_S).
//! - The gripper closes on things ([`crate::grip`]), whatever closes it: its goal
//!   stays within the grip of where it is, and it may be that much further open
//!   than any joint may lag. Opening, it is watched as every joint is.

use crate::follow::{Follow, FollowState, Lead, Trail, LAG_S};
use crate::grip::{Grip, Hand, HOLDS};

/// What a press gets while the arm follows a leader.
pub const FOLLOWING: &str = "the arm follows the leader: switch Follow off first";

/// The tuning of a [`Jog`].
#[derive(Clone, Debug, PartialEq)]
pub struct JogParams {
    /// A press not renewed for this long dies, s.
    pub heartbeat: f64,
    /// The longest tick counted, s: a stalled loop does not turn into a jump.
    pub max_dt: f64,
    /// Per joint, the following error that latches, rad; `None` leaves the
    /// joint unwatched.
    pub lag_limit: Vec<Option<f64>>,
}

/// What a tick asks of the session.
#[derive(Clone, Debug, PartialEq)]
pub enum JogStep {
    /// Nothing to send: the servos keep their last goals.
    Idle,
    /// Send this goal, through the gate.
    Goal(Vec<f64>),
    /// Send `goal`, through the gate: what may be sent of `asked` (the leader's
    /// pose; when the gripper is held back, a plan's or a button's).
    Lead { goal: Vec<f64>, asked: Vec<f64> },
    /// Hold the arm where it is (goal = present), and say why. Reported once:
    /// the jog stays latched until [`clear`](Jog::clear).
    Latch(String),
}

/// Within this of its target a joint has arrived, rad.
const ARRIVED: f64 = 1e-9;

/// Said to a run held while the arm is still on its way to the plan's start, or
/// through it.
const COMING: &str = "the arm is still coming to rest: let go, and hold Run again";

/// Within this of the plan, on every joint, a run may start or go on, rad (2°).
pub const RUN_TOL: f64 = 2.0 * std::f64::consts::PI / 180.0;

/// A joint a plan moves less than this is still, rad.
const STILL: f64 = 1e-6;

/// A target that a renewed press moves (a drag, a Cartesian jog) is paced to
/// arrive after the next renewal is due: over this many times the time
/// between the last two changes, so a renewal up to half again as late as the
/// last still finds the goal moving. Unpaced (or paced to arrive just as it is
/// due), a stream of targets slower than the jog speed would go at the speed
/// and stop, again and again.
const PACE_SLACK: f64 = 1.5;

#[derive(Clone, Debug, PartialEq)]
enum Motion {
    /// One joint's button, +1 or -1.
    Joint { joint: usize, dir: i8 },
    /// Toward a pose: each joint's target, or `None` to keep its last goal.
    Target(Vec<Option<f64>>),
    /// Along the plan loaded with this id.
    Run(u64),
    /// After a leader arm.
    Follow(Follow),
}

/// A plan loaded to run on the arm.
#[derive(Clone, Debug, PartialEq)]
struct Run {
    id: u64,
    /// One pose per `dt`, rad: at least two.
    samples: Vec<Vec<f64>>,
    /// s
    dt: f64,
    /// The joints it moves; the others keep their last goals.
    drive: Vec<bool>,
    /// Its fastest driven joint between two samples, rad/s of its own timing.
    peak: f64,
    /// How far along the arm has gone, s of its own timing.
    t: f64,
    /// What it did while held.
    log: RunLog,
    /// The gripper of the hold on it, if it drives it.
    hand: Hand,
    /// How far open the gripper may be held by something at each pose, rad: the
    /// path from there was checked with it so ([`Jog::set_room`]). Empty: any.
    room: Vec<f64>,
    /// A thing held it further open than that: the hold ended there.
    stuck: bool,
    /// What the gripper held when the run began: the goal it squeezes with, and where
    /// the plan starts it. Kept until the plan opens it, or it would let go of the
    /// thing only to be where the plan starts.
    keep: Option<(f64, f64)>,
    /// The hold its log last wrote a row for.
    logged: Option<u64>,
}

/// Rows a run's log keeps: 10 minutes held at the session's 100 Hz. Past it
/// the first rows are kept and the log says it was cut.
pub const RUN_LOG_ROWS: usize = 60_000;

/// What a run did while held, tick by tick: the goal the arm was last sent
/// and its reading, the pair the lag latch judges, against the time held. The
/// tick only writes it: nothing in it steers the run.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunLog {
    /// Joints per row.
    pub n: usize,
    /// The time held at each row, s: the time that really passed, summed over
    /// the holds (the gaps between them left out).
    pub held: Vec<f64>,
    /// The plan's clock at each row, s (it waits while the arm goes back onto
    /// the path).
    pub t: Vec<f64>,
    /// The rows a hold began at: a chart breaks its lines there.
    pub starts: Vec<usize>,
    /// The goals, `n` per row, rad.
    pub goal: Vec<f64>,
    /// The readings, `n` per row, rad.
    pub measured: Vec<f64>,
    /// Rows past the cap were not kept.
    pub truncated: bool,
    /// The joints the run drove (the others held where they were).
    pub drive: Vec<bool>,
    /// The gripper, if it stopped on something: its gap is its squeeze, no lag.
    pub gripped: Option<usize>,
}

impl RunLog {
    /// Rows kept.
    pub fn rows(&self) -> usize {
        self.held.len()
    }

    /// A row: the plan's clock, the goal and the reading, at `held`.
    fn write(
        &mut self,
        cap: usize,
        start: bool,
        held: f64,
        t: f64,
        goal: &[f64],
        measured: &[f64],
    ) {
        if self.rows() >= cap {
            self.truncated = true;
            return;
        }
        if start {
            self.starts.push(self.rows());
        }
        self.held.push(held);
        self.t.push(t);
        self.goal.extend_from_slice(goal);
        self.measured.extend_from_slice(measured);
    }
}

/// How far off the plan's path (straight between its poses) the line from one
/// goal to the next may run, rad: the arm goes straight from goal to goal, so
/// where the plan bends between two goals more than this, the run stops its
/// step at the bend. A tenth of a degree: well under the collision check's 1°
/// steps, and over a move_j's own curve across a tick.
const CHORD_TOL: f64 = 0.1 * std::f64::consts::PI / 180.0;

/// A joint not driven keeps its goal, so a plan must keep it too: its path,
/// checked for collisions, is the plan's. The first joint `drive` leaves
/// alone that `samples` moves, said as a refusal.
pub fn undriven_moves(samples: &[Vec<f64>], drive: &[bool]) -> Option<String> {
    let first = samples.first()?;
    let j = (0..drive.len()).find(|&j| {
        !drive[j]
            && samples.iter().any(|q| match (q.get(j), first.get(j)) {
                (Some(a), Some(b)) => (a - b).abs() > STILL,
                _ => false,
            })
    })?;
    Some(format!(
        "the plan moves joint {}, which it is not to drive",
        j + 1
    ))
}

impl Run {
    /// Off the plan where it stands, the first joint past [`RUN_TOL`]. A driven
    /// joint is judged by `start` (the gate's goal, left on the path by a run, or
    /// at the plan's start by the way there: a reading lagging, or sagging, behind
    /// it is no reason to refuse), at the plan's start by `measured` too (a plan
    /// made from there): either will do, once the arm has `settled`. The others by
    /// `measured`, and the gripper at the start: it does not sag, and one that has
    /// not opened yet is not there. A driven `gripper` may be more open than the
    /// plan, by any amount (it closes first, or holds something, no wider than the
    /// way on was checked with), never more closed.
    fn off(
        &self,
        start: &[f64],
        measured: &[f64],
        gripper: Option<usize>,
        settled: bool,
    ) -> Option<String> {
        let at = self.at(self.t);
        let resume = self.t > 0.0;
        if let Some(j) = gripper.filter(|_| self.stuck) {
            if measured[j] - start[j] > HOLDS {
                if let Some(why) = self.too_open(j, measured[j]) {
                    return Some(why);
                }
            }
        }
        for j in 0..at.len() {
            let grips = self.drive[j] && gripper == Some(j);
            // (squeezing what it held at the start: that much more closed)
            let at = match self.keep {
                Some((goal, _)) if grips && resume => at[j].min(goal),
                _ => at[j],
            };
            let gap = |from: f64| {
                if grips && from >= at {
                    0.0
                } else {
                    (at - from).abs()
                }
            };
            let off = match (self.drive[j], resume) {
                (true, true) => gap(start[j]),
                (true, false) if !grips && measured[j].is_finite() => {
                    let (goal, read) = (gap(start[j]), gap(measured[j]));
                    if !settled && goal.min(read) <= RUN_TOL && goal.max(read) > RUN_TOL {
                        return Some(COMING.into());
                    }
                    goal.min(read)
                }
                _ => gap(measured[j]),
            };
            // a NaN reading is refused, not passed
            if off.is_nan() || off > RUN_TOL {
                return Some(if resume {
                    format!(
                        "the arm left the plan's path (joint {} is {:.1}° off it): plan again",
                        j + 1,
                        off.to_degrees()
                    )
                } else {
                    format!(
                        "the arm is not at the plan's start (joint {} is {:.1}° off it): \
                         plan from where it is",
                        j + 1,
                        off.to_degrees()
                    )
                });
            }
        }
        None
    }

    fn duration(&self) -> f64 {
        (self.samples.len() - 1) as f64 * self.dt
    }

    /// The plan at `t`, straight between samples.
    fn at(&self, t: f64) -> Vec<f64> {
        let last = self.samples.len() - 1;
        let x = (t / self.dt).clamp(0.0, last as f64);
        let k = (x.floor() as usize).min(last - 1);
        let f = x - k as f64;
        self.samples[k]
            .iter()
            .zip(&self.samples[k + 1])
            .map(|(a, b)| a + (b - a) * f)
            .collect()
    }

    /// How far the clock goes from `t` towards `to` in one step: to `to`, or
    /// to the first of the plan's poses between them if the line from the
    /// plan at `t` to the plan at `to` passes any of them more than
    /// [`CHORD_TOL`] away (the arm, sent straight there, would cut the bend,
    /// off the path that was checked for collisions). Always past `t`.
    fn reach(&self, t: f64, to: f64) -> f64 {
        let (a, b) = (self.at(t), self.at(to));
        let first = (t / self.dt).floor().max(0.0) as usize;
        let last = ((to / self.dt).ceil() as usize).min(self.samples.len() - 1);
        let between: Vec<usize> = (first..=last)
            .filter(|&k| k as f64 * self.dt > t && (k as f64 * self.dt) < to)
            .collect();
        if between
            .iter()
            .any(|&k| off_segment(&self.samples[k], &a, &b) > CHORD_TOL)
        {
            between[0] as f64 * self.dt
        } else {
            to
        }
    }

    /// How far open the gripper may be held at `t`, rad.
    fn room(&self, t: f64) -> f64 {
        let k = (t / self.dt).floor().max(0.0) as usize;
        let at = |k: usize| self.room.get(k).or(self.room.last()).copied();
        match (at(k), at(k + 1)) {
            (Some(a), Some(b)) => a.min(b),
            _ => f64::INFINITY,
        }
    }

    /// The least open the gripper `j`, read at `measured`, may have to be from here
    /// until the plan opens it that far itself, rad.
    fn room_ahead(&self, j: usize, measured: f64) -> f64 {
        let k = (self.t / self.dt).floor().max(0.0) as usize;
        let on = self.samples.iter().zip(&self.room).skip(k);
        on.take_while(|(q, _)| q[j] < measured)
            .map(|(_, r)| *r)
            .fold(f64::INFINITY, f64::min)
    }

    /// Why the run does not go on with a thing in the gripper `j`, read at `measured`:
    /// it holds it further open than the way on was checked with.
    fn too_open(&self, j: usize, measured: f64) -> Option<String> {
        let room = self.room_ahead(j, measured);
        (measured > room + RUN_TOL).then(|| {
            format!(
                "something holds the gripper {:.0}° open, and the way on is clear only up to \
                 {:.0}°: take it out, or plan again",
                measured.to_degrees(),
                room.to_degrees()
            )
        })
    }

    /// Where the gripper `j` is wanted at `t`: where the plan has it, or as closed as
    /// what it held from the start needs it.
    fn grip_aim(&mut self, j: usize, t: f64) -> Option<f64> {
        let a = self.aim(t)[j]?;
        match self.keep {
            Some((_, from)) if a > from + ARRIVED => {
                self.keep = None;
                Some(a)
            }
            Some((goal, _)) => Some(a.min(goal)),
            None => Some(a),
        }
    }

    /// The driven joints' poses at `t`; `None` for the others.
    fn aim(&self, t: f64) -> Vec<Option<f64>> {
        self.at(t)
            .into_iter()
            .zip(&self.drive)
            .map(|(q, &d)| d.then_some(q))
            .collect()
    }
}

/// A loaded plan, as the UI shows it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RunState {
    pub id: u64,
    /// How far along, s of the plan's own timing.
    pub t: f64,
    /// s of the plan's own timing.
    pub duration: f64,
    /// Its button is held.
    pub running: bool,
    /// Its fastest driven joint, rad/s of its own timing: at a jog speed
    /// below it, the run takes its time × peak ÷ speed.
    pub peak: f64,
}

#[derive(Clone, Debug, PartialEq)]
struct Press {
    hold: u64,
    motion: Motion,
    /// Time since the press was last renewed, s.
    age: f64,
    /// Time since the target last changed, s.
    since: f64,
    /// A moved target: the time to pace its segment over, s (`None`: the
    /// first target of the hold, at the jog speed).
    pace: Option<f64>,
    /// The speed of the paced segment, set at its first tick, rad/s.
    seg: Option<f64>,
}

#[derive(Debug)]
pub struct Jog {
    params: JogParams,
    /// Each joint's calibrated range, rad: what its servo can reach.
    hard: Vec<(f64, f64)>,
    /// rad/s
    speed: f64,
    press: Option<Press>,
    /// Every hold up to this one is over.
    over: u64,
    latched: Option<String>,
    run: Option<Run>,
    /// Rows a run's log keeps ([`RUN_LOG_ROWS`]).
    log_cap: usize,
    /// The leader's newest pose, while following.
    lead: Option<Lead>,
    /// The goals of following, a moment back: also just after it ended.
    trail: Trail,
    /// The goals last seen, and how long they have been those, s (but the gripper's:
    /// held back by a thing, its goal moves with the reading).
    was: Vec<f64>,
    still: f64,
    /// The grip was lowered: what the gripper squeezes with comes down to it.
    ease: bool,
    /// How the gripper closes on things, whatever closes it; `None`: as any
    /// joint, and stopped by one it latches.
    grip: Option<Grip>,
    /// How far past its reading the gripper's goal may be, rad: the grip's lead,
    /// or what is left of a wider one that was lowered.
    squeeze: f64,
}

impl Jog {
    /// `hard`: each joint's calibrated range; `speed`: how fast a held button
    /// turns its joint, rad/s.
    pub fn new(params: JogParams, hard: Vec<(f64, f64)>, speed: f64) -> Result<Self, String> {
        if params.lag_limit.len() != hard.len() {
            return Err(format!(
                "{} lag limits for {} joints",
                params.lag_limit.len(),
                hard.len()
            ));
        }
        let positive = |x: f64| x.is_finite() && x > 0.0;
        if !positive(params.heartbeat)
            || !positive(params.max_dt)
            || !params.lag_limit.iter().flatten().all(|&l| positive(l))
        {
            return Err(format!("not a jog's tuning: {params:?}"));
        }
        if hard
            .iter()
            .any(|(lo, hi)| lo.is_nan() || hi.is_nan() || lo > hi)
        {
            return Err(format!("not joint ranges: {hard:?}"));
        }
        let mut jog = Self {
            params,
            hard,
            speed: 0.0,
            press: None,
            over: 0,
            latched: None,
            run: None,
            log_cap: RUN_LOG_ROWS,
            lead: None,
            trail: Trail::default(),
            was: Vec::new(),
            still: f64::INFINITY,
            ease: false,
            grip: None,
            squeeze: 0.0,
        };
        jog.set_speed(speed)?;
        Ok(jog)
    }

    /// How fast a held button turns its joint, rad/s.
    pub fn set_speed(&mut self, speed: f64) -> Result<(), String> {
        if !(speed.is_finite() && speed > 0.0) {
            return Err(format!("a jog speed of {speed} rad/s is not one"));
        }
        self.speed = speed;
        Ok(())
    }

    /// How the gripper closes on things from here on, in a hold under way too.
    pub fn set_grip(&mut self, grip: Grip) -> Result<(), String> {
        if !(grip.lead.is_finite() && grip.lead > 0.0) || grip.joint >= self.hard.len() {
            return Err(format!("not a way to grip: {grip:?}"));
        }
        self.ease |= self.grip.is_some_and(|g| grip.lead < g.lead);
        self.grip = Some(grip);
        Ok(())
    }

    /// Press (or keep pressing) joint `joint`'s button, `dir` +1 or -1, as
    /// part of hold `hold`. A newer hold replaces the one held; a press of a
    /// hold that is over, or older than the one held, is ignored: `Ok(false)`.
    /// Refused while latched.
    pub fn press(&mut self, hold: u64, joint: usize, dir: i8) -> Result<bool, String> {
        self.not_following(hold)?;
        if !self.admit(hold)? {
            return Ok(false);
        }
        if joint >= self.hard.len() {
            return Err(format!("no joint {joint}"));
        }
        if dir != 1 && dir != -1 {
            return Err(format!("a jog goes +1 or -1, not {dir}"));
        }
        self.hold(hold, Motion::Joint { joint, dir });
        Ok(true)
    }

    /// Press (or keep pressing) a "go to" button as part of hold `hold`: every
    /// joint with a target heads for it, the others keep their last goals. A
    /// renewed press may change the target. As [`press`](Jog::press) otherwise.
    pub fn press_target(&mut self, hold: u64, target: Vec<Option<f64>>) -> Result<bool, String> {
        self.not_following(hold)?;
        if !self.admit(hold)? {
            return Ok(false);
        }
        let n = self.hard.len();
        if target.len() != n {
            return Err(format!("{} targets for {n} joints", target.len()));
        }
        if target.iter().flatten().any(|t| !t.is_finite()) {
            return Err(format!("not a pose: {target:?}"));
        }
        if target.iter().all(Option::is_none) {
            return Err("a pose with no joint to move".into());
        }
        // the same hold renewed: the same target keeps its segment; a moved
        // one starts a new segment, paced (never faster than the jog speed)
        let (since, pace, seg) = match &self.press {
            Some(p) if p.hold == hold => match &p.motion {
                Motion::Target(t) if *t == target => (p.since, p.pace, p.seg),
                // two changes with no tick between: the first one's pace
                Motion::Target(_) if p.since <= 0.0 => (0.0, p.pace, None),
                Motion::Target(_) => {
                    let w = p.since.min(self.params.heartbeat) * PACE_SLACK;
                    (0.0, Some(w), None)
                }
                Motion::Joint { .. } | Motion::Run(_) | Motion::Follow(_) => (0.0, None, None),
            },
            _ => (0.0, None, None),
        };
        self.hold(hold, Motion::Target(target));
        if let Some(p) = self.press.as_mut() {
            (p.since, p.pace, p.seg) = (since, pace, seg);
        }
        Ok(true)
    }

    /// Load a plan to run, `id` naming it: `samples`, one pose per `dt` s;
    /// `drive`, the joints it moves. Every driven joint of every sample must lie
    /// within `limits` (straight between two samples, so does the path between).
    /// It replaces the plan loaded, and starts at its beginning. Refused while
    /// anything is held.
    pub fn load(
        &mut self,
        id: u64,
        samples: Vec<Vec<f64>>,
        dt: f64,
        drive: Vec<bool>,
        limits: &[(f64, f64)],
    ) -> Result<(), String> {
        let n = self.hard.len();
        if self.press.is_some() {
            return Err("let go first: a plan is not loaded while the arm moves".into());
        }
        // plans are checked for collisions side by side: one whose check took
        // longer lands after a later one, and must not take its place
        if self.run.as_ref().is_some_and(|r| r.id > id) {
            return Err(format!("plan {id} came after a newer one: not loaded"));
        }
        if !(dt.is_finite() && dt > 0.0) {
            return Err(format!("a plan's time step of {dt} s is not one"));
        }
        if samples.len() < 2 {
            return Err("a plan needs two poses at least".into());
        }
        if drive.len() != n || limits.len() != n {
            return Err(format!(
                "{} joints driven and {} limits for {n} joints",
                drive.len(),
                limits.len()
            ));
        }
        if !drive.contains(&true) {
            return Err("a plan with no joint to move".into());
        }
        for (k, q) in samples.iter().enumerate() {
            if q.len() != n {
                return Err(format!(
                    "{} joints in the plan's pose {k}, for {n}",
                    q.len()
                ));
            }
            if !q.iter().all(|x| x.is_finite()) {
                return Err(format!("not a pose: the plan's pose {k}, {q:?}"));
            }
            for (j, (&x, &(lo, hi))) in q.iter().zip(limits).enumerate() {
                if drive[j] && !(lo..=hi).contains(&x) {
                    let edge = if x < lo { lo } else { hi };
                    // where it starts is where the arm is (a plan is made from
                    // its reading): a joint resting in its soft margin, on a
                    // stop say, is not something the plan does
                    if k == 0 {
                        return Err(format!(
                            "joint {} reads {:.1}°, past its soft limit at {:.1}°: \
                             jog it inward (or Go to a pose), then plan again",
                            j + 1,
                            x.to_degrees(),
                            edge.to_degrees()
                        ));
                    }
                    return Err(format!(
                        "the plan takes joint {} to {:.1}°, past its limit at {:.1}° \
                         ({:.2} s into the plan)",
                        j + 1,
                        x.to_degrees(),
                        edge.to_degrees(),
                        k as f64 * dt
                    ));
                }
            }
        }
        if let Some(e) = undriven_moves(&samples, &drive) {
            return Err(e);
        }
        let peak = samples
            .windows(2)
            .flat_map(|w| {
                w[0].iter()
                    .zip(&w[1])
                    .zip(&drive)
                    .filter(|(_, &d)| d)
                    .map(|((a, b), _)| (b - a).abs() / dt)
            })
            .fold(0.0, f64::max);
        if !(peak.is_finite() && peak > 0.0) {
            return Err("the plan does not move the arm".into());
        }
        self.run = Some(Run {
            id,
            samples,
            dt,
            peak,
            t: 0.0,
            log: RunLog {
                n,
                drive: drive.clone(),
                ..RunLog::default()
            },
            drive,
            logged: None,
            hand: Hand::default(),
            room: Vec::new(),
            stuck: false,
            keep: None,
        });
        Ok(())
    }

    /// How far open the gripper of plan `id` may be held by something at each of its
    /// poses, rad. Held further open, a run stops, still squeezing, and says so.
    pub fn set_room(&mut self, id: u64, room: Vec<f64>) {
        if let Some(run) = self.run.as_mut().filter(|r| r.id == id) {
            run.room = room;
        }
    }

    /// Press (or keep pressing) the run button of the plan `id` as part of
    /// hold `hold`. A new hold goes only if every joint is within [`RUN_TOL`]
    /// of the plan where it stopped: at its start, by `measured`, the pose
    /// read (the plan was made from it; a servo resting short of its goal is
    /// no reason to refuse); going on from where it stopped, a driven joint by
    /// `start`, the gate's goal it goes on from (left on the path by the run: a
    /// reading lagging at speed is no reason to refuse either), the others by
    /// `measured`. As [`press`](Jog::press) otherwise.
    pub fn press_run(
        &mut self,
        hold: u64,
        id: u64,
        start: &[f64],
        measured: &[f64],
    ) -> Result<bool, String> {
        self.not_following(hold)?;
        if !self.admit(hold)? {
            return Ok(false);
        }
        let Some(run) = self.run.as_ref().filter(|r| r.id == id) else {
            return self.refuse(hold, "that plan is not loaded: plan again");
        };
        if self
            .press
            .as_ref()
            .is_some_and(|p| p.hold == hold && p.motion == Motion::Run(id))
        {
            // the same hold, renewed
            self.hold(hold, Motion::Run(id));
            return Ok(true);
        }
        let n = self.hard.len();
        if start.len() != n || measured.len() != n {
            return Err(format!(
                "{} goals and {} readings for {n} joints",
                start.len(),
                measured.len()
            ));
        }
        if run.t >= run.duration() {
            return self.refuse(hold, "the plan has run to its end: plan again");
        }
        let gripper = self.grip.map(|g| g.joint);
        if let Some(why) = run.off(start, measured, gripper, self.still >= LAG_S) {
            return self.refuse(hold, why);
        }
        if let Some(run) = &mut self.run {
            run.hand = Hand::default();
            if run.t == 0.0 {
                run.keep = gripper.filter(|&j| run.drive[j]).and_then(|j| {
                    let from = run.samples[0][j];
                    let holds = measured[j] - start[j] > HOLDS && start[j] < from;
                    holds.then_some((start[j], from))
                });
            }
        }
        self.hold(hold, Motion::Run(id));
        Ok(true)
    }

    /// Why a new hold of the plan loaded would be refused from here, in the
    /// words [`press_run`](Jog::press_run) refuses it with (the same check):
    /// `None` when it would start or go on, and with no plan, one held, or one
    /// run to its end. (Not that the arm is still coming to rest: that is over in a
    /// moment.) The UI says it before a press.
    pub fn run_off(&self, start: &[f64], measured: &[f64]) -> Option<String> {
        let run = self.run.as_ref()?;
        let n = self.hard.len();
        let held = self
            .press
            .as_ref()
            .is_some_and(|p| p.motion == Motion::Run(run.id));
        if held || run.t >= run.duration() || start.len() != n || measured.len() != n {
            return None;
        }
        run.off(start, measured, self.grip.map(|g| g.joint), true)
    }

    /// The plan loaded, if one is.
    /// What the run of plan `id` did while held; `None` unless it is the
    /// plan loaded.
    pub fn run_log(&self, id: u64) -> Option<&RunLog> {
        self.run.as_ref().filter(|r| r.id == id).map(|r| &r.log)
    }

    /// Rows a run's log keeps, from the next load (tests).
    #[cfg(test)]
    pub fn set_log_cap(&mut self, rows: usize) {
        self.log_cap = rows;
    }

    pub fn run(&self) -> Option<RunState> {
        let r = self.run.as_ref()?;
        Some(RunState {
            id: r.id,
            t: r.t,
            duration: r.duration(),
            running: self
                .press
                .as_ref()
                .is_some_and(|p| p.motion == Motion::Run(r.id)),
            peak: r.peak,
        })
    }

    /// Whether a press of `hold` may go on: `Ok(false)` for a hold that is
    /// over or older than the one held; refused while latched.
    fn admit(&mut self, hold: u64) -> Result<bool, String> {
        // (a press refused meanwhile does not end the one held: see `release`)
        if self.press.as_ref().is_some_and(|p| p.hold == hold) {
            return Ok(true);
        }
        if hold <= self.over || self.press.as_ref().is_some_and(|p| hold < p.hold) {
            return Ok(false);
        }
        if let Some(why) = &self.latched {
            let why = format!("{why}; clear it first");
            return self.refuse(hold, why);
        }
        Ok(true)
    }

    /// Hold `hold` refused: it is over. A heartbeat of it that comes in late, once
    /// what refused it is gone, does not start it.
    fn refuse<T>(&mut self, hold: u64, why: impl Into<String>) -> Result<T, String> {
        self.over = self.over.max(hold);
        Err(why.into())
    }

    fn hold(&mut self, hold: u64, motion: Motion) {
        self.press = Some(Press {
            hold,
            motion,
            age: 0.0,
            since: 0.0,
            pace: None,
            seg: None,
        });
    }

    /// Hold `hold` let go: it, and every hold before it, is over. But for one
    /// that follows: the presses refused meanwhile are let go of too, and only
    /// its own release ends it.
    pub fn release(&mut self, hold: u64) {
        self.over = self.over.max(hold);
        if self.press.as_ref().is_some_and(|p| {
            p.hold == hold || (p.hold < hold && !matches!(p.motion, Motion::Follow(_)))
        }) {
            self.end_press();
        }
    }

    /// Any press dies: Stop, torque off, a link change. The arm is held where
    /// it is, or let go: nothing is left of a goal it was still on its way to.
    pub fn stop(&mut self) {
        self.end_press();
        self.settle();
    }

    /// The arm's goal is where it is (or about to be): no lag to allow for.
    fn settle(&mut self) {
        self.trail.clear();
        self.squeeze = 0.0;
    }

    /// Refused while following, and hold `hold` over.
    fn not_following(&mut self, hold: u64) -> Result<(), String> {
        if self.following() {
            return self.refuse(hold, FOLLOWING);
        }
        Ok(())
    }

    /// Press (or keep pressing) Follow as part of hold `hold`: the arm goes
    /// after the pose last given to [`lead`](Jog::lead). A renewed press may
    /// change `speed` (rad/s, once matched). Refused while another control is held; as
    /// [`press`](Jog::press) otherwise.
    pub fn press_follow(&mut self, hold: u64, speed: f64) -> Result<bool, String> {
        if !self.admit(hold)? {
            return Ok(false);
        }
        if !(speed.is_finite() && speed > 0.0) {
            return Err(format!("a follow speed of {speed} rad/s is not one"));
        }
        let follow = match self.press.take() {
            Some(Press {
                hold: h,
                motion: Motion::Follow(mut f),
                ..
            }) if h == hold => {
                f.speed = speed;
                f
            }
            None
            | Some(Press {
                motion: Motion::Follow(_),
                ..
            }) => {
                // (one that took over from another does not go on to that one's pose)
                self.lead = None;
                Follow::new(speed, self.params.lag_limit.clone())
            }
            Some(other) => {
                self.press = Some(other);
                return self.refuse(hold, "let go of the arm's buttons first");
            }
        };
        self.hold(hold, Motion::Follow(follow));
        Ok(true)
    }

    /// The leader's newest pose, before each tick of a hold that follows.
    pub fn lead(&mut self, lead: Lead) -> Result<(), String> {
        let n = self.hard.len();
        if lead.asked.len() != n
            || lead.aim.len() != n
            || !lead.asked.iter().chain(&lead.aim).all(|x| x.is_finite())
        {
            return Err(format!("not a pose of the leader: {lead:?}"));
        }
        self.lead = Some(lead);
        Ok(())
    }

    /// There is no leader to follow any more: the hold is over, and the arm
    /// keeps its last goal.
    pub fn end_follow(&mut self) {
        if self.following() {
            self.end_press();
        }
    }

    pub fn following(&self) -> bool {
        self.follow().is_some()
    }

    fn follow(&self) -> Option<&Follow> {
        match &self.press.as_ref()?.motion {
            Motion::Follow(f) => Some(f),
            _ => None,
        }
    }

    /// How far following has come; `None` when not following.
    pub fn follow_state(&self) -> Option<FollowState> {
        self.follow()?.state
    }

    /// The speed goals may go at, rad/s, when that is not the jog speed: the
    /// follow speed, once matched.
    pub fn follow_speed(&self) -> Option<f64> {
        self.follow().filter(|f| f.matched()).map(|f| f.speed)
    }

    /// The most a joint turns now while it follows, rad/s: until matched, no more than the
    /// jog speed.
    pub fn follows_at(&self) -> f64 {
        let asked = self.follow().map_or(self.speed, |f| f.speed);
        self.follow_speed().unwrap_or(self.speed.min(asked))
    }

    /// Which hold is on.
    pub fn held(&self) -> Option<u64> {
        self.press.as_ref().map(|p| p.hold)
    }

    /// How fast a held button turns its joint, rad/s.
    pub fn speed(&self) -> f64 {
        self.speed
    }

    /// The press held, if any, ends, and its hold is over.
    fn end_press(&mut self) {
        if let Some(p) = self.press.take() {
            self.over = self.over.max(p.hold);
            self.lead = None;
        }
    }

    /// Hold `hold` is over: it ended, or was let go of.
    pub fn is_over(&self, hold: u64) -> bool {
        match &self.press {
            Some(p) if p.hold == hold => false,
            // (a newer one has taken its place)
            Some(p) if hold < p.hold => true,
            _ => hold <= self.over,
        }
    }

    /// The highest hold that is over.
    pub fn over(&self) -> u64 {
        self.over
    }

    /// Whether a press is held (a joint, a target or a run): goals go out.
    pub fn pressed(&self) -> bool {
        self.press.is_some()
    }

    /// Whether what is held is a plan's run.
    pub fn running(&self) -> bool {
        let run = |p: &Press| matches!(p.motion, Motion::Run(_));
        self.press.as_ref().is_some_and(run)
    }

    /// The joint and direction held, if any.
    pub fn jogging(&self) -> Option<(usize, i8)> {
        match self.press.as_ref()?.motion {
            Motion::Joint { joint, dir } => Some((joint, dir)),
            Motion::Target(_) | Motion::Run(_) | Motion::Follow(_) => None,
        }
    }

    /// The pose a held "go to" heads for, if one is held.
    pub fn target(&self) -> Option<&[Option<f64>]> {
        match &self.press.as_ref()?.motion {
            Motion::Target(t) => Some(t),
            Motion::Joint { .. } | Motion::Run(_) | Motion::Follow(_) => None,
        }
    }

    /// Whether the goals `last` are at the target held (`None`: no target
    /// held).
    pub fn arrived(&self, last: &[f64]) -> Option<bool> {
        let t = self.target()?;
        Some(far(t, last) <= ARRIVED)
    }

    pub fn latched(&self) -> Option<&str> {
        self.latched.as_deref()
    }

    /// Unlatch. Nothing resumes (the latch ended the press): a jog needs a new
    /// press.
    pub fn clear(&mut self) {
        self.latched = None;
    }

    /// Latch from outside, as a following error does (a goal that could not be
    /// written): the press ends, and nothing moves until cleared.
    pub fn fault(&mut self, why: String) {
        self.end_press();
        self.settle();
        self.latched = Some(why);
    }

    /// One loop: `dt` since the last tick, `last` the gate's last goal,
    /// `measured` the pose just read.
    pub fn tick(&mut self, dt: f64, last: &[f64], measured: &[f64]) -> JogStep {
        match (self.next(dt, last, measured), self.grip) {
            // whatever moves the arm: a goal that squeezes too hard is held back
            // (following and a run that drives the gripper do it on their way)
            (JogStep::Goal(asked), Some(g)) => {
                let j = g.joint;
                let reach = self.speed * self.counted(dt);
                let held = g.hold(asked[j], last[j], measured[j], reach);
                if held == asked[j] {
                    return JogStep::Goal(asked);
                }
                let mut goal = asked.clone();
                goal[j] = held;
                JogStep::Lead { goal, asked }
            }
            (step, _) => step,
        }
    }

    /// `dt` as a step counts it: a stalled loop does not turn into a jump.
    pub fn counted(&self, dt: f64) -> f64 {
        if dt.is_finite() {
            dt.clamp(0.0, self.params.max_dt)
        } else {
            0.0
        }
    }

    /// The tick, but for the limit on the gripper's squeeze.
    fn next(&mut self, dt: f64, last: &[f64], measured: &[f64]) -> JogStep {
        if self.latched.is_some() {
            return JogStep::Idle;
        }
        // the heartbeat runs on the time that really passed (one that is not a
        // time ends the press); the step on at most max_dt of it
        let elapsed = if dt.is_finite() {
            dt.max(0.0)
        } else {
            f64::INFINITY
        };
        self.note_following(elapsed, last, measured);
        if let Some(why) = self.following_error(last, measured) {
            // a run's report keeps the row that latched it (its largest gap)
            self.log_run_row(dt, last, measured);
            self.end_press();
            self.settle();
            self.latched = Some(why.clone());
            return JogStep::Latch(why);
        }
        let step = self.counted(dt);
        let Some(p) = self.press.as_mut() else {
            let ease = std::mem::take(&mut self.ease);
            // at rest, a grip lowered is taken at its word: the goal comes nearer the
            // gripper, as far as the grip has it
            if let Some(g) = self.grip.filter(|_| ease) {
                let j = g.joint;
                let eased = g.hold(last[j], last[j], measured[j], self.speed * step);
                if eased != last[j] {
                    self.ease = true;
                    let mut goal = last.to_vec();
                    goal[j] = eased;
                    return JogStep::Goal(goal);
                }
            }
            return JogStep::Idle;
        };
        p.age += elapsed;
        p.since += elapsed;
        if p.age > self.params.heartbeat {
            self.end_press();
            return JogStep::Idle;
        }
        if let Motion::Follow(f) = &mut p.motion {
            let Some(lead) = &self.lead else {
                return JogStep::Idle;
            };
            let goal = f.step(lead, step, self.speed, self.grip, last, measured);
            // sent every tick, the same goal too: what was asked for has moved
            let asked = lead.asked.clone();
            return JogStep::Lead { goal, asked };
        }
        let mut goal = last.to_vec();
        let grip = self.grip;
        if let Motion::Run(id) = p.motion {
            let Some(run) = self.run.as_mut().filter(|r| r.id == id) else {
                // (a plan loaded is never replaced while held: defensive)
                self.end_press();
                return JogStep::Idle;
            };
            // the row: the goal last sent and the reading, as the latch above
            // judged them; a hold's first tick adds no time (the gap before it
            // was not held)
            Self::write_row(run, p.hold, elapsed, self.log_cap, last, measured);
            let reach = self.speed * step;
            let grip = grip.filter(|g| run.drive[g.joint]);
            let mut aim = run.aim(run.t);
            if let Some(g) = grip {
                aim[g.joint] = run.grip_aim(g.joint, run.t);
            }
            // where the joints may be sent of it, and how far off the path they
            // are: a gripper that something stopped is not off it. (One still
            // closing is: the arm waits, or it would lift a thing before it is
            // held, and pass where the plan was not checked with an open gripper.)
            let mut to = aim.clone();
            let mut judged = aim.clone();
            if let Some(g) = grip {
                let j = g.joint;
                to[j] = aim[j].map(|a| run.hand.step(g, step, a, last[j], measured[j]));
                if run.hand.stopped() {
                    judged[j] = None;
                }
                let holds = run.hand.holds(last[j], measured[j]);
                if holds {
                    run.log.gripped = Some(j);
                }
                // held further open than the way on was checked with: the hold ends once
                // it is a thing that does; the clock waits while it may be closing yet
                if holds && run.too_open(j, measured[j]).is_some() {
                    run.stuck = true;
                    self.end_press();
                    return JogStep::Idle;
                }
                if measured[j] > run.room(run.t) + RUN_TOL {
                    if let Some(a) = to[j] {
                        let off = a - last[j];
                        goal[j] = last[j] + off.clamp(-reach, reach);
                    }
                    return held_back(goal, Some(g), &aim);
                }
            }
            if far(&judged, last) > ARRIVED {
                let off = far(&to, last);
                // onto the path where the plan's clock stands (a start or a
                // resume up to RUN_TOL off, a goal the gate cut short): one
                // straight line at the speed, the clock waiting
                for (g, a) in goal.iter_mut().zip(&to) {
                    if let Some(a) = *a {
                        *g = if off <= reach {
                            a
                        } else {
                            *g + (a - *g) * (reach / off)
                        };
                    }
                }
                return held_back(goal, grip, &aim);
            }
            let end = run.duration();
            let done = run.t >= end;
            // on the path: the clock goes at the rate that takes the fastest
            // joint at the speed (the plan's own timing at most)
            if !done {
                let rate = (self.speed / run.peak).min(1.0);
                // the arm goes straight from this goal to the next: across a
                // bend of the plan, only to it
                run.t = run.reach(run.t, (run.t + step * rate).min(end));
                aim = run.aim(run.t);
                if let Some(g) = grip {
                    aim[g.joint] = run.grip_aim(g.joint, run.t);
                }
                for (g, a) in goal.iter_mut().zip(&aim) {
                    if let Some(a) = *a {
                        *g = a;
                    }
                }
            }
            if let Some(g) = grip {
                // held back, it goes after what it holds at the speed at most
                let (j, was) = (g.joint, last[g.joint]);
                let to = aim[j].unwrap_or(was).max(g.bound(measured[j]));
                if (to - was).abs() > reach + ARRIVED {
                    goal[j] = was + reach.copysign(to - was);
                } else {
                    goal[j] = to;
                }
            }
            // at its end it only goes on squeezing
            if done && goal == last {
                return JogStep::Idle;
            }
            return held_back(goal, grip, &aim);
        }
        match &p.motion {
            Motion::Joint { joint, dir } => goal[*joint] += f64::from(*dir) * self.speed * step,
            Motion::Target(t) => {
                // one straight line: the joint farthest off moves at the
                // speed (a moved target: its segment's pace), the others in
                // proportion
                let far = far(t, last);
                if far <= ARRIVED {
                    return JogStep::Idle;
                }
                // (a speed lowered mid-segment holds at once)
                let speed = match (p.seg, p.pace) {
                    (Some(v), _) => v.min(self.speed),
                    (None, Some(w)) if w > 0.0 => {
                        let v = (far / w).min(self.speed);
                        p.seg = Some(v);
                        v
                    }
                    _ => self.speed,
                };
                let reach = speed * step;
                for (g, t) in goal.iter_mut().zip(t) {
                    if let Some(t) = *t {
                        *g = if far <= reach {
                            t
                        } else {
                            *g + (t - *g) * (reach / far)
                        };
                    }
                }
            }
            Motion::Run(_) | Motion::Follow(_) => unreachable!("ticked above"),
        }
        JogStep::Goal(goal)
    }

    /// What the lag limits go by, beside the jog's own: the last goals of a
    /// following arm, and how hard the gripper may be squeezing.
    fn note_following(&mut self, elapsed: f64, last: &[f64], measured: &[f64]) {
        self.trail.age(elapsed);
        let gripper = self.grip.map(|g| g.joint);
        let moved =
            |(i, (a, b)): (usize, (&f64, &f64))| Some(i) != gripper && (a - b).abs() > ARRIVED;
        if self.was.len() != last.len() || last.iter().zip(&self.was).enumerate().any(moved) {
            // (the first seen: nothing is known to have moved)
            self.still = if self.was.is_empty() { self.still } else { 0.0 };
            self.was = last.to_vec();
        } else {
            self.still += elapsed;
        }
        if self.following() && last.len() == self.hard.len() {
            self.trail.mark(last);
        }
        if let Some(g) = self.grip {
            if let (Some(goal), Some(at)) = (last.get(g.joint), measured.get(g.joint)) {
                self.squeeze = g.lead.max(self.squeeze.min(at - goal));
            }
        }
    }

    /// One row of `run`'s log for hold `hold`, `elapsed` after the last.
    fn write_row(
        run: &mut Run,
        hold: u64,
        elapsed: f64,
        cap: usize,
        last: &[f64],
        measured: &[f64],
    ) {
        let start = run.logged != Some(hold);
        run.logged = Some(hold);
        let held = run
            .log
            .held
            .last()
            .map_or(0.0, |h| if start { *h } else { h + elapsed });
        run.log.write(cap, start, held, run.t, last, measured);
    }

    /// The row a held run logs at a tick that latches it (the lag check's
    /// here; a servo's alarm's from the session).
    pub fn log_run_row(&mut self, dt: f64, last: &[f64], measured: &[f64]) {
        let Some(p) = &self.press else { return };
        let Motion::Run(id) = p.motion else { return };
        let elapsed = if dt.is_finite() { dt.max(0.0) } else { 0.0 };
        let hold = p.hold;
        if let Some(run) = self.run.as_mut().filter(|r| r.id == id) {
            Self::write_row(run, hold, elapsed, self.log_cap, last, measured);
        }
    }

    /// Why the arm is not where it was sent, if it is not.
    fn following_error(&self, last: &[f64], measured: &[f64]) -> Option<String> {
        let n = self.hard.len();
        if last.len() != n || measured.len() != n {
            return Some(format!(
                "{} goals and {} readings for {n} joints",
                last.len(),
                measured.len()
            ));
        }
        for i in 0..n {
            let Some(limit) = self.params.lag_limit[i] else {
                continue;
            };
            let (lo, hi) = self.hard[i];
            let lag = (last[i].clamp(lo, hi) - measured[i]).abs();
            // where it may be: anywhere its goals have been lately, the last one (also
            // of a hold let go of since) included
            let (from, to) = self
                .trail
                .goals(i)
                .chain([last[i]])
                .map(|g| g.clamp(lo, hi))
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), g| {
                    (a.min(g), b.max(g))
                });
            // and the gripper that much further open, with something in it
            let squeeze = match self.grip {
                Some(g) if g.joint == i => self.squeeze,
                _ => 0.0,
            };
            let off = (from - measured[i]).max(measured[i] - to - squeeze);
            // a NaN reading or goal compares false: caught here, not passed
            if lag.is_nan() || off > limit {
                return Some(format!(
                    "joint {} is {:.1}° from where it was sent",
                    i + 1,
                    lag.to_degrees()
                ));
            }
        }
        None
    }
}

/// How far the goals `last` are from the target, on the joint farthest off,
/// rad.
/// How far `s` is from the segment `a`–`b` in joint space, rad.
fn off_segment(s: &[f64], a: &[f64], b: &[f64]) -> f64 {
    let ab: f64 = a.iter().zip(b).map(|(a, b)| (b - a).powi(2)).sum();
    let u = if ab > 0.0 {
        let along: f64 = s
            .iter()
            .zip(a)
            .zip(b)
            .map(|((s, a), b)| (s - a) * (b - a))
            .sum();
        (along / ab).clamp(0.0, 1.0)
    } else {
        0.0
    };
    s.iter()
        .zip(a)
        .zip(b)
        .map(|((s, a), b)| (s - (a + (b - a) * u)).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// `goal` to send, of the plan's `aim`: with the gripper held back, what was asked
/// for is said too.
fn held_back(goal: Vec<f64>, grip: Option<Grip>, aim: &[Option<f64>]) -> JogStep {
    let wanted = grip.and_then(|g| Some((g.joint, aim[g.joint]?)));
    match wanted {
        Some((j, a)) if a < goal[j] => {
            let mut asked = goal.clone();
            asked[j] = a;
            JogStep::Lead { goal, asked }
        }
        _ => JogStep::Goal(goal),
    }
}

fn far(target: &[Option<f64>], last: &[f64]) -> f64 {
    target
        .iter()
        .zip(last)
        .filter_map(|(t, l)| t.map(|t| (t - l).abs()))
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;

    const HARD: (f64, f64) = (-1.8, 1.8);

    fn jog() -> Jog {
        let params = JogParams {
            heartbeat: 0.25,
            max_dt: 0.05,
            lag_limit: vec![Some(0.1); 6],
        };
        Jog::new(params, vec![HARD; 6], 0.5).unwrap()
    }

    fn goal(s: JogStep) -> Vec<f64> {
        match s {
            JogStep::Goal(g) => g,
            other => panic!("not a goal: {other:?}"),
        }
    }

    // One joint moves from the gate's last goal; the others keep their last
    // goals even where the arm has sagged from them.
    #[test]
    fn a_press_moves_one_joint_from_the_last_goal() {
        let mut j = jog();
        let last = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let sagged = [0.15, 0.17, 0.3, 0.38, 0.5, 0.6];
        assert_eq!(j.press(1, 2, 1), Ok(true));
        let g = goal(j.tick(0.01, &last, &sagged));
        assert!((g[2] - (0.3 + 0.5 * 0.01)).abs() < 1e-12);
        for i in [0, 1, 3, 4, 5] {
            assert_eq!(g[i], last[i], "joint {i}");
        }
        j.press(2, 2, -1).unwrap();
        let g = goal(j.tick(0.02, &last, &last));
        assert!((g[2] - (0.3 - 0.5 * 0.02)).abs() < 1e-12);
        assert_eq!(j.jogging(), Some((2, -1)));
    }

    /// Hold a "go to" from `last` until it sends nothing more (renewing the
    /// press each tick); every goal sent, in order.
    fn run_to(
        j: &mut Jog,
        hold: u64,
        target: &[Option<f64>],
        last: &[f64],
        dt: f64,
    ) -> Vec<Vec<f64>> {
        let mut last = last.to_vec();
        let mut sent = Vec::new();
        for _ in 0..10_000 {
            j.press_target(hold, target.to_vec()).unwrap();
            match j.tick(dt, &last, &last) {
                JogStep::Goal(g) => {
                    last = g.clone();
                    sent.push(g);
                }
                JogStep::Idle => return sent,
                other => panic!("{other:?}"),
            }
        }
        panic!("never arrived");
    }

    fn on0(t: f64) -> Vec<Option<f64>> {
        vec![Some(t), None, None, None, None, None]
    }

    // A target that renewed presses keep moving (a tip drag, a Cartesian
    // jog), slower than the jog speed and renewed on an uneven beat (100 to
    // 150 ms): the goal follows at the target's own pace and never stops; it
    // is never faster than the jog speed.
    #[test]
    fn a_moving_target_is_followed_without_stopping() {
        let mut j = jog(); // 0.5 rad/s
        let v = 0.5 * 0.7;
        let beats = [10, 12, 15, 11, 13, 10, 14, 12, 15, 10, 11, 13];
        let mut last = vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let (mut next, mut b) = (0, 0);
        let mut speeds = Vec::new();
        for k in 0..400 {
            if k == next {
                let t = -1.0 + v * f64::from(k) * 0.01;
                assert!(j.press_target(1, on0(t)).unwrap());
                next += beats[b % beats.len()];
                b += 1;
            }
            match j.tick(0.01, &last, &last) {
                JogStep::Goal(g) => {
                    if k >= 100 {
                        speeds.push((g[0] - last[0]) / 0.01);
                    }
                    last = g;
                }
                JogStep::Idle => assert!(k < 100, "the goal stopped at tick {k}"),
                other => panic!("{other:?}"),
            }
        }
        let (lo, hi) = speeds
            .iter()
            .fold((f64::INFINITY, 0.0_f64), |(l, h), &u| (l.min(u), h.max(u)));
        let mean = speeds.iter().sum::<f64>() / speeds.len() as f64;
        assert!(hi <= 0.5 + 1e-12, "faster than the jog speed: {hi}");
        assert!(lo > 0.5 * v, "a near stop: {lo} against {v}");
        assert!((mean - v).abs() < 0.05 * v, "mean {mean} against {v}");
    }

    // A renewal with the same target is a heartbeat: the segment keeps its
    // pace (it does not start over at the jog speed); a "go to" that is never
    // moved goes at the jog speed (a_target_is_reached_on_one_straight_line).
    #[test]
    fn a_heartbeat_keeps_the_segments_pace() {
        let mut j = jog();
        let mut last = vec![0.0; 6];
        assert!(j.press_target(1, on0(0.0)).unwrap());
        for _ in 0..10 {
            assert_eq!(j.tick(0.01, &last, &last), JogStep::Idle);
        }
        // moved 0.02 rad after 0.1 s: paced over 0.15 s, 0.1333 rad/s
        assert!(j.press_target(1, on0(0.02)).unwrap());
        let g = goal(j.tick(0.01, &last, &last));
        let step = g[0] - last[0];
        assert!((step - 0.02 / 0.15 * 0.01).abs() < 1e-12, "{step}");
        last = g;
        for _ in 0..5 {
            assert!(j.press_target(1, on0(0.02)).unwrap());
            let g = goal(j.tick(0.01, &last, &last));
            assert!((g[0] - last[0] - step).abs() < 1e-12, "{g:?}");
            last = g;
        }
        // the jog speed lowered mid-segment: at once, never above it
        j.set_speed(0.05).unwrap();
        assert!(j.press_target(1, on0(0.02)).unwrap());
        let g = goal(j.tick(0.01, &last, &last));
        assert!((g[0] - last[0] - 0.0005).abs() < 1e-12, "{g:?}");
        last = g;
        j.set_speed(0.5).unwrap();
        // a new hold's first target, even a near one: the jog speed again
        assert!(j.press_target(2, on0(0.02)).unwrap());
        let g = goal(j.tick(0.01, &last, &last));
        assert!((g[0] - last[0] - 0.005).abs() < 1e-12, "{g:?}");
    }

    // Two moves with no tick between (a batch of requests): paced as the
    // first, not at the jog speed.
    #[test]
    fn two_moves_between_ticks_keep_the_pace() {
        let mut j = jog();
        let last = vec![0.0; 6];
        assert!(j.press_target(1, on0(0.0)).unwrap());
        for _ in 0..10 {
            assert_eq!(j.tick(0.01, &last, &last), JogStep::Idle);
        }
        assert!(j.press_target(1, on0(0.01)).unwrap());
        assert!(j.press_target(1, on0(0.015)).unwrap());
        let g = goal(j.tick(0.01, &last, &last));
        assert!((g[0] - 0.015 / 0.15 * 0.01).abs() < 1e-12, "{g:?}");
    }

    // A target moved after a pause is paced over at most the heartbeat (it
    // does not crawl for having waited); one moved far is never faster than
    // the jog speed.
    #[test]
    fn a_moved_target_after_a_pause_or_far_away() {
        let mut j = jog();
        let mut last = vec![0.0; 6];
        for k in 0..100 {
            if k % 10 == 0 {
                assert!(j.press_target(1, on0(0.0)).unwrap());
            }
            assert_eq!(j.tick(0.01, &last, &last), JogStep::Idle);
        }
        // 1 s still; paced over 0.25 s × 1.5
        assert!(j.press_target(1, on0(0.03)).unwrap());
        let g = goal(j.tick(0.01, &last, &last));
        assert!((g[0] - 0.03 / 0.375 * 0.01).abs() < 1e-12, "{g:?}");
        last = g;
        assert!(j.press_target(1, on0(1.0)).unwrap());
        let g = goal(j.tick(0.01, &last, &last));
        assert!((g[0] - last[0] - 0.005).abs() < 1e-12, "{g:?}");
    }

    // Every joint named heads for its target on one straight line: the one
    // farthest off at the speed, the others in proportion; all arrive
    // together, exactly; joints not named keep their last goals.
    #[test]
    fn a_target_is_reached_on_one_straight_line() {
        let mut j = jog();
        let start = [0.0, 0.0, 0.3, 0.0, 0.0, 0.5];
        let target = [Some(1.0), Some(-0.5), None, Some(0.0), Some(0.25), None];
        let sent = run_to(&mut j, 1, &target, &start, 0.05);
        // 1.0 rad at 0.5 rad/s in 0.05 s steps
        assert_eq!(sent.len(), 40);
        for g in &sent {
            let k = g[0];
            assert!((g[1] + 0.5 * k).abs() < 1e-12, "{g:?}");
            assert!((g[4] - 0.25 * k).abs() < 1e-12, "{g:?}");
            assert_eq!((g[2], g[3], g[5]), (0.3, 0.0, 0.5));
        }
        for w in sent.windows(2) {
            assert!(
                w[1][0] - w[0][0] <= 0.5 * 0.05 + 1e-12,
                "faster than the speed"
            );
        }
        assert_eq!(sent.last().unwrap(), &vec![1.0, -0.5, 0.3, 0.0, 0.25, 0.5]);
        assert_eq!(j.arrived(sent.last().unwrap()), Some(true));
        assert_eq!(j.arrived(&start), Some(false));
        assert_eq!(j.jogging(), None);
    }

    // At the target already: nothing is sent; a joint press has no target.
    #[test]
    fn a_target_already_reached_sends_nothing() {
        let mut j = jog();
        let at = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let target: Vec<_> = at.iter().map(|&x| Some(x)).collect();
        assert_eq!(j.press_target(1, target), Ok(true));
        assert_eq!(j.tick(0.01, &at, &at), JogStep::Idle);
        j.press(2, 0, 1).unwrap();
        assert_eq!(j.target(), None);
        assert_eq!(j.arrived(&at), None);
    }

    // A "go to" is hold-to-run like a jog: it dies without its heartbeat, and
    // stops where it is let go; a late press of it is ignored.
    #[test]
    fn a_target_stops_where_it_is_let_go() {
        let mut j = jog();
        let last = [0.0; 6];
        let target = vec![Some(1.0); 6];
        j.press_target(1, target.clone()).unwrap();
        let g = goal(j.tick(0.05, &last, &last));
        j.release(1);
        assert_eq!(j.tick(0.05, &g, &g), JogStep::Idle);
        assert_eq!(j.press_target(1, target.clone()), Ok(false));
        j.press_target(2, target.clone()).unwrap();
        assert_eq!(j.tick(0.3, &g, &g), JogStep::Idle, "no heartbeat for 0.3 s");
        assert_eq!(j.target(), None);
        assert_eq!(j.press_target(2, target), Ok(false));
    }

    // A renewed press may change the target (a drag): the line runs from the
    // last goal to the new target.
    #[test]
    fn a_renewed_press_may_move_the_target() {
        let mut j = jog();
        let last = [0.0; 6];
        let mut target = vec![None; 6];
        target[0] = Some(1.0);
        j.press_target(1, target.clone()).unwrap();
        let g = goal(j.tick(0.05, &last, &last));
        target[0] = Some(-1.0);
        j.press_target(1, target).unwrap();
        let g2 = goal(j.tick(0.05, &g, &g));
        assert!((g2[0] - (g[0] - 0.025)).abs() < 1e-12, "{g:?} {g2:?}");
    }

    // A joint that does not follow latches a "go to" as it does a jog.
    #[test]
    fn a_target_whose_joint_does_not_follow_latches() {
        let mut j = jog();
        let last = [0.0; 6];
        j.press_target(1, vec![Some(1.0); 6]).unwrap();
        let mut stuck = last;
        stuck[3] = -0.2;
        assert!(matches!(j.tick(0.01, &last, &stuck), JogStep::Latch(_)));
        assert_eq!(j.target(), None);
        let e = j.press_target(2, vec![Some(1.0); 6]).unwrap_err();
        assert!(e.contains("clear it first"), "{e}");
        assert_eq!(j.over(), 2, "a refused hold is over");
    }

    #[test]
    fn refuses_what_is_not_a_pose() {
        let mut j = jog();
        assert!(j.press_target(1, vec![Some(0.0); 5]).is_err());
        assert!(j.press_target(2, vec![Some(f64::NAN); 6]).is_err());
        assert!(j.press_target(3, vec![Some(f64::INFINITY); 6]).is_err());
        assert!(j.press_target(4, vec![None; 6]).is_err());
        assert_eq!(j.target(), None);
    }

    #[test]
    fn a_newer_hold_replaces_the_held_one() {
        let mut j = jog();
        let last = [0.0; 6];
        j.press(1, 0, 1).unwrap();
        j.press(2, 4, -1).unwrap();
        let g = goal(j.tick(0.01, &last, &last));
        assert_eq!(g[0], 0.0);
        assert!(g[4] < 0.0);
    }

    // Requests can overtake each other: a press of a hold let go, or older
    // than the one held, is ignored and answered false.
    #[test]
    fn a_late_press_is_ignored() {
        let mut j = jog();
        let last = [0.0; 6];
        j.press(1, 0, 1).unwrap();
        j.release(1);
        assert_eq!(j.press(1, 0, 1), Ok(false), "its release came first");
        assert_eq!(j.tick(0.01, &last, &last), JogStep::Idle);
        j.press(3, 4, 1).unwrap();
        assert_eq!(j.press(2, 0, 1), Ok(false), "older than the one held");
        assert_eq!(j.jogging(), Some((4, 1)));
        // a release of an older hold leaves the newer one
        j.release(2);
        assert_eq!(j.jogging(), Some((4, 1)));
        j.release(3);
        assert_eq!(j.jogging(), None);
        // a release that overtook its own press
        j.release(5);
        assert_eq!(j.press(5, 0, 1), Ok(false));
        assert_eq!(j.press(4, 0, 1), Ok(false));
        assert_eq!(j.press(6, 0, 1), Ok(true));
    }

    // A press not renewed dies after the heartbeat, and its hold is over;
    // renewed, it carries on.
    #[test]
    fn a_press_dies_without_a_heartbeat() {
        let mut j = jog();
        let last = [0.0; 6];
        j.press(1, 1, 1).unwrap();
        // ticks of 0.05 s: alive through 0.25 s, gone after
        for k in 1..=5 {
            assert!(
                matches!(j.tick(0.05, &last, &last), JogStep::Goal(_)),
                "tick {k}"
            );
        }
        assert_eq!(j.tick(0.05, &last, &last), JogStep::Idle);
        assert_eq!(j.jogging(), None);
        assert_eq!(
            j.press(1, 1, 1),
            Ok(false),
            "a heartbeat that came back late"
        );
        // renewed every tick, it never dies
        j.press(2, 1, 1).unwrap();
        for _ in 0..50 {
            assert!(matches!(j.tick(0.05, &last, &last), JogStep::Goal(_)));
            assert_eq!(j.press(2, 1, 1), Ok(true));
        }
    }

    // A slow tick steps at most max_dt (no jump), but its whole time counts
    // toward the heartbeat: a stall longer than it ends the press, as does a
    // dt that is not a time; a negative one moves nothing.
    #[test]
    fn a_long_or_bad_tick_steps_little_and_ages_the_press_fully() {
        let mut j = jog();
        let last = [0.0; 6];
        j.press(1, 0, 1).unwrap();
        let g = goal(j.tick(0.1, &last, &last));
        assert!((g[0] - 0.5 * 0.05).abs() < 1e-12, "clamped step: {g:?}");
        assert_eq!(goal(j.tick(0.1, &last, &last))[0], 0.5 * 0.05);
        // 0.3 s have passed, past the 0.25 s heartbeat
        assert_eq!(j.tick(0.1, &last, &last), JogStep::Idle);
        j.press(2, 0, 1).unwrap();
        assert_eq!(j.tick(5.0, &last, &last), JogStep::Idle, "a 5 s stall");
        assert_eq!(j.press(2, 0, 1), Ok(false));
        for bad in [f64::NAN, f64::INFINITY] {
            j.press(3, 0, 1).unwrap();
            assert_eq!(j.tick(bad, &last, &last), JogStep::Idle, "{bad}");
            j.release(3);
        }
        j.press(4, 0, 1).unwrap();
        assert_eq!(goal(j.tick(-1.0, &last, &last)), last.to_vec());
    }

    // Stop ends the hold for good: its heartbeats, still coming, do not
    // restart it.
    #[test]
    fn release_and_stop_end_the_jog() {
        let mut j = jog();
        let last = [0.0; 6];
        j.press(1, 3, 1).unwrap();
        j.release(1);
        assert_eq!(j.tick(0.01, &last, &last), JogStep::Idle);
        j.press(2, 3, 1).unwrap();
        j.stop();
        assert_eq!(j.tick(0.01, &last, &last), JogStep::Idle);
        assert_eq!(j.jogging(), None);
        assert_eq!(j.press(2, 3, 1), Ok(false));
        assert_eq!(j.press(3, 3, 1), Ok(true));
    }

    // A joint that does not follow latches once; presses are refused until
    // cleared, and clearing resumes nothing, not even the hold that was on.
    #[test]
    fn a_joint_that_does_not_follow_latches() {
        let mut j = jog();
        let last = [0.0, 0.5, 0.0, 0.0, 0.0, 0.0];
        let blocked = [0.0, 0.35, 0.0, 0.0, 0.0, 0.0];
        j.press(1, 1, 1).unwrap();
        let JogStep::Latch(why) = j.tick(0.01, &last, &blocked) else {
            panic!("no latch");
        };
        assert!(why.contains("joint 2") && why.contains("8.6°"), "{why}");
        assert_eq!(j.latched(), Some(why.as_str()));
        assert_eq!(j.jogging(), None, "the press died");
        assert_eq!(
            j.tick(0.01, &last, &blocked),
            JogStep::Idle,
            "reported once"
        );
        assert!(j.press(2, 1, 1).unwrap_err().contains("clear it first"));
        j.clear();
        assert_eq!(j.latched(), None);
        assert_eq!(
            j.press(2, 1, 1),
            Ok(false),
            "a hold refused while latched is over"
        );
        assert_eq!(j.press(1, 1, 1), Ok(false), "the hold that latched is over");
        assert_eq!(j.tick(0.01, &last, &last), JogStep::Idle, "nothing resumes");
        j.press(3, 1, 1).unwrap();
        assert!(matches!(j.tick(0.01, &last, &last), JogStep::Goal(_)));
    }

    // The lag is against the goal clamped to the calibrated range: a joint held
    // past it sits at the edge, which is no lag.
    #[test]
    fn a_goal_past_the_range_lags_only_from_its_edge() {
        let mut j = jog();
        let mut last = [0.0; 6];
        last[1] = 2.0;
        let mut at_edge = [0.0; 6];
        at_edge[1] = 1.8;
        assert_eq!(j.tick(0.01, &last, &at_edge), JogStep::Idle);
        at_edge[1] = 1.65;
        assert!(matches!(j.tick(0.01, &last, &at_edge), JogStep::Latch(_)));
    }

    #[test]
    fn a_bad_reading_latches_and_an_unwatched_joint_does_not() {
        let mut j = jog();
        let last = [0.0; 6];
        let mut bad = [0.0; 6];
        bad[3] = f64::NAN;
        assert!(matches!(j.tick(0.01, &last, &bad), JogStep::Latch(_)));
        let mut j = jog();
        assert!(matches!(j.tick(0.01, &last, &[0.0; 5]), JogStep::Latch(_)));
        let mut params = jog().params;
        params.lag_limit[5] = None;
        let mut j = Jog::new(params, vec![HARD; 6], 0.5).unwrap();
        let mut gripping = [0.0; 6];
        gripping[5] = 1.0;
        assert_eq!(j.tick(0.01, &last, &gripping), JogStep::Idle);
    }

    #[test]
    fn refuses_what_is_not_a_jog() {
        let mut j = jog();
        assert!(j.press(1, 6, 1).is_err());
        assert!(j.press(2, 0, 0).is_err());
        assert!(j.press(3, 0, 2).is_err());
        for bad in [0.0, -0.5, f64::NAN, f64::INFINITY] {
            assert!(j.set_speed(bad).is_err(), "{bad}");
        }
        let p = |hb: f64, dt: f64, lag: f64| JogParams {
            heartbeat: hb,
            max_dt: dt,
            lag_limit: vec![Some(lag); 6],
        };
        for (hb, dt, lag) in [
            (0.0, 0.05, 0.1),
            (0.25, 0.0, 0.1),
            (0.25, 0.05, 0.0),
            (f64::NAN, 0.05, 0.1),
            (0.25, 0.05, f64::NAN),
        ] {
            assert!(
                Jog::new(p(hb, dt, lag), vec![HARD; 6], 0.5).is_err(),
                "{hb} {dt} {lag}"
            );
        }
        assert!(Jog::new(p(0.25, 0.05, 0.1), vec![HARD; 5], 0.5).is_err());
        assert!(Jog::new(p(0.25, 0.05, 0.1), vec![(1.0, -1.0); 6], 0.5).is_err());
        assert!(Jog::new(p(0.25, 0.05, 0.1), vec![HARD; 6], 0.0).is_err());
    }

    // ===== runs =====

    const DT: f64 = 0.02;

    /// Five poses 20 ms apart: the first three joints along a bent path (the
    /// fastest step 0.1 rad, so 5 rad/s at its own timing), the rest still,
    /// the gripper at 0.2.
    fn plan() -> Vec<Vec<f64>> {
        vec![
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.2],
            vec![0.05, -0.02, 0.0, 0.0, 0.0, 0.2],
            vec![0.15, -0.06, 0.01, 0.0, 0.0, 0.2],
            vec![0.25, -0.06, 0.05, 0.0, 0.0, 0.2],
            vec![0.30, -0.03, 0.05, 0.0, 0.0, 0.2],
        ]
    }

    const ARM: [bool; 6] = [true, true, true, true, true, false];

    fn loaded() -> Jog {
        let mut j = jog();
        j.load(9, plan(), DT, ARM.to_vec(), &[HARD; 6]).unwrap();
        j
    }

    /// Whether `q` lies on the plan's path (straight between its poses), on
    /// every joint.
    fn on_path(q: &[f64]) -> bool {
        plan().windows(2).any(|w| {
            let (a, b) = (&w[0], &w[1]);
            let (k, d) = (0..6)
                .map(|i| (i, b[i] - a[i]))
                .fold(
                    (0, 0.0f64),
                    |m, (i, d)| if d.abs() > m.1.abs() { (i, d) } else { m },
                );
            let f = (q[k] - a[k]) / d;
            (-1e-12..=1.0 + 1e-12).contains(&f)
                && (0..6).all(|i| (a[i] + (b[i] - a[i]) * f - q[i]).abs() < 1e-9)
        })
    }

    /// Hold run `id` from `last` (the gate passing every goal) until it sends
    /// nothing more; every goal sent, in order.
    fn run_on(j: &mut Jog, hold: u64, last: &[f64], dt: f64) -> Vec<Vec<f64>> {
        let mut last = last.to_vec();
        let mut sent = Vec::new();
        for _ in 0..100_000 {
            assert_eq!(j.press_run(hold, 9, &last, &last), Ok(true));
            match j.tick(dt, &last, &last) {
                JogStep::Goal(g) => {
                    last = g.clone();
                    sent.push(g);
                }
                JogStep::Idle => return sent,
                other => panic!("{other:?}"),
            }
        }
        panic!("never ended");
    }

    fn fastest(a: &[f64], b: &[f64]) -> f64 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (y - x).abs())
            .fold(0.0, f64::max)
    }

    // Every goal is on the plan's path; the fastest joint goes at the jog
    // speed, never faster, so the run takes the plan's time × 5 rad/s ÷ the
    // speed; it ends at the plan's last pose, and then sends nothing.
    #[test]
    fn a_run_keeps_to_the_plans_path_at_the_speed() {
        let mut j = loaded(); // 0.5 rad/s
        let p = plan();
        let sent = run_on(&mut j, 1, &p[0], 0.01);
        let mut prev = p[0].clone();
        for g in &sent {
            assert!(on_path(g), "off the path: {g:?}");
            assert!(
                fastest(&prev, g) <= 0.5 * 0.01 + 1e-12,
                "too fast: {prev:?} -> {g:?}"
            );
            prev = g.clone();
        }
        assert_eq!(sent.last().unwrap(), &p[4]);
        // 0.08 s at 5 rad/s, at 0.5 rad/s: 0.8 s, 80 ticks of 10 ms
        assert!((79..=81).contains(&sent.len()), "{} ticks", sent.len());
        let r = j.run().unwrap();
        assert!((r.t - r.duration).abs() < 1e-12 && (r.duration - 0.08).abs() < 1e-12);
        assert!((r.peak - 5.0).abs() < 1e-9, "peak {}", r.peak);
        assert_eq!(j.tick(0.01, &p[4], &p[4]), JogStep::Idle);
    }

    // Never faster than the plan's own timing, however high the speed.
    #[test]
    fn a_run_is_never_faster_than_its_plan() {
        let mut j = loaded();
        j.set_speed(100.0).unwrap();
        let sent = run_on(&mut j, 1, &plan()[0], 0.01);
        assert!(
            (8..=9).contains(&sent.len()),
            "{} ticks for 0.08 s",
            sent.len()
        );
    }

    // A long tick (a stalled loop, inside the heartbeat) moves the plan's
    // clock by max_dt at most: no jump.
    #[test]
    fn a_long_tick_runs_no_further_than_max_dt() {
        let mut j = loaded();
        let p = plan();
        j.press_run(1, 9, &p[0], &p[0]).unwrap();
        let g = goal(j.tick(0.2, &p[0], &p[0]));
        // max_dt 0.05 s at rate 0.1: 0.005 s along, a quarter of the first
        // step (joint 1, 0.05 rad)
        assert!((j.run().unwrap().t - 0.005).abs() < 1e-12);
        assert!((fastest(&p[0], &g) - 0.0125).abs() < 1e-12);
        assert!(on_path(&g));
    }

    // The arm goes straight from one goal to the next. A tick long enough to
    // pass one of the plan's poses where it bends stops there: the line from
    // goal to goal never cuts the bend, off the path checked for collisions.
    // Every goal-to-goal line lies on the path, and every bend is a goal.
    #[test]
    fn a_run_never_cuts_a_bend_of_its_plan() {
        let p = plan();
        // a tick passing one pose, and one passing two (max_dt)
        for tick in [0.03, 0.05] {
            let mut j = loaded();
            j.set_speed(100.0).unwrap(); // the plan's own timing
            let sent = run_on(&mut j, 1, &p[0], tick);
            let mut prev = p[0].clone();
            for g in &sent {
                for f in [0.25, 0.5, 0.75] {
                    let q: Vec<f64> = prev.iter().zip(g).map(|(a, b)| a + (b - a) * f).collect();
                    assert!(
                        on_path(&q),
                        "tick {tick}: {prev:?} -> {g:?} leaves the path"
                    );
                }
                assert!(
                    fastest(&prev, g) <= 5.0 * tick + 1e-12,
                    "tick {tick}: faster than the plan: {prev:?} -> {g:?}"
                );
                prev = g.clone();
            }
            for (k, bend) in p.iter().enumerate().take(4).skip(1) {
                assert!(
                    sent.contains(bend),
                    "tick {tick}: bend {k} not a goal: {sent:?}"
                );
            }
            assert_eq!(sent.last().unwrap(), &p[4]);
        }
    }

    // A plan that does not bend (a straight line, or a curve within a tenth of
    // a degree of the line) is not slowed: a step goes past its poses.
    #[test]
    fn a_straight_plan_is_not_stopped_at_its_poses() {
        let line = |k: f64, off: f64| vec![0.05 * k, -0.02 * k, 0.01 * k + off, 0.0, 0.0, 0.2];
        for off in [0.0, 0.0005] {
            let mut j = jog();
            let poses: Vec<Vec<f64>> = (0..5)
                .map(|k| line(k as f64, if k == 2 { off } else { 0.0 }))
                .collect();
            j.load(9, poses.clone(), DT, ARM.to_vec(), &[HARD; 6])
                .unwrap();
            j.set_speed(100.0).unwrap();
            let sent = run_on(&mut j, 1, &poses[0], 0.05);
            // 0.08 s of plan at its own timing in steps of 0.05 s: two
            assert_eq!(sent.len(), 2, "off {off}: {sent:?}");
            assert_eq!(sent.last().unwrap(), &poses[4]);
        }
        // a tenth of a degree is the line: 0.0005 rad (0.03°) is well within it
    }

    // Plans are checked for collisions side by side, so one can land after a
    // later one: it never takes the later one's place.
    #[test]
    fn an_older_plan_never_replaces_a_newer_one() {
        let mut j = loaded(); // plan 9
        let e = j.load(8, plan(), DT, ARM.to_vec(), &[HARD; 6]).unwrap_err();
        assert!(e.contains("plan 8 came after a newer one"), "{e}");
        assert_eq!(j.run().unwrap().id, 9);
        j.load(10, plan(), DT, ARM.to_vec(), &[HARD; 6]).unwrap();
        assert_eq!(j.run().unwrap().id, 10);
    }

    // A speed change mid-run sets the next tick's pace.
    #[test]
    fn a_speed_change_takes_hold_mid_run() {
        let mut j = loaded();
        let p = plan();
        j.press_run(1, 9, &p[0], &p[0]).unwrap();
        let g = goal(j.tick(0.01, &p[0], &p[0]));
        let t1 = j.run().unwrap().t;
        j.set_speed(0.25).unwrap();
        j.press_run(1, 9, &g, &g).unwrap();
        goal(j.tick(0.01, &g, &g));
        let t2 = j.run().unwrap().t;
        assert!((t1 - 0.001).abs() < 1e-12 && (t2 - t1 - 0.0005).abs() < 1e-12);
    }

    // Started up to 2° off the plan's start, the arm first goes onto it on a
    // straight line at the speed, the plan's clock standing; then on along.
    #[test]
    fn a_run_goes_onto_the_path_before_along_it() {
        let mut j = loaded();
        let p = plan();
        let mut off = p[0].clone();
        off[1] += 1.5f64.to_radians();
        j.press_run(1, 9, &off, &off).unwrap();
        let g = goal(j.tick(0.01, &off, &off));
        assert_eq!(j.run().unwrap().t, 0.0);
        assert!((g[1] - (off[1] - 0.005)).abs() < 1e-12 && g[0] == p[0][0]);
        let sent = run_on(&mut j, 1, &g, 0.01);
        let first = sent.iter().position(|g| j_on_start(g)).unwrap();
        assert!(sent[first + 1..].iter().all(|g| on_path(g)));
        assert_eq!(sent.last().unwrap(), &p[4]);
    }

    fn j_on_start(g: &[f64]) -> bool {
        fastest(g, &plan()[0]) < 1e-12
    }

    // A goal the gate cut short: the clock waits while the arm goes back
    // onto the path where it stands, so nothing runs ahead.
    #[test]
    fn the_clock_waits_for_a_goal_cut_short() {
        let mut j = loaded();
        let p = plan();
        j.press_run(1, 9, &p[0], &p[0]).unwrap();
        let mut g = goal(j.tick(0.01, &p[0], &p[0]));
        let t = j.run().unwrap().t;
        let want = g.clone();
        g[0] -= 0.002; // the gate held joint 1 back
        j.press_run(1, 9, &g, &g).unwrap();
        let back = goal(j.tick(0.01, &g, &g));
        assert_eq!(j.run().unwrap().t, t);
        assert!(fastest(&back, &want) < 1e-12, "{back:?} != {want:?}");
    }

    // Let go, the arm stops on the path; held again (a new hold) it goes on
    // from there, if the arm is still within 2° of it; else it is refused
    // (the session then ends the hold).
    #[test]
    fn let_go_and_hold_again_goes_on_from_there() {
        let mut j = loaded();
        let p = plan();
        j.press_run(1, 9, &p[0], &p[0]).unwrap();
        let mut last = p[0].clone();
        for _ in 0..30 {
            j.press_run(1, 9, &last, &last).unwrap();
            last = goal(j.tick(0.01, &last, &last));
        }
        j.release(1);
        assert!(!j.run().unwrap().running);
        assert_eq!(j.tick(0.01, &last, &last), JogStep::Idle);
        let t = j.run().unwrap().t;
        assert!(t > 0.0);
        // moved 3° off it (a jog, a hand): refused
        let mut moved = last.clone();
        moved[2] += 3f64.to_radians();
        let e = j.press_run(2, 9, &moved, &moved).unwrap_err();
        assert!(
            e.contains("left the plan's path") && e.contains("joint 3"),
            "{e}"
        );
        // going on, the gripper (not driven) is checked by its reading
        let mut grip = last.clone();
        grip[5] += 3f64.to_radians();
        let e = j.press_run(3, 9, &last, &grip).unwrap_err();
        assert!(e.contains("joint 6"), "{e}");
        // and a driven joint by its goal, where the run left it: a reading
        // 3° behind (the arm lagging at speed), the gripper's goal 3° off,
        // and it goes on from there
        let mut goals = last.clone();
        goals[5] = grip[5];
        assert_eq!(j.press_run(4, 9, &goals, &moved), Ok(true));
        let g = goal(j.tick(0.01, &last, &last));
        assert!(j.run().unwrap().t > t && on_path(&g));
    }

    // What the UI says before a press is what a press would be told, from
    // the same check: a driven joint going on from its goal (a reading
    // sagging 6° behind it, under the lag latch, is no reason), the first
    // joint off named, nothing while held, done, or with no plan.
    #[test]
    fn the_run_said_before_a_press_is_what_a_press_is_told() {
        let mut j = loaded();
        let p = plan();
        let mut off = p[0].clone();
        off[0] += 3f64.to_radians();
        off[1] += 8f64.to_radians();
        let said = j.run_off(&off, &off).unwrap();
        assert_eq!(
            said,
            "the arm is not at the plan's start (joint 1 is 3.0° off it): plan from where it is"
        );
        assert_eq!(j.press_run(1, 9, &off, &off), Err(said));
        assert_eq!(j.run_off(&p[0], &p[0]), None);
        j.press_run(2, 9, &p[0], &p[0]).unwrap();
        let mut last = p[0].clone();
        for _ in 0..30 {
            j.press_run(2, 9, &last, &last).unwrap();
            // held: nothing to say
            assert_eq!(j.run_off(&last, &off), None);
            last = goal(j.tick(0.01, &last, &last));
        }
        j.release(2);
        // the reading sags 6° behind the goal the run left on the path
        let mut sag = last.clone();
        sag[1] -= 6f64.to_radians();
        assert_eq!(j.run_off(&last, &sag), None);
        assert_eq!(j.press_run(3, 9, &last, &sag), Ok(true));
        j.release(3);
        // the goal moved off it (Go home): said, as a press is told
        let mut home = last.clone();
        home[0] -= 35f64.to_radians();
        let said = j.run_off(&home, &home).unwrap();
        assert!(
            said.starts_with("the arm left the plan's path (joint 1 is 35.0° off it)"),
            "{said}"
        );
        assert_eq!(j.press_run(4, 9, &home, &home), Err(said));
        // lengths that do not fit: nothing said (a press says why)
        assert_eq!(j.run_off(&home[..3], &home), None);
        // run to its end: the Run bar says done, not this
        let mut q = last.clone();
        while j.run().unwrap().t < j.run().unwrap().duration {
            j.press_run(5, 9, &q, &q).unwrap();
            q = goal(j.tick(0.01, &q, &q));
        }
        j.release(5);
        assert_eq!(j.run_off(&home, &home), None);
        // no plan
        assert_eq!(jog().run_off(&p[0], &p[0]), None);
    }

    // A run starts only within 2° of the plan's start: a joint it drives by its
    // reading (a plan made from there) or by where it was sent (the way there: a
    // real arm rests a few degrees below that, however often it goes there again),
    // the others by their reading. A renewed hold is not checked again.
    #[test]
    fn a_run_starts_only_at_the_plans_start() {
        let mut j = loaded();
        let p = plan();
        let mut off = p[0].clone();
        off[0] += 2.5f64.to_radians();
        let e = j.press_run(1, 9, &off, &off).unwrap_err();
        assert!(
            e.contains("not at the plan's start") && e.contains("joint 1"),
            "{e}"
        );
        let mut grip = p[0].clone();
        grip[5] += 3f64.to_radians();
        assert!(j
            .press_run(2, 9, &p[0], &grip)
            .unwrap_err()
            .contains("joint 6"));
        // sent there, and resting 4° below: it goes
        let mut sag = p[0].clone();
        sag[1] -= 4f64.to_radians();
        assert_eq!(j.run_off(&p[0], &sag), None);
        assert_eq!(j.press_run(30, 9, &p[0], &sag), Ok(true));
        j.release(30);
        // but on its way there still, whatever took it there: not yet, until it has
        // had the time to arrive. Nor through the start, on its way elsewhere
        let mut away = p[0].clone();
        away[1] += 4f64.to_radians();
        for (hold, sent, read) in [(1, &p[0], &sag), (3, &away, &p[0])] {
            let mut j = loaded();
            let mut came = sent.clone();
            came[1] -= 1f64.to_radians();
            j.tick(0.01, &came, read);
            j.tick(0.01, sent, read);
            assert_eq!(j.press_run(hold, 9, sent, read), Err(COMING.into()));
            // (there already, by goal and reading: at once)
            assert_eq!(j.press_run(hold + 1, 9, &p[0], &p[0]), Ok(true));
            j.release(hold + 1);
            for _ in 0..=(LAG_S / 0.01) as usize {
                j.tick(0.01, sent, read);
            }
            assert_eq!(j.press_run(hold + 2, 9, sent, read), Ok(true));
        }
        let mut j = loaded();
        // the goals 2.5° and 3° off, the reading on the plan: it goes
        let mut goals = off.clone();
        goals[5] = grip[5];
        assert_eq!(j.press_run(3, 9, &goals, &p[0]), Ok(true));
        // renewed: not checked again
        assert_eq!(j.press_run(3, 9, &off, &off), Ok(true));
        // a joint whose reading is not a number is not within anything
        let mut nan = p[0].clone();
        nan[5] = f64::NAN;
        j.release(3);
        assert!(j.press_run(4, 9, &p[0], &nan).is_err());
        let mut nan = p[0].clone();
        nan[0] = f64::NAN;
        assert!(j.press_run(5, 9, &p[0], &nan).is_err());
    }

    // Run to its end, a plan takes no new hold; loading it again starts over.
    #[test]
    fn a_run_at_its_end_is_over_until_loaded_again() {
        let mut j = loaded();
        let p = plan();
        run_on(&mut j, 1, &p[0], 0.01);
        j.release(1);
        assert!(j
            .press_run(2, 9, &p[4], &p[4])
            .unwrap_err()
            .contains("run to its end"));
        j.load(9, plan(), DT, ARM.to_vec(), &[HARD; 6]).unwrap();
        assert_eq!(j.run().unwrap().t, 0.0);
        assert_eq!(j.press_run(3, 9, &p[0], &p[0]), Ok(true));
    }

    // The plan a run led to is loaded by itself: never into the hold that ran, and
    // that hold, let go of or lost, does not start it, however late a press of it
    // comes in.
    #[test]
    fn a_hold_that_ran_a_plan_to_its_end_starts_no_other() {
        let next = |j: &mut Jog| j.load(10, plan(), DT, ARM.to_vec(), &[HARD; 6]);
        let p = plan();
        for lost in [false, true] {
            let mut j = loaded();
            run_on(&mut j, 1, &p[0], 0.01);
            assert!(j.run().unwrap().running);
            assert!(next(&mut j).unwrap_err().contains("let go first"));
            if lost {
                while j.run().unwrap().running {
                    assert_eq!(j.tick(0.05, &p[4], &p[4]), JogStep::Idle);
                }
            } else {
                j.release(1);
            }
            next(&mut j).unwrap();
            assert_eq!(j.press_run(1, 10, &p[0], &p[0]), Ok(false));
            assert_eq!(j.tick(0.01, &p[0], &p[0]), JogStep::Idle);
            assert_eq!(j.press_run(2, 10, &p[0], &p[0]), Ok(true));
        }
    }

    // A latch ends the run's press and keeps its place; another plan's id,
    // or none loaded, is refused.
    #[test]
    fn a_latch_ends_the_run_and_a_wrong_plan_is_refused() {
        let mut j = jog();
        let p = plan();
        assert!(j
            .press_run(1, 9, &p[0], &p[0])
            .unwrap_err()
            .contains("not loaded"));
        j.load(9, plan(), DT, ARM.to_vec(), &[HARD; 6]).unwrap();
        assert!(j
            .press_run(2, 8, &p[0], &p[0])
            .unwrap_err()
            .contains("not loaded"));
        j.press_run(3, 9, &p[0], &p[0]).unwrap();
        let g = goal(j.tick(0.01, &p[0], &p[0]));
        let t = j.run().unwrap().t;
        let mut sagged = g.clone();
        sagged[0] -= 0.2;
        assert!(matches!(j.tick(0.01, &g, &sagged), JogStep::Latch(_)));
        let r = j.run().unwrap();
        assert!(!r.running && r.t == t);
    }

    // With no grip set, a gripper is a joint like any: it stops on something, its
    // goal goes on, and past the lag limit the run latches, joint 6 named; the
    // arm joints, on their path, never did.
    #[test]
    fn a_driven_gripper_that_stops_on_something_latches_the_run() {
        let mut j = jog();
        let close: Vec<Vec<f64>> = (0..30)
            .map(|k| vec![0.01 * k as f64, 0.0, 0.0, 0.0, 0.0, 0.2 - 0.02 * k as f64])
            .collect();
        j.load(9, close.clone(), DT, vec![true; 6], &[HARD; 6])
            .unwrap();
        j.press_run(1, 9, &close[0], &close[0]).unwrap();
        let mut sent = close[0].clone();
        for k in 0..2000 {
            if k % 10 == 0 {
                j.press_run(1, 9, &sent, &sent).unwrap();
            }
            // the arm follows; the gripper is stopped where it closed on it
            let mut read = sent.clone();
            read[5] = 0.18;
            match j.tick(0.01, &sent, &read) {
                JogStep::Latch(why) => {
                    assert!(why.contains("joint 6"), "{why}");
                    assert!(!j.run().unwrap().running);
                    // the row that latched it is in its log: the report's
                    // largest gap is the one that stopped it
                    let log = j.run_log(9).unwrap();
                    let n = log.rows();
                    assert_eq!(log.goal[(n - 1) * 6..n * 6], sent[..]);
                    assert_eq!(log.measured[(n - 1) * 6 + 5], 0.18);
                    let gap = (sent[5] - 0.18).abs();
                    assert!(gap > 0.1, "{gap}");
                    return;
                }
                step => {
                    if let JogStep::Goal(g) = step {
                        sent = g;
                    }
                }
            }
        }
        panic!("a stopped gripper never latched the run");
    }

    const G: usize = 5;

    fn grips(lead_deg: f64) -> Jog {
        let mut j = jog();
        let lead = lead_deg.to_radians();
        j.set_grip(Grip { joint: G, lead }).unwrap();
        j
    }

    /// The gripper closes from 0.6 to 0 rad, then the pan turns 0.3 rad with it
    /// closed, then it opens again: 20 ms a pose.
    fn pick() -> Vec<Vec<f64>> {
        let pose = |pan: f64, grip: f64| vec![pan, 0.0, 0.0, 0.0, 0.0, grip];
        let mut p: Vec<_> = (0..=30)
            .map(|k| pose(0.0, 0.6 - 0.02 * f64::from(k)))
            .collect();
        p.extend((1..=15).map(|k| pose(0.02 * f64::from(k), 0.0)));
        p.extend((1..=30).map(|k| pose(0.3, 0.02 * f64::from(k))));
        p
    }

    /// The arm on the way of a run: the joints where they are sent, the gripper
    /// going after its goal at `v` rad/s, and no lower than `thing`.
    struct Rig {
        sent: Vec<f64>,
        read: Vec<f64>,
        v: f64,
        thing: f64,
    }

    impl Rig {
        fn at(q: &[f64], v: f64, thing: f64) -> Self {
            Rig {
                sent: q.to_vec(),
                read: q.to_vec(),
                v,
                thing,
            }
        }

        /// One tick of 10 ms with hold `hold` pressed; what was asked for.
        fn tick(&mut self, j: &mut Jog, hold: u64) -> Result<Vec<f64>, String> {
            assert_eq!(j.press_run(hold, 9, &self.sent, &self.read), Ok(true));
            self.free(j)
        }

        /// One tick with nothing pressed anew.
        fn free(&mut self, j: &mut Jog) -> Result<Vec<f64>, String> {
            let asked = match j.tick(0.01, &self.sent, &self.read) {
                JogStep::Goal(g) => {
                    self.sent = g.clone();
                    g
                }
                JogStep::Lead { goal, asked } => {
                    self.sent = goal;
                    asked
                }
                JogStep::Idle => self.sent.clone(),
                JogStep::Latch(why) => return Err(why),
            };
            let g =
                self.read[G] + (self.sent[G] - self.read[G]).clamp(-self.v * 0.01, self.v * 0.01);
            self.read = self.sent.clone();
            self.read[G] = g.max(self.thing);
            Ok(asked)
        }
    }

    fn picking(lead_deg: f64) -> Jog {
        let mut j = grips(lead_deg);
        j.load(9, pick(), DT, vec![true; 6], &[HARD; 6]).unwrap();
        j
    }

    // A run closes the gripper on something and goes on to its end, holding it:
    // its goal is never more than the lead past the reading, the arm joints stay
    // on the plan, and opening again is as the plan has it. What was asked for is
    // the plan's own.
    #[test]
    fn a_run_closes_the_gripper_on_something_and_goes_on() {
        for lead in [3.0, 5.0, 30.0f64] {
            let mut j = picking(lead);
            let mut a = Rig::at(&pick()[0], 2.0, 0.35);
            let (mut most, mut wanted) = (0.0f64, 1.0f64);
            let mut n = 0;
            while j.run().unwrap().t < j.run().unwrap().duration {
                let before = a.read[G];
                let asked = a.tick(&mut j, 1).unwrap();
                most = most.max(before - a.sent[G]);
                wanted = wanted.min(asked[G]);
                n += 1;
                assert!(n < 2_000, "it stands at {:?}", j.run());
            }
            assert!(
                most <= lead.to_radians() + 1e-9,
                "{lead}: {}",
                most.to_degrees()
            );
            assert!(
                most > lead.to_radians().min(0.35) - 1e-3,
                "{lead}: it squeezes"
            );
            assert!(
                wanted.abs() < 1e-9,
                "the plan's own was asked for: {wanted}"
            );
            assert_eq!(j.run_log(9).unwrap().gripped, Some(G));
            assert!((a.sent[0] - 0.3).abs() < 1e-9 && (a.sent[G] - 0.6).abs() < 1e-9);
        }
    }

    // The arm does not go on with a gripper still on its way: a slow one that
    // has nothing in it is waited for to where the plan has it, one that stops
    // on a thing until it has stopped.
    #[test]
    fn a_run_waits_for_a_gripper_that_is_still_closing() {
        for thing in [-1.0, 0.35] {
            let mut j = picking(5.0);
            let mut a = Rig::at(&pick()[0], 0.2, thing); // the run closes at 0.5
            let mut n = 0;
            while a.sent[0] < 0.2 {
                a.tick(&mut j, 1).unwrap();
                if a.sent[0] > 1e-9 {
                    let to = thing.max(0.0);
                    assert!(
                        a.read[G] < to + 6f64.to_radians(),
                        "{thing}: open at {}",
                        a.read[G]
                    );
                }
                n += 1;
                assert!(n < 2_000, "{thing}: it stands at {:?}", j.run());
            }
            let gripped = j.run_log(9).unwrap().gripped;
            assert_eq!(gripped, (thing > 0.0).then_some(G));
        }
    }

    // The arm goes to the thing with the gripper open, which then closes fast, its
    // servo 0.12 s late: at rest before, it has not met anything, and is waited for.
    #[test]
    fn a_run_waits_for_a_gripper_late_to_close() {
        // (ticks of 10 ms, as the plan's rows)
        const LATE: usize = 12;
        let pose = |pan: f64, grip: f64| vec![pan, 0.0, 0.0, 0.0, 0.0, grip];
        let mut plan: Vec<_> = (0..=100).map(|k| pose(0.003 * f64::from(k), 0.6)).collect();
        plan.extend((1..=30).map(|k| pose(0.3, 0.6 - 0.02 * f64::from(k))));
        plan.extend((1..=100).map(|k| pose(0.3 - 0.003 * f64::from(k), 0.0)));
        let mut j = grips(5.0);
        j.set_speed(2.0).unwrap();
        j.load(9, plan.clone(), 0.01, vec![true; 6], &[HARD; 6])
            .unwrap();
        let mut sent = vec![plan[0].clone(); LATE + 1];
        let mut n = 0;
        while j.run().unwrap().t < j.run().unwrap().duration {
            let last = sent[sent.len() - 1].clone();
            let mut read = last.clone();
            read[G] = sent[sent.len() - 1 - LATE][G];
            assert_eq!(j.press_run(1, 9, &last, &read), Ok(true));
            match j.tick(0.01, &last, &read) {
                JogStep::Goal(g) | JogStep::Lead { goal: g, .. } => sent.push(g),
                other => panic!("{other:?}"),
            }
            let back = j.run().unwrap().t > 1.32;
            assert!(!back || read[G] < 0.2, "it goes back open at {}", read[G]);
            n += 1;
            assert!(n < 2_000, "it stands at {:?}", j.run());
        }
        assert_eq!(j.run_log(9).unwrap().gripped, None);
    }

    // A press refused does not start later: once what refused it is gone, its hold is
    // over, and a heartbeat of it that comes in late does nothing.
    #[test]
    fn a_refused_hold_never_starts() {
        let mut j = picking(5.0);
        let at = pick()[0].clone();
        let mut off = at.clone();
        off[0] += 0.1;
        assert!(j.press_run(1, 9, &off, &off).is_err());
        assert_eq!(j.press_run(1, 9, &at, &at), Ok(false));
        assert!(j.press_run(2, 8, &at, &at).is_err());
        assert_eq!(j.press_run(2, 9, &at, &at), Ok(false));
        assert_eq!(j.press_run(3, 9, &at, &at), Ok(true));
        assert!(j.press_follow(4, 1.0).is_err());
        assert_eq!(
            j.press_run(3, 9, &at, &at),
            Ok(true),
            "the one held goes on"
        );
        j.release(3);
        assert_eq!(j.press_follow(4, 1.0), Ok(false));
        assert_eq!(j.press_follow(5, 1.0), Ok(true));
    }

    // Let go while it holds something, it goes on squeezing (no latch, though
    // the lead is more than a joint may lag), and Run goes on from there. More
    // closed than the plan, it is refused.
    #[test]
    fn a_run_goes_on_with_something_in_the_gripper() {
        let mut j = picking(20.0);
        let mut a = Rig::at(&pick()[0], 2.0, 0.35);
        let go_to = |j: &mut Jog, a: &mut Rig, hold: u64, pan: f64| {
            for _ in 0..2_000 {
                if a.sent[0] >= pan {
                    return;
                }
                a.tick(j, hold).unwrap();
            }
            panic!("it stands at {:?}", j.run());
        };
        go_to(&mut j, &mut a, 1, 0.1);
        j.release(1);
        let held = a.sent.clone();
        for _ in 0..500 {
            a.free(&mut j).unwrap();
        }
        assert_eq!(a.sent, held, "it stays, squeezing");
        assert_eq!(j.run_off(&a.sent, &a.read), None);
        let t = j.run().unwrap().t;
        go_to(&mut j, &mut a, 2, 0.2);
        assert!(j.run().unwrap().t > t);
        j.release(2);
        let mut closed = a.sent.clone();
        closed[G] = pick()[45][G] - 3f64.to_radians();
        let e = j.press_run(3, 9, &closed, &closed).unwrap_err();
        assert!(e.contains("joint 6 is 3.0° off it"), "{e}");
        // and at the start: more open closes first, more closed is refused
        let mut j = picking(5.0);
        let mut start = pick()[0].clone();
        start[G] -= 3f64.to_radians();
        assert!(j
            .press_run(1, 9, &start, &start)
            .unwrap_err()
            .contains("joint 6"));
        // however far open it was sent: it has not opened yet
        let e = j.press_run(2, 9, &pick()[0], &start).unwrap_err();
        assert!(e.contains("joint 6 is 3.0° off it"), "{e}");
        start[G] += 23f64.to_radians();
        assert_eq!(j.press_run(3, 9, &start, &start), Ok(true));
    }

    // The way on was checked with the gripper as open as `room` has it: held further
    // open by a thing, the arm does not go on. The hold ends, the gripper squeezing,
    // and what a press is told says why. With room enough, it goes on.
    #[test]
    fn a_gripper_held_too_far_open_for_the_way_on_stops_the_run() {
        for (lead, room, goes) in [(5.0, 0.2, false), (30.0, 0.2, false), (5.0, 0.36, true)] {
            let mut j = picking(lead);
            j.set_room(9, pick().iter().map(|q| q[G].max(room)).collect());
            let mut a = Rig::at(&pick()[0], 2.0, 0.35);
            let mut held = true;
            for _ in 0..400 {
                held = j.press_run(1, 9, &a.sent, &a.read).unwrap();
                if !held {
                    break;
                }
                a.free(&mut j).unwrap();
            }
            assert_eq!(held, goes, "{lead} {room}");
            if goes {
                assert!(a.sent[0] > 0.2, "{}", a.sent[0]);
                continue;
            }
            assert_eq!(a.sent[0], 0.0, "the arm did not go on");
            assert!(a.read[G] - a.sent[G] > HOLDS, "it holds it still");
            let why = j.run_off(&a.sent, &a.read).unwrap();
            assert!(why.contains("20° open") && why.contains("11°"), "{why}");
            assert_eq!(j.press_run(2, 9, &a.sent, &a.read), Err(why));
            // taken out, the gripper closes and it goes on
            a.thing = -1.0;
            for _ in 0..50 {
                a.free(&mut j).unwrap();
            }
            for _ in 0..200 {
                a.tick(&mut j, 3).unwrap();
            }
            assert!(a.sent[0] > 0.1, "{}", a.sent[0]);
        }
    }

    // A plan made from where the arm is begins at the gripper's reading: what it
    // holds is not let go of only to be there. Its squeeze stays until the plan
    // closes it further, or opens it. Let go of on the way, it goes on from there.
    #[test]
    fn a_run_from_a_held_thing_goes_on_holding_it() {
        let pose = |pan: f64, grip: f64| vec![pan, 0.0, 0.0, 0.0, 0.0, grip];
        for opens in [false, true] {
            let to = if opens { 0.9 } else { 0.1 };
            let plan: Vec<_> = (0..=40)
                .map(|k| f64::from(k) / 40.0)
                .map(|f| pose(0.3 * f, 0.5 + (to - 0.5) * f))
                .collect();
            let mut j = grips(5.0);
            j.load(9, plan, DT, vec![true; 6], &[HARD; 6]).unwrap();
            let mut a = Rig::at(&pose(0.0, 0.5), 2.0, 0.5);
            let squeezed = 0.5 - 4f64.to_radians();
            a.sent[G] = squeezed;
            let mut most = f64::NEG_INFINITY;
            for k in 0..600 {
                if k == 20 {
                    j.release(1);
                    assert_eq!(j.run_off(&a.sent, &a.read), None);
                }
                a.tick(&mut j, if k < 20 { 1 } else { 2 }).unwrap();
                most = most.max(a.sent[G]);
                if j.run().unwrap().t >= j.run().unwrap().duration {
                    break;
                }
            }
            assert!((a.sent[0] - 0.3).abs() < 1e-9, "{opens}: {}", a.sent[0]);
            let end = if opens { 0.9 } else { squeezed };
            assert!((most - end).abs() < 1e-9, "{opens}: {most}");
        }
    }

    // The thing slips out while the arm is on its way: the gripper's goal goes after
    // it at the speed, no faster.
    #[test]
    fn a_gripper_that_loses_its_thing_closes_at_the_speed() {
        let mut j = picking(5.0);
        let mut a = Rig::at(&pick()[0], 50.0, 0.35);
        let mut lost = false;
        for _ in 0..2_000 {
            if a.sent[0] > 0.1 {
                (a.thing, lost) = (-1.0, true);
            }
            let was = a.sent[G];
            a.tick(&mut j, 1).unwrap();
            assert!(
                (a.sent[G] - was).abs() <= 0.5 * 0.01 + 1e-9,
                "{was} {:?}",
                a.sent
            );
            if lost && a.sent[G] == 0.0 {
                return;
            }
        }
        panic!("it never closed: {:?}", a.sent);
    }

    // What one hold knew of the gripper is not what the next goes by: the thing taken
    // out and the gripper opened meanwhile, the arm waits for it to close again.
    #[test]
    fn a_new_hold_looks_at_the_gripper_anew() {
        let mut j = picking(5.0);
        let mut a = Rig::at(&pick()[0], 2.0, 0.35);
        for _ in 0..2_000 {
            if a.sent[0] >= 0.1 {
                break;
            }
            a.tick(&mut j, 1).unwrap();
        }
        j.release(1);
        a.thing = -1.0;
        (a.sent[G], a.read[G]) = (0.5, 0.5);
        let pan = a.sent[0];
        for _ in 0..2_000 {
            a.tick(&mut j, 2).unwrap();
            if a.sent[0] > pan + 1e-9 {
                assert!(a.read[G] < 6f64.to_radians(), "open at {}", a.read[G]);
                return;
            }
        }
        panic!("it never went on");
    }

    // The arm joints are watched in such a run as in any, held or let go.
    #[test]
    fn a_blocked_arm_joint_latches_a_run_that_grips() {
        let mut j = picking(5.0);
        let mut a = Rig::at(&pick()[0], 2.0, 0.35);
        let why = (0..2_000).find_map(|_| {
            let said = a.tick(&mut j, 1).err();
            a.read[0] = a.read[0].min(0.1); // the pan stops there
            said
        });
        let why = why.expect("latched");
        assert!(why.starts_with("joint 1 is "), "{why}");
    }

    // A plan that leaves the gripper alone is run as without a grip: the same
    // goals, and a gripper 10° from its own latches it.
    #[test]
    fn a_run_that_leaves_the_gripper_alone_is_as_ever() {
        let p = plan();
        let mut with = grips(3.0);
        with.load(9, plan(), DT, ARM.to_vec(), &[HARD; 6]).unwrap();
        let sent = run_on(&mut with, 1, &p[0], 0.01);
        assert_eq!(sent, run_on(&mut loaded(), 1, &p[0], 0.01));
        with.release(1);
        with.load(9, plan(), DT, ARM.to_vec(), &[HARD; 6]).unwrap();
        // it is where the plan has it, or there is no run: more open is off too
        let mut open = p[0].clone();
        open[G] += 5f64.to_radians();
        let e = with.press_run(2, 9, &p[0], &open).unwrap_err();
        assert!(e.contains("joint 6"), "{e}");
        with.press_run(3, 9, &p[0], &p[0]).unwrap();
        // but whatever moves the arm squeezes no harder than the grip
        let JogStep::Lead { goal, asked } = with.tick(0.01, &p[0], &open) else {
            panic!("not held back");
        };
        assert!((goal[G] - p[0][G] - 0.5 * 0.01).abs() < 1e-9, "{goal:?}");
        assert_eq!(asked[G], p[0][G]);
        let mut read = p[0].clone();
        read[G] += 11f64.to_radians();
        assert!(matches!(with.tick(0.01, &p[0], &read), JogStep::Latch(_)));
        let e = with.press_run(4, 9, &p[0], &p[0]).unwrap_err();
        assert!(e.contains("clear it first"), "{e}");
    }

    // A run logs, per tick held, the goal last sent and the reading (as the
    // latch judges them) against the time held. Holding again starts a new
    // stretch, the time let go left out; another plan's log is not this one;
    // a new load starts an empty log.
    #[test]
    fn a_run_logs_what_the_arm_did_while_held() {
        let mut j = loaded();
        let p = plan();
        j.press_run(1, 9, &p[0], &p[0]).unwrap();
        let mut sent = p[0].clone();
        let (mut goals, mut readings) = (vec![], vec![]);
        for k in 0..4 {
            let mut m = sent.clone();
            if k == 2 {
                m[1] -= 0.05; // behind by a known amount, once
            }
            goals.extend_from_slice(&sent);
            readings.extend_from_slice(&m);
            sent = goal(j.tick(0.01, &sent, &m));
        }
        let log = j.run_log(9).unwrap().clone();
        assert_eq!((log.n, log.rows(), log.truncated), (6, 4, false));
        assert_eq!(log.starts, vec![0]);
        // the joints it drove, as loaded (the report says the others held)
        assert_eq!(log.drive, ARM.to_vec());
        assert_eq!((log.goal, log.measured), (goals, readings));
        for (k, h) in log.held.iter().enumerate() {
            assert!((h - 0.01 * k as f64).abs() < 1e-12, "{:?}", log.held);
        }
        assert!(log.t[0] == 0.0 && log.t.windows(2).all(|w| w[1] > w[0]));
        // let go a while, hold again
        j.release(1);
        assert_eq!(j.tick(0.5, &sent, &sent), JogStep::Idle);
        j.press_run(2, 9, &sent, &sent).unwrap();
        sent = goal(j.tick(0.01, &sent, &sent));
        goal(j.tick(0.01, &sent, &sent));
        let log = j.run_log(9).unwrap();
        assert_eq!((log.rows(), log.starts.clone()), (6, vec![0, 4]));
        assert!(
            (log.held[4] - 0.03).abs() < 1e-12 && (log.held[5] - 0.04).abs() < 1e-12,
            "{:?}",
            log.held
        );
        assert!(j.run_log(8).is_none());
        j.release(2);
        j.load(10, plan(), DT, ARM.to_vec(), &[HARD; 6]).unwrap();
        assert!(j.run_log(9).is_none());
        assert_eq!(j.run_log(10).unwrap().rows(), 0);
    }

    // At its cap the log keeps its first rows and says it was cut; the run
    // goes on exactly as it would have.
    #[test]
    fn a_log_at_its_cap_is_cut_and_the_run_goes_on_the_same() {
        let go = |cap: Option<usize>| {
            let mut j = jog();
            if let Some(c) = cap {
                j.set_log_cap(c);
            }
            j.load(9, plan(), DT, ARM.to_vec(), &[HARD; 6]).unwrap();
            let p = plan();
            j.press_run(1, 9, &p[0], &p[0]).unwrap();
            let mut sent = p[0].clone();
            let mut out = vec![];
            for _ in 0..6 {
                sent = goal(j.tick(0.01, &sent, &sent));
                out.push(sent.clone());
            }
            (out, j.run_log(9).unwrap().clone())
        };
        let (free, all) = go(None);
        let (cut, log) = go(Some(3));
        assert_eq!(free, cut);
        assert_eq!((all.rows(), all.truncated), (6, false));
        assert_eq!((log.rows(), log.truncated), (3, true));
        assert_eq!(log.goal[..], all.goal[..3 * 6]);
    }

    // What a plan must be to load: refused while anything is held, and for
    // each way it is not one.
    #[test]
    fn what_is_not_a_plan_is_refused() {
        let mut j = jog();
        let lim = [HARD; 6];
        let load = |j: &mut Jog, s: Vec<Vec<f64>>, dt: f64, d: Vec<bool>| {
            j.load(1, s, dt, d, &lim).unwrap_err()
        };
        assert!(load(&mut j, plan(), 0.0, ARM.to_vec()).contains("time step"));
        assert!(load(&mut j, plan(), f64::NAN, ARM.to_vec()).contains("time step"));
        assert!(load(&mut j, plan()[..1].to_vec(), DT, ARM.to_vec()).contains("two poses"));
        assert!(load(&mut j, plan(), DT, vec![true; 5]).contains("for 6 joints"));
        assert!(load(&mut j, plan(), DT, vec![false; 6]).contains("no joint"));
        // past the limit later in the plan: the plan takes it there; at its
        // start: the arm is there already (resting in its soft margin)
        let mut out = plan();
        out[3][1] = -1.9;
        let e = load(&mut j, out, DT, ARM.to_vec());
        assert!(
            e.contains("takes joint 2") && e.contains("0.06 s into"),
            "{e}"
        );
        let mut rest = plan();
        rest[0][1] = -1.85;
        let e = load(&mut j, rest, DT, ARM.to_vec());
        // whole: the UI says it for a graph program in its own words
        // (Deck.tsx programWords parses it)
        assert_eq!(
            e,
            "joint 2 reads -106.0°, past its soft limit at -103.1°: \
             jog it inward (or Go to a pose), then plan again"
        );
        let mut short = plan();
        short[2].pop();
        assert!(load(&mut j, short, DT, ARM.to_vec()).contains("pose 2"));
        let mut nan = plan();
        nan[3][1] = f64::NAN;
        assert!(load(&mut j, nan, DT, ARM.to_vec()).contains("not a pose"));
        let mut past = plan();
        past[3][2] = 1.9;
        let e = load(&mut j, past, DT, ARM.to_vec());
        assert!(e.contains("joint 3") && e.contains("0.06 s"), "{e}");
        let still = vec![plan()[0].clone(); 3];
        assert!(load(&mut j, still, DT, ARM.to_vec()).contains("does not move"));
        let mut grip = plan();
        grip[4][5] = 0.3;
        assert!(load(&mut j, grip.clone(), DT, ARM.to_vec()).contains("joint 6"));
        // the same plan driving the gripper: loads
        assert!(j.load(1, grip, DT, vec![true; 6], &lim).is_ok());
        // a press held: refused
        j.press(5, 0, 1).unwrap();
        assert!(load(&mut j, plan(), DT, ARM.to_vec()).contains("let go first"));
    }
}
