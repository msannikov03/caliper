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
//! - Each hold of a button has its own id, rising. However a press ends (let
//!   go, Stop, a latch, a lost heartbeat), its hold is over: a press of it that
//!   arrives late (requests can overtake each other on the way) is ignored, and
//!   answered `false` so the UI stops sending it.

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
    /// Hold the arm where it is (goal = present), and say why. Reported once:
    /// the jog stays latched until [`clear`](Jog::clear).
    Latch(String),
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Press {
    hold: u64,
    joint: usize,
    dir: i8,
    /// Time since the press was last renewed, s.
    age: f64,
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

    /// Press (or keep pressing) joint `joint`'s button, `dir` +1 or -1, as
    /// part of hold `hold`. A newer hold replaces the one held; a press of a
    /// hold that is over, or older than the one held, is ignored: `Ok(false)`.
    /// Refused while latched.
    pub fn press(&mut self, hold: u64, joint: usize, dir: i8) -> Result<bool, String> {
        if hold <= self.over || self.press.is_some_and(|p| hold < p.hold) {
            return Ok(false);
        }
        if let Some(why) = &self.latched {
            // refused, so this hold is over: a heartbeat of it that comes in
            // after the latch is cleared does not start it
            self.over = self.over.max(hold);
            return Err(format!("{why}; clear it first"));
        }
        if joint >= self.hard.len() {
            return Err(format!("no joint {joint}"));
        }
        if dir != 1 && dir != -1 {
            return Err(format!("a jog goes +1 or -1, not {dir}"));
        }
        self.press = Some(Press {
            hold,
            joint,
            dir,
            age: 0.0,
        });
        Ok(true)
    }

    /// Hold `hold` let go: it, and every hold before it, is over.
    pub fn release(&mut self, hold: u64) {
        self.over = self.over.max(hold);
        if self.press.is_some_and(|p| p.hold <= hold) {
            self.press = None;
        }
    }

    /// Any press dies: Stop, torque off, a link change.
    pub fn stop(&mut self) {
        self.end_press();
    }

    /// The press held, if any, ends, and its hold is over.
    fn end_press(&mut self) {
        if let Some(p) = self.press.take() {
            self.over = self.over.max(p.hold);
        }
    }

    /// The highest hold that is over.
    pub fn over(&self) -> u64 {
        self.over
    }

    /// The joint and direction held, if any.
    pub fn jogging(&self) -> Option<(usize, i8)> {
        self.press.map(|p| (p.joint, p.dir))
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
        self.latched = Some(why);
    }

    /// One loop: `dt` since the last tick, `last` the gate's last goal,
    /// `measured` the pose just read.
    pub fn tick(&mut self, dt: f64, last: &[f64], measured: &[f64]) -> JogStep {
        if self.latched.is_some() {
            return JogStep::Idle;
        }
        if let Some(why) = self.following_error(last, measured) {
            self.end_press();
            self.latched = Some(why.clone());
            return JogStep::Latch(why);
        }
        // the heartbeat runs on the time that really passed (one that is not a
        // time ends the press); the step on at most max_dt of it, so a stalled
        // loop does not turn into a jump
        let elapsed = if dt.is_finite() {
            dt.max(0.0)
        } else {
            f64::INFINITY
        };
        let step = if dt.is_finite() {
            dt.clamp(0.0, self.params.max_dt)
        } else {
            0.0
        };
        let Some(p) = self.press.as_mut() else {
            return JogStep::Idle;
        };
        p.age += elapsed;
        if p.age > self.params.heartbeat {
            self.end_press();
            return JogStep::Idle;
        }
        let mut goal = last.to_vec();
        goal[p.joint] += f64::from(p.dir) * self.speed * step;
        JogStep::Goal(goal)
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
            // a NaN reading or goal compares false: caught here, not passed
            if lag.is_nan() || lag > limit {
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
}
