//! Following a leader arm, pure and clock-free: the part of [`Jog`](crate::jog::Jog)
//! that turns a leader's pose into the next goal. The session hands over the
//! leader's newest pose every loop ([`Lead`]); whether there still is one (a
//! leader gone silent, its torque on) is the session's to judge.
//!
//! - **Matching first.** The two arms start in different poses. Each joint goes
//!   to the leader's pose by itself, no faster than the jog speed. Once all are
//!   within [`MATCH_TOL`] it is following, until the hold ends.
//! - **Following**, each joint goes to the leader's newest pose at no more than
//!   the follow speed. A leader moved faster is followed late, not in jumps.
//! - **Distances are the goals'**, not the readings': a loaded joint rests a few
//!   degrees below its goal and would never count as there. But the arm must have
//!   come along: matched, it goes at the follow speed, and a joint still held up
//!   by something would shoot off once free. So each reading must be within the
//!   joint's usual lag limit of the leader's pose as well.
//! - **The gripper closes on things**; that is what demonstrations are for: see
//!   [`grip`](crate::grip).

use std::collections::VecDeque;

use crate::grip::{Grip, Hand};

/// Every joint within this of the leader's pose: matched, rad (5°).
pub const MATCH_TOL: f64 = 5.0 * std::f64::consts::PI / 180.0;

/// How late a healthy servo may be behind a moving goal, s. A joint may be anywhere
/// its goal was in this time, and the jog's limit off that: at 120°/s, 18° behind
/// and the limit. A guess until a real arm is measured.
pub const LAG_S: f64 = 0.15;

/// A leader's pose, as this arm's joint angles, rad.
#[derive(Clone, Debug, PartialEq)]
pub struct Lead {
    /// Where the leader is.
    pub asked: Vec<f64>,
    /// The same, inside this arm's soft limits.
    pub aim: Vec<f64>,
}

/// How far a hold has come.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FollowState {
    /// Every joint has been within [`MATCH_TOL`], and read near: it follows.
    pub matched: bool,
    /// The joint farthest from the leader's pose, and how far, rad.
    pub joint: usize,
    pub to_go: f64,
}

/// One hold's following.
#[derive(Clone, Debug, PartialEq)]
pub struct Follow {
    /// The most a joint turns once matched, rad/s.
    pub speed: f64,
    /// How near the leader's pose each joint must be read to match, rad; `None`:
    /// not looked at.
    near: Vec<Option<f64>>,
    /// `None` before the first step.
    pub state: Option<FollowState>,
    hand: Hand,
}

impl Follow {
    pub fn new(speed: f64, near: Vec<Option<f64>>) -> Self {
        Self {
            speed,
            near,
            state: None,
            hand: Hand::default(),
        }
    }

    pub fn matched(&self) -> bool {
        self.state.is_some_and(|s| s.matched)
    }

    /// The goal after `last`, `dt` s on. `match_speed`: the most a joint turns
    /// until matched, rad/s. `grip`: which joint is the gripper, if one is.
    pub fn step(
        &mut self,
        lead: &Lead,
        dt: f64,
        match_speed: f64,
        grip: Option<Grip>,
        last: &[f64],
        measured: &[f64],
    ) -> Vec<f64> {
        let mut to = lead.aim.clone();
        if let Some(g) = grip {
            let j = g.joint;
            to[j] = self.hand.step(g, dt, to[j], last[j], measured[j]);
        }
        let farthest = |to_go: &dyn Fn(usize) -> Option<f64>| {
            (0..last.len())
                .filter_map(|j| Some((j, to_go(j)?)))
                .fold((0, 0.0), |far, x| if x.1 > far.1 { x } else { far })
        };
        let is_gripper = |j| grip.is_some_and(|g| g.joint == j);
        let (mut joint, mut to_go) = farthest(&|j| {
            // (stopped by something, it does not keep the arm from following)
            let done = is_gripper(j) && self.hand.stopped();
            (!done).then(|| (lead.aim[j] - last[j]).abs())
        });
        // the goals are there: is the arm? (a gripper closing may have met a thing)
        let (behind, by) = farthest(&|j| {
            let closing = is_gripper(j) && measured[j] > lead.aim[j];
            let off = (lead.aim[j] - measured[j]).abs();
            (!closing && off > self.near[j]?).then_some(off)
        });
        let matched = self.matched() || (to_go <= MATCH_TOL && by == 0.0);
        if !matched && to_go <= MATCH_TOL {
            (joint, to_go) = (behind, by);
        }
        self.state = Some(FollowState {
            matched,
            joint,
            to_go,
        });
        let reach = dt
            * if matched {
                self.speed
            } else {
                match_speed.min(self.speed)
            };
        to.iter()
            .zip(last)
            .map(|(to, last)| last + (to - last).clamp(-reach, reach))
            .collect()
    }
}

/// Where the goals of a following hold have been lately: as far back as a healthy
/// servo may be late.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Trail(VecDeque<Mark>);

#[derive(Clone, Debug, PartialEq)]
struct Mark {
    /// s ago
    age: f64,
    goal: Vec<f64>,
}

impl Trail {
    /// `dt` s went by. What is older than [`LAG_S`] goes, but for the newest of
    /// it: where a joint that much late is now.
    pub fn age(&mut self, dt: f64) {
        for m in &mut self.0 {
            m.age += dt;
        }
        while self.0.get(1).is_some_and(|m| m.age >= LAG_S) {
            self.0.pop_front();
        }
        if self.0.len() == 1 && self.0[0].age >= LAG_S {
            self.0.clear();
        }
    }

    pub fn mark(&mut self, goal: &[f64]) {
        self.0.push_back(Mark {
            age: 0.0,
            goal: goal.to_vec(),
        });
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// Joint `j`'s goals of the last [`LAG_S`], rad. A healthy joint that is late
    /// is somewhere between them, whichever way they went. (Not the way they went
    /// added up: to and fro, that grows without the goals going anywhere, and a
    /// joint that is stopped would never be missed.)
    pub fn goals(&self, j: usize) -> impl Iterator<Item = f64> + '_ {
        self.0.iter().map(move |m| m.goal[j])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jog::{Jog, JogParams, JogStep, FOLLOWING};

    const DT: f64 = 0.01;
    const G: usize = 5;

    fn rad(deg: f64) -> f64 {
        deg.to_radians()
    }

    /// The two sliders: how fast it follows (°/s), how hard it grips (°).
    type Sliders = (f64, f64);

    fn follow(j: &mut Jog, hold: u64, (speed, grip): Sliders) -> Result<bool, String> {
        j.set_grip(Grip {
            joint: G,
            lead: rad(grip),
        })?;
        j.press_follow(hold, rad(speed))
    }

    /// A jog as the session makes it: 30°/s, 10° of lag.
    fn jog() -> Jog {
        let tuning = JogParams {
            heartbeat: 0.3,
            max_dt: 0.05,
            lag_limit: vec![Some(rad(10.0)); 6],
        };
        Jog::new(tuning, vec![(-3.0, 3.0); 6], rad(30.0)).unwrap()
    }

    /// An arm of six servos, each where its goal was `late` ticks ago, `sag`
    /// below it, unless something stops it.
    struct Arm {
        goals: VecDeque<Vec<f64>>,
        late: usize,
        sag: f64,
        /// No joint `.0` past `.1` (a gripper: no further closed).
        stop: Option<(usize, f64)>,
    }

    impl Arm {
        fn at(q: [f64; 6], late: usize) -> Self {
            Arm {
                goals: vec![q.map(rad).to_vec(); late + 1].into(),
                late,
                sag: 0.0,
                stop: None,
            }
        }
        fn last(&self) -> &[f64] {
            &self.goals[self.goals.len() - 1]
        }
        fn send(&mut self, goal: Vec<f64>) {
            self.goals.push_back(goal);
            if self.goals.len() > self.late + 1 {
                self.goals.pop_front();
            }
        }
        fn measured(&self) -> Vec<f64> {
            let mut q = self.goals[0].clone();
            q[1] -= self.sag;
            if let Some((j, at)) = self.stop {
                q[j] = if j == G { q[j].max(at) } else { q[j].min(at) };
            }
            q
        }
    }

    fn lead(deg: [f64; 6]) -> Lead {
        let q = deg.map(rad).to_vec();
        Lead {
            asked: q.clone(),
            aim: q,
        }
    }

    /// One loop of a held Follow with the leader at `deg`; why it latched, if it
    /// did.
    fn tick(j: &mut Jog, arm: &mut Arm, p: Sliders, deg: [f64; 6]) -> Result<(), String> {
        assert_eq!(follow(j, 1, p), Ok(true));
        j.lead(lead(deg)).unwrap();
        match j.tick(DT, arm.last(), &arm.measured()) {
            JogStep::Lead { goal, asked } => {
                assert_eq!(asked, deg.map(rad).to_vec());
                arm.send(goal);
                Ok(())
            }
            JogStep::Latch(why) => Err(why),
            other => panic!("{other:?}"),
        }
    }

    // Far apart, each joint goes to the leader by itself at the jog speed; only
    // when the last of them is within 5° is it following, at the follow speed.
    #[test]
    fn it_matches_the_leader_before_it_follows() {
        let (mut j, mut arm) = (jog(), Arm::at([0.0; 6], 2));
        let leader = [10.0, 0.0, -40.0, 0.0, 0.0, 0.0];
        let mut ticks = 0;
        loop {
            let before = arm.last().to_vec();
            tick(&mut j, &mut arm, (120.0, 10.0), leader).unwrap();
            let s = j.follow_state().unwrap();
            if s.matched {
                break;
            }
            // the joint farthest off is named, with its own distance
            assert_eq!(s.joint, 2);
            assert!((s.to_go - (rad(40.0) - before[2].abs())).abs() < 1e-9);
            for (b, a) in before.iter().zip(arm.last()) {
                assert!((a - b).abs() <= rad(30.0) * DT + 1e-9, "{b} -> {a}");
            }
            assert_eq!(j.follow_speed(), None);
            ticks += 1;
        }
        // 35° at 30°/s; the pan, with 10° to go, was there long before
        assert!((115..=118).contains(&ticks), "{ticks}");
        assert!((arm.last()[0] - rad(10.0)).abs() < 1e-9);
        assert_eq!(j.follow_speed(), Some(rad(120.0)));
        // from here a leap of the leader's is followed at the follow speed, and
        // it is still following
        let before = arm.last()[0];
        for _ in 0..10 {
            tick(
                &mut j,
                &mut arm,
                (120.0, 10.0),
                [60.0, 0.0, -40.0, 0.0, 0.0, 0.0],
            )
            .unwrap();
        }
        assert!((arm.last()[0] - before - rad(12.0)).abs() < 1e-9);
        assert!(j.follow_state().unwrap().matched);
    }

    // The goals are there and a joint is not: something holds it 12° away. It is
    // not matched, so nothing goes at the follow speed, and that joint is named.
    // Freed, and there, it is.
    #[test]
    fn a_joint_held_up_on_the_way_is_not_matched() {
        let (mut j, mut arm) = (jog(), Arm::at([0.0; 6], 2));
        let leader = [12.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        arm.stop = Some((0, 0.0));
        for _ in 0..30 {
            tick(&mut j, &mut arm, (120.0, 5.0), leader).unwrap();
        }
        // 9° of the way sent: within the 5°, and within what a joint may lag
        assert!((arm.last()[0] - rad(9.0)).abs() < 1e-9);
        let s = j.follow_state().unwrap();
        assert!(!s.matched && s.joint == 0, "{s:?}");
        assert!((s.to_go - rad(12.0)).abs() < 1e-9, "{s:?}");
        assert_eq!(j.follow_speed(), None);
        // let go of, resting a little low as a loaded joint does
        arm.stop = Some((0, rad(3.0)));
        tick(&mut j, &mut arm, (120.0, 5.0), leader).unwrap();
        assert!(j.follow_state().unwrap().matched);
    }

    // Nor is a gripper held shut that the leader has open: what it has not met yet is
    // in its way only when it closes.
    #[test]
    fn a_gripper_held_shut_is_not_matched() {
        let mut f = Follow::new(rad(120.0), vec![Some(rad(10.0)); 6]);
        let grip = Some(Grip {
            joint: G,
            lead: rad(5.0),
        });
        let open = lead([0.0, 0.0, 0.0, 0.0, 0.0, 30.0]);
        let (read, mut last) = (vec![0.0; 6], vec![0.0; 6]);
        for _ in 0..200 {
            last = f.step(&open, DT, rad(30.0), grip, &last, &read);
        }
        assert_eq!(last, open.aim);
        assert!(!f.matched() && f.state.unwrap().joint == G);
        f.step(&open, DT, rad(30.0), grip, &last, &last);
        assert!(f.matched());
    }

    // A follow speed under the jog speed holds while matching too.
    #[test]
    fn matching_is_no_faster_than_following() {
        let (mut j, mut arm) = (jog(), Arm::at([0.0; 6], 0));
        j.set_speed(rad(90.0)).unwrap();
        tick(&mut j, &mut arm, (30.0, 10.0), [50.0; 6]).unwrap();
        assert!((arm.last()[0] - rad(0.3)).abs() < 1e-9);
    }

    /// Follow a pan that turns at `speed` °/s from 0 for `secs`, matched.
    fn turning(j: &mut Jog, arm: &mut Arm, speed: f64, secs: f64) -> Result<f64, String> {
        let mut at = 0.0;
        for _ in 0..(secs / DT).round() as usize {
            at += speed * DT;
            tick(j, arm, (240.0, 10.0), [at, 0.0, 0.0, 0.0, 0.0, 0.0])?;
        }
        Ok(at)
    }

    // A healthy servo, 0.15 s late and resting 9° low, never latches: not at
    // full speed, not when the leader stops dead or turns back.
    #[test]
    fn a_healthy_joint_late_behind_a_fast_leader_does_not_latch() {
        for speed in [60.0, 120.0, 240.0] {
            let (mut j, mut arm) = (jog(), Arm::at([0.0; 6], 14));
            arm.sag = rad(9.0);
            let mut at = turning(&mut j, &mut arm, speed, 0.5).unwrap();
            for _ in 0..30 {
                let p = [at, 0.0, 0.0, 0.0, 0.0, 0.0];
                tick(&mut j, &mut arm, (240.0, 10.0), p).unwrap();
            }
            for _ in 0..50 {
                at -= speed * DT;
                let p = [at, 0.0, 0.0, 0.0, 0.0, 0.0];
                tick(&mut j, &mut arm, (240.0, 10.0), p).unwrap();
            }
            // let go at full speed: what is left of the way is no error either
            j.release(1);
            for _ in 0..30 {
                let step = j.tick(DT, arm.last(), &arm.measured());
                assert_eq!(step, JogStep::Idle, "{speed}");
                let stay = arm.last().to_vec();
                arm.send(stay);
            }
        }
    }

    // A joint something stops latches however fast its goal goes, no farther
    // off than its limit at that speed.
    #[test]
    fn a_blocked_joint_latches_at_any_speed() {
        for speed in [10.0, 60.0, 120.0] {
            let (mut j, mut arm) = (jog(), Arm::at([0.0; 6], 2));
            arm.stop = Some((0, rad(3.0)));
            let why = turning(&mut j, &mut arm, speed, 5.0).unwrap_err();
            assert!(why.starts_with("joint 1 is"), "{why}");
            let lag = (arm.last()[0] - rad(3.0)).to_degrees();
            let limit = 10.0 + speed * LAG_S;
            assert!(lag > limit - 0.1 && lag < limit + 3.0 * speed * DT, "{lag}");
            assert!(!j.following());
        }
        // standing still, pushed off its goal: the jog's own limit
        for (off, latches) in [(9.5, false), (10.5, true)] {
            let (mut j, mut arm) = (jog(), Arm::at([0.0; 6], 2));
            for _ in 0..30 {
                tick(&mut j, &mut arm, (120.0, 10.0), [0.0; 6]).unwrap();
            }
            arm.stop = Some((0, rad(-off)));
            let r = tick(&mut j, &mut arm, (120.0, 10.0), [0.0; 6]);
            assert_eq!(r.is_err(), latches, "{off}: {r:?}");
        }
    }

    // The leader wiggles where a stopped joint is not, 18° to 24° away: its goals go
    // 18° in 0.15 s, to and fro, and get nowhere. That hides nothing.
    #[test]
    fn a_blocked_joint_latches_behind_a_wiggling_leader() {
        let (mut j, mut arm) = (jog(), Arm::at([0.0; 6], 2));
        arm.stop = Some((0, 0.0));
        let wiggle = |k: usize| match k {
            0..15 => 1.2 * k as f64,
            _ => 24.0 - 1.2 * ((k - 15) % 10).abs_diff(5) as f64,
        };
        let latched = (0..400).find(|&k| {
            let p = [wiggle(k), 0.0, 0.0, 0.0, 0.0, 0.0];
            tick(&mut j, &mut arm, (240.0, 10.0), p).is_err()
        });
        // once every goal of the last LAG_S is more than 10° away
        assert!(latched.is_some_and(|k| k < 30), "{latched:?}");
    }

    // Let go right after a long step: the joint has not begun it yet, and that is
    // no error. It is forgotten in time all the same.
    #[test]
    fn the_last_goal_of_a_hold_is_allowed_for_too() {
        let (mut j, mut arm) = (jog(), Arm::at([0.0; 6], 1));
        let p = (240.0, 10.0);
        tick(&mut j, &mut arm, p, [0.0; 6]).unwrap();
        // a loop that took 50 ms: 12° at once
        follow(&mut j, 1, p).unwrap();
        j.lead(lead([30.0; 6])).unwrap();
        let JogStep::Lead { goal, .. } = j.tick(0.05, arm.last(), &arm.measured()) else {
            panic!("not followed");
        };
        assert!((goal[0] - rad(12.0)).abs() < 1e-9);
        j.release(1);
        // the servo late: read where it was
        assert_eq!(j.tick(DT, &goal, &[0.0; 6]), JogStep::Idle);
        for _ in 0..20 {
            assert_eq!(j.tick(DT, &goal, &goal), JogStep::Idle);
        }
        // and now a joint that far off is an error
        assert!(matches!(j.tick(DT, &goal, &[0.0; 6]), JogStep::Latch(_)));
    }

    // Closed on something, the gripper's goal stays the grip lead past it, for
    // as long as it holds, and nothing latches. Opening is free.
    #[test]
    fn a_gripper_closing_on_something_squeezes_no_more_than_its_lead() {
        let (mut j, mut arm) = (jog(), Arm::at([0.0, 0.0, 0.0, 0.0, 0.0, 60.0], 2));
        arm.stop = Some((G, rad(40.0)));
        let p = (120.0, 10.0);
        let mut shut = [0.0, 0.0, 0.0, 0.0, 0.0, 60.0];
        for _ in 0..500 {
            shut[G] = (shut[G] - 0.8f64).max(-5.0);
            tick(&mut j, &mut arm, p, shut).unwrap();
            let past = arm.measured()[G] - arm.last()[G];
            assert!(past <= rad(10.0) + 1e-9, "{}", past.to_degrees());
        }
        assert!((arm.last()[G] - rad(30.0)).abs() < 1e-9);
        // more of a grip asked for while it holds
        for _ in 0..50 {
            tick(&mut j, &mut arm, (120.0, 25.0), shut).unwrap();
        }
        assert!((arm.last()[G] - rad(15.0)).abs() < 1e-9);
        // opening, the goal runs as far ahead as the follow speed takes it
        shut[G] = 90.0;
        for _ in 0..20 {
            tick(&mut j, &mut arm, p, shut).unwrap();
        }
        assert!((arm.last()[G] - rad(15.0 + 24.0)).abs() < 1e-9);
    }

    // A gripper with something in it can come no nearer to a closed leader's:
    // that does not keep the arm from following. One still on its way does.
    #[test]
    fn a_full_gripper_counts_as_matched_and_a_closing_one_does_not() {
        let start = [0.0, 0.0, 0.0, 0.0, 0.0, 60.0];
        // (a lead of 3° is less than the 5° that count as matched)
        for grip in [3.0, 10.0] {
            let (mut j, mut arm) = (jog(), Arm::at(start, 14));
            arm.stop = Some((G, rad(40.0)));
            let mut there = 0;
            while !j.follow_state().is_some_and(|s| s.matched) {
                tick(&mut j, &mut arm, (120.0, grip), [0.0; 6]).unwrap();
                there += 1;
                assert!(there < 400, "{:?}", j.follow_state());
            }
            assert!((arm.measured()[G] - rad(40.0)).abs() < 1e-9, "{grip}");
        }
    }

    /// `hold` on a button, renewed each tick: what the arm is sent goes to it.
    fn button(j: &mut Jog, arm: &mut Arm, hold: u64, on: (usize, i8), n: usize) {
        for _ in 0..n {
            assert_eq!(j.press(hold, on.0, on.1), Ok(true));
            match j.tick(DT, arm.last(), &arm.measured()) {
                JogStep::Goal(goal) | JogStep::Lead { goal, .. } => arm.send(goal),
                other => panic!("{other:?}"),
            }
        }
    }

    /// An arm that followed a closed leader, a thing in the gripper at 40°.
    fn holding(grip: f64) -> (Jog, Arm) {
        let (mut j, mut arm) = (jog(), Arm::at([0.0, 0.0, 0.0, 0.0, 0.0, 60.0], 2));
        arm.stop = Some((G, rad(40.0)));
        for _ in 0..200 {
            tick(&mut j, &mut arm, (120.0, grip), [0.0; 6]).unwrap();
        }
        j.release(1);
        (j, arm)
    }

    fn squeeze(arm: &Arm) -> f64 {
        (arm.measured()[G] - arm.last()[G]).to_degrees()
    }

    // Follow let go of with something in the gripper: it goes on holding it. Its
    // button then squeezes no harder, and does not latch (the arm would let go);
    // opened and shut on the thing again, it holds it as before.
    #[test]
    fn a_button_squeezes_no_harder_than_the_grip() {
        let (mut j, mut arm) = holding(20.0);
        for _ in 0..200 {
            assert_eq!(j.tick(DT, arm.last(), &arm.measured()), JogStep::Idle);
        }
        for (hold, dir, n) in [(2, -1, 100), (3, 1, 100), (4, -1, 200)] {
            button(&mut j, &mut arm, hold, (G, dir), n);
            assert!(squeeze(&arm) <= 20.0 + 1e-9, "{}", squeeze(&arm));
        }
        assert!((squeeze(&arm) - 20.0).abs() < 1e-9);
    }

    // The grip lowered while it holds something, the arm at rest: no latch (the squeeze
    // is still the old one), and what is over it is let go of at the speed, by itself:
    // the goal comes nearer the gripper, never past it, and nothing else moves.
    #[test]
    fn a_grip_lowered_lets_go_of_the_rest() {
        let (mut j, mut arm) = holding(20.0);
        j.set_grip(Grip {
            joint: G,
            lead: rad(4.0),
        })
        .unwrap();
        let (sent, read) = (arm.last().to_vec(), arm.measured()[G]);
        for k in 0..60 {
            let was = arm.last()[G];
            match j.tick(DT, arm.last(), &arm.measured()) {
                JogStep::Goal(g) => arm.send(g),
                JogStep::Idle => {}
                step => panic!("{k}: {step:?}"),
            }
            let eased = (arm.last()[G] - was).to_degrees();
            assert!((-1e-9..=0.3 + 1e-9).contains(&eased), "{k}: {eased}");
        }
        assert_eq!(arm.last()[..G], sent[..G]);
        assert_eq!(arm.measured()[G], read, "it did not open");
        assert!((squeeze(&arm) - 4.0).abs() < 1e-9, "{}", squeeze(&arm));
        // done: nothing more is sent, whatever the gripper does after
        assert_eq!(j.tick(DT, arm.last(), &arm.measured()), JogStep::Idle);
        let mut pried = arm.measured();
        pried[G] += rad(3.0);
        assert_eq!(j.tick(DT, arm.last(), &pried), JogStep::Idle);
        // from here on it is the new one that is allowed for
        arm.stop = Some((G, arm.last()[G] + rad(14.1)));
        let step = j.tick(DT, arm.last(), &arm.measured());
        assert!(matches!(step, JogStep::Latch(_)), "{step:?}");
    }

    // Something keeps the gripper from opening, or opens it further than a thing
    // in it would: an error like any joint's.
    #[test]
    fn a_gripper_that_cannot_open_latches() {
        let (mut j, mut arm) = (jog(), Arm::at([0.0, 0.0, 0.0, 0.0, 0.0, 20.0], 2));
        let mut open = [0.0, 0.0, 0.0, 0.0, 0.0, 20.0];
        tick(&mut j, &mut arm, (120.0, 5.0), open).unwrap();
        open[G] = 90.0;
        let mut stuck = arm.measured();
        let why = (0..200).find_map(|_| {
            follow(&mut j, 1, (120.0, 5.0)).unwrap();
            j.lead(lead(open)).unwrap();
            let step = j.tick(DT, arm.last(), &stuck);
            stuck[..G].copy_from_slice(&arm.measured()[..G]);
            match step {
                JogStep::Lead { goal, .. } => arm.send(goal),
                JogStep::Latch(why) => return Some(why),
                other => panic!("{other:?}"),
            }
            None
        });
        assert!(why.expect("latched").starts_with("joint 6 is"));
        assert!((arm.last()[G] - rad(20.0)).to_degrees() < 10.0 + 18.0 + 3.0);
        // held by the thing in it: 5° and the usual 10° are allowed, no more
        for (off, latches) in [(14.5, false), (15.5, true)] {
            let (mut j, mut arm) = holding(5.0);
            arm.stop = Some((G, arm.last()[G] + rad(off)));
            let step = j.tick(DT, arm.last(), &arm.measured());
            assert_eq!(matches!(step, JogStep::Latch(_)), latches, "{off}");
        }
    }

    // Nothing else moves the arm while it follows: a press is refused, and
    // letting go of that press does not end the following. Its own release does,
    // for good.
    #[test]
    fn other_presses_are_refused_and_change_nothing() {
        let (mut j, mut arm) = (jog(), Arm::at([0.0; 6], 0));
        let p = (120.0, 10.0);
        tick(&mut j, &mut arm, p, [0.0; 6]).unwrap();
        assert_eq!(j.press(2, 0, 1).unwrap_err(), FOLLOWING);
        let to = vec![Some(0.5); 6];
        assert_eq!(j.press_target(3, to).unwrap_err(), FOLLOWING);
        let q = [0.0; 6];
        assert_eq!(j.press_run(4, 1, &q, &q).unwrap_err(), FOLLOWING);
        j.release(4);
        tick(&mut j, &mut arm, p, [0.0; 6]).unwrap();
        assert!(j.following());
        j.release(1);
        assert!(!j.following());
        assert_eq!(follow(&mut j, 1, p), Ok(false));
        // the presses refused are over as well
        assert_eq!(j.press(3, 0, 1), Ok(false));
        assert_eq!(j.press(5, 0, 1), Ok(true));
        // and while a button is held, following does not begin
        assert!(follow(&mut j, 6, p).unwrap_err().contains("let go"));
        assert!(!j.following());
    }

    // The window gone, the presses stop: so does the arm, and a new hold has to
    // match first again.
    #[test]
    fn a_hold_not_renewed_ends() {
        let (mut j, mut arm) = (jog(), Arm::at([0.0; 6], 0));
        let p = (120.0, 10.0);
        tick(&mut j, &mut arm, p, [1.0; 6]).unwrap();
        assert!(j.follow_state().unwrap().matched);
        for _ in 0..31 {
            j.lead(lead([1.0; 6])).unwrap();
            j.tick(DT, arm.last(), &arm.measured());
        }
        assert!(!j.following());
        assert_eq!(follow(&mut j, 1, p), Ok(false));
        assert_eq!(follow(&mut j, 2, p), Ok(true));
        assert_eq!(j.follow_speed(), None);
    }

    #[test]
    fn what_is_no_pose_and_no_way_to_follow_is_refused() {
        let mut j = jog();
        for p in [(0.0, 10.0), (f64::NAN, 10.0), (60.0, 0.0)] {
            assert!(follow(&mut j, 1, p).is_err(), "{p:?}");
        }
        let lead_of = |joint| Grip { joint, lead: 0.1 };
        assert!(j.set_grip(lead_of(6)).is_err());
        let mut l = lead([0.0; 6]);
        l.asked[3] = f64::NAN;
        assert!(j.lead(l).is_err());
        assert!(j
            .lead(Lead {
                asked: vec![0.0; 5],
                aim: vec![0.0; 5]
            })
            .is_err());
        // held with no pose yet, it sends nothing
        assert_eq!(follow(&mut j, 1, (60.0, 5.0)), Ok(true));
        assert_eq!(j.tick(DT, &[0.0; 6], &[0.0; 6]), JogStep::Idle);
    }
}
