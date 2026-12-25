//! Chunks of actions on a clock: where a policy wants the arm now.
//!
//! A policy answers one look at the world with a chunk: where to be at each of the next
//! frames, counted from that look. It is played on the policy's own clock, which starts
//! at 0 and runs only while there is something to play:
//!
//! - **An answer is late.** It is for the moment it was asked at. What was meant for the
//!   time it took to come is skipped, or the arm would do it twice.
//! - **The next is asked for ahead** ([`Player::wants`]), so that the arm does not stop
//!   between chunks. Later than that, the rest of the old one is played, then the clock
//!   and the arm wait.
//! - **The path is kept, the pace is not.** Where the policy is faster than it may be, the
//!   clock runs slower; no joint cuts a corner for being the fast one.
//! - **A new chunk starts elsewhere.** Up to [`NEAR`] off, the arm slides over on its way.
//!   Further, it first goes straight there: the line its path was checked with. The first
//!   one, from wherever the arm was, slowly.

/// This near the chunk's path the arm is on it, rad (2°).
pub const NEAR: f64 = 2.0 * std::f64::consts::PI / 180.0;

/// Asked for this much earlier than the last answers took, s: they vary.
const SPARE_S: f64 = 0.06;

/// A chunk, its rows cleared to go.
#[derive(Clone, Debug, PartialEq)]
pub struct Rows {
    /// The policy's clock when it was asked ([`Player::time`]), s.
    pub asked: f64,
    /// Where to be at `asked`, one frame later, and so on: joint angles, rad.
    pub rows: Vec<Vec<f64>>,
}

/// The most a joint may turn, rad/s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Speeds {
    /// On the way to where the first chunk starts.
    pub approach: f64,
    pub play: f64,
}

/// What playing came to, since it began.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Played {
    /// All the time since the first chunk came, s.
    pub time: f64,
    /// Of it, spent with nothing left to play: the policy was late, or its path ended.
    pub waited: f64,
    /// Of it, lost by going slower than the policy asked.
    pub slowed: f64,
}

/// Plays one hold's chunks.
#[derive(Clone, Debug)]
pub struct Player {
    fps: f64,
    /// How many rows of a chunk are played before it looks again.
    steps: usize,
    time: f64,
    chunk: Option<Rows>,
    /// Where the arm was last wanted.
    at: Vec<f64>,
    /// On the chunk's path, or near it.
    on: bool,
    /// It has been on one.
    begun: bool,
    played: Played,
}

impl Player {
    /// For a policy trained at `fps` actions a second, which looks again after `steps` of
    /// them, and an arm whose goal is `at`.
    pub fn new(fps: f64, steps: usize, at: Vec<f64>) -> Self {
        Self {
            fps,
            steps,
            time: 0.0,
            chunk: None,
            at,
            on: true,
            begun: false,
            played: Played::default(),
        }
    }

    /// The policy's clock, s.
    pub fn time(&self) -> f64 {
        self.time
    }

    pub fn played(&self) -> Played {
        self.played
    }

    /// Where the arm was last wanted.
    pub fn at(&self) -> &[f64] {
        &self.at
    }

    /// It is on the way to where the first chunk starts.
    pub fn approaches(&self) -> bool {
        self.chunk.is_some() && !self.on && !self.begun
    }

    /// Where the arm would be wanted now, playing `chunk`.
    pub fn start_of(&self, chunk: &Rows) -> Option<Vec<f64>> {
        Self::row(&chunk.rows, (self.time - chunk.asked) * self.fps)
    }

    /// Play `chunk` from now on, in place of what is left of the one before. One without
    /// rows is nothing to play.
    pub fn give(&mut self, chunk: Rows) {
        let start = self.start_of(&chunk);
        self.on = start
            .as_ref()
            .is_none_or(|to| farthest(&self.at, to) <= NEAR);
        self.chunk = start.is_some().then_some(chunk);
    }

    /// The arm is not to go on: it stays at `at`, and there is nothing to play.
    pub fn stay(&mut self, at: Vec<f64>) {
        self.at = at;
        self.chunk = None;
    }

    /// What is left of the chunk after its first `rows`, s on the policy's clock.
    fn after(&self, rows: usize) -> f64 {
        self.chunk.as_ref().map_or(0.0, |c| {
            let last = rows.min(c.rows.len() - 1) as f64;
            (c.asked + last / self.fps - self.time).max(0.0)
        })
    }

    /// What is left to play, s on the policy's clock.
    pub fn left(&self) -> f64 {
        self.after(usize::MAX)
    }

    /// Whether it is time to ask for the next chunk, if an answer takes `takes` s. Ahead,
    /// unless more than half of a chunk would be over by the time it came: then at its
    /// end, and all of the next is played.
    pub fn wants(&self, takes: f64) -> bool {
        let all = self
            .chunk
            .as_ref()
            .map_or(0.0, |c| (c.rows.len() - 1) as f64 / self.fps);
        let ahead = takes + SPARE_S;
        self.after(self.steps) <= if ahead > all / 2.0 { 1e-9 } else { ahead }
    }

    /// Where the arm is wanted `dt` s on. `None` with nothing to play.
    pub fn step(&mut self, dt: f64, speeds: Speeds) -> Option<Vec<f64>> {
        let chunk = self.chunk.as_ref()?;
        self.played.time += dt;
        let row = |time: f64| Self::row(&chunk.rows, (time - chunk.asked) * self.fps);
        let here = row(self.time)?;
        let at = &mut self.at;
        if !self.on {
            // straight there; the clock waits
            let speed = if self.begun {
                speeds.play
            } else {
                speeds.approach
            };
            let left = farthest(at, &here);
            if left > speed * dt {
                let f = speed * dt / left;
                at.iter_mut()
                    .zip(&here)
                    .for_each(|(a, h)| *a += (h - *a) * f);
                // (going to the start slowly is not the policy asking for too much)
                if self.begun {
                    self.played.slowed += dt;
                }
                return Some(at.clone());
            }
            self.on = true;
        }
        self.begun = true;
        let speed = speeds.play;
        let end = chunk.asked + (chunk.rows.len() - 1) as f64 / self.fps;
        let left = (end - self.time).max(0.0);
        // the pace at which the fastest joint may keep up from here
        let ahead = dt.min(left);
        let turns = farthest(&here, &row(self.time + ahead)?);
        // (while it slides over, half of what it may turn is for that)
        let off = farthest(at, &here);
        let may = if off > 1e-9 { speed / 2.0 } else { speed };
        let pace = if turns > may * ahead {
            may * ahead / turns
        } else {
            1.0
        };
        let go = left.min(dt * pace);
        self.time += go;
        self.played.waited += (dt - go / pace).max(0.0);
        self.played.slowed += go / pace - go;
        let to = row(self.time)?;
        let left = farthest(at, &to);
        let f = if left > speed * dt {
            speed * dt / left
        } else {
            1.0
        };
        at.iter_mut().zip(&to).for_each(|(a, t)| *a += (t - *a) * f);
        Some(at.clone())
    }

    /// The row at `k` frames after the first, between two of them; the first before it,
    /// the last after it.
    fn row(rows: &[Vec<f64>], k: f64) -> Option<Vec<f64>> {
        let last = rows.len().checked_sub(1)?;
        let k = k.clamp(0.0, last as f64);
        let (i, f) = (k.floor() as usize, k.fract());
        let (a, b) = (&rows[i], &rows[(i + 1).min(last)]);
        Some(a.iter().zip(b).map(|(a, b)| a + (b - a) * f).collect())
    }
}

/// The most any joint is apart.
pub fn farthest(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FPS: f64 = 30.0;
    const DT: f64 = 0.01;

    /// Two joints, `n` rows from `from`, the first joint turning `v` rad/s.
    fn line(asked: f64, from: f64, v: f64, n: usize) -> Rows {
        let at = |k: usize| from + v * k as f64 / FPS;
        Rows {
            asked,
            rows: (0..n).map(|k| vec![at(k), -0.5 * at(k)]).collect(),
        }
    }

    /// An arm on `line`'s path, its first joint at `from`.
    fn player(from: f64) -> Player {
        Player::new(FPS, usize::MAX, vec![from, -0.5 * from])
    }

    fn at_most(play: f64) -> Speeds {
        Speeds {
            approach: 0.2,
            play,
        }
    }

    fn near(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn a_chunk_is_played_at_its_own_rate_then_waits() {
        let mut p = player(0.2);
        assert_eq!(p.step(DT, at_most(1.0)), None);
        assert!(p.wants(0.0));
        p.give(line(0.0, 0.2, 0.5, 31));
        assert!(near(p.step(0.0, at_most(1.0)).unwrap()[0], 0.2));
        assert!(near(p.left(), 1.0));
        for k in 1..=100 {
            let at = p.step(DT, at_most(1.0)).unwrap();
            assert!(near(at[0], 0.2 + 0.5 * DT * f64::from(k)), "{k}: {at:?}");
            assert!(near(at[1], -0.5 * at[0]));
        }
        for _ in 0..50 {
            assert!(near(p.step(DT, at_most(1.0)).unwrap()[0], 0.7));
        }
        let played = p.played();
        assert!(
            near(played.time, 1.5) && near(played.waited, 0.5),
            "{played:?}"
        );
        assert!(near(played.slowed, 0.0));
        assert!(near(p.time(), 1.0), "the clock waits too");
    }

    // Studio says before a run how long the arm will stand after each answer
    // (`pauseOf` in pilot.ts). The same table is in its test.
    #[test]
    fn how_long_it_stands_between_answers() {
        for (chunk, steps, takes, pause) in [
            (100, 100, 0.02, 0.0),
            (50, 50, 0.25, 0.0),
            (50, 50, 0.7, 0.0),
            (50, 50, 1.0, 1.0), // no longer asked ahead
            (50, 50, 1.9, 1.9),
            (50, 10, 1.0, 0.18), // after every other one
            (100, 1, 2.0, 0.35), // the same
            (15, 8, 0.1, 0.0),
            (15, 8, 0.23, 0.03),
            (15, 8, 0.44, 0.24),
            (15, 8, 2.15, 1.95),
        ] {
            let mut p = Player::new(FPS, steps, vec![0.0, 0.0]);
            let (mut due, mut answers, mut from) = (None, 0, Played::default());
            // (the first has nothing before it)
            while answers < 21 {
                if due.is_none() && p.wants(if answers == 0 { 0.0 } else { takes }) {
                    due = Some((takes, p.time()));
                }
                if let Some((left, asked)) = &mut due {
                    *left -= DT;
                    if *left < 1e-9 {
                        p.give(line(*asked, 0.0, 0.0, chunk));
                        answers += 1;
                        if answers == 1 {
                            from = p.played();
                        }
                        due = None;
                    }
                }
                p.step(DT, at_most(1.0));
            }
            let stood = (p.played().waited - from.waited) / 20.0;
            assert!(
                (stood - pause).abs() < 0.04,
                "{chunk} {steps} {takes}: {stood}"
            );
        }
    }

    #[test]
    fn what_was_meant_for_the_time_an_answer_took_is_not_done_again() {
        let mut p = player(0.0);
        p.give(line(0.0, 0.0, 0.5, 31));
        (0..80).for_each(|_| drop(p.step(DT, at_most(1.0))));
        // asked now, there 0.15 s later: the arm went on meanwhile
        let asked = p.time();
        (0..15).for_each(|_| drop(p.step(DT, at_most(1.0))));
        p.give(line(asked, 0.5 * asked, 0.5, 31));
        for k in 1..=60 {
            let at = p.step(DT, at_most(1.0)).unwrap()[0];
            assert!(near(at, 0.5 * (0.95 + DT * f64::from(k))), "{k}: {at}");
        }
        assert!(near(p.played().waited, 0.0));
    }

    // Asked at the end of a chunk, answered 0.4 s later: the arm stood still, and nothing
    // was meant to happen meanwhile.
    #[test]
    fn a_late_answer_is_played_from_where_the_arm_waited() {
        let mut p = player(0.0);
        p.give(line(0.0, 0.0, 0.5, 31));
        (0..140).for_each(|_| drop(p.step(DT, at_most(1.0))));
        p.give(line(1.0, 0.5, 0.5, 31));
        assert!(near(p.step(DT, at_most(1.0)).unwrap()[0], 0.505));
        assert!(near(p.played().waited, 0.4));
    }

    #[test]
    fn the_next_is_asked_for_ahead() {
        let mut p = player(0.0);
        p.give(line(0.0, 0.0, 0.5, 31));
        let asks = |p: &mut Player, takes: f64| {
            let mut t = 0;
            while !p.wants(takes) {
                p.step(DT, at_most(1.0));
                t += 1;
            }
            f64::from(t) * DT
        };
        assert!((asks(&mut p, 0.3) - (1.0 - 0.3 - SPARE_S)).abs() <= DT);
        assert!((asks(&mut p, 0.1) - 0.2).abs() <= DT);
    }

    // It looks again after the rows it was made for, and plays the rest while it waits.
    #[test]
    fn a_policy_that_looks_again_early_is_asked_early() {
        let mut p = Player::new(FPS, 15, vec![0.0; 2]);
        p.give(line(0.0, 0.0, 0.5, 31));
        let mut t = 0.0;
        while !p.wants(0.1) {
            p.step(DT, at_most(1.0));
            t += DT;
        }
        assert!((t - (0.5 - 0.1 - SPARE_S)).abs() <= DT, "{t}");
        assert!(p.left() > 0.6);
        (0..60).for_each(|_| drop(p.step(DT, at_most(1.0))));
        assert!(near(p.played().waited, 0.0), "{:?}", p.played());
        assert!(p.at()[0] > 0.45);
    }

    // The first chunk starts 23° away: slowly there, then at its own rate.
    #[test]
    fn the_first_chunk_is_approached_slowly() {
        let mut p = player(0.0);
        p.give(line(0.0, 0.4, 0.5, 31));
        assert!(p.approaches());
        let mut n = 0;
        while p.approaches() {
            let before = p.at().to_vec();
            let at = p.step(DT, at_most(1.0)).unwrap();
            assert!(farthest(&at, &before) <= 0.2 * DT + 1e-3 || !p.approaches());
            n += 1;
            assert!(n < 1000);
        }
        assert!((f64::from(n) * DT - 2.0).abs() < 0.02, "{n}");
        let t = p.time();
        p.step(0.1, at_most(1.0));
        assert!(near(p.time(), t + 0.1));
        // the second one, as far off, at the speed it plays at
        let asked = p.time();
        p.give(line(asked, 0.1, 0.5, 31));
        assert!(!p.approaches());
        assert!(near(p.played().slowed, 0.0));
        let before = p.at().to_vec();
        assert!(near(
            farthest(&p.step(DT, at_most(1.0)).unwrap(), &before),
            DT
        ));
        // which is lost time
        assert!(near(p.played().slowed, DT));
    }

    // 6 s for an answer good for 1 s: asked ahead, each would be over when it came.
    #[test]
    fn a_policy_slower_than_its_chunks_still_gets_them_played() {
        let mut p = player(0.0);
        p.give(line(0.0, 0.0, 0.5, 31));
        for k in 1..=4 {
            let mut n = 0;
            while !p.wants(6.0) {
                p.step(DT, at_most(1.0));
                n += 1;
                assert!(n < 200);
            }
            assert!(p.at()[0] > 0.5 * f64::from(k) - 0.01, "{k}: {:?}", p.at());
            let asked = p.time();
            (0..600).for_each(|_| drop(p.step(DT, at_most(1.0))));
            p.give(line(asked, 0.5 * asked, 0.5, 31));
        }
        assert!((p.played().waited - 24.0).abs() < 0.1, "{:?}", p.played());
    }

    // Twice as fast as it may go: the same path in twice the time.
    #[test]
    fn too_fast_a_chunk_goes_slower_along_the_same_path() {
        let mut p = player(0.0);
        // a corner: the second joint turns only from the middle on
        let rows = (0..=30)
            .map(|k| vec![k as f64 / FPS, (k as f64 - 15.0).max(0.0) / FPS])
            .collect();
        p.give(Rows { asked: 0.0, rows });
        let mut before = p.step(0.0, at_most(0.5)).unwrap();
        for k in 0..200 {
            let at = p.step(DT, at_most(0.5)).unwrap();
            assert!(farthest(&at, &before) <= 0.5 * DT + 1e-9, "{k}");
            assert!(near(at[1], (at[0] - 0.5).max(0.0)), "off the path: {at:?}");
            before = at;
        }
        assert!((before[0] - 1.0).abs() < 0.02, "{before:?}");
        assert!((p.played().slowed - 1.0).abs() < 0.03, "{:?}", p.played());
        assert!(near(p.played().waited, 0.0));
    }

    #[test]
    fn a_chunk_that_starts_a_little_off_is_joined_on_the_way() {
        let mut p = player(0.0);
        p.give(line(0.0, 0.0, 0.5, 31));
        (0..50).for_each(|_| drop(p.step(DT, at_most(1.0))));
        p.give(line(0.5, 0.25 + 0.03, 0.5, 31));
        let (mut before, mut joined) = (p.at().to_vec(), None);
        for k in 1..=50 {
            let at = p.step(DT, at_most(1.0)).unwrap();
            assert!(at[0] >= before[0] - 1e-9, "never back");
            assert!(farthest(&at, &before) <= DT + 1e-9, "no jump: {k}");
            if near(at[0], 0.28 + 0.5 * (p.time() - 0.5)) {
                joined = joined.or(Some(k));
            }
            before = at;
        }
        assert!(joined.is_some_and(|k| k < 10), "{joined:?}");
        assert!(p.time() > 0.95, "the clock hardly waited: {}", p.time());
    }

    // Its fastest joint asks for twice the most, and starts 1.7° ahead: the arm still gets
    // there, for the clock leaves it some speed for that.
    #[test]
    fn a_chunk_faster_than_the_arm_is_joined_too() {
        let mut p = player(0.0);
        p.give(line(0.0, 0.0, 0.0, 31));
        p.step(DT, at_most(1.0));
        p.give(line(p.time(), 0.03, 2.0, 31));
        let start = p.time();
        (0..10).for_each(|_| drop(p.step(DT, at_most(1.0))));
        let there = 0.03 + 2.0 * (p.time() - start);
        assert!(near(p.at()[0], there), "{:?}, not {there}", p.at());
    }

    // An answer half a second late: it is where the chunk is by now that counts, not where
    // it began, and that is far.
    #[test]
    fn a_late_answer_is_near_or_far_by_where_it_is_now() {
        let mut p = player(0.0);
        p.give(line(0.0, 0.0, 0.5, 31));
        (0..50).for_each(|_| drop(p.step(DT, at_most(1.0))));
        p.give(line(0.0, p.at()[0], 0.5, 31));
        let t = p.time();
        p.step(DT, at_most(1.0));
        assert!(near(p.time(), t), "its clock waits: {} {t}", p.time());
    }

    // 20° off: straight to where the chunk is, its clock waiting, then along it.
    #[test]
    fn a_chunk_that_starts_far_off_is_gone_to_first() {
        let mut p = player(0.0);
        p.give(line(0.0, 0.0, 0.5, 31));
        (0..50).for_each(|_| drop(p.step(DT, at_most(1.0))));
        let from = p.at().to_vec();
        let next = line(0.5, 0.6, 0.5, 31);
        let to = next.rows[0].clone();
        p.give(next);
        let mut n = 0;
        while p.time() <= 0.5 + 1e-9 {
            let at = p.step(DT, at_most(1.0)).unwrap();
            if p.time() <= 0.5 + 1e-9 {
                let f = (at[0] - from[0]) / (to[0] - from[0]);
                assert!(near(at[1], from[1] + (to[1] - from[1]) * f), "bent: {at:?}");
            }
            n += 1;
            assert!(n < 100);
        }
        assert!((f64::from(n) * DT - 0.35).abs() < 0.02, "{n}");
    }

    #[test]
    fn nothing_to_play_is_no_chunk() {
        let mut p = player(0.0);
        p.give(Rows {
            asked: 0.0,
            rows: Vec::new(),
        });
        assert_eq!(p.step(DT, at_most(1.0)), None);
        // a single row is a place to be
        p.give(line(0.0, 0.03, 0.0, 1));
        (0..10).for_each(|_| drop(p.step(DT, at_most(1.0))));
        assert!(near(p.at()[0], 0.03));
        assert!(p.wants(0.0) && near(p.left(), 0.0));
    }
}
