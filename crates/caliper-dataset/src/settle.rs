//! Where a joint comes to rest against where it was told to be (D017, D019).
//!
//! While an arm moves, its reading trails its command, so the two differ by
//! an amount that says nothing. Once both stand still that lag is gone, and
//! what is left is an offset: the joint rests beside its command. Each joint
//! is looked at by itself, so a gripper that flickers or a second arm that
//! keeps moving does not hide the rests of the others.
//!
//! One such rest proves little. An arm folded onto the end of its travel
//! reads the same 6° off in every episode when the command goes on past the
//! stop, and is exact everywhere else (public SO-101 sets do this). So an
//! offset counts as the arm's own only when different poses agree on it
//! ([`Joint::offset`]), and one that shows at an end alone is told apart
//! ([`Joint::past_stop`]).
//!
//! The data cannot say WHY a joint rests off its command. Two arms calibrated
//! differently, a joint sagging under load and a hand in the way all look the
//! same here, so nothing below names a cause.

use crate::review::median;
use std::collections::{BTreeMap, BTreeSet};

/// The pose bands a joint's travel is split into.
const BANDS: usize = 5;
/// Episodes that must rest in a band before it counts.
const BAND_EPISODES: usize = 3;
/// A reading within this fraction of the joint's travel from its lowest or
/// highest reading is on the end of it.
const AT_END: f64 = 0.02;

/// One rest of one joint: a run of frames in which its command and its
/// reading both stood still.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Rest {
    /// The episode's place in the dataset.
    pub episode: usize,
    /// Median reading over the run.
    pub reading: f64,
    /// Median of `reading - command` over the run.
    pub offset: f64,
}

/// The rests of joint `j` in one episode: runs of frames each at the end of
/// `window` steps in which neither its command nor its reading moved more than
/// `tol`. A non-finite value is never at rest.
pub(crate) fn rests(
    episode: usize,
    command: &[Vec<f32>],
    reading: &[Vec<f32>],
    j: usize,
    tol: f64,
    window: usize,
) -> Vec<Rest> {
    let n = command.len().min(reading.len());
    if window == 0 || n <= window {
        return Vec::new();
    }
    let still = |rows: &[Vec<f32>], end: usize| {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for row in &rows[end - window..=end] {
            let v = f64::from(row[j]);
            if !v.is_finite() {
                return false;
            }
            lo = lo.min(v);
            hi = hi.max(v);
        }
        hi - lo <= tol
    };
    let mut runs: Vec<Vec<usize>> = Vec::new();
    for i in (window..n).filter(|&i| still(command, i) && still(reading, i)) {
        match runs.last_mut() {
            Some(run) if run.last() == Some(&(i - 1)) => run.push(i),
            _ => runs.push(vec![i]),
        }
    }
    runs.into_iter()
        .map(|run| {
            let over =
                |f: &dyn Fn(usize) -> f64| median(run.iter().map(|&i| f(i)).collect::<Vec<_>>());
            Rest {
                episode,
                reading: over(&|i| f64::from(reading[i][j])),
                offset: over(&|i| f64::from(reading[i][j]) - f64::from(command[i][j])),
            }
        })
        .collect()
}

/// An offset, and how many episodes show it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Shown {
    pub by: f64,
    pub episodes: usize,
}

/// What one joint's rests say, against the smallest offset that matters.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Joint {
    /// The joint rests off its command by the same amount in every pose it
    /// rests in, and those are at least two parts of its travel.
    pub offset: Option<Shown>,
    /// It rests on an end of its travel with the command further out, by an
    /// amount its other poses do not show.
    pub past_stop: Option<Shown>,
    /// It rests in some other pose too, where an arm that is off would show
    /// it. Without one, `past_stop` may be an arm that is off everywhere.
    pub elsewhere: bool,
}

/// Judge one joint by its rests: `lo`/`hi` are its lowest and highest reading
/// in the dataset, `limit` the smallest offset that matters, `share` the part
/// of the episodes resting in each part of the travel that must show it.
pub(crate) fn judge(rests: &[Rest], lo: f64, hi: f64, limit: f64, share: f64) -> Joint {
    let travel = hi - lo;
    if !(travel > 0.0 && limit > 0.0) {
        return Joint::default();
    }
    // one value per episode, so an episode of many rests does not outvote one
    // of few
    let per_episode = |keep: &dyn Fn(&Rest) -> bool| -> Vec<f64> {
        let mut by: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
        for r in rests.iter().filter(|r| keep(r)) {
            by.entry(r.episode).or_default().push(r.offset);
        }
        by.into_values().map(median).collect()
    };
    let enough = |v: &Vec<f64>| v.len() >= BAND_EPISODES;
    let middle = |v: &[f64]| median(v.to_vec());

    // on an end, and the command beyond it. Each end by itself: the two
    // offsets have opposite signs
    let below = |r: &Rest| r.reading - lo <= AT_END * travel && r.offset > 0.0;
    let above = |r: &Rest| hi - r.reading <= AT_END * travel && r.offset < 0.0;
    let band = |r: &Rest| (((r.reading - lo) / travel * BANDS as f64) as usize).min(BANDS - 1);
    let mut poses: Vec<Vec<f64>> = (0..BANDS)
        .map(|b| per_episode(&|r| !below(r) && !above(r) && band(r) == b))
        .filter(enough)
        .collect();
    let elsewhere = !poses.is_empty();
    let common = |poses: &[Vec<f64>]| median(poses.iter().map(|v| middle(v)).collect());
    // the same offset as `by`, give or take what sag varies by with the pose
    let agrees = |o: f64, by: f64| {
        o.signum() == by.signum()
            && o.abs() >= limit / 2.0
            && (o - by).abs() <= limit.max(by.abs() / 2.0)
    };

    let steady = |poses: &[Vec<f64>], by: f64| {
        poses.iter().all(|v| {
            agrees(middle(v), by)
                && v.iter().filter(|o| agrees(**o, by)).count() as f64 >= share * v.len() as f64
        })
    };

    // an end where the arm is off by what every other pose shows is one more
    // that shows it; an end alone is a stop
    let inner = common(&poses);
    let own = elsewhere && inner.abs() >= limit && steady(&poses, inner);
    let mut stops: Vec<Shown> = Vec::new();
    for end in [per_episode(&below), per_episode(&above)] {
        if !enough(&end) {
            continue;
        }
        if own && agrees(middle(&end), inner) {
            poses.push(end);
        } else {
            let past: Vec<f64> = end.into_iter().filter(|o| o.abs() >= limit).collect();
            if enough(&past) {
                stops.push(Shown {
                    by: middle(&past).abs(),
                    episodes: past.len(),
                });
            }
        }
    }

    let by = common(&poses);
    let offset = (poses.len() >= 2 && by.abs() >= limit && steady(&poses, by)).then(|| Shown {
        by,
        // (whatever it reads at a stop besides)
        episodes: rests
            .iter()
            .filter(|r| agrees(r.offset, by))
            .map(|r| r.episode)
            .collect::<BTreeSet<_>>()
            .len(),
    });
    Joint {
        offset,
        past_stop: stops.into_iter().max_by_key(|s| s.episodes),
        elsewhere,
    }
}

/// Running correlation of one joint's command and reading: whether the
/// reading follows the command at all. Commands that are not positions
/// (deltas, velocities, torques) do not, and an offset between such a command
/// and a position means nothing.
#[derive(Clone, Default)]
pub(crate) struct Follow {
    n: f64,
    a: f64,
    s: f64,
    aa: f64,
    ss: f64,
    c: f64,
}

impl Follow {
    pub(crate) fn push(&mut self, command: f64, reading: f64) {
        if !(command.is_finite() && reading.is_finite()) {
            return;
        }
        // Welford's update, for two variables
        self.n += 1.0;
        let (da, ds) = (command - self.a, reading - self.s);
        self.a += da / self.n;
        self.s += ds / self.n;
        self.aa += da * (command - self.a);
        self.ss += ds * (reading - self.s);
        self.c += da * (reading - self.s);
    }

    /// Pearson's r; 0 when either side never moved.
    pub(crate) fn r(&self) -> f64 {
        let d = (self.aa * self.ss).sqrt();
        if d > 0.0 { self.c / d } else { 0.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(v: &[f32]) -> Vec<Vec<f32>> {
        v.iter().map(|&x| vec![x]).collect()
    }

    fn one(command: &[f32], reading: &[f32], window: usize) -> Vec<Rest> {
        rests(4, &rows(command), &rows(reading), 0, 0.1, window)
    }

    #[test]
    fn a_lag_is_not_an_offset() {
        // the command moves 1 per frame and stops; the reading trails by 3
        // frames and catches up
        let command: Vec<f32> = (0..40).map(|k| (k as f32).min(20.0)).collect();
        let reading: Vec<f32> = (0..40)
            .map(|k| ((k as f32) - 3.0).clamp(0.0, 20.0))
            .collect();
        assert_eq!(
            one(&command, &reading, 5),
            vec![Rest {
                episode: 4,
                reading: 20.0,
                offset: 0.0,
            }]
        );
    }

    #[test]
    fn each_stop_is_its_own_rest() {
        let mut v = vec![0.0f32; 12];
        v.extend((0..10).map(|k| k as f32));
        v.extend([9.0; 12]);
        let c: Vec<f32> = v.iter().map(|x| x + 2.5).collect();
        let r = one(&c, &v, 5);
        assert_eq!(r.len(), 2, "{r:?}");
        assert_eq!((r[0].reading, r[1].reading), (0.0, 9.0));
        assert!(r.iter().all(|r| r.offset == -2.5));
    }

    #[test]
    fn a_joint_rests_whatever_the_others_do() {
        let (mut c, mut s) = (rows(&[10.0; 20]), rows(&[4.0; 20]));
        for k in 0..20 {
            c[k].push(k as f32);
            s[k].push(k as f32 - 1.0);
        }
        let r = rests(0, &c, &s, 0, 0.1, 5);
        assert_eq!((r.len(), r[0].offset), (1, -6.0));
        assert_eq!(rests(0, &c, &s, 1, 0.1, 5), vec![]);
    }

    #[test]
    fn a_joint_that_never_rests_has_none() {
        let v: Vec<f32> = (0..40).map(|k| k as f32).collect();
        assert_eq!(one(&v, &v, 5), vec![]);
        // too short to tell, and a window of nothing
        assert_eq!(one(&[1.0; 5], &[1.0; 5], 5), vec![]);
        assert_eq!(one(&[1.0; 9], &[1.0; 9], 0), vec![]);
    }

    #[test]
    fn a_non_finite_value_is_never_at_rest() {
        let mut c = [1.0; 12];
        c[6] = f32::NAN;
        // frame 5 alone: every later window holds the NaN
        let r = one(&c, &[2.0; 12], 5);
        assert_eq!((r.len(), r[0].offset), (1, 1.0));
        assert_eq!(one(&c[1..], &[2.0; 11], 5), vec![]);
    }

    /// Rests of `n` episodes at each (reading, offset).
    fn at(n: usize, poses: &[(f64, f64)]) -> Vec<Rest> {
        (0..n)
            .flat_map(|e| {
                poses.iter().map(move |&(reading, offset)| Rest {
                    episode: e,
                    reading,
                    offset,
                })
            })
            .collect()
    }

    fn of(r: &[Rest]) -> Joint {
        judge(r, -100.0, 100.0, 4.0, 0.8)
    }

    fn all_ten(by: f64) -> Option<Shown> {
        Some(Shown { by, episodes: 10 })
    }

    #[test]
    fn an_offset_in_every_pose_is_the_arms_own() {
        let j = of(&at(10, &[(-50.0, 6.0), (10.0, 5.0), (60.0, 7.0)]));
        assert_eq!((j.offset, j.past_stop), (all_ten(6.0), None));
        // both ends of the reach and nothing between: still two poses
        let j = of(&at(10, &[(-100.0, 6.0), (100.0, 6.0)]));
        assert_eq!((j.offset, j.past_stop), (all_ten(6.0), None));
        // and an arm that is off is off at the end it parks at, too
        let j = of(&at(10, &[(-100.0, 6.5), (10.0, 6.0)]));
        assert_eq!((j.offset, j.past_stop), (all_ten(6.25), None));
    }

    #[test]
    fn an_arm_folded_onto_its_stop_is_not_off() {
        // the public sets that taught this: 6.4 at the low end in every
        // episode, under 1 elsewhere
        let j = of(&at(10, &[(-100.0, 6.4), (10.0, 0.9), (60.0, 0.8)]));
        assert_eq!((j.offset, j.past_stop), (None, all_ten(6.4)));
        // the high end, where past it is the other way
        let j = of(&at(10, &[(100.0, -11.0), (10.0, 0.0)]));
        assert_eq!((j.offset, j.past_stop), (None, all_ten(11.0)));
        assert!(j.elsewhere);
        // both ends in every episode: they do not cancel out
        let j = of(&at(10, &[(-100.0, 8.0), (10.0, 0.0), (100.0, -8.0)]));
        assert_eq!((j.offset, j.past_stop), (None, all_ten(8.0)));
        // on the end but short of it: not past it
        let j = of(&at(10, &[(-100.0, -6.0), (10.0, 0.0)]));
        assert_eq!((j.offset, j.past_stop), (None, None));
        // nowhere but on the end: a stop and an arm that is off look the same
        let j = of(&at(10, &[(-100.0, 6.4)]));
        assert!(j.past_stop.is_some() && !j.elsewhere);
    }

    #[test]
    fn a_stop_does_not_hide_an_arm_that_is_off() {
        // off by -6 in its working poses; folded, the command is past the stop
        let j = of(&at(10, &[(-100.0, 8.0), (10.0, -6.0), (60.0, -6.0)]));
        assert_eq!((j.offset, j.past_stop), (all_ten(-6.0), all_ten(8.0)));
        // and an offset that some poses do not show does not hide the stop
        let j = of(&at(
            10,
            &[(-100.0, 6.0), (-50.0, 6.0), (10.0, 6.0), (80.0, 0.0)],
        ));
        assert_eq!((j.offset, j.past_stop), (None, all_ten(6.0)));
    }

    #[test]
    fn one_pose_or_a_mixed_offset_says_nothing() {
        // the same pose every time: a table under it looks the same
        assert_eq!(of(&at(10, &[(10.0, 6.0)])).offset, None);
        // each way by pose, one pose without it, and two that disagree: no
        // pose shows the 6 in the middle of 1.9 and 10.1
        for poses in [
            [(-50.0, 6.0), (10.0, 6.0), (60.0, -6.0)],
            [(-50.0, 9.0), (10.0, 9.0), (60.0, 0.5)],
            [(-50.0, 1.9), (10.0, 6.0), (60.0, 10.1)],
        ] {
            assert_eq!(of(&at(10, &poses)).offset, None, "{poses:?}");
        }
        // half the episodes only
        let mut r = at(10, &[(-50.0, 6.0), (60.0, 6.0)]);
        for r in r.iter_mut().filter(|r| r.episode < 4) {
            r.offset = 0.0;
        }
        assert_eq!(of(&r).offset, None);
        // two episodes are too few for a pose
        assert_eq!(of(&at(2, &[(-50.0, 6.0), (60.0, 6.0)])), Joint::default());
        // a joint without travel
        let r = at(10, &[(0.0, 6.0)]);
        assert_eq!(judge(&r, 0.0, 0.0, 4.0, 0.8), Joint::default());
    }

    #[test]
    fn follow_tells_a_position_from_a_delta() {
        let (mut pos, mut delta) = (Follow::default(), Follow::default());
        let q = |k: usize| (k as f64 * 0.1).sin();
        for k in 0..200 {
            pos.push(q(k + 1) + 0.3, q(k));
            delta.push(q(k + 1) - q(k), q(k));
        }
        pos.push(f64::NAN, 0.0);
        assert!(pos.r() > 0.98, "{}", pos.r());
        assert!(delta.r().abs() < 0.3, "{}", delta.r());
        assert_eq!(Follow::default().r(), 0.0);
    }
}
