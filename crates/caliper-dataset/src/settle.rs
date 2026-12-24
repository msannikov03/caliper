//! Where the arm comes to rest against where it was told to be (D017, D019).
//!
//! While an arm moves, its reading trails its command, so the two differ by
//! an amount that says nothing. Once both stand still that lag is gone, and
//! what is left is an offset: the joint rests beside its command.
//!
//! One such rest proves little. An arm folded onto the end of its travel
//! reads the same 6° off in every episode when the command goes on past the
//! stop, and is exact everywhere else (public SO-101 sets do this). So rests
//! on an end of the travel are told apart ([`Joint::past_stop`]), and an
//! offset counts as the arm's own only when it shows in different poses
//! ([`Joint::offset`]).
//!
//! The data cannot say WHY a joint rests off its command. Two arms calibrated
//! differently, a joint sagging under load and a hand in the way all look the
//! same here, so nothing below names a cause.

use crate::review::median;

/// The pose bands a joint's travel is split into.
const BANDS: usize = 5;
/// Episodes that must rest in a band before it counts.
const BAND_EPISODES: usize = 3;
/// A reading within this fraction of the joint's travel from its lowest or
/// highest reading is on the end of it.
const AT_END: f64 = 0.02;

/// One rest: a run of frames in which command and reading both stood still.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Rest {
    /// The episode's place in the dataset.
    pub episode: usize,
    pub frames: usize,
    /// Median reading over the run, per joint.
    pub reading: Vec<f64>,
    /// Median of `reading - command` over the run, per joint.
    pub offset: Vec<f64>,
}

/// The rests of one episode: runs of frames each at the end of `window` steps
/// in which no joint of the command or the reading moved more than its `tol`.
/// Rows holding a non-finite value are never at rest.
pub(crate) fn rests(
    episode: usize,
    command: &[Vec<f32>],
    reading: &[Vec<f32>],
    tol: &[f64],
    window: usize,
) -> Vec<Rest> {
    let n = command.len().min(reading.len());
    let dim = tol.len();
    if window == 0 || n <= window || dim == 0 {
        return Vec::new();
    }
    let still = |rows: &[Vec<f32>], end: usize| {
        (0..dim).all(|j| {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for row in &rows[end - window..=end] {
                let v = f64::from(row[j]);
                if !v.is_finite() {
                    return false;
                }
                lo = lo.min(v);
                hi = hi.max(v);
            }
            hi - lo <= tol[j]
        })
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
            let over = |f: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
                (0..dim)
                    .map(|j| median(run.iter().map(|&i| f(i, j)).collect()))
                    .collect()
            };
            Rest {
                episode,
                frames: run.len(),
                reading: over(&|i, j| f64::from(reading[i][j])),
                offset: over(&|i, j| f64::from(reading[i][j]) - f64::from(command[i][j])),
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
    /// The joint rests off its command the same way in every pose it rests
    /// in, and those are at least two bands of its travel.
    pub offset: Option<Shown>,
    /// It rests on an end of its travel with the command further out.
    pub past_stop: Option<Shown>,
    /// It rests in some other pose too, where an arm that is off would show
    /// it. Without one, `past_stop` may be an arm that is off everywhere.
    pub elsewhere: bool,
}

/// Judge joint `j`: `lo`/`hi` are its lowest and highest reading in the
/// dataset, `limit` the smallest offset that matters, `share` the part of the
/// episodes (of those that rest in a band) that must show it.
pub(crate) fn judge(rests: &[Rest], j: usize, lo: f64, hi: f64, limit: f64, share: f64) -> Joint {
    let travel = hi - lo;
    if !(travel > 0.0 && limit > 0.0) {
        return Joint::default();
    }
    // on an end, and the command beyond it
    let below = |r: &Rest| r.reading[j] - lo <= AT_END * travel && r.offset[j] > 0.0;
    let above = |r: &Rest| hi - r.reading[j] <= AT_END * travel && r.offset[j] < 0.0;
    let past = |r: &Rest| below(r) || above(r);
    // one value per episode, so an episode of many rests does not outvote one
    // of few
    let per_episode = |keep: &dyn Fn(&Rest) -> bool| -> Vec<f64> {
        let mut by: std::collections::BTreeMap<usize, Vec<f64>> = Default::default();
        for r in rests.iter().filter(|r| keep(r)) {
            by.entry(r.episode).or_default().push(r.offset[j]);
        }
        by.into_values().map(median).collect()
    };

    // each end by itself: the two offsets have opposite signs
    let beyond = |end: &dyn Fn(&Rest) -> bool| {
        let v = per_episode(&|r| end(r) && r.offset[j].abs() >= limit);
        Shown {
            episodes: v.len(),
            by: median(v).abs(),
        }
    };
    let past_stop = [beyond(&below), beyond(&above)]
        .into_iter()
        .filter(|s| s.episodes >= BAND_EPISODES)
        .max_by_key(|s| s.episodes);

    let band = |r: &Rest| (((r.reading[j] - lo) / travel * BANDS as f64) as usize).min(BANDS - 1);
    let bands: Vec<Vec<f64>> = (0..BANDS)
        .map(|b| per_episode(&|r| !past(r) && band(r) == b))
        .filter(|v| v.len() >= BAND_EPISODES)
        .collect();
    let by = median(bands.iter().map(|v| median(v.clone())).collect());
    let shows = |o: &f64| o.signum() == by.signum() && o.abs() >= limit / 2.0;
    let steady = bands
        .iter()
        .all(|v| v.iter().filter(|o| shows(o)).count() as f64 >= share * v.len() as f64);
    let offset = (bands.len() >= 2 && by.abs() >= limit && steady).then(|| Shown {
        by,
        episodes: per_episode(&|r| !past(r))
            .iter()
            .filter(|o| shows(o))
            .count(),
    });
    Joint {
        offset,
        past_stop,
        elsewhere: !bands.is_empty(),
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

    #[test]
    fn a_lag_is_not_an_offset() {
        // the command moves 1 per frame and stops; the reading trails by 3
        // frames and catches up
        let command: Vec<f32> = (0..40).map(|k| (k as f32).min(20.0)).collect();
        let reading: Vec<f32> = (0..40)
            .map(|k| ((k as f32) - 3.0).clamp(0.0, 20.0))
            .collect();
        let r = rests(4, &rows(&command), &rows(&reading), &[0.1], 5);
        assert_eq!(
            r,
            vec![Rest {
                episode: 4,
                // from 5 steps after the reading's last move (frame 23) on
                frames: 40 - 28,
                reading: vec![20.0],
                offset: vec![0.0],
            }]
        );
    }

    #[test]
    fn each_stop_is_its_own_rest() {
        let mut v = vec![0.0f32; 12];
        v.extend((0..10).map(|k| k as f32));
        v.extend([9.0; 12]);
        let c: Vec<f32> = v.iter().map(|x| x + 2.5).collect();
        let r = rests(0, &rows(&c), &rows(&v), &[0.1], 5);
        assert_eq!(r.len(), 2, "{r:?}");
        assert_eq!((r[0].reading[0], r[1].reading[0]), (0.0, 9.0));
        assert!(r.iter().all(|r| r.offset == [-2.5]));
    }

    #[test]
    fn an_arm_that_never_rests_has_none() {
        let v: Vec<f32> = (0..40).map(|k| k as f32).collect();
        assert_eq!(rests(0, &rows(&v), &rows(&v), &[0.1], 5), vec![]);
        // too short to tell, and a window of nothing
        let short = rows(&[1.0; 5]);
        assert_eq!(rests(0, &short, &short, &[0.1], 5), vec![]);
        let some = rows(&[1.0; 9]);
        assert_eq!(rests(0, &some, &some, &[0.1], 0), vec![]);
    }

    #[test]
    fn a_non_finite_row_is_never_at_rest() {
        let mut c = rows(&[1.0; 12]);
        c[6][0] = f32::NAN;
        let r = rests(0, &c, &rows(&[2.0; 12]), &[0.1], 5);
        // frame 5 alone: every later window holds the NaN
        assert_eq!((r.len(), r[0].frames, r[0].offset[0]), (1, 1, 1.0));
    }

    /// Rests of `n` episodes at each (reading, offset).
    fn at(n: usize, poses: &[(f64, f64)]) -> Vec<Rest> {
        (0..n)
            .flat_map(|e| {
                poses.iter().map(move |&(q, o)| Rest {
                    episode: e,
                    frames: 10,
                    reading: vec![q],
                    offset: vec![o],
                })
            })
            .collect()
    }

    fn of(r: &[Rest]) -> Joint {
        judge(r, 0, -100.0, 100.0, 4.0, 0.8)
    }

    #[test]
    fn an_offset_in_every_pose_is_the_arms_own() {
        let j = of(&at(10, &[(-50.0, 6.0), (10.0, 5.0), (60.0, 7.0)]));
        assert_eq!(
            j.offset,
            Some(Shown {
                by: 6.0,
                episodes: 10
            })
        );
        assert_eq!(j.past_stop, None);
    }

    #[test]
    fn an_arm_folded_onto_its_stop_is_not_off() {
        // the public sets that taught this: 6.4 at the low end in every
        // episode, under 1 elsewhere
        let j = of(&at(10, &[(-100.0, 6.4), (10.0, 0.9), (60.0, 0.8)]));
        assert_eq!(j.offset, None);
        assert_eq!(
            j.past_stop,
            Some(Shown {
                by: 6.4,
                episodes: 10
            })
        );
        // the high end, where past it is the other way
        let j = of(&at(10, &[(100.0, -11.0), (10.0, 0.0)]));
        assert_eq!(j.offset, None);
        assert_eq!(j.past_stop.unwrap().by, 11.0);
        assert!(j.elsewhere);
        // both ends in every episode: they do not cancel out
        let j = of(&at(10, &[(-100.0, 8.0), (10.0, 0.0), (100.0, -8.0)]));
        assert_eq!(j.offset, None);
        assert_eq!(
            j.past_stop,
            Some(Shown {
                by: 8.0,
                episodes: 10
            })
        );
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
        assert_eq!(j.offset.unwrap().by, -6.0);
        assert_eq!(j.past_stop.unwrap().by, 8.0);
    }

    #[test]
    fn one_pose_or_a_mixed_offset_says_nothing() {
        // the same pose every time: a table under it looks the same
        assert_eq!(of(&at(10, &[(10.0, 6.0)])).offset, None);
        // each way by pose, and one pose without it
        assert_eq!(of(&at(10, &[(-50.0, 6.0), (60.0, -6.0)])).offset, None);
        let j = of(&at(10, &[(-50.0, 9.0), (10.0, 9.0), (60.0, 0.5)]));
        assert_eq!(j.offset, None);
        // half the episodes only
        let mut r = at(10, &[(-50.0, 6.0), (60.0, 6.0)]);
        for r in r.iter_mut().filter(|r| r.episode % 2 == 0) {
            r.offset = vec![0.0];
        }
        assert_eq!(of(&r).offset, None);
        // two episodes are too few for a band
        assert_eq!(of(&at(2, &[(-50.0, 6.0), (60.0, 6.0)])), Joint::default());
        // a joint without travel
        let r = at(10, &[(0.0, 6.0)]);
        assert_eq!(judge(&r, 0, 0.0, 0.0, 4.0, 0.8), Joint::default());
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
