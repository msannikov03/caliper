//! Which episodes to look at first (D018): each one's motion against the
//! other demonstrations of the same task.
//!
//! Four plain measures per episode: how long it ran, how rough the motion is,
//! how much of it stands still, and how far it ends from where the others end.
//! An episode stands out when one of them lies far outside the spread of its
//! task's episodes (median and MAD, so a few bad takes do not hide
//! themselves). Standing out is a reason to look, not a verdict: a rare but
//! good demonstration stands out too. A take in which nothing moves is listed
//! whatever the others do.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// An episode worth a look, and why. See [`DataReport::review_first`].
///
/// [`DataReport::review_first`]: crate::DataReport::review_first
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EpisodeReview {
    pub episode: i64,
    /// How far out it lies: 1 is the limit for standing out, 2 twice that.
    pub score: f64,
    /// What stands out, largest first, in plain words.
    pub reasons: Vec<String>,
    /// Nothing moves in it from start to end.
    #[serde(default)]
    pub motionless: bool,
}

/// One episode's motion, in numbers that compare across a task.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Motion {
    pub episode: i64,
    /// The task's label: episodes are compared within it.
    pub task: String,
    pub seconds: f64,
    /// RMS change of the per-frame step, as a fraction of each joint's range.
    pub rough: f64,
    /// `rough` over the RMS step itself: near 0 for a smooth motion, towards 2
    /// for one that shakes. A fast take is rougher too, but it does not shake.
    pub shake: f64,
    /// Fraction of the frames in which no joint moved.
    pub still: f64,
    /// The furthest any joint got from where it started, as a fraction of its
    /// range.
    pub travel: f64,
    /// Where it ends, each joint as a fraction of its range.
    pub end: Vec<f64>,
}

/// Limits for standing out.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    /// Robust z-score.
    pub z: f64,
    /// Episodes of one task needed before any is compared.
    pub min_episodes: usize,
}

/// Median; the mean of the middle two for an even count, 0 for none.
pub(crate) fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    let m = v.len() / 2;
    if v.len() % 2 == 1 {
        v[m]
    } else {
        (v[m - 1] + v[m]) / 2.0
    }
}

/// A frame's step below this fraction of the joint's range is no motion: one
/// count of a 12-bit servo over a 90° range is 0.001.
const STILL_STEP: f64 = 0.0015;
/// A take in which no joint gets further than this from its start holds no
/// demonstration: a servo's flicker, or an arm that was never switched on.
const NO_TRAVEL: f64 = 0.01;

/// The motion of one episode, from its rows of joint positions (commands, or
/// readings when there are none). `None` when it is too short to have any, or
/// holds a non-finite value (D016's business).
pub(crate) fn motion(
    episode: i64,
    task: String,
    rows: &[Vec<f32>],
    range: &[f64],
    fps: f64,
) -> Option<Motion> {
    // joints that move at all: a dead one (D001) would divide by nothing
    let live: Vec<usize> = (0..range.len()).filter(|&j| range[j] > 0.0).collect();
    if rows.len() < 4 || live.is_empty() || fps <= 0.0 {
        return None;
    }
    if rows.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let at = |k: usize, j: usize| f64::from(rows[k][j]) / range[j];
    let (mut sq, mut steps, mut still) = (0.0, 0.0, 0usize);
    for k in 1..rows.len() {
        let mut moved = false;
        for &j in &live {
            let step = at(k, j) - at(k - 1, j);
            moved |= step.abs() > STILL_STEP;
            steps += step * step;
            if k >= 2 {
                let change = step - (at(k - 1, j) - at(k - 2, j));
                sq += change * change;
            }
        }
        still += usize::from(!moved);
    }
    let rms = |sum: f64, n: usize| (sum / (n * live.len()) as f64).sqrt();
    let (rough, step) = (rms(sq, rows.len() - 2), rms(steps, rows.len() - 1));
    Some(Motion {
        episode,
        task,
        seconds: rows.len() as f64 / fps,
        rough,
        shake: if step > 0.0 { rough / step } else { 0.0 },
        still: still as f64 / (rows.len() - 1) as f64,
        travel: live
            .iter()
            .flat_map(|&j| (1..rows.len()).map(move |k| (at(k, j) - at(0, j)).abs()))
            .fold(0.0, f64::max),
        end: live.iter().map(|&j| at(rows.len() - 1, j)).collect(),
    })
}

/// The episodes that stand out within their task, furthest out first.
pub(crate) fn review(all: &[Motion], limits: Limits) -> Vec<EpisodeReview> {
    let mut tasks: BTreeMap<&str, Vec<&Motion>> = BTreeMap::new();
    for m in all {
        tasks.entry(&m.task).or_default().push(m);
    }
    let mut out: Vec<EpisodeReview> = all
        .iter()
        .filter(|m| m.travel < NO_TRAVEL)
        .map(|m| EpisodeReview {
            episode: m.episode,
            score: MOTIONLESS,
            reasons: vec!["nothing moves in it from start to end".into()],
            motionless: true,
        })
        .collect();
    // (what is usual is taken from the takes that hold a motion)
    for group in tasks.values_mut() {
        group.retain(|m| m.travel >= NO_TRAVEL);
    }
    // (a spread needs three at the very least, whatever was asked for)
    for group in tasks
        .values()
        .filter(|g| g.len() >= limits.min_episodes.max(3))
    {
        let column =
            |f: &dyn Fn(&Motion) -> f64| -> Vec<f64> { group.iter().map(|m| f(m)).collect() };
        let dim = group[0].end.len();
        let usual_end: Vec<f64> = (0..dim)
            .map(|j| median(group.iter().map(|m| m.end[j]).collect()))
            .collect();
        let end_off = |m: &Motion| {
            (m.end
                .iter()
                .zip(&usual_end)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                / dim as f64)
                .sqrt()
        };
        // each measure with the least spread taken as real: below it, takes
        // that are all alike would flag each other over nothing
        let seconds = Spread::of(column(&|m| m.seconds), 0.05, 0.5);
        let rough = Spread::of(column(&|m| m.rough), 0.15, 0.0);
        let shake = Spread::of(column(&|m| m.shake), 0.15, 0.02);
        let still = Spread::of(column(&|m| m.still), 0.0, 0.03);
        let ends = Spread::of(column(&end_off), 0.0, 0.03);
        for m in group {
            let mut why: Vec<(f64, String)> = Vec::new();
            let z = seconds.z(m.seconds);
            why.push((
                z.abs() / limits.z,
                format!(
                    "runs {:.1} s, the usual is {:.1} s",
                    m.seconds, seconds.median
                ),
            ));
            why.push((
                rough.z(m.rough).min(shake.z(m.shake)) / limits.z,
                format!(
                    "jerky: {:.1}× the usual change of speed from frame to frame",
                    m.rough / rough.median.max(f64::MIN_POSITIVE)
                ),
            ));
            why.push((
                still.z(m.still) / limits.z,
                format!(
                    "stands still {:.0} % of the time, the usual is {:.0} %",
                    m.still * 100.0,
                    still.median * 100.0
                ),
            ));
            why.push((
                ends.z(end_off(m)) / limits.z,
                format!(
                    "ends away from where the others end (by {:.0} % of the joints' range)",
                    end_off(m) * 100.0
                ),
            ));
            why.retain(|(s, _)| *s >= 1.0);
            why.sort_by(|a, b| b.0.total_cmp(&a.0));
            if let Some((score, _)) = why.first() {
                out.push(EpisodeReview {
                    episode: m.episode,
                    score: score.min(MOTIONLESS / 2.0),
                    reasons: why.iter().map(|(_, r)| r.clone()).collect(),
                    motionless: false,
                });
            }
        }
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.episode.cmp(&b.episode)));
    out
}

/// The score of a take in which nothing moves: before any that only stands
/// out.
const MOTIONLESS: f64 = 100.0;

/// Median and robust spread (1.4826 × MAD) of one measure.
struct Spread {
    median: f64,
    scale: f64,
}

impl Spread {
    /// `rel` and `abs`: the least spread, as a fraction of the median and
    /// outright.
    fn of(v: Vec<f64>, rel: f64, abs: f64) -> Self {
        let m = median(v.clone());
        let mad = median(v.into_iter().map(|x| (x - m).abs()).collect());
        Self {
            median: m,
            scale: (1.4826 * mad)
                .max(rel * m.abs())
                .max(abs)
                .max(f64::MIN_POSITIVE),
        }
    }

    fn z(&self, x: f64) -> f64 {
        (x - self.median) / self.scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: Limits = Limits {
        z: 5.0,
        min_episodes: 8,
    };

    /// A smooth reach of `n` frames from 0 to `to` on two joints of range 1.
    fn reach(n: usize, to: f64) -> Vec<Vec<f32>> {
        (0..n)
            .map(|k| {
                let u = k as f64 / (n - 1) as f64;
                let s = u * u * (3.0 - 2.0 * u);
                vec![(s * to) as f32, (0.5 * s * to) as f32]
            })
            .collect()
    }

    fn of(ep: i64, rows: &[Vec<f32>]) -> Motion {
        motion(ep, "pick".into(), rows, &[1.0, 1.0], 30.0).unwrap()
    }

    /// Ten ordinary takes, a little different each.
    fn usual() -> Vec<Motion> {
        (0..10)
            .map(|e| of(e, &reach(90 + 3 * e as usize, 0.9 + 0.01 * e as f64)))
            .collect()
    }

    fn only(all: &[Motion]) -> EpisodeReview {
        let r = review(all, LIMITS);
        assert_eq!(r.len(), 1, "{r:?}");
        r.into_iter().next().unwrap()
    }

    #[test]
    fn ordinary_takes_do_not_stand_out() {
        assert_eq!(review(&usual(), LIMITS), vec![]);
        // all the same to the bit: nothing to tell apart
        let same: Vec<Motion> = (0..10).map(|e| of(e, &reach(90, 0.9))).collect();
        assert_eq!(review(&same, LIMITS), vec![]);
    }

    #[test]
    fn a_jerky_take_stands_out_as_jerky() {
        let mut rows = reach(100, 0.95);
        for (k, r) in rows.iter_mut().enumerate() {
            r[0] += if k % 2 == 0 { 0.01 } else { -0.01 };
        }
        let mut all = usual();
        all.push(of(42, &rows));
        let r = only(&all);
        assert_eq!(r.episode, 42);
        assert!(r.reasons[0].starts_with("jerky"), "{r:?}");
    }

    #[test]
    fn a_fast_take_is_not_a_jerky_one() {
        // the same reach in a third of the time
        let mut all = usual();
        all.push(of(42, &reach(30, 0.95)));
        let r = review(&all, LIMITS);
        assert!(
            !r.iter()
                .flat_map(|r| &r.reasons)
                .any(|w| w.starts_with("jerky")),
            "{r:?}"
        );
    }

    #[test]
    fn a_take_with_a_long_pause_stands_out_as_still() {
        let mut rows = reach(60, 0.95);
        let stop = rows[30].clone();
        for _ in 0..45 {
            rows.insert(30, stop.clone());
        }
        let mut all = usual();
        all.push(of(42, &rows));
        let r = only(&all);
        assert!(
            r.reasons.iter().any(|w| w.starts_with("stands still")),
            "{r:?}"
        );
    }

    #[test]
    fn a_take_that_stops_short_stands_out_by_its_end() {
        let mut all = usual();
        all.push(of(42, &reach(100, 0.3)));
        let r = only(&all);
        assert!(
            r.reasons.iter().any(|w| w.starts_with("ends away")),
            "{r:?}"
        );
    }

    #[test]
    fn a_take_cut_short_stands_out_by_its_length() {
        let mut all = usual();
        all.push(of(42, &reach(12, 0.95)));
        let r = only(&all);
        assert!(
            r.reasons.contains(&"runs 0.4 s, the usual is 3.4 s".into()),
            "{r:?}"
        );
    }

    #[test]
    fn the_furthest_out_comes_first() {
        let mut all = usual();
        all.push(of(42, &reach(400, 0.95)));
        all.push(of(43, &reach(900, 0.95)));
        let r = review(&all, LIMITS);
        assert_eq!(r.iter().map(|x| x.episode).collect::<Vec<_>>(), [43, 42]);
        assert!(r[0].score > r[1].score && r[1].score >= 1.0);
        assert_eq!(r[0].reasons[0], "runs 30.0 s, the usual is 3.5 s");
    }

    #[test]
    fn a_take_in_which_nothing_moves_is_listed_first_whatever_the_others_do() {
        let flat = |e: i64| {
            let rows: Vec<Vec<f32>> = (0..90)
                .map(|k| vec![0.5 + 0.0005 * (k % 2) as f32, 0.2])
                .collect();
            of(e, &rows)
        };
        let mut all = usual();
        all.push(of(42, &reach(9000, 0.95)));
        all.push(flat(43));
        let r = review(&all, LIMITS);
        assert_eq!((r[0].episode, r[0].motionless), (43, true));
        assert_eq!((r[1].episode, r[1].motionless), (42, false));
        assert_eq!(r.len(), 2);
        // alone in its set too (whatever the least group), and the others are
        // not judged by it
        for min_episodes in [0, 8] {
            let r = review(
                &[flat(1)],
                Limits {
                    min_episodes,
                    ..LIMITS
                },
            );
            assert!(r.len() == 1 && r[0].motionless);
        }
        let mut most: Vec<Motion> = (20..60).map(flat).collect();
        most.extend(usual());
        assert!(review(&most, LIMITS).iter().all(|r| r.motionless));
    }

    #[test]
    fn takes_are_compared_within_their_task() {
        // a second task that runs ten times as long is no outlier of the first
        let mut all = usual();
        for e in 0..10 {
            let mut m = of(100 + e, &reach(900 + 30 * e as usize, 0.2));
            m.task = "wipe".into();
            all.push(m);
        }
        assert_eq!(review(&all, LIMITS), vec![]);
        // too few of a task to say what is usual
        let mut one = of(200, &reach(900, 0.2));
        one.task = "rare".into();
        all.push(one);
        assert_eq!(review(&all, LIMITS), vec![]);
    }

    #[test]
    fn an_episode_too_short_or_not_finite_has_no_motion() {
        assert_eq!(
            motion(0, "t".into(), &reach(3, 1.0), &[1.0, 1.0], 30.0),
            None
        );
        let mut rows = reach(50, 1.0);
        rows[7][1] = f32::NAN;
        assert_eq!(motion(0, "t".into(), &rows, &[1.0, 1.0], 30.0), None);
        // a joint that never moves in the whole set is left out, not divided by
        let m = motion(0, "t".into(), &reach(50, 1.0), &[1.0, 0.0], 30.0).unwrap();
        assert_eq!(m.end.len(), 1);
        assert!(m.rough.is_finite());
    }
}
