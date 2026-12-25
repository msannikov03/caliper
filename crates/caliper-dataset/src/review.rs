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
    /// Whether anything moves in it at all.
    pub moves: bool,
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

/// What a channel's numbers are, as far as its name tells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Where a joint, a gripper or a base is; what an unnamed channel is taken
    /// for.
    Position,
    /// How fast it goes, or by how much it steps: anything but 0 is motion.
    Rate,
    /// Torque, force, current: no motion to be read from it.
    Effort,
}

impl Kind {
    /// By the words of the channel's name: `x.vel` is a rate,
    /// `shoulder_pan.pos` a position.
    pub(crate) fn of(name: &str) -> Self {
        let name = name.to_lowercase();
        let any = |words: &[&str]| {
            name.split(|c: char| !c.is_ascii_alphanumeric())
                .any(|w| words.contains(&w))
        };
        if any(&["vel", "velocity", "speed", "delta", "rate", "qvel", "dq"]) {
            Self::Rate
        } else if any(&[
            "torque", "effort", "force", "current", "load", "acc", "accel", "voltage", "temp",
        ]) {
            Self::Effort
        } else {
            Self::Position
        }
    }
}

/// One channel of the motion: its kind, its range over the dataset, and the
/// change that is only its sensor's noise.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Channel {
    pub kind: Kind,
    pub range: f64,
    pub noise: f64,
}

impl Channel {
    /// The noise is three counts of a 12-bit servo, in radians (metres) or in
    /// degrees (percent): `small` says which.
    pub(crate) fn new(kind: Kind, range: f64, small: bool) -> Self {
        Self {
            kind,
            range,
            noise: if small { 0.0045 } else { 0.26 },
        }
    }
}

/// Whether numbers this large are radians (or metres) rather than degrees (or
/// percent): most of them have to be small. Judged over a whole arm, because
/// one joint alone tells little: in degrees one may stay within a few, and in
/// radians a wrist may turn round more than once.
pub(crate) fn small_units(largest: impl Iterator<Item = f64>) -> bool {
    let (mut small, mut n) = (0, 0);
    for v in largest {
        n += 1;
        small += usize::from(v <= RADIANS_WITHIN);
    }
    2 * small > n
}

/// Values that never pass this are radians (or metres), not degrees: a full
/// turn and a little.
const RADIANS_WITHIN: f64 = 6.5;
/// A frame's step below this fraction of the joint's range is no motion.
const STILL_STEP: f64 = 0.0015;

/// The motion of one episode, from its rows: readings, or commands when there
/// are none (`readings` false; those can ask for a motion that never shows in
/// them, so such an episode is never called motionless). `None` when it is
/// too short to have any, or holds a non-finite value (D016's business).
pub(crate) fn motion(
    episode: i64,
    task: String,
    rows: &[Vec<f32>],
    channels: &[Channel],
    readings: bool,
    fps: f64,
) -> Option<Motion> {
    if rows.len() < 4 || fps <= 0.0 || rows.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    let raw = |k: usize, j: usize| f64::from(rows[k][j]);
    let of = |kind: Kind| -> Vec<usize> {
        (0..channels.len())
            .filter(|&j| channels[j].kind == kind)
            .collect()
    };
    let (positions, rates) = (of(Kind::Position), of(Kind::Rate));
    if positions.is_empty() && rates.is_empty() {
        return None; // forces alone say nothing of motion
    }
    let going = |k: usize| rates.iter().any(|&j| raw(k, j).abs() > channels[j].noise);
    let moves = !readings
        || (0..rows.len()).any(|k| {
            going(k)
                || positions
                    .iter()
                    .any(|&j| (raw(k, j) - raw(0, j)).abs() > channels[j].noise)
        });
    // the ones that do more than flicker: what the rest is measured over
    let live: Vec<usize> = positions
        .into_iter()
        .filter(|&j| channels[j].range > channels[j].noise)
        .collect();
    let at = |k: usize, j: usize| raw(k, j) / channels[j].range;
    let (mut sq, mut steps, mut still) = (0.0, 0.0, 0usize);
    for k in 1..rows.len() {
        let mut moved = going(k);
        for &j in &live {
            let step = at(k, j) - at(k - 1, j);
            moved |= step.abs() > STILL_STEP.max(0.5 * channels[j].noise / channels[j].range);
            steps += step * step;
            if k >= 2 {
                let change = step - (at(k - 1, j) - at(k - 2, j));
                sq += change * change;
            }
        }
        still += usize::from(!moved);
    }
    let rms = |sum: f64, n: usize| (sum / (n * live.len().max(1)) as f64).sqrt();
    let (rough, step) = (rms(sq, rows.len() - 2), rms(steps, rows.len() - 1));
    Some(Motion {
        episode,
        task,
        seconds: rows.len() as f64 / fps,
        rough,
        shake: if step > 0.0 { rough / step } else { 0.0 },
        still: still as f64 / (rows.len() - 1) as f64,
        moves,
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
        .filter(|m| !m.moves)
        .map(|m| EpisodeReview {
            episode: m.episode,
            score: MOTIONLESS,
            reasons: vec!["nothing moves in it from start to end".into()],
            motionless: true,
        })
        .collect();
    // (what is usual is taken from the takes that hold a motion)
    for group in tasks.values_mut() {
        group.retain(|m| m.moves);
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
                / dim.max(1) as f64)
                .sqrt()
        };
        // each measure with the least spread taken as real: below it, takes
        // that are all alike would flag each other over nothing
        let seconds = Spread::of(column(&|m| m.seconds), 0.05, 0.5);
        let rough = Spread::of(column(&|m| m.rough), 0.15, ROUGH_SPREAD);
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
            // a fast take is rougher too, but shakes no more than the others;
            // one that turns back every frame shakes whatever they do
            let shaking = if m.shake >= 1.0 {
                f64::INFINITY
            } else {
                shake.z(m.shake)
            };
            why.push((
                rough.z(m.rough).min(shaking) / limits.z,
                if rough.median > ROUGH_SPREAD {
                    format!(
                        "jerky: {:.1}× the usual change of speed from frame to frame",
                        m.rough / rough.median
                    )
                } else {
                    "jerky: its speed changes from frame to frame, the others' hardly does".into()
                },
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

/// The least spread of the roughness taken as real, as a fraction of a
/// joint's range: a fifth of a servo's count over a quarter turn.
const ROUGH_SPREAD: f64 = 2e-4;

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

    /// Two joints in radians.
    fn chans(a: f64, b: f64) -> [Channel; 2] {
        [a, b].map(|range| Channel::new(Kind::Position, range, true))
    }

    fn of(ep: i64, rows: &[Vec<f32>]) -> Motion {
        motion(ep, "pick".into(), rows, &chans(1.0, 1.0), true, 30.0).unwrap()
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
    fn a_shaking_take_stands_out_among_noisy_ones() {
        // slow takes whose sensor noise is as large as their steps
        let mut seed = 7u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (f64::from(seed >> 8) / f64::from(1u32 << 24) - 0.5) * 0.008
        };
        let mut take = |e: i64, shake: f32| {
            let mut rows = reach(300 + e as usize, 0.4);
            for (k, r) in rows.iter_mut().enumerate() {
                r[0] += noise() as f32 + if k % 2 == 0 { shake } else { 0.0 };
                r[1] += noise() as f32;
            }
            of(e, &rows)
        };
        let mut all: Vec<Motion> = (0..10).map(|e| take(e, 0.0)).collect();
        assert!(median(all.iter().map(|m| m.shake).collect()) > 1.2);
        assert_eq!(review(&all, LIMITS), vec![]);
        all.push(take(10, 0.2));
        assert!(only(&all).reasons[0].starts_with("jerky"));
    }

    #[test]
    fn the_unit_is_the_whole_arms_not_one_joints() {
        // degrees, one joint barely used; radians, one wrist turned twice
        assert!(!small_units([90.0, 80.0, 5.0].into_iter()));
        assert!(small_units([1.5, 2.0, 12.0].into_iter()));
        assert!(!small_units([].into_iter()));
    }

    #[test]
    fn forces_alone_are_no_motion_to_judge() {
        let c = [Channel::new(Kind::Effort, 10.0, false)];
        let rows: Vec<Vec<f32>> = (0..60).map(|k| vec![k as f32]).collect();
        assert_eq!(motion(0, "t".into(), &rows, &c, true, 30.0), None);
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
    fn a_flat_line_of_takes_does_not_make_one_rounding_error_a_jerk() {
        // eight exact ramps, and one off by the last bit of one value
        let ramp: Vec<Vec<f32>> = (0..128).map(|k| vec![k as f32 / 128.0, 0.0]).collect();
        let mut all: Vec<Motion> = (0..8).map(|e| of(e, &ramp)).collect();
        let mut off = ramp.clone();
        off[64][0] = f32::from_bits(off[64][0].to_bits() + 1);
        all.push(of(8, &off));
        assert_eq!(review(&all, LIMITS), vec![]);
        // one that shakes among them does, without a ratio to nothing
        let mut shaky = ramp;
        for (k, r) in shaky.iter_mut().enumerate() {
            r[0] += if k % 2 == 0 { 0.02 } else { 0.0 };
        }
        all.push(of(9, &shaky));
        assert_eq!(
            only(&all).reasons,
            ["jerky: its speed changes from frame to frame, the others' hardly does"]
        );
    }

    #[test]
    fn what_a_channel_is_comes_from_the_words_of_its_name() {
        for (name, kind) in [
            ("shoulder_pan.pos", Kind::Position),
            ("left_gripper", Kind::Position),
            ("", Kind::Position),
            // "vel" inside a word is not the word
            ("level.pos", Kind::Position),
            ("theta.vel", Kind::Rate),
            ("Joint1_Velocity", Kind::Rate),
            ("delta_x", Kind::Rate),
            ("elbow.torque", Kind::Effort),
        ] {
            assert_eq!(Kind::of(name), kind, "{name}");
        }
    }

    #[test]
    fn a_robot_that_drives_at_one_speed_moves() {
        // arm still, base at 0.3 m/s from the first frame to the last
        let c = [
            Channel::new(Kind::Position, 90.0, false),
            Channel::new(Kind::Rate, 0.5, true),
        ];
        let take = |v: f32| motion(0, "t".into(), &vec![vec![10.0, v]; 60], &c, true, 30.0);
        let m = take(0.3).unwrap();
        assert_eq!((m.moves, m.still), (true, 0.0));
        let m = take(0.0).unwrap();
        assert_eq!((m.moves, m.still), (false, 1.0));
    }

    #[test]
    fn small_and_large_motions_are_told_from_noise_by_size_not_by_range() {
        let degrees = |range: f64| [Channel::new(Kind::Position, range, false)];
        // a careful 1.5° in a set whose other task sweeps 180°
        let fine: Vec<Vec<f32>> = (0..60).map(|k| vec![k as f32 * 0.025]).collect();
        assert!(
            motion(0, "t".into(), &fine, &degrees(180.0), true, 30.0)
                .unwrap()
                .moves
        );
        // one count of flicker, and that is all the joint ever does
        let flicker: Vec<Vec<f32>> = (0..60).map(|k| vec![(k % 2) as f32 * 0.088]).collect();
        let m = motion(0, "t".into(), &flicker, &degrees(0.088), true, 30.0).unwrap();
        assert_eq!((m.moves, m.end.len()), (false, 0));
        assert_eq!((m.rough, m.shake, m.still), (0.0, 0.0, 1.0));
        // the same numbers as commands: they may be steps of a moving arm
        assert!(
            motion(0, "t".into(), &flicker, &degrees(0.088), false, 30.0)
                .unwrap()
                .moves
        );
    }

    #[test]
    fn an_episode_too_short_or_not_finite_has_no_motion() {
        let of = |rows: &[Vec<f32>], c: [Channel; 2]| motion(0, "t".into(), rows, &c, true, 30.0);
        assert_eq!(of(&reach(3, 1.0), chans(1.0, 1.0)), None);
        let mut rows = reach(50, 1.0);
        rows[7][1] = f32::NAN;
        assert_eq!(of(&rows, chans(1.0, 1.0)), None);
        // a joint that never moves in the whole set is left out, not divided by
        let m = of(&reach(50, 1.0), chans(1.0, 0.0)).unwrap();
        assert_eq!(m.end.len(), 1);
        assert!(m.rough.is_finite());
    }
}
