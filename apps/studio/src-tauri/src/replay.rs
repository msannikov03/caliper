//! A recorded episode as a plan for the arm, pure: what its servos were sent
//! (`action`), row by row, as joint angles. Everything after that is a run like any
//! other (its path checked, held, stopped by letting go).

use caliper::hal::So101Calibration;
use caliper::hal::SO101_MOTORS;
use serde_json::Value;

use crate::hw_link::GRIPPER;

/// An episode may go this far past a soft limit, rad (1°), and is kept at it: the
/// limits of the day it was recorded, and a servo's step, are not quite these. One
/// that goes further is refused: the rest of it was made for where it went. Not so a
/// gripper that closes: LeRobot's 0 is the stop itself, past the limit, and it only
/// closes less far.
const PAST: f64 = std::f64::consts::PI / 180.0;

/// The path run is this near to every row recorded, rad (0.25°, three steps of a
/// servo). What is left out is the flicker between neighbouring steps, in a joint that
/// rests or goes slowly: each would be a place where it turns back, those are checked
/// for collisions one by one, and a minute of them is too long to be checked.
const FLICKER: f64 = 0.25 * std::f64::consts::PI / 180.0;

/// A gripper that moved less than this, in LeRobot's 0 to 100, was not used: it is
/// left as it is.
const UNUSED: f64 = 2.0;

/// The poses of an episode, one per row, for the arm calibrated as `cal` (the second:
/// as it was when the dataset was opened, which nothing changes while it is) and kept
/// within `soft`. `names`: what its `action` calls the joints. A gripper that was not
/// used stands still in them.
pub(crate) fn poses(
    names: &Value,
    rows: &[Vec<f32>],
    (cal, recorded): (&So101Calibration, &Value),
    soft: &[(f64, f64)],
    fps: u32,
) -> Result<Vec<Vec<f64>>, String> {
    if crate::rec::calibration_json(cal)? != *recorded {
        return Err("the arm was calibrated since: its numbers mean other poses now".into());
    }
    let ours: Vec<String> = SO101_MOTORS.iter().map(|m| format!("{m}.pos")).collect();
    if *names != serde_json::json!(ours) {
        return Err(format!(
            "its actions are not this arm's six joints ({}): it cannot be replayed",
            ours.join(", ")
        ));
    }
    if rows.len() < 2 {
        return Err("there is no motion in it".into());
    }
    if soft.len() != ours.len() {
        return Err("the arm's limits are not known yet: try again".into());
    }
    let mut q = Vec::with_capacity(rows.len());
    for (k, row) in rows.iter().enumerate() {
        let units: Option<[f64; 6]> = row
            .iter()
            .map(|v| f64::from(*v))
            .collect::<Vec<_>>()
            .try_into()
            .ok()
            .filter(|u: &[f64; 6]| u.iter().all(|v| v.is_finite()));
        let units = units.ok_or_else(|| format!("its row {k} is not six numbers"))?;
        q.push(cal.lerobot_to_joint_rad(&units).to_vec());
    }
    let grip = |f: fn(f64, f64) -> f64, from: f64| {
        rows.iter().map(|r| f64::from(r[GRIPPER])).fold(from, f)
    };
    let used = grip(f64::max, f64::MIN) - grip(f64::min, f64::MAX) >= UNUSED;
    if !used {
        let at = q[0][GRIPPER];
        q.iter_mut().for_each(|q| q[GRIPPER] = at);
    }
    for (j, &(lo, hi)) in soft.iter().enumerate() {
        if j == GRIPPER && !used {
            continue; // (it stays where the arm has it)
        }
        let below = |v: f64| if j == GRIPPER { 0.0 } else { lo - v };
        let past = |v: f64| below(v).max(v - hi);
        let far = (0..q.len()).max_by(|&a, &b| past(q[a][j]).total_cmp(&past(q[b][j])));
        if let Some(k) = far.filter(|&k| past(q[k][j]) > PAST) {
            let v = q[k][j];
            return Err(format!(
                "it takes joint {} ({}) to {:.1}°, {:.1}° past its soft limit at {:.1}° ({:.1} s into it)",
                j + 1,
                SO101_MOTORS[j],
                v.to_degrees(),
                past(v).to_degrees(),
                (if v < lo { lo } else { hi }).to_degrees(),
                k as f64 / f64::from(fps)
            ));
        }
        let mut path: Vec<f64> = q.iter().map(|q| q[j].clamp(lo, hi)).collect();
        straighten(&mut path, FLICKER);
        for (q, v) in q.iter_mut().zip(path) {
            q[j] = v;
        }
    }
    Ok(q)
}

/// Replace `path` by straight pieces between some of its own values, nowhere more than
/// `tol` from what it was (Ramer, Douglas and Peucker's way, over the rows).
fn straighten(path: &mut [f64], tol: f64) {
    let mut pieces = vec![(0, path.len().saturating_sub(1))];
    while let Some((a, b)) = pieces.pop() {
        let on = |k: usize| path[a] + (path[b] - path[a]) * (k - a) as f64 / (b - a) as f64;
        let off = |k: usize| (path[k] - on(k)).abs();
        match (a + 1..b).max_by(|&x, &y| off(x).total_cmp(&off(y))) {
            Some(k) if off(k) > tol => pieces.extend([(a, k), (k, b)]),
            Some(_) => {
                let line: Vec<f64> = (a + 1..b).map(on).collect();
                path[a + 1..b].copy_from_slice(&line);
            }
            None => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use caliper::hal::{calibrate_virtual, VirtualArm};
    use serde_json::json;

    const WIDE: [(f64, f64); 6] = [(-1.5, 1.5); 6];

    fn names() -> Value {
        json!(SO101_MOTORS.map(|m| format!("{m}.pos")))
    }

    fn cal() -> So101Calibration {
        calibrate_virtual(&VirtualArm::so101()).unwrap()
    }

    /// `n` rows with the pan turning 1° a row and the gripper closing from 60 by
    /// `grip` in all.
    fn turn(n: usize, grip: f32) -> Vec<Vec<f32>> {
        let at = |k: usize| k as f32 / (n - 1) as f32;
        (0..n)
            .map(|k| vec![k as f32, 0.0, 0.0, 0.0, 0.0, 60.0 - grip * at(k)])
            .collect()
    }

    fn of(rows: &[Vec<f32>], soft: &[(f64, f64)]) -> Result<Vec<Vec<f64>>, String> {
        poses(&names(), rows, (&cal(), &json_of(&cal())), soft, 30)
    }

    fn json_of(cal: &So101Calibration) -> Value {
        crate::rec::calibration_json(cal).unwrap()
    }

    // Each row is where the calibration puts it, one pose per row.
    #[test]
    fn an_episode_is_the_poses_its_servos_were_sent() {
        let rows = turn(31, 40.0);
        let q = of(&rows, &[(-3.0, 3.0); 6]).unwrap();
        assert_eq!(q.len(), 31);
        for (q, r) in q.iter().zip(&rows) {
            let units: [f64; 6] = std::array::from_fn(|i| f64::from(r[i]));
            let want = cal().lerobot_to_joint_rad(&units);
            for (a, b) in q.iter().zip(want) {
                assert!((a - b).abs() <= FLICKER, "{a} {b}");
            }
        }
        assert!(q[0][GRIPPER] - q[30][GRIPPER] > 0.5, "the gripper closes");
    }

    // A gripper that was not used stands still, wherever it was: also past a limit
    // (the arm's own is what counts, and it is not driven).
    #[test]
    fn a_gripper_that_was_not_used_stands_still() {
        let still = |rows: &[Vec<f32>], soft: &[(f64, f64)]| {
            let q = of(rows, soft).unwrap();
            q.iter().all(|r| r[GRIPPER] == q[0][GRIPPER])
        };
        let mut soft = [(-3.0, 3.0); 6];
        assert!(still(&turn(31, 1.9), &soft));
        assert!(!still(&turn(31, 2.1), &soft));
        soft[GRIPPER] = (-0.1, 0.1);
        assert!(still(&turn(31, 1.9), &soft));
        assert!(of(&turn(31, 2.1), &soft).unwrap_err().contains("gripper"));
    }

    // Closed onto its stop, as LeRobot's 0 is, the gripper closes to its limit.
    #[test]
    fn a_gripper_closed_all_the_way_closes_to_its_limit() {
        let rad = |v: f64| cal().lerobot_to_joint_rad(&[0.0, 0.0, 0.0, 0.0, 0.0, v])[GRIPPER];
        let mut soft = [(-3.0, 3.0); 6];
        soft[GRIPPER].0 = rad(0.0) + 3f64.to_radians();
        let q = of(&turn(31, 60.0), &soft).unwrap();
        assert!((q[0][GRIPPER] - rad(60.0)).abs() < 1e-3);
        assert_eq!(q[30][GRIPPER], soft[GRIPPER].0);
    }

    // Up to a degree past a soft limit it is kept at it; further, it is refused, by
    // the joint, how far and when.
    #[test]
    fn an_episode_past_the_soft_limits_is_refused() {
        let pan = |deg: f64| {
            let zero = cal().lerobot_to_joint_rad(&[0.0; 6])[0];
            let mut soft = [(-3.0, 3.0); 6];
            soft[0].1 = zero + deg.to_radians();
            soft
        };
        let soft = pan(29.1);
        let q = of(&turn(31, 0.0), &soft).unwrap();
        assert_eq!(q[30][0], soft[0].1);
        assert!(q.iter().all(|q| q[0] <= soft[0].1));
        let e = of(&turn(31, 0.0), &pan(28.0)).unwrap_err();
        assert!(e.contains("joint 1 (shoulder_pan)"), "{e}");
        assert!(
            e.contains("2.0° past its soft limit") && e.contains("(1.0 s into it)"),
            "{e}"
        );
        // and at the other end
        let mut low = pan(90.0);
        low[0].0 = low[0].1 - 85f64.to_radians();
        let e = of(&turn(31, 0.0), &low).unwrap_err();
        assert!(
            e.contains("5.0° past") && e.contains("(0.0 s into it)"),
            "{e}"
        );
    }

    #[test]
    fn what_is_not_this_arms_episode_is_refused() {
        let rows = turn(5, 0.0);
        let no = |names: Value, rows: &[Vec<f32>], soft: &[(f64, f64)], why: &str| {
            let e = poses(&names, rows, (&cal(), &json_of(&cal())), soft, 30).unwrap_err();
            assert!(e.contains(why), "{e}");
        };
        let mut other = SO101_MOTORS.map(|m| format!("{m}.pos"));
        other.swap(0, 1);
        no(json!(other), &rows, &WIDE, "not this arm's six joints");
        no(json!(other[..5]), &rows, &WIDE, "not this arm's six joints");
        no(Value::Null, &rows, &WIDE, "not this arm's six joints");
        let mut other = json_of(&cal());
        other["elbow_flex"]["homing_offset"] = json!(1234);
        let e = poses(&names(), &rows, (&cal(), &other), &WIDE, 30).unwrap_err();
        assert!(e.contains("calibrated since"), "{e}");
        no(names(), &rows[..1], &WIDE, "no motion");
        no(names(), &[], &WIDE, "no motion");
        no(names(), &rows, &WIDE[..5], "not known yet");
        for bad in [vec![0.0; 5], vec![0.0, f32::NAN, 0.0, 0.0, 0.0, 0.0]] {
            let mut rows = rows.clone();
            rows[3] = bad;
            no(names(), &rows, &WIDE, "row 3 is not six numbers");
        }
    }

    // A minute of a hand's slow move, there and back, each value up to a servo step
    // off: the path run is within the tolerance of every row, and turns back about
    // where the hand did, not at most rows (or it would be too long to be checked).
    #[test]
    fn the_flicker_of_the_servos_is_left_out() {
        let step = 360.0 / 4096.0;
        let hand = |k: usize| 10.0 * (k as f64 / 1800.0 * std::f64::consts::TAU).sin();
        let was: Vec<f64> = (0..1800)
            .map(|k| ((hand(k) / step).round() + (k * 7 % 3) as f64 - 1.0) * step)
            .collect();
        let back = |p: &[f64]| {
            let ways: Vec<f64> = p
                .windows(2)
                .map(|w| w[1] - w[0])
                .filter(|d| *d != 0.0)
                .collect();
            ways.windows(2).filter(|w| w[0] * w[1] < 0.0).count()
        };
        let mut now = was.clone();
        straighten(&mut now, FLICKER.to_degrees());
        assert!(was
            .iter()
            .zip(&now)
            .all(|(a, b)| (a - b).abs() <= 0.25 + 1e-9));
        assert!(back(&was) > 1_000, "{}", back(&was));
        assert!(back(&now) < 50, "{}", back(&now));
        // and an episode of it is run that way
        let rows: Vec<Vec<f32>> = was
            .iter()
            .map(|v| vec![*v as f32, 0.0, 0.0, 0.0, 0.0, 50.0])
            .collect();
        let q = of(&rows, &[(-3.0, 3.0); 6]).unwrap();
        let pan: Vec<f64> = q.iter().map(|q| q[0]).collect();
        assert!(back(&pan) < 50, "{}", back(&pan));
        // the ends are its own, and too short a path is left alone
        assert_eq!((now[0], now[1799]), (was[0], was[1799]));
        for mut short in [vec![], vec![1.0], vec![1.0, 2.0]] {
            let was = short.clone();
            straighten(&mut short, 0.1);
            assert_eq!(short, was);
        }
    }
}
