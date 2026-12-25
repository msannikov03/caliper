//! From what happened, when it happened, to the rows of a dataset.
//!
//! The arm is read a hundred times a second, a camera delivers thirty pictures
//! in its own time, and a dataset is a table with a fixed number of rows per
//! second. [`align`] makes the one from the other by three rules, for the row
//! at time `t`:
//!
//! - **state**: the newest reading the bus had delivered by `t`;
//! - **action**: the first goal the arm was *sent* after that reading, or, when
//!   none was sent within a row's time of it, the goal it was still holding;
//! - **picture**: the newest one each camera had taken by `t`.
//!
//! Nothing here looks into the future of the state or the pictures, so a policy
//! sees in training what it will see on the arm. Nothing old is passed off as
//! new either: a source that falls silent for longer than its limit makes the
//! take bad, by its name.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A moment, in nanoseconds of the session's clock.
pub type Stamp = u64;

/// One second in [`Stamp`]s.
pub const SECOND: Stamp = 1_000_000_000;

/// One reading of the arm.
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    /// When the bus was asked.
    pub asked: Stamp,
    /// When it had answered.
    pub got: Stamp,
    pub state: Vec<f32>,
}

/// One goal sent to the arm.
#[derive(Clone, Debug, PartialEq)]
pub struct Goal {
    pub sent: Stamp,
    /// What the arm was given: after the safety gate and the servo's rounding.
    pub action: Vec<f32>,
    /// What was asked for.
    pub requested: Vec<f32>,
}

/// One picture of one camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Picture {
    pub taken: Stamp,
    /// The camera's own counter: a jump is a picture that never arrived.
    pub seq: u64,
    /// Where its JPEG lies in the take's file.
    pub offset: u64,
    pub len: u64,
}

/// Everything one take saw, each list in the order it happened.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Events {
    pub readings: Vec<Reading>,
    pub goals: Vec<Goal>,
    /// From the goal with this index on, who asked for them.
    pub drivers: Vec<(usize, Value)>,
    /// One list per camera.
    pub pictures: Vec<Vec<Picture>>,
}

/// How long a source may be silent. No row is ever made from anything older.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Limits {
    /// The arm's reading, nanoseconds.
    pub reading: Stamp,
    /// How long a camera may show nothing new, in pictures of its own rate:
    /// 2.5 lets one picture go missing now and then (it is counted), not two in
    /// a row.
    pub picture_periods: f64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            reading: 50_000_000,
            picture_periods: 2.5,
        }
    }
}

/// Why a take is bad: which source, when, and what it did.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fault {
    /// `arm`, a camera's name, or `disk`.
    pub source: String,
    /// Seconds into the take.
    pub at: f64,
    pub what: String,
}

/// One row: indices into [`Events`], and how far each was from the row's time.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub at: Stamp,
    pub reading: usize,
    pub goal: usize,
    /// One per camera.
    pub pictures: Vec<usize>,
}

/// A take as rows, with what is wrong with it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Aligned {
    pub rows: Vec<Row>,
    /// At most one per source: the first.
    pub faults: Vec<Fault>,
    /// Per camera: rows that repeat the picture of the row before.
    pub repeated: Vec<usize>,
    /// Per camera: pictures the camera counted that never arrived.
    pub missing: Vec<u64>,
}

/// One camera, as far as the rows need to know.
#[derive(Clone, Debug, PartialEq)]
pub struct Source {
    pub name: String,
    pub fps: u32,
}

/// The rows of a take that ran from `start` to `stop` at `fps` rows a second.
///
/// The first row is where every source has something to show (and up to a row's
/// time later, to fall between the pictures). The last one leaves a row's time
/// before `stop`, for the goal that answers it.
pub fn align(
    events: &Events,
    cameras: &[Source],
    fps: u32,
    limits: &Limits,
    start: Stamp,
    stop: Stamp,
) -> Aligned {
    let mut out = Aligned {
        repeated: vec![0; cameras.len()],
        missing: vec![0; cameras.len()],
        ..Aligned::default()
    };
    let seconds = |t: Stamp| t.saturating_sub(start) as f64 / SECOND as f64;
    let fault = |faults: &mut Vec<Fault>, source: &str, at: Stamp, what: String| {
        if !faults.iter().any(|f| f.source == source) {
            faults.push(Fault {
                source: source.into(),
                at: seconds(at),
                what,
            });
        }
    };

    // each source, all through the take, whatever rows there are
    let arm = std::iter::once((
        "arm",
        "reading",
        limits.reading,
        events.readings.iter().map(|r| r.got).collect::<Vec<_>>(),
    ));
    let sources = arm.chain(cameras.iter().zip(&events.pictures).map(|(c, p)| {
        let limit = limits.picture_periods * SECOND as f64 / f64::from(c.fps.max(1));
        let taken = p.iter().map(|p| p.taken).collect();
        (c.name.as_str(), "picture", limit as Stamp, taken)
    }));
    // where all of them have begun
    let mut from = start;
    for (source, thing, limit, times) in sources {
        // (nothing from the take itself: older things are not what it shows)
        if times.iter().all(|t| *t < start) {
            let what = "nothing came from it".into();
            fault(&mut out.faults, source, start, what);
        } else if let Some((since, gap)) = silence(&times, limit, start, stop) {
            let what = format!("no {thing} for {:.0} ms", gap as f64 / 1e6);
            fault(&mut out.faults, source, since + limit, what);
        }
        from = from.max(times.into_iter().find(|t| *t >= start).unwrap_or(start));
    }
    if events.goals.is_empty() && !events.readings.is_empty() {
        let what = "it was never given a goal, so there is no action to record".into();
        fault(&mut out.faults, "arm", start, what);
    }
    if events.readings.is_empty()
        || events.goals.is_empty()
        || events.pictures.len() != cameras.len()
        || events.pictures.iter().any(Vec::is_empty)
    {
        return out;
    }

    let period = SECOND / Stamp::from(fps);
    from += between_pictures(events, from, period);
    let (mut r, mut g) = (0, 0);
    let mut p = vec![0; cameras.len()];
    for k in 0.. {
        // (not k * period: that would drift by the division's remainder)
        let t = from + k * SECOND / Stamp::from(fps);
        if t + period > stop {
            break;
        }
        while events.readings.get(r + 1).is_some_and(|x| x.got <= t) {
            r += 1;
        }
        let reading = &events.readings[r];
        // the first goal after the reading, if it came in time to answer it
        while events
            .goals
            .get(g + 1)
            .is_some_and(|x| x.sent <= reading.got)
        {
            g += 1;
        }
        let next = if events.goals[g].sent > reading.got {
            g
        } else {
            g + 1
        };
        let in_time = reading.got + period;
        let answer = events.goals.get(next).filter(|x| x.sent <= in_time);
        let goal = if answer.is_some() { next } else { g };
        if events.goals[goal].sent > in_time {
            // only before the very first goal
            let what = "it had no goal yet, so there is no action to record".into();
            fault(&mut out.faults, "arm", t, what);
        }
        let mut pictures = Vec::with_capacity(cameras.len());
        for (c, list) in events.pictures.iter().enumerate() {
            let before = p[c];
            while list.get(p[c] + 1).is_some_and(|x| x.taken <= t) {
                p[c] += 1;
            }
            if out.rows.last().is_some() && p[c] == before {
                out.repeated[c] += 1;
            }
            pictures.push(p[c]);
        }
        out.rows.push(Row {
            at: t,
            reading: r,
            goal,
            pictures,
        });
    }
    for (c, list) in events.pictures.iter().enumerate() {
        out.missing[c] = list
            .windows(2)
            .map(|w| w[1].seq.saturating_sub(w[0].seq + 1))
            .sum();
    }
    if out.rows.is_empty() && out.faults.is_empty() {
        fault(
            &mut out.faults,
            "arm",
            stop,
            "the take is shorter than one row".into(),
        );
    }
    out
}

/// The first time between `start` and `stop` that a source said nothing for
/// longer than `limit`: since when, and for how long. Where the rows fall does
/// not matter, so the same loss is always judged the same.
fn silence(times: &[Stamp], limit: Stamp, start: Stamp, stop: Stamp) -> Option<(Stamp, Stamp)> {
    let mut last = start;
    for t in times.iter().copied().chain([stop]) {
        // (what came before or after the take is no part of it)
        let t = t.min(stop);
        if t.saturating_sub(last) > limit {
            return Some((last, t - last));
        }
        last = last.max(t);
    }
    None
}

/// How much later than `from` the rows should begin so that they fall well
/// between the pictures. On top of them, a camera's jitter of a microsecond
/// would decide row by row whether a picture is shown twice or not at all.
fn between_pictures(events: &Events, from: Stamp, period: Stamp) -> Stamp {
    let (from, period) = (from as i64, period as i64);
    let near = period / 4;
    let too_near = |offset: i64| -> i64 {
        let pictures = events.pictures.iter().flatten();
        pictures
            .map(|p| {
                let after = (from + offset - p.taken as i64).rem_euclid(period);
                (near - after.min(period - after)).max(0)
            })
            .sum()
    };
    // (the first of the best: no later than it has to be)
    let offsets = (0..16).map(|k| k * period / 16);
    offsets.min_by_key(|o| too_near(*o)).unwrap_or(0) as Stamp
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: Stamp = 1_000_000;

    /// `seconds` of a healthy arm at 100 Hz, answered 1 ms after each reading,
    /// and of `cameras` at 30 pictures a second, each a little later than the
    /// one before. The state counts readings, the action is the state + 0.5.
    fn healthy(seconds: u64, cameras: usize) -> Events {
        let mut e = Events {
            pictures: vec![Vec::new(); cameras],
            ..Events::default()
        };
        for k in 0..seconds * 100 {
            let asked = k * 10 * MS;
            e.readings.push(Reading {
                asked,
                got: asked + 2 * MS,
                state: vec![k as f32],
            });
            e.goals.push(Goal {
                sent: asked + 3 * MS,
                action: vec![k as f32 + 0.5],
                requested: vec![k as f32 + 0.75],
            });
        }
        for (c, list) in e.pictures.iter_mut().enumerate() {
            for k in 0..seconds * 30 {
                list.push(Picture {
                    taken: k * SECOND / 30 + (4 + c as u64) * MS,
                    seq: k,
                    offset: 0,
                    len: 1,
                });
            }
        }
        e
    }

    fn two() -> Vec<Source> {
        ["front", "wrist"]
            .map(|n| Source {
                name: n.into(),
                fps: 30,
            })
            .to_vec()
    }

    fn run(e: &Events, cameras: &[Source], stop: Stamp) -> Aligned {
        align(e, cameras, 30, &Limits::default(), 0, stop)
    }

    #[test]
    fn a_healthy_take_has_every_row_and_no_faults() {
        let e = healthy(2, 2);
        let a = run(&e, &two(), 2 * SECOND);
        assert_eq!(a.faults, vec![]);
        // 60 rows less the wait for the first picture and the last row's answer
        assert_eq!(a.rows.len(), 59);
        assert_eq!((a.repeated, a.missing), (vec![0, 0], vec![0, 0]));
        for (k, row) in a.rows.iter().enumerate() {
            // well after the later camera's picture, well before the next
            let first = a.rows[0].at;
            assert!((13 * MS..29 * MS).contains(&first), "{first}");
            assert_eq!(row.at, first + k as u64 * SECOND / 30);
            let r = &e.readings[row.reading];
            // the newest reading there was, not the next one
            assert!(r.got <= row.at && row.at - r.got < 10 * MS, "row {k}");
            // the goal that answered it: same tick, never the previous one
            assert_eq!(e.goals[row.goal].action[0], r.state[0] + 0.5, "row {k}");
            for (c, &p) in row.pictures.iter().enumerate() {
                assert_eq!(p, k, "camera {c}");
                assert!(e.pictures[c][p].taken <= row.at);
            }
        }
    }

    #[test]
    fn an_hour_of_rows_does_not_drift_from_the_clock() {
        // 1/30 s is no whole number of nanoseconds
        let mut e = healthy(1, 0);
        let hour = 3600 * SECOND;
        e.readings.push(Reading {
            asked: hour,
            got: hour,
            state: vec![0.0],
        });
        let a = run(&e, &[], hour);
        let last = a.rows.last().unwrap();
        // (the first reading comes 2 ms in)
        assert_eq!(a.rows.len(), 3600 * 30 - 1);
        assert_eq!(last.at - a.rows[0].at, (3600 * 30 - 2) * SECOND / 30);
    }

    #[test]
    fn an_arm_that_holds_records_the_goal_it_holds() {
        let mut e = healthy(2, 0);
        // the last goal goes out at 0.5 s; the readings go on
        e.goals.truncate(50);
        let a = run(&e, &[], 2 * SECOND);
        assert_eq!(a.faults, vec![]);
        assert_eq!(a.rows.last().unwrap().goal, 49);
        // a goal sent long after a reading does not answer it
        e.goals.push(Goal {
            sent: 1500 * MS,
            action: vec![-1.0],
            requested: vec![-1.0],
        });
        let a = run(&e, &[], 2 * SECOND);
        let first = a.rows.iter().find(|r| r.goal == 50).unwrap();
        let got = e.readings[first.reading].got;
        assert!(got + SECOND / 30 >= 1500 * MS && first.at < 1500 * MS + 10 * MS);
        for row in &a.rows {
            let (r, g) = (&e.readings[row.reading], &e.goals[row.goal]);
            assert!(g.sent <= r.got + SECOND / 30, "too late to answer it");
        }
    }

    #[test]
    fn a_goal_from_before_the_take_is_still_the_goal_it_holds() {
        let mut e = healthy(2, 0);
        e.goals.truncate(1);
        let a = align(&e, &[], 30, &Limits::default(), SECOND, 2 * SECOND);
        assert_eq!(a.faults, vec![]);
        assert!(a.rows.iter().all(|r| r.goal == 0));
        assert_eq!(a.rows[0].at, SECOND + 2 * MS, "the first reading");
    }

    #[test]
    fn a_silent_source_is_at_fault_by_name_once() {
        // the arm stops answering between 0.8 and 1.0 s
        let mut e = healthy(2, 2);
        e.readings.retain(|r| !(800 * MS..SECOND).contains(&r.got));
        let a = run(&e, &two(), 2 * SECOND);
        assert_eq!(a.faults.len(), 1, "{:?}", a.faults);
        assert_eq!(a.faults[0].source, "arm");
        // (the last one came at 0.792 s)
        assert!((0.84..0.85).contains(&a.faults[0].at), "{:?}", a.faults);
        assert!(a.faults[0].what.starts_with("no reading for"));

        // the wrist camera dies at 1 s
        let mut e = healthy(2, 2);
        e.pictures[1].retain(|p| p.taken < SECOND);
        let a = run(&e, &two(), 2 * SECOND);
        assert_eq!(a.faults.len(), 1, "{:?}", a.faults);
        assert_eq!(a.faults[0].source, "wrist");
        assert!(
            a.faults[0].at > 1.0 && a.faults[0].at < 1.15,
            "{:?}",
            a.faults
        );

        // wherever the rows are: the last reading is after the last row, and
        // then nothing until the end
        let mut e = healthy(2, 0);
        e.readings.retain(|r| r.got <= 1932 * MS);
        for (stop, faults) in [(1982, 0), (1983, 1)] {
            let a = run(&e, &[], stop * MS);
            assert_eq!(a.faults.len(), faults, "{stop}: {:?}", a.faults);
        }

        // one that has just died when the take ends, after the last row
        for (source, dies) in [("arm", 1940), ("wrist", 1910)] {
            let mut e = healthy(2, 2);
            if source == "arm" {
                e.readings.retain(|r| r.got < dies * MS);
            } else {
                e.pictures[1].retain(|p| p.taken < dies * MS);
            }
            let a = run(&e, &two(), 2 * SECOND);
            assert_eq!(a.faults.len(), 1, "{:?}", a.faults);
            assert_eq!(a.faults[0].source, source);
        }
    }

    #[test]
    fn one_missing_picture_is_counted_two_in_a_row_are_a_fault() {
        // wherever the rows fall between the pictures
        for phase in [0, 5, 15, 25, 32] {
            let mut e = healthy(2, 1);
            let cam = &two()[..1];
            let run = |e: &Events| {
                let start = 100 * MS + phase * MS;
                align(e, cam, 30, &Limits::default(), start, 2 * SECOND)
            };
            e.pictures[0].remove(20);
            let a = run(&e);
            assert_eq!(
                (a.faults.len(), a.repeated[0], a.missing[0]),
                (0, 1, 1),
                "{phase}"
            );
            e.pictures[0].remove(20);
            let a = run(&e);
            assert_eq!(
                (a.faults.len(), a.repeated[0], a.missing[0]),
                (1, 2, 2),
                "{phase}"
            );
        }
    }

    #[test]
    fn a_jittering_camera_repeats_no_picture() {
        for phase in 0..33 {
            let mut e = healthy(3, 1);
            for (k, p) in e.pictures[0].iter_mut().enumerate() {
                // up to 6 ms late, differently every time
                p.taken += (k as u64 * 7919 % 61) * MS / 10;
            }
            let start = 200 * MS + phase * MS;
            let a = align(&e, &two()[..1], 30, &Limits::default(), start, 3 * SECOND);
            assert_eq!((a.faults.len(), a.repeated[0]), (0, 0), "{phase}");
        }
    }

    #[test]
    fn a_source_that_starts_late_or_never_is_at_fault() {
        let mut e = healthy(3, 2);
        e.pictures[0].retain(|p| p.taken > 1200 * MS);
        let a = run(&e, &two(), 3 * SECOND);
        assert_eq!(a.faults.len(), 1);
        assert_eq!(
            (&*a.faults[0].source, a.faults[0].at),
            ("front", 0.083333333)
        );
        assert_eq!(a.faults[0].what, "no picture for 1204 ms");
        e.pictures[0].clear();
        let a = run(&e, &two(), 3 * SECOND);
        assert_eq!((a.rows.len(), a.faults.len()), (0, 1));
        assert_eq!(
            (&*a.faults[0].source, &*a.faults[0].what),
            ("front", "nothing came from it")
        );

        let a = run(&Events::default(), &[], SECOND);
        assert_eq!(a.faults[0].source, "arm");
    }

    #[test]
    fn what_came_only_before_the_take_is_nothing() {
        // too short a take for its silence to be too long
        let (start, stop) = (SECOND, SECOND + 70 * MS);
        for source in ["front", "arm"] {
            let mut e = healthy(2, 2);
            if source == "arm" {
                e.readings.retain(|r| r.got < 900 * MS);
            } else {
                e.pictures[0].retain(|p| p.taken < 100 * MS);
            }
            let limits = Limits {
                reading: SECOND / 10,
                ..Limits::default()
            };
            let a = align(&e, &two(), 30, &limits, start, stop);
            assert_eq!(a.faults.len(), 1, "{:?}", a.faults);
            assert_eq!(
                (&*a.faults[0].source, &*a.faults[0].what),
                (source, "nothing came from it")
            );
        }
    }

    #[test]
    fn an_arm_without_a_goal_has_no_action() {
        let mut e = healthy(2, 0);
        e.goals.clear();
        let a = run(&e, &[], 2 * SECOND);
        assert_eq!(a.rows.len(), 0);
        assert!(a.faults[0].what.contains("never given a goal"));
        // the first goal comes half a second in: the rows before it have none
        let mut e = healthy(2, 0);
        e.goals.retain(|g| g.sent > 500 * MS);
        let a = run(&e, &[], 2 * SECOND);
        assert!(a.faults[0].what.contains("no goal yet"), "{:?}", a.faults);
    }

    #[test]
    fn a_take_of_nothing_is_bad() {
        let a = run(&healthy(1, 0), &[], 20 * MS);
        assert_eq!((a.rows.len(), a.faults.len()), (0, 1));
    }
}
