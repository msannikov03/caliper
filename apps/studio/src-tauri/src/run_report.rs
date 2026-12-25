//! A run's tracking report: how far the arm was from the goals it was sent,
//! from the run's own log ([`RunLog`]). Pure: the session hands over a copy of
//! the log, and this works on it off the session's thread.
//!
//! The error is the goal last sent minus the reading, per joint and row (the
//! pair the lag latch judges, so the report's largest error compares with the
//! latch's limit directly).

use crate::jog::RunLog;
use serde::Serialize;

/// One joint's error over a run, rad.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct JointError {
    /// The largest |goal − reading|.
    pub max: f64,
    /// The root mean square over all rows.
    pub rms: f64,
    /// When the largest was: the time held, s.
    pub at_held: f64,
    /// When the largest was: the plan's clock, s.
    pub at_t: f64,
}

/// The rows a chart is drawn from: thinned to about `points`.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Series {
    /// The time held at each, s.
    pub held: Vec<f64>,
    /// The plan's clock at each, s.
    pub t: Vec<f64>,
    /// The goal at each, one per joint, rad.
    pub goal: Vec<Vec<f64>>,
    /// The reading at each, one per joint, rad.
    pub measured: Vec<Vec<f64>>,
    /// Indices (into these) a hold began at: a chart breaks its lines there.
    pub starts: Vec<usize>,
}

/// What `hw_run_report` answers.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RunReportDto {
    pub id: u64,
    /// Rows in the log (all of them, not only the series').
    pub rows: usize,
    /// The time held in all, s.
    pub held: f64,
    /// Rows past the log's cap were not kept: the report covers the first ones.
    pub truncated: bool,
    /// The joints the run drove; the others were held where they were.
    pub drive: Vec<bool>,
    /// The gripper (0-based), if it stopped on something: its gap is its squeeze.
    pub gripped: Option<usize>,
    /// Per joint, over every row.
    pub joints: Vec<JointError>,
    pub series: Series,
}

/// Per joint, the error over every row of `log`. Empty rows: none.
pub fn joint_errors(log: &RunLog) -> Vec<JointError> {
    let (n, rows) = (log.n, log.rows());
    if rows == 0 {
        return Vec::new();
    }
    (0..n)
        .map(|j| {
            let (mut max, mut at, mut sq) = (0.0f64, 0usize, 0.0f64);
            for k in 0..rows {
                let e = (log.goal[k * n + j] - log.measured[k * n + j]).abs();
                sq += e * e;
                if e > max {
                    max = e;
                    at = k;
                }
            }
            JointError {
                max,
                rms: (sq / rows as f64).sqrt(),
                at_held: log.held[at],
                at_t: log.t[at],
            }
        })
        .collect()
}

/// The rows a chart shows: every `ceil(rows / points)`-th, the last, each
/// hold's first, and each joint's largest error (so the peak is never thinned
/// away), in order, each once.
pub fn series_rows(log: &RunLog, errors: &[JointError], points: usize) -> Vec<usize> {
    let rows = log.rows();
    if rows == 0 {
        return Vec::new();
    }
    let stride = rows.div_ceil(points.max(1)).max(1);
    let mut keep: Vec<usize> = (0..rows).step_by(stride).collect();
    keep.push(rows - 1);
    keep.extend_from_slice(&log.starts);
    let n = log.n;
    for (j, e) in errors.iter().enumerate() {
        if let Some(k) =
            (0..rows).find(|&k| (log.goal[k * n + j] - log.measured[k * n + j]).abs() == e.max)
        {
            keep.push(k);
        }
    }
    keep.sort_unstable();
    keep.dedup();
    keep
}

/// The report of plan `id`'s run: its errors, and a series of about `points`.
pub fn report(id: u64, log: &RunLog, points: usize) -> RunReportDto {
    let joints = joint_errors(log);
    let keep = series_rows(log, &joints, points);
    let n = log.n;
    let row = |v: &[f64], k: usize| v[k * n..(k + 1) * n].to_vec();
    let series = Series {
        held: keep.iter().map(|&k| log.held[k]).collect(),
        t: keep.iter().map(|&k| log.t[k]).collect(),
        goal: keep.iter().map(|&k| row(&log.goal, k)).collect(),
        measured: keep.iter().map(|&k| row(&log.measured, k)).collect(),
        starts: log
            .starts
            .iter()
            .filter_map(|s| keep.binary_search(s).ok())
            .collect(),
    };
    RunReportDto {
        id,
        rows: log.rows(),
        held: log.held.last().copied().unwrap_or(0.0),
        truncated: log.truncated,
        drive: log.drive.clone(),
        gripped: log.gripped,
        joints,
        series,
    }
}

/// Every row as CSV: `held_s,t_s,hold_start`, then each joint's goal and
/// reading in degrees, named.
pub fn to_csv(log: &RunLog, names: &[String]) -> String {
    let n = log.n;
    let name = |j: usize| {
        names
            .get(j)
            .cloned()
            .unwrap_or_else(|| format!("joint{}", j + 1))
    };
    let mut out = String::from("held_s,t_s,hold_start");
    for j in 0..n {
        out.push_str(&format!(",{0}_goal_deg,{0}_measured_deg", name(j)));
    }
    out.push('\n');
    for k in 0..log.rows() {
        let start = u8::from(log.starts.binary_search(&k).is_ok());
        out.push_str(&format!("{},{},{start}", log.held[k], log.t[k]));
        for j in 0..n {
            out.push_str(&format!(
                ",{},{}",
                log.goal[k * n + j].to_degrees(),
                log.measured[k * n + j].to_degrees()
            ));
        }
        out.push('\n');
    }
    out
}

/// Every row as JSON (radians, as the app works in), with the joints' names
/// and errors.
pub fn to_json(id: u64, log: &RunLog, names: &[String]) -> Result<String, String> {
    #[derive(Serialize)]
    #[serde(rename_all = "camelCase")]
    struct Export<'a> {
        id: u64,
        joints: &'a [String],
        units: &'static str,
        truncated: bool,
        errors: Vec<JointError>,
        held: &'a [f64],
        t: &'a [f64],
        starts: &'a [usize],
        goal: Vec<&'a [f64]>,
        measured: Vec<&'a [f64]>,
    }
    let n = log.n.max(1);
    let doc = Export {
        id,
        joints: names,
        units: "s, rad",
        truncated: log.truncated,
        errors: joint_errors(log),
        held: &log.held,
        t: &log.t,
        starts: &log.starts,
        goal: log.goal.chunks(n).collect(),
        measured: log.measured.chunks(n).collect(),
    };
    serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two joints, four rows; joint 1's errors 0, 0.3, −0.4, 0 (RMS by hand:
    /// √((0.09 + 0.16) / 4) = 0.25), joint 2 none. A second hold from row 2.
    fn log() -> RunLog {
        RunLog {
            n: 2,
            held: vec![0.0, 0.01, 0.01, 0.02],
            t: vec![0.0, 0.002, 0.004, 0.006],
            starts: vec![0, 2],
            goal: vec![0.0, 1.0, 0.5, 1.0, 0.6, 1.0, 0.7, 1.0],
            measured: vec![0.0, 1.0, 0.2, 1.0, 1.0, 1.0, 0.7, 1.0],
            truncated: false,
            drive: vec![true, false],
            gripped: None,
        }
    }

    #[test]
    fn the_errors_are_the_goal_against_the_reading_per_joint() {
        let e = joint_errors(&log());
        assert_eq!(e.len(), 2);
        assert!((e[0].max - 0.4).abs() < 1e-12, "{e:?}");
        assert!((e[0].rms - 0.25).abs() < 1e-12, "{e:?}");
        assert_eq!((e[0].at_held, e[0].at_t), (0.01, 0.004));
        assert_eq!(
            e[1],
            JointError {
                max: 0.0,
                rms: 0.0,
                at_held: 0.0,
                at_t: 0.0
            }
        );
        assert!(joint_errors(&RunLog::default()).is_empty());
    }

    #[test]
    fn a_thinned_series_keeps_the_peak_the_holds_and_the_end() {
        let n = 1;
        let rows = 10_000;
        let mut l = RunLog {
            n,
            held: (0..rows).map(|k| k as f64 * 0.01).collect(),
            t: (0..rows).map(|k| k as f64 * 0.001).collect(),
            starts: vec![0, 4_321],
            goal: vec![0.0; rows],
            measured: vec![0.0; rows],
            truncated: true,
            drive: vec![true],
            gripped: None,
        };
        l.measured[7_777] = -0.2;
        let r = report(4, &l, 2_000);
        assert_eq!((r.id, r.rows, r.truncated), (4, rows, true));
        assert!((r.held - 99.99).abs() < 1e-9);
        let s = &r.series;
        assert!(s.held.len() <= 2_000 + 4, "{}", s.held.len());
        assert!(
            s.held.windows(2).all(|w| w[0] < w[1]),
            "in order, each once"
        );
        let at = |h: f64| s.held.iter().position(|&x| (x - h).abs() < 1e-9);
        assert_eq!(s.measured[at(77.77).unwrap()], vec![-0.2], "the peak kept");
        assert!(
            (s.held.last().unwrap() - 99.99).abs() < 1e-9,
            "the end kept"
        );
        assert_eq!(s.starts.len(), 2);
        assert!(
            (s.held[s.starts[1]] - 43.21).abs() < 1e-9,
            "the second hold's first row kept"
        );
        // a short run: every row
        let r = report(1, &log(), 2_000);
        assert_eq!(r.series.held.len(), 4);
        assert_eq!(r.series.starts, vec![0, 2]);
        assert_eq!(r.series.goal[2], vec![0.6, 1.0]);
        // which joints it drove, as logged (the UI says the others held)
        assert_eq!(r.drive, vec![true, false]);
    }

    #[test]
    fn the_export_has_every_row_named_in_degrees_or_radians() {
        let names = vec!["pan".to_string(), "lift".to_string()];
        let csv = to_csv(&log(), &names);
        let lines: Vec<&str> = csv.lines().collect();
        assert_eq!(lines.len(), 5);
        assert_eq!(
            lines[0],
            "held_s,t_s,hold_start,pan_goal_deg,pan_measured_deg,lift_goal_deg,lift_measured_deg"
        );
        let row: Vec<f64> = lines[3].split(',').map(|x| x.parse().unwrap()).collect();
        assert_eq!(row[..3], [0.01, 0.004, 1.0]);
        assert!(
            (row[3] - 0.6f64.to_degrees()).abs() < 1e-9
                && (row[4] - 1.0f64.to_degrees()).abs() < 1e-9
        );
        let json: serde_json::Value =
            serde_json::from_str(&to_json(9, &log(), &names).unwrap()).unwrap();
        assert_eq!(json["id"], 9);
        assert_eq!(json["joints"][1], "lift");
        assert_eq!(json["goal"].as_array().unwrap().len(), 4);
        assert_eq!(json["measured"][2][0], 1.0);
        assert!((json["errors"][0]["rms"].as_f64().unwrap() - 0.25).abs() < 1e-12);
    }
}
