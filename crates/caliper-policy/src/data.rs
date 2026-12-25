//! The dataset a policy was trained on, where it is on this computer. It knows what the
//! checkpoint does not say: the rate, and how the arm was calibrated.
//!
//! A name alone proves nothing (two datasets are called `pick-cube` soon enough), so the
//! training numbers have to agree: the checkpoint has a copy of the dataset's.

use crate::checkpoint::{Checkpoint, Stats};
use crate::fit::{Finding, Severity};
use serde_json::Value;
use std::path::{Path, PathBuf};

/// No `info.json` or `stats.json` is this big, bytes.
const MAX_JSON: u64 = 64 << 20;

/// Numbers that went through 32 bits are this near, for each unit of their size.
const SAME: f64 = 1e-4;

/// A calibration this near is the same, degrees or percent: nobody sets a joint nearer.
const MOVED: f64 = 1.0;

#[derive(Clone, Debug, PartialEq)]
pub struct Data {
    /// What its folder is called.
    pub name: String,
    pub root: PathBuf,
    /// Its numbers are the checkpoint's own. Else it only has the name, and had room for them:
    /// it was gone on with since, or is another one of that name.
    pub same: bool,
    pub fps: f64,
    /// The arm's calibration, as LeRobot's file has it, if Caliper recorded it: in degrees
    /// then, and the same in all of it.
    pub calibration: Option<Value>,
}

/// The dataset `c` was trained on: `open` (one that is at hand, whatever it is called), or
/// where the checkpoint says it was, or where LeRobot keeps them under `home`.
pub fn find(c: &Checkpoint, open: Option<&Path>, home: Option<&Path>) -> Option<Data> {
    let id = c.trained_on.as_deref().filter(|id| plain(id));
    let kept = |id: &str| {
        let own = std::env::var_os("HF_LEROBOT_HOME").map(PathBuf::from);
        let usual = home.map(|h| h.join(".cache/huggingface/lerobot"));
        own.into_iter().chain(usual).map(|at| at.join(id)).collect()
    };
    let named: Vec<PathBuf> = id.map(kept).unwrap_or_default();
    let named = c.trained_in.iter().cloned().chain(named);
    open.map(|root| (root.to_path_buf(), called(c, root)))
        .into_iter()
        .chain(named.map(|root| (root, true)))
        .find_map(|(root, named)| read(c, &root, named))
}

/// `user/name`, and no way out of a folder it is put into.
fn plain(id: &str) -> bool {
    id.split('/').all(|part| !["", ".", ".."].contains(&part)) && !id.contains('\\')
}

/// Whether the checkpoint has the name of `root` for its dataset.
fn called(c: &Checkpoint, root: &Path) -> bool {
    let id = c.trained_on.as_deref().and_then(|id| id.rsplit('/').next());
    let of = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned());
    let ours = of(root);
    ours.is_some() && (ours.as_deref() == id || ours == c.trained_in.as_deref().and_then(of))
}

fn read(c: &Checkpoint, root: &Path, named: bool) -> Option<Data> {
    let json = |file: &str| -> Option<Value> {
        let path = root.join("meta").join(file);
        let file = std::fs::metadata(&path).ok()?;
        // (a pipe has no end)
        let small = file.is_file() && file.len() <= MAX_JSON;
        serde_json::from_slice(&small.then(|| std::fs::read(&path))?.ok()?).ok()
    };
    let (info, stats) = (json("info.json")?, json("stats.json")?);
    let state = c.state_stats.as_ref()?;
    let numbers = &stats["observation.state"];
    let same = same(state, numbers);
    if !(same || named && grown(state, numbers)) {
        return None;
    }
    let sessions = json("caliper_sessions.json");
    let calibration = sessions
        .and_then(|s| Some(s.as_array()?.last()?["same"]["calibration"].clone()))
        .filter(Value::is_object);
    Some(Data {
        name: root.file_name()?.to_string_lossy().into_owned(),
        root: root.to_path_buf(),
        same,
        fps: info["fps"].as_f64().filter(|fps| *fps > 0.0)?,
        calibration,
    })
}

/// Compares `ours` with the row `what` of a dataset's numbers, joint by joint.
fn every(
    ours: &Option<Vec<f64>>,
    numbers: &Value,
    what: &str,
    ok: impl Fn(f64, f64) -> bool,
) -> bool {
    let theirs = numbers[what].as_array();
    ours.as_ref().zip(theirs).is_some_and(|(ours, theirs)| {
        ours.len() == theirs.len()
            && ours
                .iter()
                .zip(theirs)
                .all(|(a, b)| b.as_f64().is_some_and(|b| ok(*a, b)))
    })
}

fn near(a: f64) -> f64 {
    SAME * a.abs().max(1.0)
}

fn same(ours: &Stats, numbers: &Value) -> bool {
    let equal = |a: f64, b: f64| (a - b).abs() <= near(a);
    every(&ours.mean, numbers, "mean", equal) && every(&ours.std, numbers, "std", equal)
}

/// Whether the dataset can have become this one by going on with it: what was the lowest
/// and the highest is still in it.
fn grown(ours: &Stats, numbers: &Value) -> bool {
    every(&ours.min, numbers, "min", |a, b| b <= a + near(a))
        && every(&ours.max, numbers, "max", |a, b| b >= a - near(a))
}

impl Data {
    /// The first of its videos for the input `key` (`observation.images.front`), if it has
    /// videos. LeRobot kept them the other way round before its format 3.
    pub fn video(&self, key: &str) -> Option<PathBuf> {
        if !plain(key) || key.contains('/') {
            return None;
        }
        let videos = self.root.join("videos");
        let kept = [
            videos.join(key).join("chunk-000"),
            videos.join("chunk-000").join(key),
        ];
        kept.iter().find_map(|at| {
            let files = std::fs::read_dir(at).ok()?.flatten().map(|f| f.path());
            files
                .filter(|f| f.extension().is_some_and(|e| e == "mp4"))
                .min()
        })
    }

    /// F018, if the arm, calibrated as `now`, is not calibrated as it was in this dataset.
    pub fn calibrated_anew(&self, now: &Value) -> Option<Finding> {
        let moved = recalibrated(self.calibration.as_ref()?, now);
        let (first, more) = moved.split_first()?;
        let say = |(name, by): &(String, f64)| match name.as_str() {
            "gripper" => format!("{name} by {:.0} %", by.abs()),
            _ => format!("{name} by {:.1}°", by.abs()),
        };
        let all = more.iter().map(say).fold(say(first), |a, b| a + ", " + &b);
        Some(Finding {
            code: "F018",
            severity: Severity::Warning,
            joint: None,
            message: format!(
                "The arm was calibrated anew since its dataset \"{}\" was recorded, and the same numbers are other poses now: {all}. It will be off by that much. Load the calibration it was recorded with.",
                self.name
            ),
        })
    }
}

/// What another calibration changed: by how much each joint's zero is elsewhere now, in
/// degrees (a gripper's ends: in percent of its way). Empty: nothing to speak of. The two are
/// LeRobot's calibration files.
pub fn recalibrated(was: &Value, now: &Value) -> Vec<(String, f64)> {
    let joint = |of: &Value, name: &str| -> Option<[f64; 3]> {
        let n = |key: &str| of[name][key].as_f64();
        Some([n("homing_offset")?, n("range_min")?, n("range_max")?])
    };
    // the servo's own steps, the same place whatever its offset; a turn has 4096
    let apart = |a: f64, b: f64| (b - a + 2048.0).rem_euclid(4096.0) - 2048.0;
    let mut out = Vec::new();
    for name in was.as_object().into_iter().flatten().map(|(name, _)| name) {
        let (Some([h, lo, hi]), Some([h2, lo2, hi2])) = (joint(was, name), joint(now, name)) else {
            continue;
        };
        // (which end is open; LeRobot reads it for a gripper, not for a joint in degrees)
        let turned = |of: &Value| of[name]["drive_mode"].as_i64().unwrap_or(0) != 0;
        let by = if name == "gripper" && turned(was) != turned(now) {
            100.0
        } else if name == "gripper" {
            let (low, high) = (apart(h + lo, h2 + lo2), apart(h + hi, h2 + hi2));
            let far = if low.abs() > high.abs() { low } else { high };
            100.0 * far / (hi - lo).abs().max(1.0)
        } else {
            apart(h + (lo + hi) / 2.0, h2 + (lo2 + hi2) / 2.0) * 360.0 / 4096.0
        };
        if by.abs() >= MOVED {
            out.push((name.clone(), by));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{Fixture, Folder, folder};
    use serde_json::json;

    /// A dataset with `f`'s training numbers, `name` in a folder of its own.
    fn dataset(f: &Fixture, name: &str) -> (Folder, PathBuf) {
        let at = folder(name);
        let root = at.join(name);
        std::fs::create_dir_all(root.join("meta")).unwrap();
        let row = |what: &str| f.stats[&format!("observation.state.{what}")].clone();
        write(&root, "info.json", &json!({"fps": 25}));
        write(
            &root,
            "stats.json",
            &json!({"observation.state": {
                "mean": row("mean"), "std": row("std"), "min": row("min"), "max": row("max"),
            }}),
        );
        (at, root)
    }

    fn write(root: &Path, file: &str, v: &Value) {
        std::fs::write(root.join("meta").join(file), v.to_string()).unwrap();
    }

    #[test]
    fn its_first_video() {
        let f = Fixture::act("data-videos");
        let (_at, root) = dataset(&f, "videos-set");
        let d = find(&f.open(), Some(&root), None).unwrap();
        assert_eq!(d.root, root);
        let key = "observation.images.front";
        assert_eq!(d.video(key), None);
        let put = |at: &str| {
            let at = root.join("videos").join(at);
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::fs::write(&at, b"x").unwrap();
            at
        };
        // LeRobot's format 2.1, then 3; its first episode may be gone
        let old = put("chunk-000/observation.images.front/episode_000003.mp4");
        assert_eq!(d.video(key).unwrap(), old);
        put("observation.images.front/chunk-000/file-004.mp4");
        let first = put("observation.images.front/chunk-000/file-001.mp4");
        put("observation.images.front/chunk-000/file-000.txt");
        assert_eq!(d.video(key).unwrap(), first);
        for no in ["observation.images.wrist", "..", "a/b", ""] {
            assert_eq!(d.video(no), None, "{no}");
        }
    }

    fn numbers(root: &Path) -> Value {
        serde_json::from_slice(&std::fs::read(root.join("meta/stats.json")).unwrap()).unwrap()
    }

    #[test]
    fn the_dataset_at_hand_is_known_by_its_numbers() {
        let f = Fixture::act("data-open");
        let (_at, root) = dataset(&f, "whatever");
        let c = f.open();
        let found = find(&c, Some(&root), None).unwrap();
        assert_eq!((found.name.as_str(), found.fps), ("whatever", 25.0));
        assert!(found.same);
        assert_eq!(found.calibration, None);
        assert_eq!(find(&c, None, None), None);

        // recorded on since: the mean is another. Its name has to say it now
        let mut now = numbers(&root);
        now["observation.state"]["mean"][1] = json!(3.25);
        now["observation.state"]["max"][1] = json!(1000.0);
        write(&root, "stats.json", &now);
        assert_eq!(find(&c, Some(&root), None), None);
        let mut c = c;
        c.trained_on = Some("somebody/whatever".into());
        let found = find(&c, Some(&root), None).unwrap();
        assert!(found.fps == 25.0 && !found.same, "it may be another one's");
        c.trained_on = Some("somebody/else".into());
        assert_eq!(find(&c, Some(&root), None), None);
        c.trained_in = Some("/home/other/whatever".into());
        assert!(find(&c, Some(&root), None).is_some());

        // the name of another one: what was its lowest is not in it
        now["observation.state"]["min"][2] = json!(500.0);
        write(&root, "stats.json", &now);
        assert_eq!(find(&c, Some(&root), None), None);
    }

    /// Each of its four rows can tell it from another dataset, and so can their width.
    #[test]
    fn one_number_apart_is_another_dataset() {
        let f = Fixture::act("data-apart");
        let (_at, root) = dataset(&f, "cubes");
        let mut c = f.open();
        let was = numbers(&root);
        let with = |change: &dyn Fn(&mut Value)| {
            let mut now = was.clone();
            change(&mut now["observation.state"]);
            write(&root, "stats.json", &now);
        };
        with(&|s| s["std"][4] = json!(777.0));
        assert_eq!(find(&c, Some(&root), None), None);

        c.trained_on = Some("me/cubes".into());
        assert!(find(&c, Some(&root), None).is_some(), "recorded on since");
        for (what, narrower) in [("min", 1e4), ("max", -1e4)] {
            with(&|s| {
                s["mean"][0] = json!(777.0);
                s[what][5] = json!(narrower);
            });
            assert_eq!(find(&c, Some(&root), None), None, "{what}");
        }
        // more than the arm's joints in it: the policy was given a part of them
        with(&|s| {
            for what in ["mean", "std", "min", "max"] {
                s[what].as_array_mut().unwrap().push(json!(0.5));
            }
        });
        assert_eq!(find(&c, Some(&root), None), None);
    }

    #[test]
    fn it_is_looked_for_where_lerobot_keeps_it() {
        let f = Fixture::act("data-kept");
        let (at, root) = dataset(&f, "cubes");
        let home = folder("data-home");
        let kept = home.join(".cache/huggingface/lerobot/me/cubes");
        std::fs::create_dir_all(kept.parent().unwrap()).unwrap();
        let mut c = f.open();
        c.trained_on = Some("me/cubes".into());
        assert_eq!(find(&c, None, Some(&home)), None);
        std::fs::rename(&root, &kept).unwrap();
        assert_eq!(find(&c, None, Some(&home)).unwrap().name, "cubes");
        // a name is no way to somewhere else
        c.trained_on = Some("me/../me/cubes".into());
        assert_eq!(find(&c, None, Some(&home)), None);
        // where the checkpoint says it was
        std::fs::rename(&kept, &root).unwrap();
        c.trained_in = Some(root.clone());
        assert!(find(&c, None, None).is_some());
        drop(at);
    }

    #[test]
    fn a_damaged_one_is_none() {
        let f = Fixture::act("data-damaged");
        let (_at, root) = dataset(&f, "bad");
        let c = f.open();
        for (file, v) in [
            ("info.json", json!({"fps": 0})),
            ("info.json", json!([])),
            ("stats.json", json!({"observation.state": {"mean": [1, 2]}})),
            ("stats.json", json!(null)),
        ] {
            let before = std::fs::read(root.join("meta").join(file)).unwrap();
            write(&root, file, &v);
            assert_eq!(find(&c, Some(&root), None), None, "{file} {v}");
            std::fs::write(root.join("meta").join(file), before).unwrap();
        }
        assert!(find(&c, Some(&root), None).is_some());
    }

    #[test]
    fn a_calibration_is_compared_by_where_the_joints_are() {
        let one = |h: i64, lo: i64, hi: i64| json!({"homing_offset": h, "range_min": lo, "range_max": hi, "id": 1, "drive_mode": 0});
        let was = json!({"shoulder_pan": one(100, 1000, 3000), "gripper": one(0, 2000, 3000)});
        assert!(recalibrated(&was, &was).is_empty());
        // the same places under another offset, also once around
        let turned =
            json!({"shoulder_pan": one(300, 800, 2800), "gripper": one(-4096, 2000, 3000)});
        assert!(recalibrated(&was, &turned).is_empty());
        // a stop found 200 steps further on one side only: the middle is 100 off
        let now = json!({"shoulder_pan": one(100, 1000, 3200), "gripper": one(0, 1900, 3000)});
        let moved = recalibrated(&was, &now);
        let by: Vec<_> = moved.iter().map(|(n, by)| (n.as_str(), *by)).collect();
        assert_eq!(
            by,
            [("gripper", -10.0), ("shoulder_pan", 100.0 * 360.0 / 4096.0)]
        );
        // less than anybody sees
        let now = json!({"shoulder_pan": one(100, 1010, 3000), "gripper": one(0, 2005, 3000)});
        assert!(recalibrated(&was, &now).is_empty());
        assert!(recalibrated(&json!(null), &now).is_empty());
    }
}
