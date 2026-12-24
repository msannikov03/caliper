//! What a dataset was recorded with: `meta/caliper_sessions.json`.
//!
//! One entry per time a recorder added to it, so that months later a dataset
//! still says how its arm was calibrated and tuned (LeRobot issue #5329). The
//! rows carry their entry's number in `caliper.timing`, which survives every
//! edit of the dataset; the file itself is only ever added to.

use crate::Error;
use crate::take::write_whole;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::path::Path;

/// Dataset-relative path of the sessions file.
pub const SESSIONS_FILE: &str = "meta/caliper_sessions.json";

/// One sitting.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Session {
    /// Seconds since 1970, when its first take began.
    pub started: u64,
    pub caliper: String,
    /// What has to be the same in every session.
    pub same: Value,
    pub notes: Value,
}

/// The sessions of the dataset at `root`; none if it has no such file.
pub fn read(root: &Path) -> Result<Vec<Session>, Error> {
    match fs::read(root.join(SESSIONS_FILE)) {
        Ok(text) => Ok(serde_json::from_slice(&text)?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e.into()),
    }
}

/// Write session number `index`, unless it is there already.
pub(crate) fn add(root: &Path, index: usize, same: &Value, notes: &Value) -> Result<(), Error> {
    let mut all = read(root)?;
    if all.len() > index {
        return Ok(());
    }
    let started = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    all.push(Session {
        started,
        caliper: env!("CARGO_PKG_VERSION").into(),
        same: same.clone(),
        notes: notes.clone(),
    });
    let path = root.join(SESSIONS_FILE);
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    write_whole(&path, &serde_json::to_vec_pretty(&all)?)?;
    Ok(())
}

/// Every place where two descriptions differ, as `path: was … , now …`.
pub(crate) fn differences(was: &Value, now: &Value) -> Vec<String> {
    fn walk(path: &str, was: &Value, now: &Value, out: &mut Vec<String>) {
        if let (Value::Object(a), Value::Object(b)) = (was, now) {
            let keys: std::collections::BTreeSet<&String> = a.keys().chain(b.keys()).collect();
            for k in keys {
                let path = if path.is_empty() { k.clone() } else { format!("{path}.{k}") };
                let or_null = |m: &serde_json::Map<String, Value>| m.get(k).cloned().unwrap_or(Value::Null);
                walk(&path, &or_null(a), &or_null(b), out);
            }
        } else if was != now {
            let say = |v: &Value| if v.is_null() { "nothing".into() } else { v.to_string() };
            out.push(format!("{path}: was {}, now {}", say(was), say(now)));
        }
    }
    let mut out = Vec::new();
    walk("", was, now, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::folder;
    use serde_json::json;

    #[test]
    fn a_difference_says_where_and_what() {
        let was = json!({"calibration": {"elbow_flex": {"homing": 12, "id": 3}}, "front": "usb-1"});
        assert_eq!(differences(&was, &was), Vec::<String>::new());
        let now = json!({"calibration": {"elbow_flex": {"homing": 40, "id": 3}}, "wrist": "usb-1"});
        assert_eq!(
            differences(&was, &now),
            [
                "calibration.elbow_flex.homing: was 12, now 40",
                "front: was \"usb-1\", now nothing",
                "wrist: was nothing, now \"usb-1\"",
            ]
        );
    }

    #[test]
    fn a_session_is_written_once() {
        let root = folder("sessions");
        assert_eq!(read(&root).unwrap(), []);
        for _ in 0..2 {
            add(&root, 0, &json!(1), &json!("a")).unwrap();
        }
        add(&root, 1, &json!(2), &json!("b")).unwrap();
        let all = read(&root).unwrap();
        assert_eq!(all.iter().map(|s| s.same.clone()).collect::<Vec<_>>(), [json!(1), json!(2)]);
        fs::write(root.join(SESSIONS_FILE), "{").unwrap();
        assert!(read(&root).is_err(), "a broken file is not no file");
    }
}
