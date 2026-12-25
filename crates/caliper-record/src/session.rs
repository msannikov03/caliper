//! What a dataset was recorded with: `meta/caliper_sessions.json`.
//!
//! One entry per time a recorder added to it, so that months later a dataset
//! still says how its arm was calibrated and tuned (LeRobot issue #5329). The
//! rows carry their entry's number in `caliper.timing`, which survives every
//! edit of the dataset; the file itself is only ever added to.

use crate::Error;
use crate::recorder::CameraSpec;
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
    /// Milliseconds since 1970, when the recorder was opened. With a take's
    /// number it names that take for good.
    pub started: u64,
    pub caliper: String,
    /// How the cameras were set. The same in every session.
    pub cameras: Vec<CameraSpec>,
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

impl Session {
    /// A sitting that begins now.
    pub(crate) fn begin(cameras: &[CameraSpec], same: &Value, notes: &Value) -> Self {
        let started = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        Self {
            started,
            caliper: env!("CARGO_PKG_VERSION").into(),
            cameras: cameras.to_vec(),
            same: same.clone(),
            notes: notes.clone(),
        }
    }
}

/// The number of `session` in the dataset at `root`, which it is given if it
/// has none yet. Refused if it differs from the last one in what must be the
/// same.
pub(crate) fn number(root: &Path, session: &Session) -> Result<usize, Error> {
    let mut all = read(root)?;
    if let Some(i) = all.iter().position(|s| s == session) {
        return Ok(i);
    }
    refuse_other(&all, session)?;
    all.push(session.clone());
    write_whole(&root.join(SESSIONS_FILE), &serde_json::to_vec_pretty(&all)?)?;
    Ok(all.len() - 1)
}

/// Refuse to go on with a dataset that was recorded with something else.
pub(crate) fn refuse_other(all: &[Session], now: &Session) -> Result<(), Error> {
    let cameras = |s: &Session| -> Value {
        let set = |c: &CameraSpec| format!("{}x{} at {}", c.width, c.height, c.fps);
        let all = s.cameras.iter().map(|c| (c.name.clone(), set(c).into()));
        Value::Object(all.collect())
    };
    let differs = all.last().map_or(Vec::new(), |was| {
        let mut out = differences(&cameras(was), &cameras(now));
        out.extend(differences(&was.same, &now.same));
        out
    });
    if differs.is_empty() {
        Ok(())
    } else {
        Err(Error::Different(differs))
    }
}

/// Every place where two descriptions differ, as `path: was … , now …`.
pub(crate) fn differences(was: &Value, now: &Value) -> Vec<String> {
    fn walk(path: &str, was: &Value, now: &Value, out: &mut Vec<String>) {
        if let (Value::Object(a), Value::Object(b)) = (was, now) {
            let keys: std::collections::BTreeSet<&String> = a.keys().chain(b.keys()).collect();
            for k in keys {
                let path = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                let or_null =
                    |m: &serde_json::Map<String, Value>| m.get(k).cloned().unwrap_or(Value::Null);
                walk(&path, &or_null(a), &or_null(b), out);
            }
        } else if was != now {
            let say = |v: &Value| {
                if v.is_null() {
                    "nothing".into()
                } else {
                    v.to_string()
                }
            };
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
    fn a_session_is_written_once_and_another_arm_is_refused() {
        let root = folder("sessions");
        fs::create_dir(root.join("meta")).unwrap();
        assert_eq!(read(&root).unwrap(), []);
        let one = Session::begin(&[], &json!({"id": 1}), &json!("a"));
        let two = Session::begin(&[], &json!({"id": 1}), &json!("b"));
        for (session, number_) in [(&one, 0), (&one, 0), (&two, 1), (&one, 0)] {
            assert_eq!(number(&root, session).unwrap(), number_);
        }
        assert_eq!(read(&root).unwrap(), [one, two]);
        let other = Session::begin(&[], &json!({"id": 2}), &json!("a"));
        let e = number(&root, &other).unwrap_err().to_string();
        assert!(e.contains("id: was 1, now 2"), "{e}");
        fs::write(root.join(SESSIONS_FILE), "{").unwrap();
        assert!(read(&root).is_err(), "a broken file is not no file");
    }
}
