//! Where a finished calibration is kept the moment it is finished: a new file
//! in the app's data folder, never over another one. "Save as" copies from it;
//! a disconnect, a quit or a crash after finishing loses nothing.

use std::io::Write;
use std::path::{Path, PathBuf};

use caliper::hal::So101Calibration;

/// The stamp a file is named by, as the UI sends it from its own clock (local
/// time, e.g. "20261207-211504"). Only letters, digits and dashes are kept,
/// at most 32: a stamp is never a path.
fn clean_stamp(stamp: &str) -> String {
    let s: String = stamp
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
        .take(32)
        .collect();
    if s.is_empty() {
        "calibration".into()
    } else {
        s
    }
}

/// Write `cal` to `<dir>/so101-<stamp>.json`, or `-2`, `-3`, … if that name is
/// taken. Never replaces a file: each name is created new, so two finishes in
/// the same second, or a file the user put there, both survive. Returns the path
/// written.
pub fn autosave(dir: &Path, stamp: &str, cal: &So101Calibration) -> Result<PathBuf, String> {
    let io = |what: &Path, e: std::io::Error| format!("{}: {e}", what.display());
    std::fs::create_dir_all(dir).map_err(|e| io(dir, e))?;
    let stamp = clean_stamp(stamp);
    let json = cal.to_calibration().to_json();
    for n in 1..=999 {
        let name = if n == 1 {
            format!("so101-{stamp}.json")
        } else {
            format!("so101-{stamp}-{n}.json")
        };
        let path = dir.join(name);
        let mut f = match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io(&path, e)),
        };
        if let Err(e) = f.write_all(json.as_bytes()).and_then(|()| f.sync_all()) {
            drop(f);
            // the file is ours and half written: a calibration file that does
            // not parse must not be left where it looks like one
            let _ = std::fs::remove_file(&path);
            return Err(io(&path, e));
        }
        return Ok(path);
    }
    Err(format!(
        "{}: 999 calibrations named {stamp} already",
        dir.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use caliper::hal::{calibrate_virtual, Calibration, VirtualArm};

    fn cal() -> So101Calibration {
        calibrate_virtual(&VirtualArm::so101()).unwrap()
    }

    /// A folder no earlier run used (nothing is cleared before a test).
    fn tmp(name: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "caliper-calib-files-{name}-{}-{nanos}",
            std::process::id()
        ))
    }

    #[test]
    fn a_finished_calibration_lands_in_a_new_file_that_loads_back() {
        let dir = tmp("lands").join("calibrations");
        let c = cal();
        let p = autosave(&dir, "20261207-211504", &c).unwrap();
        assert_eq!(p, dir.join("so101-20261207-211504.json"));
        let back = So101Calibration::new(&Calibration::load(&p).unwrap()).unwrap();
        assert_eq!(back.motors(), c.motors());
    }

    #[test]
    fn a_taken_name_is_never_written_over() {
        let dir = tmp("taken");
        std::fs::create_dir_all(&dir).unwrap();
        let mine = dir.join("so101-x.json");
        std::fs::write(&mine, "the user's own file").unwrap();
        let c = cal();
        assert_eq!(autosave(&dir, "x", &c).unwrap(), dir.join("so101-x-2.json"));
        assert_eq!(autosave(&dir, "x", &c).unwrap(), dir.join("so101-x-3.json"));
        assert_eq!(
            std::fs::read_to_string(&mine).unwrap(),
            "the user's own file"
        );
    }

    #[test]
    fn a_stamp_is_never_a_path() {
        assert_eq!(clean_stamp("../../etc/passwd"), "etcpasswd");
        assert_eq!(clean_stamp("2026/12/07 21:15"), "202612072115");
        assert_eq!(clean_stamp(""), "calibration");
        assert_eq!(clean_stamp("..."), "calibration");
        assert_eq!(clean_stamp(&"9".repeat(40)).len(), 32);
        let dir = tmp("stamp");
        let p = autosave(&dir, "../escape", &cal()).unwrap();
        assert_eq!(p.parent().unwrap(), dir);
    }
}
