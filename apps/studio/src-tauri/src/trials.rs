//! The file the trials are kept in: `<app_data_dir>/trials.json`. What is in it
//! is the window's business (`trials/trials.ts`); that it is never lost is this
//! one's.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::Value;
use tauri::Manager;

/// What was found.
#[derive(Debug, PartialEq, Serialize)]
#[serde(tag = "is", rename_all = "lowercase")]
pub(crate) enum Found {
    None,
    Kept {
        doc: Value,
    },
    /// It could not be understood, and is now under another name, which `why` gives.
    Aside {
        why: String,
    },
}

/// The file as this program last read or wrote it.
struct Known {
    bytes: Option<Vec<u8>>,
    /// The number of the last save written.
    seq: u64,
}

/// `None` until it is read.
static KNOWN: Mutex<Option<Known>> = Mutex::new(None);

fn file(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("could not resolve app data dir: {e}"))?;
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    Ok(dir.join("trials.json"))
}

fn read(path: &Path) -> Result<Option<Vec<u8>>, String> {
    match std::fs::read(path) {
        Ok(b) => Ok(Some(b)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("the trials could not be read: {e}")),
    }
}

fn load(path: &Path, known: &mut Option<Known>) -> Result<Found, String> {
    *known = None;
    let bytes = read(path)?;
    let (found, bytes) = match bytes {
        None => (Found::None, None),
        Some(b) => match serde_json::from_slice(&b) {
            Ok(doc) => (Found::Kept { doc }, Some(b)),
            Err(e) => {
                let now = SystemTime::now().duration_since(UNIX_EPOCH);
                let aside = path.with_file_name(format!(
                    "trials.damaged-{}.json",
                    now.map_or(0, |t| t.as_secs())
                ));
                std::fs::rename(path, &aside)
                    .map_err(|to| format!("the trials are damaged ({e}): {to}"))?;
                let why = format!(
                    "the trials kept are damaged ({e}); they are now in {}",
                    aside.display()
                );
                (Found::Aside { why }, None)
            }
        },
    };
    *known = Some(Known { bytes, seq: 0 });
    Ok(found)
}

/// Write save number `seq`, unless a newer one is written already. A file that is not
/// as this program left it (a second Caliper) is not written over.
fn save(path: &Path, known: &mut Option<Known>, seq: u64, doc: &Value) -> Result<(), String> {
    let k = known.as_mut().ok_or("the trials were not read yet")?;
    if seq <= k.seq {
        return Ok(());
    }
    if read(path)? != k.bytes {
        return Err("another Caliper that is open has changed the trials".into());
    }
    let text = serde_json::to_vec_pretty(doc).map_err(|e| e.to_string())?;
    crate::write_replacing(path, &text).map_err(|e| e.to_string())?;
    *k = Known {
        bytes: Some(text),
        seq,
    };
    Ok(())
}

fn with<T>(f: impl FnOnce(&mut Option<Known>) -> T) -> T {
    f(&mut KNOWN.lock().unwrap_or_else(|e| e.into_inner()))
}

#[tauri::command]
pub(crate) async fn trials_load(app: tauri::AppHandle) -> Result<Found, String> {
    crate::logged(
        "trials_load",
        file(&app).and_then(|p| with(|k| load(&p, k))),
    )
}

#[tauri::command]
pub(crate) async fn trials_save(seq: u64, doc: Value, app: tauri::AppHandle) -> Result<(), String> {
    let done = file(&app).and_then(|p| with(|k| save(&p, k, seq, &doc)));
    crate::logged("trials_save", done)
}

/// One series as a table, where the person said.
#[tauri::command]
pub(crate) async fn trials_export(path: PathBuf, text: String) -> Result<(), String> {
    let written = crate::write_replacing(&path, text.as_bytes()).map_err(|e| e.to_string());
    crate::logged("trials_export", written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn folder(name: &str) -> PathBuf {
        let id = std::process::id();
        let dir = std::env::temp_dir().join(format!("caliper-trials-{id}-{name}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn on_disk(path: &Path) -> Value {
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    #[test]
    fn what_is_saved_is_there_again() {
        let path = folder("saved").join("trials.json");
        let mut k = None;
        let e = save(&path, &mut k, 1, &json!(1)).unwrap_err();
        assert!(e.contains("not read yet") && !path.exists(), "{e}");
        assert_eq!(load(&path, &mut k), Ok(Found::None));
        save(&path, &mut k, 1, &json!({"a": 1})).unwrap();
        // the third overtook the second
        save(&path, &mut k, 3, &json!({"a": 3})).unwrap();
        save(&path, &mut k, 2, &json!({"a": 2})).unwrap();
        assert_eq!(on_disk(&path), json!({"a": 3}));
        let doc = json!({"a": 3});
        assert_eq!(load(&path, &mut k), Ok(Found::Kept { doc }));
        // the window counts from one again once it was loaded anew
        save(&path, &mut k, 1, &json!({"a": 4})).unwrap();
        assert_eq!(on_disk(&path), json!({"a": 4}));
        // a file that says "null" is a file
        std::fs::write(&path, "null").unwrap();
        let doc = Value::Null;
        assert_eq!(load(&path, &mut k), Ok(Found::Kept { doc }));
    }

    #[test]
    fn a_second_caliper_is_not_written_over() {
        let path = folder("two").join("trials.json");
        let (mut a, mut b) = (None, None);
        load(&path, &mut a).unwrap();
        load(&path, &mut b).unwrap();
        save(&path, &mut a, 1, &json!("a")).unwrap();
        let e = save(&path, &mut b, 1, &json!("b")).unwrap_err();
        assert!(e.contains("another Caliper"), "{e}");
        assert_eq!(on_disk(&path), json!("a"));
        save(&path, &mut a, 2, &json!("a2")).unwrap();
        // nor is one that has gone made anew without what was in it
        std::fs::remove_file(&path).unwrap();
        assert!(save(&path, &mut a, 3, &json!("a3")).is_err());
        assert!(!path.exists());
    }

    #[test]
    fn a_damaged_file_is_set_aside_and_never_written_over() {
        let dir = folder("damaged");
        let path = dir.join("trials.json");
        let half = br#"{"version":1,"ser"#;
        std::fs::write(&path, half).unwrap();
        let mut k = None;
        let Ok(Found::Aside { why }) = load(&path, &mut k) else {
            panic!("not set aside");
        };
        assert!(!path.exists());
        let aside = std::fs::read_dir(&dir).unwrap().next().unwrap().unwrap();
        assert!(why.contains(&aside.path().display().to_string()), "{why}");
        assert_eq!(std::fs::read(aside.path()).unwrap(), half);
        save(&path, &mut k, 1, &json!(1)).unwrap();
        assert_eq!(on_disk(&path), json!(1));
    }

    // Not to be read just now (here: a folder of that name): it is left alone, and
    // nothing is written.
    #[test]
    fn a_file_that_cannot_be_read_is_left_alone() {
        let path = folder("unread").join("trials.json");
        std::fs::create_dir(&path).unwrap();
        let mut k = None;
        assert!(load(&path, &mut k)
            .unwrap_err()
            .contains("could not be read"));
        assert!(save(&path, &mut k, 1, &json!(1)).is_err());
        assert!(path.is_dir());
    }

    #[test]
    fn what_was_found_as_the_window_reads_it() {
        let said = |f: Found| serde_json::to_value(f).unwrap();
        assert_eq!(said(Found::None), json!({"is": "none"}));
        let doc = json!([1]);
        assert_eq!(said(Found::Kept { doc }), json!({"is": "kept", "doc": [1]}));
        let why = "w".to_string();
        assert_eq!(
            said(Found::Aside { why }),
            json!({"is": "aside", "why": "w"})
        );
    }
}
