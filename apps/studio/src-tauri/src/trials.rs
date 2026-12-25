//! The file the trials are kept in: `<app_data_dir>/trials.json`. What is in it
//! is the window's business (`trials/trials.ts`); that it is never lost is this
//! one's.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;
use tauri::Manager;

fn file(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    let dir = app
        .path()
        .app_data_dir()
        .map_err(|e| format!("could not resolve app data dir: {e}"))?;
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    Ok(dir.join("trials.json"))
}

/// What is kept, or `None` if nothing is. A file that cannot be understood is
/// set aside under another name, which the error gives.
fn load(path: &Path) -> Result<Option<Value>, String> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("the trials could not be read: {e}")),
    };
    let why = match serde_json::from_slice(&bytes) {
        Ok(doc) => return Ok(Some(doc)),
        Err(e) => e,
    };
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let aside = path.with_file_name(format!(
        "trials.damaged-{}.json",
        now.map_or(0, |t| t.as_secs())
    ));
    std::fs::rename(path, &aside).map_err(|e| format!("the trials are damaged ({why}): {e}"))?;
    Err(format!(
        "the trials kept are damaged ({why}); they are now in {}",
        aside.display()
    ))
}

#[tauri::command]
pub async fn trials_load(app: tauri::AppHandle) -> Result<Option<Value>, String> {
    crate::logged("trials_load", load(&file(&app)?))
}

#[tauri::command]
pub async fn trials_save(doc: Value, app: tauri::AppHandle) -> Result<(), String> {
    let text = serde_json::to_vec_pretty(&doc).map_err(|e| e.to_string())?;
    let written = crate::write_replacing(&file(&app)?, &text).map_err(|e| e.to_string());
    crate::logged("trials_save", written)
}

/// One series as a table, where the person said.
#[tauri::command]
pub async fn trials_export(path: PathBuf, text: String) -> Result<(), String> {
    let written = crate::write_replacing(&path, text.as_bytes()).map_err(|e| e.to_string());
    crate::logged("trials_export", written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_damaged_file_is_set_aside_and_never_written_over() {
        let dir = std::env::temp_dir().join(format!("caliper-trials-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("trials.json");
        assert_eq!(load(&path), Ok(None));
        crate::write_replacing(&path, br#"{"version":1,"series":[]}"#).unwrap();
        assert_eq!(load(&path), Ok(Some(json!({"version": 1, "series": []}))));
        std::fs::write(&path, b"{\"version\":1,\"ser").unwrap();
        let e = load(&path).unwrap_err();
        assert!(!path.exists());
        let aside = std::fs::read_dir(&dir).unwrap().next().unwrap().unwrap();
        assert!(e.contains(&aside.path().display().to_string()), "{e}");
        assert_eq!(
            std::fs::read(aside.path()).unwrap(),
            b"{\"version\":1,\"ser"
        );
        assert_eq!(load(&path), Ok(None));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
