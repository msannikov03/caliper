//! What a policy saw in training: the first picture of its dataset, to hold against what its
//! camera sees now. A camera that was moved a little is a reason to fail that no number
//! shows.

use crate::host::command;
use std::io::Read;
use std::path::Path;
use std::process::Stdio;
use std::thread;
use std::time::{Duration, Instant};

const SCRIPT: &str = include_str!("../host/first_picture.py");

/// More than any picture, bytes.
const MOST: u64 = 32 << 20;

/// The first picture of `video` as a JPEG, read by `python` (one that has LeRobot: it can read
/// what LeRobot writes). Blocks, for no longer than `patience`.
pub fn first(python: &Path, video: &Path, patience: Duration) -> Result<Vec<u8>, String> {
    first_by(SCRIPT, python, video, patience)
}

/// [`first`] with another script: for tests.
#[doc(hidden)]
pub fn first_by(
    script: &str,
    python: &Path,
    video: &Path,
    patience: Duration,
) -> Result<Vec<u8>, String> {
    let begun = Instant::now();
    let failed = |e: std::io::Error| format!("{}: {e}", python.display());
    let mut child = command(python)
        .args(["-c", script])
        .arg(video)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(failed)?;
    // (each ends with the process, at the latest)
    let (out, err) = (child.stdout.take(), child.stderr.take());
    let (out, err) = (whole(out), whole(err));
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if begun.elapsed() < patience => thread::sleep(Duration::from_millis(20)),
            gone => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(match gone {
                    Err(e) => failed(e),
                    _ => format!("no picture after {:.0} s", patience.as_secs_f64()),
                });
            }
        }
    };
    let jpeg = out.join().unwrap_or_default();
    if status.success() && jpeg.starts_with(&[0xff, 0xd8]) {
        return Ok(jpeg);
    }
    let said = err.join().unwrap_or_default();
    let said = String::from_utf8_lossy(&said);
    let last = said.lines().rfind(|l| !l.trim().is_empty());
    Err(last.unwrap_or("it gave no picture").trim().to_owned())
}

fn whole(from: Option<impl Read + Send + 'static>) -> thread::JoinHandle<Vec<u8>> {
    thread::spawn(move || {
        let mut all = Vec::new();
        if let Some(from) = from {
            let _ = from.take(MOST).read_to_end(&mut all);
        }
        all
    })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn by(script: &str, patience: f64) -> Result<Vec<u8>, String> {
        let patience = Duration::from_secs_f64(patience);
        first_by(script, Path::new("python3"), Path::new("a b.mp4"), patience)
    }

    #[test]
    fn a_picture_or_the_reason_there_is_none() {
        let says =
            "import sys; o = sys.stdout.buffer; o.write(b'\\xff\\xd8' + sys.argv[1].encode())";
        assert_eq!(by(says, 60.0).unwrap(), b"\xff\xd8a b.mp4");
        assert_eq!(
            by("print('hello')", 60.0).unwrap_err(),
            "it gave no picture"
        );
        let fails = "import sys; print('noise', file=sys.stderr); sys.exit('it cannot be read\\n')";
        assert_eq!(by(fails, 60.0).unwrap_err(), "it cannot be read");
        let begun = Instant::now();
        let slow = by("import time; time.sleep(600)", 0.5).unwrap_err();
        assert_eq!(slow, "no picture after 0 s");
        assert!(begun.elapsed() < Duration::from_secs(60));
        let none = first(
            Path::new("/no/python"),
            Path::new("v"),
            Duration::from_secs(1),
        );
        assert!(none.unwrap_err().starts_with("/no/python: "));
    }
}
