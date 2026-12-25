//! The process that runs a policy.
//!
//! LeRobot's policies run in Python, so one file (`host/caliper_policy_host.py`) runs in the Python
//! that has LeRobot, and answers an observation with a whole chunk of actions. It gets one JSON
//! object a line on stdin, an `ask` followed by the bytes of its pictures, and answers with one a
//! line on stdout; what else it prints is on stderr. The file says what the messages are.
//!
//! What a [`Host`] promises:
//!
//! - every wait has an end: its patience, the caller's stop flag (looked at every 20 ms), or the end
//!   of the process, noticed at once;
//! - an answer is a whole chunk of finite numbers, one for each joint, for the ask it was asked for,
//!   or it is an error;
//! - once it is dropped no process is left behind; and the process ends by itself when this one dies,
//!   because its stdin closes.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use serde::Deserialize;
use serde_json::json;

const SCRIPT: &str = include_str!("../host/caliper_policy_host.py");
/// How often a wait looks at the stop flag and at the process.
const TICK: Duration = Duration::from_millis(20);
/// How long the process may take to stop by itself.
const GRACE: Duration = Duration::from_secs(2);
/// How long the last words of a process that has ended may take to get here.
const SETTLE: Duration = Duration::from_millis(300);
/// A chunk is some ten kilobytes; more than this is no answer.
const MAX_LINE: usize = 4 << 20;
/// How much of stderr is kept: its end.
const STDERR_KEPT: usize = 8 << 10;

/// Why there is no answer.
///
/// Non-exhaustive: a `match` outside this crate needs a `_` arm. To decide between "ask again" and
/// "this host is finished", use [`Error::can_go_on`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The process could not be started.
    #[error("{python} cannot be run: {why}")]
    Start { python: String, why: String },
    /// The caller's stop flag was set.
    #[error("stopped")]
    Stopped,
    /// Nothing came in time. After an ask the process may still be at it: its late answer is
    /// skipped, and the next ask may be made.
    #[error("the policy did not answer within {} s{}", .waited.as_secs_f64(), said(.stderr))]
    Late { waited: Duration, stderr: String },
    /// The process ended, or closed its stdout.
    #[error("the policy's process ended ({how}){}", said(.stderr))]
    Ended { how: String, stderr: String },
    /// The process says that it cannot run this policy (any more).
    #[error("{message}{}", said(.stderr))]
    Refused { message: String, stderr: String },
    /// This one ask failed; the next one may not.
    #[error("{0}")]
    Ask(String),
    /// It sent something that cannot be relied on.
    #[error("the policy's process sent {0}")]
    Wire(String),
}

impl Error {
    /// True when the next [`Host::ask`] may work. False: this [`Host`] is finished, and gives the
    /// same error again.
    pub fn can_go_on(&self) -> bool {
        matches!(self, Self::Late { .. } | Self::Ask(_))
    }
}

fn said(stderr: &str) -> String {
    match stderr {
        "" => String::new(),
        text => format!(": {text}"),
    }
}

/// What the process says once the policy is loaded and has been tried.
#[derive(Clone, Debug, PartialEq)]
pub struct Ready {
    /// LeRobot's name for the kind of policy: act, smolvla, …
    pub kind: String,
    /// What it runs on: cuda, mps or cpu.
    pub device: String,
    /// How many actions an answer has.
    pub chunk: usize,
    /// How many of them LeRobot would play before it asks again.
    pub steps: usize,
    /// LeRobot's version.
    pub lerobot: String,
    /// How long an ask took on trial (the second one: the first is always slow).
    pub warm_ms: f64,
}

/// One camera's picture.
#[derive(Clone, Debug)]
pub struct Picture {
    /// The policy's own key for it: `observation.images.front`.
    pub key: String,
    pub width: u32,
    pub height: u32,
    pub jpeg: Arc<[u8]>,
}

/// What there was to see at one time.
#[derive(Clone, Debug, Default)]
pub struct Moment {
    /// The arm's joints, in LeRobot units.
    pub state: Vec<f64>,
    pub pictures: Vec<Picture>,
}

/// What the policy wants to do next, one row a step of the dataset's clock.
#[derive(Clone, Debug, PartialEq)]
pub struct Chunk {
    /// As many finite numbers a row as the state had, in LeRobot units.
    pub actions: Vec<Vec<f64>>,
    /// What LeRobot took of it.
    pub policy_ms: f64,
    /// From when the process took up the ask until the answer was made (the way there and back is
    /// not in it).
    pub total_ms: f64,
}

/// A line from the process.
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum Message {
    #[serde(rename_all = "camelCase")]
    Ready {
        kind: String,
        device: String,
        chunk: usize,
        steps: usize,
        lerobot: String,
        warm_ms: f64,
    },
    Chunk {
        id: u64,
        actions: Vec<Vec<f64>>,
        ms: Times,
    },
    Error {
        id: Option<u64>,
        message: String,
    },
}

#[derive(Deserialize)]
struct Times {
    policy: f64,
    total: f64,
}

/// What the reading thread hears.
enum Heard {
    Line(Vec<u8>),
    /// A line beyond [`MAX_LINE`]; nothing is read after it.
    TooLong,
}

/// One process with one policy.
pub struct Host {
    child: Child,
    /// To the writing thread, which has the process's stdin: a process that reads nothing blocks
    /// that thread, never a caller. `None` once the process was told to stop.
    say: Option<Sender<Vec<u8>>>,
    hear: Receiver<Heard>,
    stderr: Arc<Mutex<Tail>>,
    /// The id of the last ask.
    id: u64,
    /// Why this host is finished, once it is.
    over: Option<Error>,
    /// (Last: it is removed once the process is gone.)
    _home: Home,
}

/// `python`, to run something with the LeRobot it has.
pub(crate) fn command(python: &Path) -> Command {
    let mut command = Command::new(python);
    // -E: no PYTHONPATH, which may be for another Python (ROS sets one). Packages in the
    // user's own folder (~/.local) stay: pip takes them for installed, and leaves them out of
    // an environment.
    command.args(["-E", "-u"]);
    if let (Some(libraries), Some(app)) = (
        std::env::var_os("LD_LIBRARY_PATH"),
        std::env::var_os("APPDIR"),
    ) {
        command.env("LD_LIBRARY_PATH", without(&libraries, Path::new(&app)));
    }
    command
}

impl Host {
    /// Start `python` (one that has LeRobot) with the policy in `dir`, on `device` (auto, cpu, cuda
    /// or mps).
    ///
    /// Blocks until it is ready, `stop` is set, or `patience` is over (a big model takes minutes to
    /// load).
    pub fn start(
        python: &Path,
        dir: &Path,
        device: &str,
        patience: Duration,
        stop: &AtomicBool,
    ) -> Result<(Host, Ready), Error> {
        Self::start_script(SCRIPT, python, dir, device, patience, stop)
    }

    /// [`Host::start`] with another script: for tests, which cannot count on a LeRobot.
    #[doc(hidden)]
    pub fn start_script(
        script: &str,
        python: &Path,
        dir: &Path,
        device: &str,
        patience: Duration,
        stop: &AtomicBool,
    ) -> Result<(Host, Ready), Error> {
        let mut host = Self::spawn(script, python, dir, device).map_err(|e| Error::Start {
            python: python.display().to_string(),
            why: e.to_string(),
        })?;
        match host.next(Instant::now() + patience, patience, stop)? {
            Message::Ready {
                kind,
                device,
                chunk,
                steps,
                lerobot,
                warm_ms,
            } if (1..=chunk).contains(&steps) => Ok((
                host,
                Ready {
                    kind,
                    device,
                    chunk,
                    steps,
                    lerobot,
                    warm_ms,
                },
            )),
            Message::Error { message, .. } => Err(host.refused(message)),
            _ => Err(Error::Wire("no proper \"ready\" first".into())),
        }
    }

    fn spawn(script: &str, python: &Path, dir: &Path, device: &str) -> io::Result<Host> {
        let home = Home::new()?;
        let file = home.0.join("caliper_policy_host.py");
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        options.open(&file)?.write_all(script.as_bytes())?;

        let mut command = command(python);
        command
            .arg(&file)
            .arg(std::path::absolute(dir)?)
            .args(["--device", device])
            // LeRobot leaves a temporary file behind each time it reads a config.
            .env("TMPDIR", &home.0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command.spawn()?;

        let (say, to_say) = mpsc::channel();
        // Bounded: a process that talks without end has to wait, instead of filling the memory.
        let (heard, hear) = mpsc::sync_channel(16);
        let stderr = Arc::new(Mutex::new(Tail::default()));
        let (stdin, stdout) = (child.stdin.take(), child.stdout.take());
        let (errors, tail) = (child.stderr.take(), stderr.clone());
        // From here on Drop sees to the process.
        let host = Host {
            child,
            say: Some(say),
            hear,
            stderr,
            id: 0,
            over: None,
            _home: home,
        };
        // Each of these ends with the process, at the latest.
        let thread = |name: &str| thread::Builder::new().name(format!("policy-{name}"));
        if let (Some(stdin), Some(stdout), Some(errors)) = (stdin, stdout, errors) {
            thread("in").spawn(move || write_all(stdin, &to_say))?;
            thread("out").spawn(move || read_lines(BufReader::new(stdout), &heard))?;
            thread("err").spawn(move || keep_tail(errors, &tail))?;
        }
        Ok(host)
    }

    /// The process's id.
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// What the policy wants to do, seeing this. `state` is in LeRobot units and in the policy's
    /// order, `task` the instruction for a policy that reads one.
    ///
    /// Blocks for the answer; gives up after `patience`, or as soon as `stop` is set (then the host
    /// is done for: drop it).
    pub fn ask(
        &mut self,
        moments: &[Moment],
        task: &str,
        patience: Duration,
        stop: &AtomicBool,
    ) -> Result<Chunk, Error> {
        if let Some(e) = &self.over {
            return Err(e.clone());
        }
        let Some((now, before)) = moments.split_last() else {
            return Err(Error::Ask("there is nothing to look at".into()));
        };
        if !moments.iter().flat_map(|m| &m.state).all(|v| v.is_finite()) {
            return Err(Error::Ask("the arm's reading is not finite".into()));
        }
        self.id += 1;
        let said = |m: &Moment| {
            let images = m.pictures.iter().map(|p| {
                json!({"key": p.key, "width": p.width, "height": p.height, "bytes": p.jpeg.len()})
            });
            json!({"state": m.state, "images": images.collect::<Vec<_>>()})
        };
        let mut ask = said(now);
        ask["type"] = json!("ask");
        ask["id"] = json!(self.id);
        ask["task"] = json!(task);
        if !before.is_empty() {
            ask["before"] = before.iter().map(said).collect();
        }
        let mut bytes = format!("{ask}\n").into_bytes();
        for p in moments.iter().flat_map(|m| &m.pictures) {
            bytes.extend_from_slice(&p.jpeg);
        }
        self.say(bytes);

        let deadline = Instant::now() + patience;
        loop {
            match self.next(deadline, patience, stop)? {
                Message::Chunk { id, actions, ms } if id == self.id => {
                    return self.check(actions, ms, now.state.len());
                }
                Message::Error {
                    id: Some(id),
                    message,
                } if id == self.id => return Err(Error::Ask(message)),
                // The answer to an ask that was given up.
                Message::Chunk { id, .. } | Message::Error { id: Some(id), .. } if id < self.id => {
                }
                Message::Error { id: None, message } => return Err(self.refused(message)),
                _ => return Err(self.finish(Error::Wire("an answer to nothing".into()))),
            }
        }
    }

    /// A new try begins: the policy forgets what it has seen.
    pub fn reset(&mut self) -> Result<(), Error> {
        if let Some(e) = &self.over {
            return Err(e.clone());
        }
        self.say(b"{\"type\":\"reset\"}\n".to_vec());
        Ok(())
    }

    /// (That the process is gone shows when its answer is waited for.)
    fn say(&self, bytes: Vec<u8>) {
        if let Some(say) = &self.say {
            let _ = say.send(bytes);
        }
    }

    fn check(&mut self, actions: Vec<Vec<f64>>, ms: Times, width: usize) -> Result<Chunk, Error> {
        let wrong = if actions.is_empty() {
            "a chunk without actions".to_string()
        } else if let Some(row) = actions.iter().find(|row| row.len() != width) {
            format!("actions of {} numbers, not {width}", row.len())
        } else if !actions.iter().flatten().all(|v| v.is_finite()) {
            "an action that is not finite".to_string()
        } else {
            return Ok(Chunk {
                actions,
                policy_ms: ms.policy,
                total_ms: ms.total,
            });
        };
        Err(self.finish(Error::Wire(wrong)))
    }

    /// The next message, whatever it is. An error is the end of this host, except a late answer.
    fn next(
        &mut self,
        deadline: Instant,
        patience: Duration,
        stop: &AtomicBool,
    ) -> Result<Message, Error> {
        let mut ended: Option<Instant> = None;
        loop {
            if stop.load(Ordering::Relaxed) {
                return Err(self.finish(Error::Stopped));
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(Error::Late {
                    waited: patience,
                    stderr: self.last_words(),
                });
            }
            match self.hear.recv_timeout(left.min(TICK)) {
                Ok(Heard::Line(line)) => {
                    return serde_json::from_slice(&line).map_err(|e| {
                        let start = String::from_utf8_lossy(&line[..line.len().min(200)]);
                        self.finish(Error::Wire(format!(
                            "a line that is no message ({e}): {}",
                            start.trim_end()
                        )))
                    });
                }
                Ok(Heard::TooLong) => {
                    return Err(
                        self.finish(Error::Wire(format!("a line of more than {MAX_LINE} bytes")))
                    );
                }
                Err(RecvTimeoutError::Disconnected) => return Err(self.ended()),
                // Its stdout may outlive it, in a process of its own; what it said last may be on
                // the way.
                Err(RecvTimeoutError::Timeout) => match ended {
                    Some(at) if at.elapsed() > SETTLE => return Err(self.ended()),
                    Some(_) => {}
                    None if self.exited().is_some() => ended = Some(Instant::now()),
                    None => {}
                },
            }
        }
    }

    fn finish(&mut self, e: Error) -> Error {
        self.over = Some(e.clone());
        e
    }

    fn exited(&mut self) -> Option<ExitStatus> {
        self.child.try_wait().ok().flatten()
    }

    fn ended(&mut self) -> Error {
        let how = match self.wait(SETTLE) {
            Some(status) => status.to_string(),
            None => "it closed its output".to_string(),
        };
        let stderr = self.settled();
        self.finish(Error::Ended { how, stderr })
    }

    /// The process has said why it gives up. What led to it is quoted when that is more.
    fn refused(&mut self, message: String) -> Error {
        self.wait(SETTLE);
        let mut stderr = self.settled();
        if !stderr.contains(TRACEBACK) {
            stderr.clear();
        }
        self.finish(Error::Refused { message, stderr })
    }

    fn wait(&mut self, long: Duration) -> Option<ExitStatus> {
        let until = Instant::now() + long;
        loop {
            match self.exited() {
                None if Instant::now() < until => thread::sleep(Duration::from_millis(5)),
                status => return status,
            }
        }
    }

    /// The end of stderr, once all of it is here.
    fn settled(&self) -> String {
        let until = Instant::now() + SETTLE;
        while !lock(&self.stderr).whole && Instant::now() < until {
            thread::sleep(Duration::from_millis(5));
        }
        self.last_words()
    }

    fn last_words(&self) -> String {
        quote(&lock(&self.stderr).bytes.iter().copied().collect::<Vec<_>>())
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        self.say(b"{\"type\":\"stop\"}\n".to_vec());
        // The writing thread ends after that, and the process's stdin closes.
        self.say = None;
        if self.wait(GRACE).is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// A directory only we can read, for the script and what LeRobot leaves behind. Gone on drop.
struct Home(PathBuf);

impl Home {
    fn new() -> io::Result<Self> {
        static COUNT: AtomicU32 = AtomicU32::new(0);
        let now = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH);
        let dir = std::env::temp_dir().join(format!(
            "caliper-policy-{}-{}-{:x}",
            std::process::id(),
            COUNT.fetch_add(1, Ordering::Relaxed),
            now.unwrap_or_default().as_nanos()
        ));
        let mut builder = DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
        // An error when there is one already: it would be somebody else's.
        builder.create(&dir)?;
        Ok(Self(dir))
    }
}

impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// `libraries` without what is inside `app`: an AppImage puts its own libraries first for whatever
/// it starts, and torch is to have the system's.
fn without(libraries: &OsString, app: &Path) -> OsString {
    let kept = std::env::split_paths(libraries).filter(|p| {
        !p.as_os_str().is_empty() && (app.as_os_str().is_empty() || !p.starts_with(app))
    });
    std::env::join_paths(kept).unwrap_or_default()
}

fn write_all(mut stdin: ChildStdin, to_say: &Receiver<Vec<u8>>) {
    while let Ok(bytes) = to_say.recv() {
        if stdin.write_all(&bytes).is_err() {
            return;
        }
    }
}

fn read_lines(mut stdout: impl BufRead, heard: &SyncSender<Heard>) {
    loop {
        let mut line = Vec::new();
        match stdout
            .by_ref()
            .take(MAX_LINE as u64)
            .read_until(b'\n', &mut line)
        {
            Ok(0) | Err(_) => return,
            Ok(n) if n == MAX_LINE && line.last() != Some(&b'\n') => {
                let _ = heard.send(Heard::TooLong);
                return;
            }
            Ok(_) => {
                if heard.send(Heard::Line(line)).is_err() {
                    return;
                }
            }
        }
    }
}

/// The end of what a process printed.
#[derive(Default)]
struct Tail {
    bytes: VecDeque<u8>,
    /// Nothing comes any more.
    whole: bool,
}

/// Read all the time: a full pipe would stop the process.
fn keep_tail(mut errors: impl Read, tail: &Mutex<Tail>) {
    let mut buffer = [0; 1024];
    while let Ok(n @ 1..) = errors.read(&mut buffer) {
        let mut tail = lock(tail);
        tail.bytes.extend(&buffer[..n]);
        let extra = tail.bytes.len().saturating_sub(STDERR_KEPT);
        tail.bytes.drain(..extra);
    }
    lock(tail).whole = true;
}

fn lock(tail: &Mutex<Tail>) -> std::sync::MutexGuard<'_, Tail> {
    tail.lock().unwrap_or_else(|e| e.into_inner())
}

const TRACEBACK: &str = "Traceback (most recent call last):";

/// The line that says what went wrong first, then all of it: a traceback has that line last, and
/// other things may be printed after it.
fn quote(stderr: &[u8]) -> String {
    let text = String::from_utf8_lossy(stderr);
    let lines: Vec<&str> = text
        .lines()
        // A progress bar writes its line again and again.
        .filter_map(|l| l.rsplit('\r').map(str::trim_end).find(|l| !l.is_empty()))
        .collect();
    let raised = lines.iter().rposition(|l| l.trim() == TRACEBACK);
    let why = raised
        .and_then(|at| lines[at + 1..].iter().find(|l| !l.starts_with(' ')))
        .or(lines.last());
    match why {
        Some(why) if lines.len() > 1 => format!("{why}\n{}", lines.join("\n")),
        Some(why) => (*why).to_string(),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_traceback_is_quoted_by_its_last_line() {
        let stderr = b"loading\rloading 50%\rloading 100%\r\n\
            Traceback (most recent call last):\n  File \"a.py\", line 1, in <module>\nKeyError: 'x'\n\
            \nDuring handling of the above exception, another exception occurred:\n\n\
            Traceback (most recent call last):\n  File \"a.py\", line 3, in <module>\n    f()\n\
            ValueError: no such policy\nleaked semaphore objects\n";
        let quoted = quote(stderr);
        let mut lines = quoted.lines();
        assert_eq!(lines.next(), Some("ValueError: no such policy"));
        assert_eq!(lines.next(), Some("loading 100%"));
        assert_eq!(lines.last(), Some("leaked semaphore objects"));

        assert_eq!(quote(b"killed\n"), "killed");
        assert_eq!(quote(b"one\ntwo\n"), "two\none\ntwo");
        assert_eq!(quote(b" \n\r\n"), "");
        // Cut off in the middle of a letter and of a traceback.
        assert_eq!(
            quote(b"\xa9 x\nEOFError\n").lines().next(),
            Some("EOFError")
        );
    }

    #[test]
    fn only_the_end_of_stderr_is_kept() {
        let tail = Mutex::new(Tail::default());
        let long: String = (0..5000).map(|n| format!("line {n}\n")).collect();
        keep_tail(long.as_bytes(), &tail);
        let tail = lock(&tail);
        assert!(tail.whole);
        assert_eq!(tail.bytes.len(), STDERR_KEPT);
        let kept: Vec<u8> = tail.bytes.iter().copied().collect();
        assert!(kept.ends_with(b"line 4999\n"));
    }

    #[test]
    fn an_appimages_libraries_are_left_out() {
        let app = Path::new("/tmp/.mount_caliper");
        let libraries = OsString::from("/tmp/.mount_caliper/usr/lib::/opt/cuda/lib");
        assert_eq!(without(&libraries, app), "/opt/cuda/lib");
        assert_eq!(
            without(&libraries, Path::new("")),
            "/tmp/.mount_caliper/usr/lib:/opt/cuda/lib"
        );
    }
}
