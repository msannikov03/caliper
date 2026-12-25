//! What the app may rely on from the process that runs a policy, against a stand-in for it (which
//! needs a `python3`, but no LeRobot), and against the real script as far as that goes without one.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use caliper_policy::host::{Chunk, Error, Host, Moment, Picture, Ready};

const STAND_IN: &str = include_str!("stand_in.py");
/// Longer than anything takes that goes well, also on a busy machine.
const LONG: Duration = Duration::from_secs(20);
static GO: AtomicBool = AtomicBool::new(false);
const STATE: [f64; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

fn start(mode: &str) -> Result<(Host, Ready), Error> {
    start_within(mode, LONG, &GO)
}

fn start_within(mode: &str, patience: Duration, stop: &AtomicBool) -> Result<(Host, Ready), Error> {
    let python = Path::new("python3");
    Host::start_script(STAND_IN, python, Path::new(mode), "cpu", patience, stop)
}

fn host(mode: &str) -> Host {
    start(mode).unwrap().0
}

fn failure(mode: &str) -> Error {
    start(mode).err().expect("it started")
}

/// Whether the process is there, as a zombie too.
fn alive(pid: u32) -> bool {
    let ps = Command::new("ps")
        .args(["-p", &pid.to_string()])
        .output()
        .unwrap();
    ps.status.success()
}

/// Asked with the present moment alone.
fn ask(
    host: &mut Host,
    state: &[f64],
    task: &str,
    pictures: &[Picture],
    patience: Duration,
    stop: &AtomicBool,
) -> Result<Chunk, Error> {
    let now = Moment {
        state: state.to_vec(),
        pictures: pictures.to_vec(),
    };
    host.ask(&[now], task, patience, stop)
}

fn picture(key: &str, width: u32, height: u32, bytes: &[u8]) -> Picture {
    Picture {
        key: format!("observation.images.{key}"),
        width,
        height,
        jpeg: bytes.into(),
    }
}

#[test]
fn an_ask_gets_its_chunk() {
    fn is_send<T: Send>(_: &T) {}
    let (mut host, ready) = start("echoes").unwrap();
    is_send(&host);
    assert_eq!(
        ready,
        Ready {
            kind: "echoes".into(),
            device: "cpu".into(),
            chunk: 3,
            steps: 2,
            lerobot: "0".into(),
            warm_ms: 1.5
        }
    );
    // A new line and a brace in a picture are only bytes.
    let pictures = [
        picture("a", 4, 3, b"\n{\n"),
        picture("b", 2, 1, &[200; 70_000]),
    ];
    let sum = f64::from(b'\n') * 2.0 + f64::from(b'{') + 200.0 * 70_000.0;
    let chunk = ask(&mut host, &STATE, "pick", &pictures, LONG, &GO).unwrap();
    assert_eq!(chunk.actions[0], [1.0, 0.0, 2.0, sum, 4.0, 0.0]);
    assert_eq!(chunk.actions[2], [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_eq!((chunk.policy_ms, chunk.total_ms), (2.5, 4.0));

    host.reset().unwrap();
    let chunk = ask(&mut host, &STATE, "", &pictures, LONG, &GO).unwrap();
    assert_eq!(chunk.actions[0][..2], [2.0, 1.0]);

    // Earlier moments go first, and so do their pictures.
    let moment = |state: f64, byte: u8| Moment {
        state: vec![state; 6],
        pictures: vec![picture("a", 4, 3, &[byte]), picture("b", 2, 1, &[byte; 2])],
    };
    let all = [moment(7.0, 1), moment(8.0, 10), moment(9.0, 100)];
    let chunk = host.ask(&all, "", LONG, &GO).unwrap();
    assert_eq!(chunk.actions[0], [3.0, 1.0, 2.0, 300.0, 0.0, 0.0]);
    assert_eq!(chunk.actions[1], [7.0, 3.0, 8.0, 30.0, 0.0, 0.0]);
    assert_eq!(chunk.actions[2], [11.0; 6]);
    assert!(matches!(host.ask(&[], "", LONG, &GO), Err(Error::Ask(_))));
}

#[test]
fn the_script_is_ours_alone_and_goes_with_the_host() {
    let (host, ready) = start("tells-where").unwrap();
    let (file, tmp, flags, dir): (PathBuf, PathBuf, [u32; 2], PathBuf) =
        serde_json::from_str(&ready.lerobot).unwrap();
    assert_eq!(file.parent().unwrap(), tmp);
    // no PYTHONPATH, but the user's own packages
    assert_eq!(flags, [1, 0]);
    assert!(dir.is_absolute());
    assert!(file.is_file());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &Path| p.metadata().unwrap().permissions().mode() & 0o777;
        assert_eq!((mode(&file), mode(&tmp)), (0o600, 0o700));
    }
    let pid = host.pid();
    assert!(alive(pid));
    let dropped = Instant::now();
    drop(host);
    // It stopped when it was told to.
    assert!(dropped.elapsed() < Duration::from_millis(1500));
    assert!(!alive(pid));
    assert!(!tmp.exists());
}

#[test]
fn one_that_does_not_stop_is_killed() {
    for mode in ["hangs-on-stop", "reads-nothing"] {
        let host = host(mode);
        let (pid, dropped) = (host.pid(), Instant::now());
        drop(host);
        let took = dropped.elapsed();
        assert!(!alive(pid), "{mode}");
        assert!(
            took >= Duration::from_millis(1900) && took < Duration::from_secs(5),
            "{mode}: {took:?}"
        );
    }
}

#[test]
fn a_python_that_is_not_there_is_named() {
    let python = Path::new("/nowhere/bin/python");
    let e = Host::start(python, Path::new("."), "auto", LONG, &GO).err();
    let e = e.expect("it started").to_string();
    assert!(e.starts_with("/nowhere/bin/python cannot be run"), "{e}");
}

#[test]
fn what_fails_at_the_start_is_said_at_once() {
    let began = Instant::now();
    let e = failure("raises");
    assert!(
        matches!(&e, Error::Ended { how, .. } if how.contains('1')),
        "{e:?}"
    );
    let text = e.to_string();
    assert!(
        text.contains("ended (exit status: 1): KeyError: 'no such policy'\nTraceback"),
        "{text}"
    );
    assert_eq!(failure("refuses").to_string(), "only safetensors");
    for mode in ["junk-first", "no-steps"] {
        assert!(matches!(failure(mode), Error::Wire(_)), "{mode}");
    }
    assert!(began.elapsed() < LONG);
}

#[test]
fn a_start_ends_with_its_patience_or_with_stop() {
    let e = start_within("never-ready", Duration::from_millis(700), &GO).err();
    let e = e.expect("it started");
    assert_eq!(
        e.to_string(),
        "the policy did not answer within 0.7 s: loading"
    );

    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(300));
            stop.store(true, Ordering::Relaxed);
        });
        let began = Instant::now();
        let e = start_within("never-ready", LONG, &stop).err();
        assert_eq!(e, Some(Error::Stopped));
        // (With the two seconds a process has to stop.)
        assert!(began.elapsed() < Duration::from_secs(5));
    });
}

#[test]
fn an_answer_that_comes_too_late_is_not_taken_for_the_next() {
    let mut host = host("slow");
    let began = Instant::now();
    let patience = Duration::from_millis(100);
    let e = ask(&mut host, &STATE, "", &[], patience, &GO).unwrap_err();
    assert!(
        matches!(e, Error::Late { waited, .. } if waited == patience),
        "{e:?}"
    );
    assert!(e.can_go_on());
    assert!(began.elapsed() < Duration::from_millis(500));

    let chunk = ask(&mut host, &[7.0; 6], "", &[], LONG, &GO).unwrap();
    assert_eq!(chunk.actions[0], [7.0; 6]);
}

#[test]
fn stop_ends_a_wait_and_the_host() {
    let mut host = host("slow");
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| {
        let set = s.spawn(|| {
            std::thread::sleep(Duration::from_millis(100));
            stop.store(true, Ordering::Relaxed);
            Instant::now()
        });
        let e = ask(&mut host, &STATE, "", &[], LONG, &stop).unwrap_err();
        let late = set.join().unwrap().elapsed();
        assert_eq!(e, Error::Stopped);
        assert!(!e.can_go_on());
        assert!(late < Duration::from_millis(250), "{late:?}");
    });
    assert_eq!(
        ask(&mut host, &STATE, "", &[], LONG, &GO),
        Err(Error::Stopped)
    );
    assert_eq!(host.reset(), Err(Error::Stopped));
}

#[test]
fn a_process_that_dies_is_noticed_at_once() {
    for (mode, how, why) in [
        ("dies", "signal: 9", "out of memory"),
        (
            "raises-later",
            "exit status: 1",
            "ValueError: the tensor is on fire\nTraceback",
        ),
    ] {
        let mut host = host(mode);
        let began = Instant::now();
        let e = ask(&mut host, &STATE, "", &[], LONG, &GO).unwrap_err();
        assert!(began.elapsed() < Duration::from_secs(3), "{mode}");
        assert!(!e.can_go_on());
        let text = e.to_string();
        assert!(text.contains(how) && text.contains(why), "{mode}: {text}");
        assert_eq!(ask(&mut host, &STATE, "", &[], LONG, &GO), Err(e));
    }
}

#[test]
fn a_process_is_gone_even_when_one_it_started_is_not() {
    let mut host = host("leaves-one");
    let began = Instant::now();
    let e = ask(&mut host, &STATE, "", &[], LONG, &GO).unwrap_err();
    assert!(e.to_string().contains("exit status: 3"), "{e}");
    drop(host);
    assert!(began.elapsed() < Duration::from_secs(3));
}

#[test]
fn an_ask_that_fails_is_only_that() {
    let mut host = host("fails-once");
    let e = ask(&mut host, &STATE, "", &[], LONG, &GO).unwrap_err();
    assert_eq!(e, Error::Ask("no picture front".into()));
    assert!(e.can_go_on());
    // Never sent: JSON has no such number.
    let e = ask(&mut host, &[f64::NAN; 6], "", &[], LONG, &GO).unwrap_err();
    assert!(matches!(e, Error::Ask(_)));
    ask(&mut host, &STATE, "", &[], LONG, &GO).unwrap();
}

#[test]
fn an_error_without_an_id_is_the_end() {
    let mut host = host("gives-up");
    let e = ask(&mut host, &STATE, "", &[], LONG, &GO).unwrap_err();
    assert_eq!(e.to_string(), "the GPU is gone");
    assert!(!e.can_go_on());
    assert_eq!(ask(&mut host, &STATE, "", &[], LONG, &GO), Err(e));
}

#[test]
fn nothing_wrong_is_taken_for_an_answer() {
    for (mode, why) in [
        ("junk", "no message"),
        ("long-line", "more than"),
        ("narrow", "actions of 5 numbers, not 6"),
        ("empty", "without actions"),
        ("not-finite", "no message"),
        ("too-big", "no message"),
        ("from-the-future", "an answer to nothing"),
    ] {
        let mut host = host(mode);
        let e = ask(&mut host, &STATE, "", &[], LONG, &GO).unwrap_err();
        assert!(matches!(e, Error::Wire(_)), "{mode}: {e:?}");
        assert!(e.to_string().contains(why), "{mode}: {e}");
        assert!(!e.can_go_on());
        assert_eq!(ask(&mut host, &STATE, "", &[], LONG, &GO), Err(e), "{mode}");
    }
}

#[test]
fn a_process_that_does_not_listen_or_only_talks_blocks_nobody() {
    let mut deaf = host("reads-nothing");
    let began = Instant::now();
    let big = [picture("a", 1, 1, &[0; 1 << 20])];
    for _ in 0..3 {
        let e = ask(&mut deaf, &STATE, "", &big, Duration::from_millis(100), &GO);
        assert!(matches!(e, Err(Error::Late { .. })), "{e:?}");
    }
    assert!(began.elapsed() < Duration::from_secs(2));

    let mut talker = host("talks-without-end");
    let e = ask(&mut talker, &STATE, "", &[], LONG, &GO);
    assert!(matches!(e, Err(Error::Wire(_))), "{e:?}");
    let (pid, dropped) = (talker.pid(), Instant::now());
    drop(talker);
    assert!(!alive(pid));
    assert!(dropped.elapsed() < Duration::from_secs(5));
}

/// The real script, before it needs anything but Python: what a stand-in cannot show.
#[test]
fn the_real_script_refuses_pickles() {
    let dir = std::env::temp_dir().join(format!("caliper-policy-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), "{}").unwrap();
    std::fs::write(dir.join("pytorch_model.BIN"), "").unwrap();
    let e = Host::start(Path::new("python3"), &dir, "auto", LONG, &GO).err();
    std::fs::remove_dir_all(&dir).unwrap();
    let e = e.expect("it started");
    assert!(matches!(e, Error::Refused { .. }), "{e:?}");
    assert!(e.to_string().contains("has pytorch_model.BIN"), "{e}");
}

/// All of it: a policy with random weights, saved and played by LeRobot itself, and asked through
/// here.
///
/// `CALIPER_LEROBOT_PYTHON=…/bin/python cargo test -p caliper-policy --test host -- --ignored`
#[test]
#[ignore = "needs CALIPER_LEROBOT_PYTHON, a python with LeRobot"]
fn a_real_policy_answers_as_lerobot_plays_it() {
    const MAKE: &str = r#"
import importlib.util, json, pathlib, sys
spec = importlib.util.spec_from_file_location("t", sys.argv[1])
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)
to = pathlib.Path(sys.argv[2])
t.save(t.act_config(), to)
seen = t.observation(1)
for key, data in seen["pictures"].items():
    (to / f"{key}.jpg").write_bytes(data)
actions = t.lerobots_own(to, [seen] * 8).tolist()
(to / "own.json").write_text(json.dumps([seen["state"], actions]))
"#;
    let python = PathBuf::from(std::env::var_os("CALIPER_LEROBOT_PYTHON").expect("which python"));
    let dir = std::env::temp_dir().join(format!("caliper-policy-real-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let tests = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/test_policy_host.py");
    let made = Command::new(&python)
        .args(["-B", "-c", MAKE])
        .args([&tests, &dir])
        .output()
        .unwrap();
    assert!(
        made.status.success(),
        "{}",
        String::from_utf8_lossy(&made.stderr)
    );
    let (state, own): (Vec<f64>, Vec<Vec<f64>>) =
        serde_json::from_slice(&std::fs::read(dir.join("own.json")).unwrap()).unwrap();
    let pictures = ["front", "wrist"].map(|name| {
        let file = dir.join(format!("observation.images.{name}.jpg"));
        picture(name, 128, 96, &std::fs::read(file).unwrap())
    });

    let minutes = Duration::from_secs(180);
    let (mut host, ready) = Host::start(&python, &dir, "cpu", minutes, &GO).unwrap();
    assert_eq!(
        (ready.kind.as_str(), ready.chunk, ready.steps),
        ("act", 12, 8)
    );
    let chunk = ask(&mut host, &state, "pick", &pictures, LONG, &GO).unwrap();
    assert_eq!(chunk.actions.len(), 12);
    for (ours, theirs) in chunk.actions.iter().zip(&own) {
        for (a, b) in ours.iter().zip(theirs) {
            assert!((a - b).abs() < 2e-3, "{ours:?} is not {theirs:?}");
        }
    }
    let e = ask(&mut host, &state, "pick", &pictures[..1], LONG, &GO);
    let why = "the policy also needs the picture observation.images.wrist";
    assert_eq!(e, Err(Error::Ask(why.into())));
    host.reset().unwrap();
    let again = ask(&mut host, &state, "pick", &pictures, LONG, &GO).unwrap();
    assert_eq!(again.actions, chunk.actions);

    let (pid, dropped) = (host.pid(), Instant::now());
    drop(host);
    assert!(!alive(pid));
    assert!(dropped.elapsed() < Duration::from_millis(1900));
    std::fs::remove_dir_all(&dir).unwrap();
}
