//! The hardware session (0.5): one SO-101, real or virtual, on a Feetech bus.
//!
//! One thread owns the backend, and with it the port. It reads the arm about 100
//! times a second, mirrors it onto the loaded model, and serves the commands'
//! requests between reads, so no lock is ever held across a bus transaction. The
//! frames come from the RAW joint values, unclamped: a joint past its limit shows
//! where it is.
//!
//! Nothing here moves the arm. The torque can be turned on (the arm holds where it
//! is) or off (limp), and Stop holds and latches; motion waits for the safety layer.
//! Disconnecting leaves the arm as it is: holding if the torque is on. Whether it
//! holds is read from the motors themselves (at connect, after every request, and
//! twice a second), not inferred: an arm a previous session left holding, an arm
//! held by Stop, a motor that reset on a voltage dip all show as they are.
//!
//! The virtual SO-101 runs in wall-clock time: the thread advances it by the time
//! that passed, so it takes the same path a real arm does. It lives in the app's
//! state, not the session, so it is the same arm across reconnects.
//!
//! The joint values are the calibration's (degrees about the middle of each
//! recorded range, as radians), fed to the model unchanged, as LeRobot feeds them
//! to its URDF kinematics. Each joint's sign on a real arm is a bring-up check.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use caliper::hal::{
    calibrate_virtual, check_so101_model, diagnose, diagnose_port, serial_ports, Calibration,
    FeetechBackend, FeetechBus, HwReport, HwSeverity, RobotBackend, ServoReading, So101Calibration,
    VirtualArm, SO101_MOTORS,
};
use caliper::model::Model;
use serde::{Deserialize, Serialize};

use crate::AppState;

/// The port name that stands for the virtual SO-101.
pub(crate) const VIRTUAL: &str = "virtual";

/// Time between reads: 100 Hz, if the bus keeps up.
const PERIOD: Duration = Duration::from_millis(10);
/// Every how many reads a state event goes out (about 33 Hz).
const EMIT_EVERY: u64 = 3;
/// Reads failing in a row before the session gives up: one is a glitch, ten
/// (about 0.1 s) is a motor gone.
const MAX_FAILED_READS: u32 = 10;
/// How often the motors' torque flags are read, besides right after a request.
const TORQUE_EVERY: Duration = Duration::from_millis(500);
/// How long a command waits for the thread; a doctor with motors missing searches
/// every baud rate.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

static NEXT_SESSION_ID: AtomicU64 = AtomicU64::new(1);

// ===== wire types =====

/// One motor's state, for the motors panel.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct MotorDto {
    id: u8,
    name: String,
    /// Raw encoder position, steps.
    position: i64,
    /// Load, in the servo's own units (±1000 is its torque limit).
    load: i64,
    /// Supply voltage, V.
    voltage: f64,
    temperature_c: i64,
    /// The alarms the servo reports: "voltage", "encoder", "overheating", "overload".
    alarms: Vec<&'static str>,
    /// The motor's torque flag, as last read; `None` until it has been read.
    torque_on: Option<bool>,
}

impl From<&ServoReading> for MotorDto {
    fn from(r: &ServoReading) -> Self {
        let a = r.alarms;
        let alarms = [
            (a.voltage(), "voltage"),
            (a.encoder(), "encoder"),
            (a.overheating(), "overheating"),
            (a.overload(), "overload"),
        ]
        .into_iter()
        .filter_map(|(on, name)| on.then_some(name))
        .collect();
        MotorDto {
            id: r.id,
            name: SO101_MOTORS
                .get(usize::from(r.id).wrapping_sub(1))
                .map_or_else(|| format!("id {}", r.id), |n| n.to_string()),
            position: r.position,
            load: r.load,
            voltage: r.voltage_dv as f64 / 10.0,
            temperature_c: r.temperature_c,
            alarms,
            torque_on: None,
        }
    }
}

/// A hardware doctor finding, as the UI shows it.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct HwFindingDto {
    code: String,
    /// "error" | "warn" | "info"
    severity: &'static str,
    motor: Option<String>,
    message: String,
    fix_hint: Option<String>,
}

fn findings_dto(r: HwReport) -> Vec<HwFindingDto> {
    r.findings
        .into_iter()
        .map(|f| HwFindingDto {
            code: f.code,
            severity: match f.severity {
                HwSeverity::Error => "error",
                HwSeverity::Warn => "warn",
                HwSeverity::Info => "info",
            },
            motor: f.motor,
            message: f.message,
            fix_hint: f.fix_hint,
        })
        .collect()
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct HwStateEvent {
    session_id: u64,
    tick: u64,
    t: f64,
    /// Joint values, rad, in the model's order (the SO-101's six).
    q: Vec<f64>,
    qd: Vec<f64>,
    /// Column-major world matrices of the model's frames at `q`, unclamped.
    frames: Vec<[f64; 16]>,
    motors: Vec<MotorDto>,
    /// Some motor's torque is on, as the motors last said: the arm (or part of
    /// it) holds. Stop and an arm left holding by a previous session hold too.
    holding: bool,
    /// Torque on went through and Stop has not latched since: the state in which
    /// motion commands, when there are any, are accepted.
    enabled: bool,
    estopped: bool,
    /// Reads per second achieved over the last second.
    read_hz: f64,
    /// State reads that failed this session, retries and all: how good the link is.
    read_errors: u64,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct HwEndedEvent {
    session_id: u64,
    /// "stopped" | "superseded" | "error: <detail>".
    reason: String,
    /// What the doctor found on the way out of a failed session; empty otherwise.
    findings: Vec<HwFindingDto>,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct HwPortDto {
    /// The path to connect to, or "virtual".
    name: String,
    description: Option<String>,
}

#[derive(Deserialize, Debug)]
#[serde(rename_all = "camelCase")]
pub struct HwConnectReq {
    /// A serial port's path, or "virtual".
    port: String,
    /// The arm's LeRobot calibration file (ignored for the virtual arm).
    calibration: Option<String>,
}

/// A connect's outcome. A refused connect is not an error: it carries what the
/// doctor found, which is the point of trying.
#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct HwConnectDto {
    session_id: Option<u64>,
    error: Option<String>,
    findings: Vec<HwFindingDto>,
}

// ===== the session =====

/// Where state goes: Tauri events in the app, a collector in tests.
pub(crate) trait HwEmitter: Send + 'static {
    fn state(&self, ev: &HwStateEvent);
    fn ended(&self, ev: &HwEndedEvent);
}

struct TauriEmitter(tauri::AppHandle);
impl HwEmitter for TauriEmitter {
    fn state(&self, ev: &HwStateEvent) {
        let _ = tauri::Emitter::emit(&self.0, "hw://state", ev);
    }
    fn ended(&self, ev: &HwEndedEvent) {
        let _ = tauri::Emitter::emit(&self.0, "hw://ended", ev);
    }
}

/// What a command asks of the session thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HwRequest {
    /// Hold where the arm is.
    TorqueOn,
    /// Let go: the arm goes limp.
    TorqueOff,
    /// Hold and latch until cleared.
    Stop,
    ClearStop,
    /// Run the hardware doctor (the torque must be off).
    Doctor,
}

type Reply = Result<Vec<HwFindingDto>, String>;
type Mailbox = mpsc::Sender<(HwRequest, mpsc::Sender<Reply>)>;

pub(crate) struct HwSession {
    pub(crate) id: u64,
    mailbox: Mailbox,
    stop: Arc<AtomicBool>,
    superseded: Arc<AtomicBool>,
    dead: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl HwSession {
    /// Start reading `backend` on its own thread, mirrored onto `model`, which must
    /// be the SO-101's.
    pub(crate) fn start<E: HwEmitter>(
        backend: FeetechBackend,
        model: Arc<Model>,
        emitter: E,
    ) -> Result<Self, String> {
        check_model(&model)?;
        let id = NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed);
        let (mailbox, inbox) = mpsc::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let superseded = Arc::new(AtomicBool::new(false));
        let dead = Arc::new(AtomicBool::new(false));
        let flags = (stop.clone(), superseded.clone(), dead.clone());
        let join = std::thread::Builder::new()
            .name(format!("hw-{id}"))
            .spawn(move || run(backend, model, id, inbox, flags, emitter))
            .map_err(|e| format!("failed to start the hardware thread: {e}"))?;
        Ok(HwSession {
            id,
            mailbox,
            stop,
            superseded,
            dead,
            join: Some(join),
        })
    }

    pub(crate) fn is_alive(&self) -> bool {
        !self.dead.load(Ordering::Relaxed)
    }

    /// A handle for sending requests without holding the session.
    pub(crate) fn requester(&self) -> Requester {
        Requester(self.mailbox.clone())
    }

    /// End the session; the arm is left as it is.
    pub(crate) fn end(mut self, superseded: bool) {
        self.superseded.store(superseded, Ordering::Relaxed);
        self.stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for HwSession {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

/// Sends one request to a session's thread and waits for its answer.
#[derive(Clone)]
pub(crate) struct Requester(Mailbox);

impl Requester {
    pub(crate) fn ask(&self, req: HwRequest) -> Reply {
        let (tx, rx) = mpsc::channel();
        self.0
            .send((req, tx))
            .map_err(|_| "the arm is not connected".to_string())?;
        rx.recv_timeout(REQUEST_TIMEOUT)
            .map_err(|_| "the arm did not answer in time".to_string())?
    }
}

fn check_model(model: &Model) -> Result<(), String> {
    check_so101_model(&model.joint_names).map_err(|e| {
        format!("the loaded robot is not the SO-101 this arm needs ({e}): load the SO-101 first")
    })
}

/// Reads per second over a sliding second.
struct RateMeter(std::collections::VecDeque<Instant>);

impl RateMeter {
    fn tick(&mut self, now: Instant) -> f64 {
        self.0.push_back(now);
        while self
            .0
            .front()
            .is_some_and(|&t| now.duration_since(t) > Duration::from_secs(1))
        {
            self.0.pop_front();
        }
        self.0.len() as f64
    }
}

fn run<E: HwEmitter>(
    mut backend: FeetechBackend,
    model: Arc<Model>,
    session_id: u64,
    inbox: mpsc::Receiver<(HwRequest, mpsc::Sender<Reply>)>,
    (stop, superseded, dead): (Arc<AtomicBool>, Arc<AtomicBool>, Arc<AtomicBool>),
    emitter: E,
) {
    let mut last = Instant::now();
    let mut rate = RateMeter(Default::default());
    let mut reads = 0u64;
    let mut failed = 0u32;
    let mut read_errors = 0u64;
    let mut torque: Vec<Option<bool>> = vec![None; 6];
    read_torque(&mut backend, &mut torque);
    let mut torque_due = Instant::now() + TORQUE_EVERY;
    let reason = loop {
        if stop.load(Ordering::Relaxed) {
            break if superseded.load(Ordering::Relaxed) {
                "superseded".to_string()
            } else {
                "stopped".to_string()
            };
        }
        let started = Instant::now();
        while let Ok((req, reply)) = inbox.try_recv() {
            let holding = torque.iter().any(|t| *t != Some(false));
            let _ = reply.send(serve(&mut backend, req, holding));
            torque_due = started; // what the request did, read back now
        }
        if started >= torque_due {
            read_torque(&mut backend, &mut torque);
            torque_due = started + TORQUE_EVERY;
        }
        // the virtual arm: as much of its time as of ours
        let now = Instant::now();
        if !backend.real_time() {
            let dt = now.duration_since(last).as_secs_f64().min(0.1);
            if let Err(e) = backend.step(dt) {
                break format!("error: {e}");
            }
        }
        last = now;
        match backend.read_state() {
            Ok(st) => {
                failed = 0;
                let hz = rate.tick(Instant::now());
                if reads.is_multiple_of(EMIT_EVERY) {
                    emitter.state(&HwStateEvent {
                        session_id,
                        tick: st.tick,
                        t: st.t,
                        frames: crate::frames_at(&model, &st.q),
                        qd: st.qd.unwrap_or_else(|| vec![0.0; st.q.len()]),
                        q: st.q,
                        motors: backend
                            .readings()
                            .iter()
                            .zip(&torque)
                            .map(|(r, &t)| MotorDto {
                                torque_on: t,
                                ..MotorDto::from(r)
                            })
                            .collect(),
                        holding: torque.contains(&Some(true)),
                        enabled: backend.is_enabled(),
                        estopped: backend.is_estopped(),
                        read_hz: hz,
                        read_errors,
                    });
                }
                reads += 1;
            }
            Err(e) => {
                failed += 1;
                read_errors += 1;
                if failed >= MAX_FAILED_READS {
                    break format!("error: {e}");
                }
            }
        }
        std::thread::sleep(PERIOD.saturating_sub(started.elapsed()));
    };
    // a session that failed says why, as the doctor sees it
    let findings = if reason.starts_with("error") {
        doctor(&mut backend)
    } else {
        Vec::new()
    };
    dead.store(true, Ordering::Relaxed);
    emitter.ended(&HwEndedEvent {
        session_id,
        reason,
        findings,
    });
}

/// Read the motors' torque flags. A failed read keeps the last answer: the state
/// read that follows says what is wrong.
fn read_torque(b: &mut FeetechBackend, torque: &mut Vec<Option<bool>>) {
    if let Ok(t) = b.read_torque() {
        *torque = t.into_iter().map(Some).collect();
    }
}

/// Serve one request. `holding`: some motor's torque may be on (on, or not yet
/// read), which the doctor refuses.
fn serve(b: &mut FeetechBackend, req: HwRequest, holding: bool) -> Reply {
    let done =
        |r: Result<(), caliper::hal::Error>| r.map(|()| Vec::new()).map_err(|e| e.to_string());
    match req {
        HwRequest::TorqueOn => done(b.enable()),
        HwRequest::TorqueOff => done(b.release_torque()),
        HwRequest::Stop => done(b.estop()),
        HwRequest::ClearStop => done(b.clear_estop()),
        HwRequest::Doctor if holding => {
            Err("turn the torque off first: the doctor checks a limp arm".to_string())
        }
        HwRequest::Doctor => Ok(doctor(b)),
    }
}

/// The hardware doctor on the session's own bus, against its calibration.
fn doctor(b: &mut FeetechBackend) -> Vec<HwFindingDto> {
    let cal = *b.calibration();
    match diagnose(b.bus_mut(), Some(&cal)) {
        Ok(r) => findings_dto(r),
        Err(e) => vec![HwFindingDto {
            code: "H001".into(),
            severity: "error",
            motor: None,
            message: e.to_string(),
            fix_hint: None,
        }],
    }
}

// ===== connecting =====

/// The virtual SO-101 and its calibration, made on first use and kept.
fn virtual_arm(state: &AppState) -> Result<(VirtualArm, So101Calibration), String> {
    let mut slot = state.hw_virtual.lock().map_err(|_| "state lock poisoned")?;
    if let Some(v) = slot.as_ref() {
        return Ok(v.clone());
    }
    let arm = VirtualArm::so101();
    let cal = calibrate_virtual(&arm).map_err(|e| format!("calibrating the virtual arm: {e}"))?;
    *slot = Some((arm.clone(), cal));
    Ok((arm, cal))
}

/// Open the backend `req` names, or say why not with the doctor's findings.
fn open(
    req: &HwConnectReq,
    state: &AppState,
) -> Result<Result<FeetechBackend, HwConnectDto>, String> {
    let refused = |error: String, findings: Vec<HwFindingDto>| {
        Ok(Err(HwConnectDto {
            session_id: None,
            error: Some(error),
            findings,
        }))
    };
    if req.port == VIRTUAL {
        let (arm, cal) = virtual_arm(state)?;
        return match FeetechBackend::virtual_so101(&arm, cal) {
            Ok(b) => Ok(Ok(b)),
            Err(e) => {
                let mut bus = FeetechBus::virtual_so101(&arm);
                let findings = diagnose(&mut bus, Some(&cal))
                    .map(findings_dto)
                    .unwrap_or_default();
                refused(e.to_string(), findings)
            }
        };
    }
    let Some(path) = req.calibration.as_deref() else {
        return refused(
            "no calibration given: load the arm's LeRobot calibration file to connect; \
             the doctor ran without it"
                .into(),
            findings_dto(diagnose_port(&req.port, None)),
        );
    };
    let cal = Calibration::load(std::path::Path::new(path))
        .and_then(|c| So101Calibration::new(&c))
        .map_err(|e| format!("the calibration file {path}: {e}"))?;
    match FeetechBackend::open(&req.port, cal) {
        Ok(b) => Ok(Ok(b)),
        Err(e) => refused(
            e.to_string(),
            findings_dto(diagnose_port(&req.port, Some(&cal))),
        ),
    }
}

/// Connect to the arm `req` names, ending any session before it. Refused while the
/// live simulation runs: both would drive the arm on screen.
pub(crate) fn connect_on<E: HwEmitter>(
    state: &AppState,
    req: HwConnectReq,
    emitter: E,
) -> Result<HwConnectDto, String> {
    if crate::live::is_running(state) {
        return Err("stop the live simulation first: it drives the same arm on screen".into());
    }
    let model = {
        let guard = state.model.lock().map_err(|_| "state lock poisoned")?;
        Arc::new(guard.as_ref().ok_or("no robot loaded")?.clone())
    };
    check_model(&model)?;
    // held to the end, so connects come one at a time
    let mut slot = state.hw.lock().map_err(|_| "state lock poisoned")?;
    // the port is free before the next one opens
    if let Some(old) = slot.take() {
        old.end(true);
    }
    let backend = match open(&req, state)? {
        Ok(b) => b,
        Err(refused) => return Ok(refused),
    };
    let session = HwSession::start(backend, model, emitter)?;
    let id = session.id;
    *slot = Some(session);
    Ok(HwConnectDto {
        session_id: Some(id),
        error: None,
        findings: Vec::new(),
    })
}

/// Whether an arm is connected (a session that failed is not).
pub(crate) fn is_connected(state: &AppState) -> bool {
    state
        .hw
        .lock()
        .map(|s| s.as_ref().is_some_and(HwSession::is_alive))
        .unwrap_or(false)
}

fn ask(state: &AppState, req: HwRequest) -> Reply {
    // the request is sent with no lock held: the thread may take a while
    let requester = {
        let slot = state.hw.lock().map_err(|_| "state lock poisoned")?;
        match slot.as_ref() {
            Some(s) if s.is_alive() => s.requester(),
            _ => return Err("the arm is not connected".into()),
        }
    };
    requester.ask(req)
}

// ===== commands =====

/// The serial ports present, after the virtual SO-101.
#[tauri::command(async)]
pub fn hw_ports() -> Result<Vec<HwPortDto>, String> {
    let mut ports = vec![HwPortDto {
        name: VIRTUAL.into(),
        description: Some("Virtual SO-101".into()),
    }];
    let real = serial_ports().map_err(|e| format!("the serial ports could not be listed: {e}"))?;
    ports.extend(real.into_iter().map(|p| HwPortDto {
        name: p.name,
        description: p.description,
    }));
    Ok(ports)
}

#[tauri::command(async)]
pub fn hw_connect(
    req: HwConnectReq,
    state: tauri::State<'_, AppState>,
    app: tauri::AppHandle,
) -> Result<HwConnectDto, String> {
    crate::logged("hw_connect", connect_on(&state, req, TauriEmitter(app)))
}

/// End the session. The arm is left as it is: holding if the torque is on.
#[tauri::command(async)]
pub fn hw_disconnect(state: tauri::State<'_, AppState>) -> Result<(), String> {
    let old = state.hw.lock().map_err(|_| "state lock poisoned")?.take();
    if let Some(s) = old {
        s.end(false);
    }
    Ok(())
}

/// Torque on: the arm holds where it is. Off: it goes limp.
#[tauri::command(async)]
pub fn hw_torque(on: bool, state: tauri::State<'_, AppState>) -> Result<(), String> {
    let req = if on {
        HwRequest::TorqueOn
    } else {
        HwRequest::TorqueOff
    };
    crate::logged("hw_torque", ask(&state, req).map(drop))
}

/// Stop: hold and latch until cleared.
#[tauri::command(async)]
pub fn hw_stop(state: tauri::State<'_, AppState>) -> Result<(), String> {
    crate::logged("hw_stop", ask(&state, HwRequest::Stop).map(drop))
}

#[tauri::command(async)]
pub fn hw_clear_stop(state: tauri::State<'_, AppState>) -> Result<(), String> {
    crate::logged("hw_clear_stop", ask(&state, HwRequest::ClearStop).map(drop))
}

/// Run the hardware doctor on the connected arm (the torque must be off).
#[tauri::command(async)]
pub fn hw_doctor(state: tauri::State<'_, AppState>) -> Result<Vec<HwFindingDto>, String> {
    crate::logged("hw_doctor", ask(&state, HwRequest::Doctor))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Mutex;

    use super::*;

    #[derive(Clone, Default)]
    struct Collect {
        states: Arc<Mutex<Vec<HwStateEvent>>>,
        ended: Arc<Mutex<Vec<HwEndedEvent>>>,
    }
    impl HwEmitter for Collect {
        fn state(&self, ev: &HwStateEvent) {
            self.states.lock().unwrap().push(ev.clone());
        }
        fn ended(&self, ev: &HwEndedEvent) {
            self.ended.lock().unwrap().push(ev.clone());
        }
    }
    impl Collect {
        fn last(&self) -> HwStateEvent {
            self.states
                .lock()
                .unwrap()
                .last()
                .cloned()
                .expect("a state")
        }
        /// Wait (up to 5 s) until `f` holds for the latest state.
        fn until(&self, what: &str, f: impl Fn(&HwStateEvent) -> bool) -> HwStateEvent {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Some(s) = self.states.lock().unwrap().last().filter(|s| f(s)) {
                    return s.clone();
                }
                if Instant::now() > deadline {
                    let last = self.states.lock().unwrap().last().cloned();
                    let ended = self.ended.lock().unwrap().clone();
                    panic!("timed out waiting for {what}; last state {last:?}; ended {ended:?}");
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }
        fn ended_with(&self) -> HwEndedEvent {
            let deadline = Instant::now() + Duration::from_secs(5);
            loop {
                if let Some(e) = self.ended.lock().unwrap().last() {
                    return e.clone();
                }
                assert!(Instant::now() < deadline, "the session did not end");
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }

    /// The SO-101, loaded once: its 34 meshes cost seconds of CPU, which the
    /// timing-sensitive live tests running alongside would feel.
    fn so101() -> Arc<Model> {
        static MODEL: std::sync::OnceLock<Arc<Model>> = std::sync::OnceLock::new();
        MODEL
            .get_or_init(|| {
                let p = PathBuf::from(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../../oracle/fixtures/robots/so101.urdf"
                ));
                Arc::new(Model::from_urdf(&p).expect("the SO-101 loads"))
            })
            .clone()
    }

    /// A session reading `arm`, once it has said something.
    fn session_on(arm: &VirtualArm, cal: So101Calibration) -> (HwSession, Collect) {
        let backend = FeetechBackend::virtual_so101(arm, cal).unwrap();
        let out = Collect::default();
        let s = HwSession::start(backend, so101(), out.clone()).unwrap();
        out.until("a first state", |_| true);
        (s, out)
    }

    /// A calibrated virtual arm and a session reading it.
    fn session() -> (VirtualArm, HwSession, Collect) {
        let arm = VirtualArm::so101();
        let cal = calibrate_virtual(&arm).unwrap();
        let (s, out) = session_on(&arm, cal);
        (arm, s, out)
    }

    // The mirror follows the arm: a joint moved by hand shows on screen, frames
    // included, at a read rate near 100 Hz.
    #[test]
    fn the_mirror_follows_a_joint_moved_by_hand() {
        let (arm, s, out) = session();
        arm.hand_to(0, 30.0, 120.0);
        let st = out.until("shoulder_pan at 30°", |s| {
            (s.q[0].to_degrees() - 30.0).abs() < 1.0
        });
        assert_eq!(st.frames.len(), so101().frames.len());
        assert_eq!(st.motors.len(), 6);
        assert_eq!(st.motors[5].name, "gripper");
        assert!(!st.enabled && !st.estopped);
        let st = out.until("a second of reads", |s| s.read_hz > 50.0);
        assert!(st.read_hz <= 110.0, "{}", st.read_hz);
        s.end(false);
        assert_eq!(out.ended_with().reason, "stopped");
    }

    // A joint pushed past its limit is mirrored where it is, not clamped.
    #[test]
    fn the_mirror_is_not_clamped() {
        let (arm, s, out) = session();
        let st = out.last();
        let model = so101();
        arm.set_stops(2, -150.0, 150.0);
        arm.hand_to(2, 120.0, 300.0);
        let upper = model.limits[2].expect("elbow_flex has limits").1;
        let st2 = out.until("elbow_flex past its limit", |s| s.q[2] > upper + 0.1);
        assert!(st2.q[2] > st.q[2]);
        assert_eq!(st2.frames, crate::frames_at(&model, &st2.q));
        s.end(false);
    }

    fn holds(s: &HwStateEvent) -> bool {
        s.holding && s.motors.iter().all(|m| m.torque_on == Some(true))
    }

    // What the screen says is what the motors do: Stop holds (though commands are
    // refused), clearing it leaves the arm holding, torque off lets it go.
    #[test]
    fn torque_on_holds_and_stop_latches() {
        let (arm, s, out) = session();
        let ask = s.requester();
        assert!(!out.last().holding);
        ask.ask(HwRequest::TorqueOn).unwrap();
        out.until("holding", |s| s.enabled && holds(s));
        assert!(arm.snapshot(0).torque_on);
        ask.ask(HwRequest::Stop).unwrap();
        out.until("stopped, holding", |s| s.estopped && !s.enabled && holds(s));
        let e = ask.ask(HwRequest::TorqueOn).unwrap_err();
        assert!(e.to_lowercase().contains("stop"), "{e}");
        ask.ask(HwRequest::ClearStop).unwrap();
        out.until("cleared, still holding", |s| !s.estopped && holds(s));
        ask.ask(HwRequest::TorqueOff).unwrap();
        out.until("limp", |s| !s.holding && !s.enabled);
        assert!(!arm.snapshot(0).torque_on);
        s.end(false);
    }

    // A motor that loses its torque on its own (a reset on a voltage dip) shows it.
    #[test]
    fn a_motor_that_lets_go_on_its_own_shows_it() {
        let (arm, s, out) = session();
        s.requester().ask(HwRequest::TorqueOn).unwrap();
        out.until("holding", holds);
        arm.power_cycle();
        out.until("limp after the reset", |s| !s.holding);
        s.end(false);
    }

    // Disconnecting leaves a holding arm holding, and the next session says so.
    #[test]
    fn disconnecting_leaves_the_arm_holding() {
        let arm = VirtualArm::so101();
        let cal = calibrate_virtual(&arm).unwrap();
        let (s, _out) = session_on(&arm, cal);
        s.requester().ask(HwRequest::TorqueOn).unwrap();
        s.end(false);
        assert!((0..6).all(|i| arm.snapshot(i).torque_on));
        let (s, out) = session_on(&arm, cal);
        let first = out.states.lock().unwrap()[0].clone();
        assert!(holds(&first) && !first.enabled, "{first:?}");
        // and the doctor will not run on it
        let e = s.requester().ask(HwRequest::Doctor).unwrap_err();
        assert!(e.contains("torque off"), "{e}");
        s.end(false);
    }

    #[test]
    fn the_doctor_runs_on_a_limp_arm_only() {
        let (_arm, s, _out) = session();
        let ask = s.requester();
        assert_eq!(ask.ask(HwRequest::Doctor).unwrap(), Vec::new());
        ask.ask(HwRequest::TorqueOn).unwrap();
        let e = ask.ask(HwRequest::Doctor).unwrap_err();
        assert!(e.contains("torque off"), "{e}");
        // Stop: commands refused, the arm still holds
        ask.ask(HwRequest::Stop).unwrap();
        let e = ask.ask(HwRequest::Doctor).unwrap_err();
        assert!(e.contains("torque off"), "{e}");
        ask.ask(HwRequest::TorqueOff).unwrap();
        assert_eq!(ask.ask(HwRequest::Doctor).unwrap(), Vec::new());
        s.end(false);
    }

    // A motor unplugged mid-session ends it, and the doctor says which.
    #[test]
    fn a_motor_lost_mid_session_ends_it_with_the_doctors_word() {
        let (arm, s, out) = session();
        arm.set_plugged(2, false);
        let ended = out.ended_with();
        assert!(ended.reason.starts_with("error"), "{}", ended.reason);
        assert!(
            ended
                .findings
                .iter()
                .any(|f| f.code == "H003" && f.motor.as_deref() == Some("elbow_flex (id 3)")),
            "{:?}",
            ended.findings
        );
        assert!(!s.is_alive());
        assert!(s.requester().ask(HwRequest::TorqueOn).is_err());
    }

    // A few failed reads are a glitch, not the end; the state counts them.
    #[test]
    fn a_few_failed_reads_do_not_end_the_session() {
        let (arm, s, out) = session();
        // a read is 3 tries of 6 answers: 54 bad answers fail 2 or 3 reads in a
        // row (a torque read may take some), well short of the 10 that end it
        arm.corrupt_next(54);
        let st = out.until("failed reads, then reads again", |s| s.read_errors >= 2);
        out.until("reads going on", |s| s.tick > st.tick + 15);
        assert!(out.last().read_errors <= 3, "{}", out.last().read_errors);
        assert!(s.is_alive());
        assert!(out.ended.lock().unwrap().is_empty());
        s.end(false);
    }

    #[test]
    fn a_robot_other_than_the_so101_is_refused() {
        let arm = VirtualArm::so101();
        let cal = calibrate_virtual(&arm).unwrap();
        let backend = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        let p = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../oracle/fixtures/robots/dyn_pendulum2.urdf"
        ));
        let other = Arc::new(Model::from_urdf(&p).unwrap());
        let e = HwSession::start(backend, other, Collect::default())
            .err()
            .unwrap();
        assert!(e.contains("not the SO-101"), "{e}");
    }

    // A port that will not open: refused, with what the doctor found.
    #[test]
    fn a_refused_connect_carries_the_doctors_findings() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let req = HwConnectReq {
            port: "/dev/caliper-no-such-port".into(),
            calibration: None,
        };
        let r = connect_on(&state, req, Collect::default()).unwrap();
        assert_eq!(r.session_id, None);
        assert!(r.error.unwrap().contains("no calibration"));
        assert_eq!(r.findings[0].code, "H001");
        assert!(!is_connected(&state));
    }

    struct NoLive;
    impl crate::live::LiveEmitter for NoLive {
        fn state(&self, _: &crate::live::LiveStateEvent) {}
        fn ended(&self, _: &crate::live::LiveEndedEvent) {}
    }

    // The live simulation and the arm both drive the arm on screen: one at a time.
    #[test]
    fn the_live_simulation_and_the_arm_exclude_each_other() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let virt = || HwConnectReq {
            port: VIRTUAL.into(),
            calibration: None,
        };
        crate::live::test_start_builtin(&state, vec![0.0; 6], 20.0, 2.0, NoLive).unwrap();
        let e = connect_on(&state, virt(), Collect::default()).unwrap_err();
        assert!(e.contains("live simulation"), "{e}");
        assert!(!is_connected(&state));

        crate::live::live_stop_impl(&state).unwrap();
        connect_on(&state, virt(), Collect::default()).unwrap();
        let Err(e) = crate::live::test_start_builtin(&state, vec![0.0; 6], 20.0, 2.0, NoLive)
        else {
            panic!("the live simulation started with the arm connected");
        };
        assert!(e.contains("disconnect the arm"), "{e}");
        let s = state.hw.lock().unwrap().take().unwrap();
        s.end(false);
    }

    #[test]
    fn the_virtual_arm_connects_and_is_kept_across_reconnects() {
        let state = AppState::default();
        *state.model.lock().unwrap() = Some((*so101()).clone());
        let virt = || HwConnectReq {
            port: VIRTUAL.into(),
            calibration: None,
        };
        let out = Collect::default();
        let r = connect_on(&state, virt(), out.clone()).unwrap();
        assert!(r.session_id.is_some(), "{r:?}");
        assert!(is_connected(&state));
        let (arm, _) = virtual_arm(&state).unwrap();
        arm.hand_to(4, -40.0, 200.0);
        out.until("wrist_roll at -40°", |s| {
            (s.q[4].to_degrees() + 40.0).abs() < 1.0
        });

        // connecting again ends the first session and finds the arm where it was
        let out2 = Collect::default();
        connect_on(&state, virt(), out2.clone()).unwrap();
        assert_eq!(out.ended_with().reason, "superseded");
        out2.until("wrist_roll still at -40°", |s| {
            (s.q[4].to_degrees() + 40.0).abs() < 1.0
        });
        let s = state.hw.lock().unwrap().take().unwrap();
        s.end(false);
    }
}
