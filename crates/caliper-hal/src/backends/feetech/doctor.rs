//! Hardware doctor for an SO-101 on a Feetech bus: what is wrong, on which motor,
//! and what to do about it, in one pass.
//!
//! It only reads: no register, torque or lock is ever written, and the bus's
//! retries and baud rate are put back on every path. A motor that does not answer
//! does not stop the others from being checked. A healthy, calibrated arm set up
//! as LeRobot leaves it gives no findings.
//!
//! Every refusal of [`FeetechBackend`](super::FeetechBackend) that the motors cause
//! has a code here, so the doctor explains why the arm will not connect or enable (an
//! emergency stop is the backend's own latch, not the motors').
//!
//! What it cannot see: two motors sharing an id whose answers do not overlap. A new
//! motor, still id 1, answers 0.5 ms after a set-up shoulder_pan, and the late answer
//! is dropped before the next request, so a clean answer does not rule out a second
//! motor behind it. A motor missing from the chain gets a hint saying so.
//!
//! | code | severity | finding |
//! |---|---|---|
//! | H001 | Error | the serial port cannot be opened |
//! | H002 | Error | no motor answers at 1 Mbaud (with what answers at other rates) |
//! | H003 | Error/Warn | a motor does not answer (Error), or an id the SO-101 does not use answers (Warn) |
//! | H004 | Error | several motors answer as one id (a fresh kit leaves them all id 1) |
//! | H005 | Error | a motor is not an STS3215 |
//! | H006 | Error/Warn | supply voltage outside the servo's own limits (Error), or motors on one supply reading more than 1 V apart (Warn) |
//! | H007 | Error/Warn | temperature at the servo's own limit (Error) or within 10 °C of it (Warn) |
//! | H008 | Error | the servo reports an alarm (voltage, encoder, overheating, overload) |
//! | H009 | Error/Info | the motors hold another calibration than the one given (Error), or none was given (Info) |
//! | H010 | Error | a joint rests well outside its calibrated range (enabling refuses) |
//! | H011 | Error | a motor is not in position mode, or reports multi-turn positions |
//! | H012 | Error/Warn | reads fail: an unreliable link |
//! | H013 | Info | settings differ from those LeRobot writes (P, I, D, return delay) |
//! | H014 | Warn | the gripper's force caps are not LeRobot's (torque limit, protection current, overload torque) |

use serde::Serialize;

use super::setup::GRIPPER_SETTINGS;
use super::{Alarms, FeetechBus, Probe, SO101_IDS, SO101_MOTORS, STS3215_MODEL, So101Calibration};
use crate::Error;

/// Stable finding codes.
pub mod hw_codes {
    pub const PORT: &str = "H001";
    pub const NO_ANSWER: &str = "H002";
    pub const MOTOR_MISSING: &str = "H003";
    pub const SHARED_ID: &str = "H004";
    pub const WRONG_MODEL: &str = "H005";
    pub const VOLTAGE: &str = "H006";
    pub const TEMPERATURE: &str = "H007";
    pub const ALARM: &str = "H008";
    pub const CALIBRATION: &str = "H009";
    pub const OUT_OF_RANGE: &str = "H010";
    pub const NOT_POSITION_MODE: &str = "H011";
    pub const UNRELIABLE_LINK: &str = "H012";
    pub const SETTINGS: &str = "H013";
    pub const GRIPPER_CAPS: &str = "H014";
}
use hw_codes as code;

/// How bad a finding is, as the asset doctor grades them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub enum HwSeverity {
    /// The arm will not connect or enable, or will not run reliably.
    Error,
    /// It works, but something is off and may get worse.
    Warn,
    /// Worth knowing; nothing is wrong.
    Info,
}

/// One finding: `message` says what is wrong and where, `fix_hint` what to do.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct HwFinding {
    pub code: String,
    pub severity: HwSeverity,
    /// The motor, as "elbow_flex (id 3)", when the finding is about one.
    pub motor: Option<String>,
    pub message: String,
    pub fix_hint: Option<String>,
}

/// Every finding of one pass, errors first.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct HwReport {
    pub findings: Vec<HwFinding>,
}

impl HwReport {
    fn new(mut findings: Vec<HwFinding>) -> Self {
        findings.sort_by_key(|f| f.severity);
        HwReport { findings }
    }

    pub fn is_clean(&self) -> bool {
        self.findings.is_empty()
    }

    pub fn has_errors(&self) -> bool {
        self.findings
            .iter()
            .any(|f| f.severity == HwSeverity::Error)
    }

    /// The findings with `code`.
    pub fn with_code(&self, code: &str) -> Vec<&HwFinding> {
        self.findings.iter().filter(|f| f.code == code).collect()
    }
}

fn finding(
    code: &str,
    severity: HwSeverity,
    motor: Option<usize>,
    message: String,
    fix: &str,
) -> HwFinding {
    HwFinding {
        code: code.to_string(),
        severity,
        motor: motor.map(motor_name),
        message,
        fix_hint: (!fix.is_empty()).then(|| fix.to_string()),
    }
}

fn motor_name(slot: usize) -> String {
    format!("{} (id {})", SO101_MOTORS[slot], SO101_IDS[slot])
}

/// Settings LeRobot writes at every connect (`configure_motors` and the SO-101
/// follower's `configure`): P, I, D coefficients and the return delay.
const LEROBOT_SETTINGS: [(&str, i64); 4] = [
    ("p_coefficient", 16),
    ("i_coefficient", 0),
    ("d_coefficient", 32),
    ("return_delay_time", 0),
];

/// State reads made to measure the link.
const LINK_READS: usize = 20;

/// Steps a joint may rest outside its calibrated range before enabling refuses
/// (the backend's own slack).
const RANGE_SLACK: i64 = 45;

/// Open the SO-101's serial port at 1 Mbaud and diagnose it; a port that will not
/// open is itself a finding.
pub fn diagnose_port(path: &str, cal: Option<&So101Calibration>) -> HwReport {
    match FeetechBus::open(path, super::SO101_BAUD, &SO101_IDS) {
        Ok(mut bus) => diagnose(&mut bus, cal).unwrap_or_else(|e| {
            HwReport::new(vec![finding(
                code::PORT,
                HwSeverity::Error,
                None,
                format!("{path}: {e}"),
                "",
            )])
        }),
        Err(e) => HwReport::new(vec![port_finding(path, &e)]),
    }
}

fn port_finding(path: &str, e: &Error) -> HwFinding {
    let text = e.to_string();
    let lower = text.to_lowercase();
    let listed = serialport::available_ports()
        .map(|ps| ps.into_iter().map(|p| p.port_name).collect::<Vec<String>>());
    let fix = if lower.contains("permission") {
        "Your user may not open serial ports: on Linux, add it to the `dialout` group \
         (then log out and in)."
            .to_string()
    } else if lower.contains("busy") || lower.contains("resource") {
        "Another program has the port open (LeRobot, a terminal, another Studio): close it."
            .to_string()
    } else {
        match listed {
            Ok(ports) if ports.is_empty() => "No serial port is present: plug the arm's \
                 controller board in (USB), and check its cable carries data."
                .to_string(),
            Ok(ports) => format!("Ports present: {}. Pick the arm's.", ports.join(", ")),
            Err(e) => format!(
                "The serial ports could not be listed ({e}): check the path, and that the \
                 arm's controller board is plugged in."
            ),
        }
    };
    HwFinding {
        code: code::PORT.to_string(),
        severity: HwSeverity::Error,
        motor: None,
        message: format!("the port {path} cannot be opened: {text}"),
        fix_hint: Some(fix),
    }
}

/// Diagnose the SO-101 on `bus` (ids 1–6), against `cal` if given. Only reads; the
/// bus's retries and baud rate are as they were afterwards. Fails on a bus that does
/// not hold the SO-101's ids, and when the port cannot be put back at its baud rate
/// after looking for motors at the others.
pub fn diagnose(bus: &mut FeetechBus, cal: Option<&So101Calibration>) -> Result<HwReport, Error> {
    if bus.ids() != SO101_IDS {
        return Err(Error::Backend(format!(
            "the bus holds motors {:?}, not the SO-101's 1-6",
            bus.ids()
        )));
    }
    let (retries, baud) = (bus.retries(), bus.baud());
    let findings = run(bus, cal);
    bus.set_retries(retries);
    if bus.baud() != baud {
        bus.set_baud(baud).map_err(|e| back_home(baud, e))?;
    }
    findings.map(HwReport::new)
}

fn back_home(baud: u32, e: Error) -> Error {
    Error::Backend(format!("could not put the port back at {baud} baud: {e}"))
}

/// What a motor answered to three probes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Seen {
    Model(u16),
    Garbled,
    Silent,
}

fn run(bus: &mut FeetechBus, cal: Option<&So101Calibration>) -> Result<Vec<HwFinding>, Error> {
    let mut out = Vec::new();
    bus.set_retries(0);
    let seen: Vec<Seen> = SO101_IDS
        .into_iter()
        .map(|id| {
            // up to three tries: a clean answer settles it
            let mut garbled = false;
            for _ in 0..3 {
                match bus.probe(id) {
                    Probe::Answers(m) => return Seen::Model(m),
                    Probe::Garbled => garbled = true,
                    Probe::Silent => {}
                }
            }
            if garbled { Seen::Garbled } else { Seen::Silent }
        })
        .collect();
    let answering: Vec<usize> = (0..6)
        .filter(|&i| matches!(seen[i], Seen::Model(_)))
        .collect();

    for i in (0..6).filter(|&i| seen[i] == Seen::Garbled) {
        out.push(finding(
            code::SHARED_ID,
            HwSeverity::Error,
            Some(i),
            format!(
                "answers to id {} come back garbled: likely several motors share id {}",
                SO101_IDS[i], SO101_IDS[i]
            ),
            "Motors leave the factory all as id 1: set them up one at a time (motor setup), \
             each alone on the bus.",
        ));
    }

    let silent: Vec<usize> = (0..6).filter(|&i| seen[i] == Seen::Silent).collect();
    if answering.is_empty() && seen.contains(&Seen::Garbled) {
        // a fresh kit plugged in whole: the shared id says it all
        return Ok(out);
    }
    if answering.is_empty() {
        let Elsewhere {
            found: elsewhere,
            unsearched,
        } = search_other_bauds(bus)?;
        let message = if elsewhere.is_empty() && unsearched.is_empty() {
            format!(
                "no motor answers at {} baud, nor at any other rate",
                bus.baud()
            )
        } else if elsewhere.is_empty() {
            let rates: Vec<String> = unsearched.iter().map(u32::to_string).collect();
            format!(
                "no motor answers at {} baud, nor at the other rates searched (not \
                 searched: {} baud)",
                bus.baud(),
                rates.join(", ")
            )
        } else {
            format!(
                "none of the SO-101's motors (ids 1-6) answers at {} baud; found: {}",
                bus.baud(),
                describe_found(&elsewhere)
            )
        };
        let fix = if elsewhere.is_empty() {
            "Check the motors' power supply (plugged in, switched on) and the cable from the \
             controller board to the first motor."
        } else {
            "The motors are not set up for the SO-101 (id 1-6 at 1 Mbaud): run motor setup."
        };
        out.push(finding(
            code::NO_ANSWER,
            HwSeverity::Error,
            None,
            message,
            fix,
        ));
        return Ok(out);
    }
    if !silent.is_empty() {
        let elsewhere = search_other_bauds(bus)?.found;
        let mut explained = Vec::new();
        for &i in &silent {
            let id = SO101_IDS[i];
            let other = elsewhere.iter().find(|&&(_, fid, _)| fid == id);
            explained.extend(other.copied());
            let (message, fix) = match other {
                Some(&(b, _, _)) => (
                    format!("does not answer at {} baud: it answers at {b}", bus.baud()),
                    "Set this motor up again (motor setup), alone on the bus.".to_string(),
                ),
                None => (
                    "does not answer".to_string(),
                    missing_hint(i, matches!(seen[0], Seen::Model(_))),
                ),
            };
            out.push(finding(
                code::MOTOR_MISSING,
                HwSeverity::Error,
                Some(i),
                message,
                &fix,
            ));
        }
        // every other motor found: an id the SO-101 does not use, or a motor at
        // another rate whose id another motor already answers as
        let extra: Vec<(u32, u8, u16)> = elsewhere
            .into_iter()
            .filter(|f| !explained.contains(f))
            .collect();
        if !extra.is_empty() {
            out.push(finding(
                code::MOTOR_MISSING,
                HwSeverity::Warn,
                None,
                format!(
                    "motors the SO-101 does not expect answer: {}",
                    describe_found(&extra)
                ),
                "A motor with a wrong id or baud rate: set it up again (motor setup), alone \
                 on the bus.",
            ));
        }
    }

    bus.set_retries(1);
    let mut volts: Vec<(usize, i64)> = Vec::new();
    let mut unlike_lerobot: Vec<String> = Vec::new();
    let mut partial: Vec<usize> = Vec::new();
    let mut checked = 0;
    for &i in &answering {
        let Seen::Model(m) = seen[i] else { continue };
        if m != STS3215_MODEL {
            // another kind of servo lays its registers out otherwise: nothing more to read
            out.push(finding(
                code::WRONG_MODEL,
                HwSeverity::Error,
                Some(i),
                format!("is model {m}, not an STS3215 ({STS3215_MODEL})"),
                "The SO-101 is built from STS3215 servos: replace this one, or check that \
                 this is the arm you meant.",
            ));
            continue;
        }
        checked += 1;
        let facts = check_motor(bus, i, cal, &mut out);
        if let Some(v) = facts.voltage_dv {
            volts.push((i, v));
        }
        unlike_lerobot.extend(facts.unlike_lerobot);
        if facts.failed {
            partial.push(i);
        }
    }
    if let (Some(lo), Some(hi)) = (
        volts.iter().min_by_key(|v| v.1),
        volts.iter().max_by_key(|v| v.1),
    ) && hi.1 - lo.1 > 10
    {
        out.push(finding(
            code::VOLTAGE,
            HwSeverity::Warn,
            None,
            format!(
                "motors on one supply read different voltages: {} {:.1} V, {} {:.1} V",
                SO101_MOTORS[lo.0],
                lo.1 as f64 / 10.0,
                SO101_MOTORS[hi.0],
                hi.1 as f64 / 10.0
            ),
            "A loose or thin power connection along the chain: reseat the plugs before the \
             lower-reading motor.",
        ));
    }
    if !unlike_lerobot.is_empty() {
        out.push(finding(
            code::SETTINGS,
            HwSeverity::Info,
            None,
            format!(
                "settings differ from those LeRobot writes: {}",
                unlike_lerobot.join("; ")
            ),
            "Run configure (motor setup) to write LeRobot's settings.",
        ));
    }
    if cal.is_none() {
        out.push(finding(
            code::CALIBRATION,
            HwSeverity::Info,
            None,
            "no calibration given: the arm cannot be driven without one".to_string(),
            "Calibrate the arm, or load the calibration file made for it.",
        ));
    }

    // the link: repeated state reads of every motor, not retried
    bus.set_retries(0);
    if checked == 6 && partial.is_empty() {
        let failed = (0..LINK_READS).filter(|_| bus.read().is_err()).count();
        if failed > 0 {
            out.push(finding(
                code::UNRELIABLE_LINK,
                if failed * 10 >= LINK_READS {
                    HwSeverity::Error
                } else {
                    HwSeverity::Warn
                },
                None,
                format!("{failed} of {LINK_READS} reads of the arm failed"),
                "Check the data cable and plugs along the chain, and that the supply holds \
                 under load; a USB hub can also drop bytes.",
            ));
        }
    }
    for i in partial {
        out.push(finding(
            code::UNRELIABLE_LINK,
            HwSeverity::Error,
            Some(i),
            "answers, but some of its registers could not be read: the checks that \
             needed them were skipped"
                .to_string(),
            "Check its cable and plugs, then run the doctor again.",
        ));
    }
    Ok(out)
}

/// What to check when motor `slot` does not answer at any rate.
fn missing_hint(slot: usize, id1_answers: bool) -> String {
    if slot == 0 {
        return "Check the cable from the controller board to it, and the power supply."
            .to_string();
    }
    let mut hint = format!(
        "Check the cable between {} and it: the motors are chained, so a loose plug cuts \
         off every motor after it.",
        SO101_MOTORS[slot - 1]
    );
    if id1_answers {
        hint.push_str(
            " If this motor was replaced, the new one still answers as id 1, as it left \
             the factory, where shoulder_pan hides it: plug it in alone and set it up \
             (motor setup).",
        );
    }
    hint
}

/// What a motor's own checks leave for the checks across motors.
#[derive(Default)]
struct MotorFacts {
    voltage_dv: Option<i64>,
    unlike_lerobot: Vec<String>,
    /// A read failed, and the checks needing it were skipped.
    failed: bool,
}

/// Motor `id`'s registers `names`, or `None` (noting the failure) when a read fails.
fn regs<const N: usize>(
    bus: &mut FeetechBus,
    id: u8,
    names: [&str; N],
    failed: &mut bool,
) -> Option<[i64; N]> {
    let mut values = [0; N];
    for (v, name) in values.iter_mut().zip(names) {
        match bus.read_register(id, name) {
            Ok(x) => *v = x,
            Err(_) => {
                *failed = true;
                return None;
            }
        }
    }
    Some(values)
}

/// The gripper's caps read (`None`: the read failed) that are not LeRobot's,
/// as `name got (want)`.
fn caps_differ(got: [Option<i64>; 3]) -> Vec<String> {
    GRIPPER_SETTINGS
        .into_iter()
        .zip(got)
        .filter_map(|((name, want), got)| {
            got.filter(|&g| g != want)
                .map(|g| format!("{name} {g} ({want})"))
        })
        .collect()
}

/// One STS3215's own checks. Each reads only what it needs, so a failed read skips
/// the checks that needed it and no other.
fn check_motor(
    bus: &mut FeetechBus,
    i: usize,
    cal: Option<&So101Calibration>,
    out: &mut Vec<HwFinding>,
) -> MotorFacts {
    let id = SO101_IDS[i];
    let mut f = MotorFacts::default();

    if let Some([mode]) = regs(bus, id, ["operating_mode"], &mut f.failed)
        && mode != 0
    {
        out.push(finding(
            code::NOT_POSITION_MODE,
            HwSeverity::Error,
            Some(i),
            format!("is in operating mode {mode}, not position mode (0): a goal does not hold it"),
            "Run configure (motor setup) to put it back in position mode.",
        ));
    }
    if let Some([phase]) = regs(bus, id, ["phase"], &mut f.failed)
        && phase & 0x10 != 0
    {
        out.push(finding(
            code::NOT_POSITION_MODE,
            HwSeverity::Error,
            Some(i),
            "reports multi-turn positions (Phase bit 4): its readings are not one turn".into(),
            "Run configure (motor setup): it clears the bit, as LeRobot does.",
        ));
    }

    let volt_regs = ["present_voltage", "min_voltage_limit", "max_voltage_limit"];
    if let Some([v, v_min, v_max]) = regs(bus, id, volt_regs, &mut f.failed) {
        f.voltage_dv = Some(v);
        if v < v_min || v > v_max {
            out.push(finding(
                code::VOLTAGE,
                HwSeverity::Error,
                Some(i),
                format!(
                    "reads {:.1} V, outside its limits {:.1}-{:.1} V",
                    v as f64 / 10.0,
                    v_min as f64 / 10.0,
                    v_max as f64 / 10.0
                ),
                "Check the power supply: its voltage must suit the motors (the 7.4 V and 12 V \
                 STS3215 versions differ), and it must be on.",
            ));
        }
    }

    let heat_regs = ["present_temperature", "max_temperature_limit"];
    if let Some([t, t_max]) = regs(bus, id, heat_regs, &mut f.failed) {
        if t >= t_max {
            out.push(finding(
                code::TEMPERATURE,
                HwSeverity::Error,
                Some(i),
                format!("is at {t} °C, its limit ({t_max} °C): it stops driving"),
                "Let it cool with the torque off; then lighten the load or the duty.",
            ));
        } else if t >= t_max - 10 {
            out.push(finding(
                code::TEMPERATURE,
                HwSeverity::Warn,
                Some(i),
                format!("is at {t} °C, within 10 °C of its limit ({t_max} °C)"),
                "Give it a rest with the torque off; a joint held against a load heats up.",
            ));
        }
    }

    if let Some([status]) = regs(bus, id, ["status"], &mut f.failed) {
        let alarms = Alarms(status as u8);
        if alarms.any() {
            let mut what = Vec::new();
            if alarms.voltage() {
                what.push("voltage");
            }
            if alarms.encoder() {
                what.push("encoder");
            }
            if alarms.overheating() {
                what.push("overheating");
            }
            if alarms.overload() {
                what.push("overload");
            }
            if what.is_empty() {
                what.push("other");
            }
            out.push(finding(
                code::ALARM,
                HwSeverity::Error,
                Some(i),
                format!(
                    "reports an alarm: {} (status {status:#04x})",
                    what.join(", ")
                ),
                "An overload clears with the torque off; an encoder alarm that stays means \
                 the servo needs replacing.",
            ));
        }
    }

    if let Some(got) = regs(bus, id, LEROBOT_SETTINGS.map(|(n, _)| n), &mut f.failed) {
        for ((name, want), got) in LEROBOT_SETTINGS.into_iter().zip(got) {
            if got != want {
                f.unlike_lerobot
                    .push(format!("{} {name} {got} ({want})", SO101_MOTORS[i]));
            }
        }
    }

    // the gripper's caps (LeRobot's configure writes them): uncapped, a
    // gripper closing on something squeezes at the servo's full torque
    if SO101_MOTORS[i] == "gripper" {
        // each read on its own: one that fails does not hide another that differs
        let got =
            GRIPPER_SETTINGS.map(|(name, _)| regs(bus, id, [name], &mut f.failed).map(|[v]| v));
        let differ = caps_differ(got);
        if !differ.is_empty() {
            out.push(finding(
                code::GRIPPER_CAPS,
                HwSeverity::Warn,
                Some(i),
                format!("its force caps are not LeRobot's: {}", differ.join(", ")),
                "Run configure (motor setup) to write them: uncapped, the gripper squeezes at \
                 full torque and can overheat.",
            ));
        }
    }

    let cal_regs = ["homing_offset", "min_position_limit", "max_position_limit"];
    if let Some(cal) = cal
        && let Some([homing, lo, hi]) = regs(bus, id, cal_regs, &mut f.failed)
    {
        let m = cal.motors()[i];
        let mut differ = Vec::new();
        if homing != m.homing_offset {
            differ.push(format!("homing offset {homing} ({})", m.homing_offset));
        }
        if lo != m.range_min {
            differ.push(format!("min limit {lo} ({})", m.range_min));
        }
        if hi != m.range_max {
            differ.push(format!("max limit {hi} ({})", m.range_max));
        }
        if !differ.is_empty() {
            out.push(finding(
                code::CALIBRATION,
                HwSeverity::Error,
                Some(i),
                format!(
                    "holds another calibration than the one given: {}",
                    differ.join(", ")
                ),
                "Calibrate the arm again, or load the calibration file made for this arm.",
            ));
        } else if let Some([present]) = regs(bus, id, ["present_position"], &mut f.failed) {
            let by = (m.range_min - present).max(present - m.range_max);
            if by > RANGE_SLACK {
                out.push(finding(
                    code::OUT_OF_RANGE,
                    HwSeverity::Error,
                    Some(i),
                    format!(
                        "rests {:.0}° outside its calibrated range: enabling would refuse",
                        by as f64 * 360.0 / 4096.0
                    ),
                    "Move the joint back into its range by hand, or calibrate again.",
                ));
            }
        }
    }
    f
}

/// What a search of the other baud rates found.
struct Elsewhere {
    /// Motors answering at a rate other than the bus's, and ids the SO-101 does not
    /// use answering at the bus's own rate: (baud, id, model).
    found: Vec<(u32, u8, u16)>,
    /// Rates the port would not take, or where the broadcast ping failed.
    unsearched: Vec<u32>,
}

/// Search every baud rate. At each one broadcast ping finds any id, and each of the
/// SO-101's ids is also asked on its own, in case answers to the broadcast collide.
/// The port is put back at its rate; failing that is an error, as every later read
/// would go out at the wrong rate.
fn search_other_bauds(bus: &mut FeetechBus) -> Result<Elsewhere, Error> {
    let home = bus.baud();
    let mut found = Vec::new();
    let mut unsearched = Vec::new();
    for b in FeetechBus::bauds() {
        if bus.set_baud(b).is_err() {
            unsearched.push(b);
            continue;
        }
        match bus.broadcast_scan() {
            Ok(ids) => found.extend(ids.into_iter().map(|(id, m)| (b, id, m))),
            Err(_) => unsearched.push(b),
        }
        if b != home {
            for id in SO101_IDS {
                if !found.iter().any(|&(fb, fid, _)| fb == b && fid == id)
                    && let Probe::Answers(m) = bus.probe(id)
                {
                    found.push((b, id, m));
                }
            }
        }
    }
    bus.set_baud(home).map_err(|e| back_home(home, e))?;
    // at the bus's own rate only the ids it does not hold are news
    found.retain(|&(b, id, _)| b != home || !SO101_IDS.contains(&id));
    Ok(Elsewhere { found, unsearched })
}

fn describe_found(found: &[(u32, u8, u16)]) -> String {
    found
        .iter()
        .map(|(b, id, m)| {
            if *m == STS3215_MODEL {
                format!("id {id} at {b} baud")
            } else {
                format!("id {id} (model {m}) at {b} baud")
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::super::calibration::testkit::calibrate;
    use super::super::{FeetechBackend, VirtualArm};
    use super::*;
    use crate::RobotBackend;

    /// A virtual SO-101 set up as LeRobot leaves it, calibrated, and its bus.
    fn arm() -> (VirtualArm, FeetechBus, So101Calibration) {
        let arm = VirtualArm::so101();
        let mut bus = FeetechBus::virtual_so101(&arm);
        let cal = calibrate(&arm, &mut bus);
        (arm, bus, cal)
    }

    fn codes(r: &HwReport) -> Vec<(&str, HwSeverity, Option<&str>)> {
        r.findings
            .iter()
            .map(|f| (f.code.as_str(), f.severity, f.motor.as_deref()))
            .collect()
    }

    fn snapshots(arm: &VirtualArm) -> Vec<super::super::ServoSnapshot> {
        (0..arm.servo_count()).map(|i| arm.snapshot(i)).collect()
    }

    #[test]
    fn a_healthy_calibrated_arm_is_clean_and_only_read() {
        let (arm, mut bus, cal) = arm();
        let r = diagnose(&mut bus, Some(&cal)).unwrap();
        assert!(r.is_clean(), "{:?}", codes(&r));

        // holding, too: nothing written, the bus as it was
        let raw: Vec<i64> = bus.read().unwrap().iter().map(|s| s.position).collect();
        bus.write_goals(&raw).unwrap();
        bus.set_torque(true).unwrap();
        let before = snapshots(&arm);
        assert!(diagnose(&mut bus, Some(&cal)).unwrap().is_clean());
        assert_eq!(snapshots(&arm), before);
        assert_eq!((bus.retries(), bus.baud()), (2, 1_000_000));
    }

    #[test]
    fn no_calibration_given_is_worth_knowing() {
        let (_arm, mut bus, _cal) = arm();
        let r = diagnose(&mut bus, None).unwrap();
        assert_eq!(codes(&r), [(code::CALIBRATION, HwSeverity::Info, None)]);
    }

    // One motor unplugged and another overheated: both found, neither hides the
    // other, and the bus comes back at its rate after the search of the others.
    #[test]
    fn an_unplugged_motor_and_an_overheated_one_are_both_reported() {
        let (arm, mut bus, cal) = arm();
        arm.set_plugged(3, false);
        arm.set_temperature(1, 75.0);
        let before = snapshots(&arm);
        let r = diagnose(&mut bus, Some(&cal)).unwrap();
        let wrist = r.with_code(code::MOTOR_MISSING);
        assert_eq!(wrist.len(), 1);
        assert_eq!(wrist[0].motor.as_deref(), Some("wrist_flex (id 4)"));
        assert!(
            wrist[0]
                .fix_hint
                .as_deref()
                .unwrap()
                .contains("between elbow_flex and it")
        );
        let hot = r.with_code(code::TEMPERATURE);
        assert_eq!(hot.len(), 1);
        assert_eq!(
            (hot[0].severity, hot[0].motor.as_deref()),
            (HwSeverity::Error, Some("shoulder_lift (id 2)"))
        );
        assert!(r.with_code(code::ALARM)[0].message.contains("overheating"));
        assert_eq!(snapshots(&arm), before);
        assert_eq!((bus.retries(), bus.baud()), (2, 1_000_000));
    }

    #[test]
    fn a_motor_at_another_baud_rate_is_found_there() {
        let (_arm, mut bus, cal) = arm();
        bus.set_torque(false).unwrap();
        bus.write_register(5, "baud_rate", 4).unwrap(); // 115200
        let r = diagnose(&mut bus, Some(&cal)).unwrap();
        let f = r.with_code(code::MOTOR_MISSING);
        assert_eq!(f.len(), 1, "{:?}", codes(&r));
        assert_eq!(f[0].motor.as_deref(), Some("wrist_roll (id 5)"));
        assert!(
            f[0].message.contains("answers at 115200"),
            "{}",
            f[0].message
        );
        assert_eq!(bus.baud(), 1_000_000);
    }

    // A fresh kit plugged in whole: every motor is id 1, so id 1 comes back garbled
    // and 2-6 are silent. One finding says why.
    #[test]
    fn a_fresh_kit_plugged_in_whole_shares_id_1() {
        let kit = VirtualArm::fresh_kit(6);
        for slot in 0..6 {
            kit.set_plugged(slot, true);
        }
        let mut bus = FeetechBus::virtual_so101(&kit);
        let r = diagnose(&mut bus, None).unwrap();
        assert_eq!(
            codes(&r),
            [(
                code::SHARED_ID,
                HwSeverity::Error,
                Some("shoulder_pan (id 1)")
            )]
        );
        assert!(r.findings[0].message.contains("several motors share id 1"));
    }

    #[test]
    fn nothing_at_1_mbaud_says_where_the_motors_are_or_that_none_answer() {
        let kit = VirtualArm::fresh_kit(1);
        kit.set_plugged(0, true);
        let mut bus = FeetechBus::virtual_so101(&kit);
        bus.set_retries(2);
        bus.bus_mut()
            .write_register(1, "baud_rate", 5) // 57600
            .unwrap();
        let r = diagnose(&mut bus, None).unwrap();
        assert_eq!(codes(&r), [(code::NO_ANSWER, HwSeverity::Error, None)]);
        assert!(r.findings[0].message.contains("id 1 at 57600 baud"));
        assert!(
            r.findings[0]
                .fix_hint
                .as_deref()
                .unwrap()
                .contains("motor setup")
        );

        kit.set_plugged(0, false);
        let r = diagnose(&mut bus, None).unwrap();
        assert!(r.findings[0].message.contains("nor at any other rate"));
        assert!(
            r.findings[0]
                .fix_hint
                .as_deref()
                .unwrap()
                .contains("power supply")
        );
        assert_eq!(bus.baud(), 1_000_000);
    }

    #[test]
    fn supply_voltage_outside_the_limits_or_uneven() {
        let (arm, mut bus, cal) = arm();
        arm.set_voltage(2, 6.2); // 1.2 V under the others
        let r = diagnose(&mut bus, Some(&cal)).unwrap();
        assert_eq!(codes(&r), [(code::VOLTAGE, HwSeverity::Warn, None)]);
        arm.set_voltage(2, 4.0); // under its own 4.5 V limit
        let r = diagnose(&mut bus, Some(&cal)).unwrap();
        assert!(
            r.findings
                .iter()
                .any(|f| f.code == code::VOLTAGE && f.motor.as_deref() == Some("elbow_flex (id 3)"))
        );
    }

    #[test]
    fn a_warm_motor_is_a_warning() {
        let (arm, mut bus, cal) = arm();
        arm.set_temperature(0, 62.0);
        let r = diagnose(&mut bus, Some(&cal)).unwrap();
        assert_eq!(
            codes(&r),
            [(
                code::TEMPERATURE,
                HwSeverity::Warn,
                Some("shoulder_pan (id 1)")
            )]
        );
    }

    // The gripper's force caps, as LeRobot's configure writes them: one
    // different is a warning on the gripper (none on a configured arm).
    #[test]
    fn a_grippers_force_caps_unlike_lerobots_are_a_warning() {
        let (_arm, mut bus, cal) = arm();
        assert!(diagnose(&mut bus, Some(&cal)).unwrap().is_clean());
        bus.set_torque(false).unwrap();
        bus.write_register(6, "max_torque_limit", 1000).unwrap();
        let r = diagnose(&mut bus, Some(&cal)).unwrap();
        assert_eq!(
            codes(&r),
            [(code::GRIPPER_CAPS, HwSeverity::Warn, Some("gripper (id 6)"))]
        );
        assert!(
            r.findings[0]
                .message
                .contains("max_torque_limit 1000 (500)"),
            "{}",
            r.findings[0].message
        );
    }

    // A cap read that failed does not hide those read that differ.
    #[test]
    fn a_failed_cap_read_keeps_the_caps_that_differ() {
        assert_eq!(
            caps_differ([Some(1000), None, Some(99)]),
            ["max_torque_limit 1000 (500)", "overload_torque 99 (25)"]
        );
        assert!(caps_differ([None, Some(250), None]).is_empty());
        assert!(caps_differ(GRIPPER_SETTINGS.map(|(_, v)| Some(v))).is_empty());
    }

    #[test]
    fn settings_unlike_lerobots_are_listed() {
        let (_arm, mut bus, cal) = arm();
        bus.set_torque(false).unwrap();
        bus.write_register(1, "p_coefficient", 32).unwrap();
        let r = diagnose(&mut bus, Some(&cal)).unwrap();
        assert_eq!(codes(&r), [(code::SETTINGS, HwSeverity::Info, None)]);
        assert!(
            r.findings[0]
                .message
                .contains("shoulder_pan p_coefficient 32 (16)")
        );
    }

    #[test]
    fn an_unreliable_link_is_measured() {
        let (arm, mut bus, cal) = arm();
        // a clean pass, to count its answers: the link reads are the last 120
        let a0 = arm.stats().answers;
        assert!(diagnose(&mut bus, Some(&cal)).unwrap().is_clean());
        let total = (arm.stats().answers - a0) as u32;
        arm.corrupt_after(total - 120 + 30, 3);
        let r = diagnose(&mut bus, Some(&cal)).unwrap();
        let f = r.with_code(code::UNRELIABLE_LINK);
        assert_eq!(f.len(), 1, "{:?}", codes(&r));
        assert!(f[0].message.contains(&format!("of {LINK_READS} reads")));
    }

    #[test]
    fn a_port_that_will_not_open() {
        let r = diagnose_port("/dev/caliper-no-such-port", None);
        assert_eq!(codes(&r), [(code::PORT, HwSeverity::Error, None)]);
        assert!(r.findings[0].fix_hint.is_some());
    }

    // Every refusal of the backend has its code: the same fault, through both.
    #[test]
    fn the_doctor_explains_every_backend_refusal() {
        type Fault = fn(&VirtualArm, &mut FeetechBus);
        let faults: [(&str, Fault); 5] = [
            (code::WRONG_MODEL, |a, _| a.set_model(0, 1060)),
            (code::MOTOR_MISSING, |a, _| a.set_plugged(2, false)),
            (code::NOT_POSITION_MODE, |_, b| {
                b.set_torque(false).unwrap();
                b.write_register(3, "operating_mode", 1).unwrap();
            }),
            (code::NOT_POSITION_MODE, |_, b| {
                b.set_torque(false).unwrap();
                b.write_register(2, "phase", 12 | 0x10).unwrap();
            }),
            (code::CALIBRATION, |_, b| {
                b.set_torque(false).unwrap();
                b.write_register(6, "homing_offset", 100).unwrap();
            }),
        ];
        for (want, fault) in faults {
            let (arm, mut bus, cal) = arm();
            fault(&arm, &mut bus);
            assert!(FeetechBackend::virtual_so101(&arm, cal).is_err(), "{want}");
            let r = diagnose(&mut bus, Some(&cal)).unwrap();
            assert!(
                r.findings
                    .iter()
                    .any(|f| f.code == want && f.severity == HwSeverity::Error),
                "{want}: {:?}",
                codes(&r)
            );
        }

        // out of range: connect works, enable refuses
        let (arm, mut bus, cal) = arm();
        arm.set_stops(2, -150.0, 150.0);
        arm.hand_to(2, 150.0, 200.0);
        arm.step(2.0);
        arm.let_go(2);
        let mut b = FeetechBackend::virtual_so101(&arm, cal).unwrap();
        assert!(b.enable().is_err());
        let r = diagnose(&mut bus, Some(&cal)).unwrap();
        assert_eq!(
            codes(&r),
            [(
                code::OUT_OF_RANGE,
                HwSeverity::Error,
                Some("elbow_flex (id 3)")
            )]
        );
    }

    // Another kind of servo: said once, and not taken for a bad link.
    #[test]
    fn a_motor_of_another_model() {
        let (arm, mut bus, cal) = arm();
        arm.set_model(4, 1060);
        // nothing more is read from it: a voltage that would be a finding is not seen
        arm.set_voltage(4, 4.0);
        let r = diagnose(&mut bus, Some(&cal)).unwrap();
        assert_eq!(
            codes(&r),
            [(
                code::WRONG_MODEL,
                HwSeverity::Error,
                Some("wrist_roll (id 5)")
            )]
        );
    }

    // A read that fails skips the checks that needed it, not those already made.
    #[test]
    fn a_failed_read_skips_only_its_own_check() {
        let (arm, mut bus, cal) = arm();
        bus.set_torque(false).unwrap();
        bus.write_register(1, "operating_mode", 1).unwrap();
        // 6 probe answers, then shoulder_pan's mode and phase; its voltage read and
        // the one retry come back corrupted
        arm.corrupt_after(8, 2);
        let r = diagnose(&mut bus, Some(&cal)).unwrap();
        let pan = Some("shoulder_pan (id 1)");
        assert_eq!(
            codes(&r),
            [
                (code::NOT_POSITION_MODE, HwSeverity::Error, pan),
                (code::UNRELIABLE_LINK, HwSeverity::Error, pan),
            ]
        );
    }

    // A motor at another rate is reported even when its id already answers, and so
    // is an id the SO-101 does not use, at any rate.
    #[test]
    fn every_motor_found_elsewhere_is_reported() {
        let (_arm, mut bus, cal) = arm();
        bus.set_torque(false).unwrap();
        bus.change_id(4, 9).unwrap();
        bus.change_baud(9, 115_200).unwrap();
        let r = diagnose(&mut bus, Some(&cal)).unwrap();
        let f = r.with_code(code::MOTOR_MISSING);
        assert_eq!(f.len(), 2, "{:?}", codes(&r));
        assert_eq!(f[0].motor.as_deref(), Some("wrist_flex (id 4)"));
        assert_eq!(f[1].severity, HwSeverity::Warn);
        assert!(
            f[1].message.contains("id 9 at 115200 baud"),
            "{}",
            f[1].message
        );
    }

    // Two motors answer as a missing id, at two other rates: one explains the
    // missing motor, the other is still reported.
    #[test]
    fn a_second_motor_at_a_missing_id_is_reported() {
        let (_arm, mut bus, cal) = arm();
        bus.set_torque(false).unwrap();
        bus.change_baud(4, 115_200).unwrap();
        bus.change_id(5, 4).unwrap();
        bus.change_baud(4, 57_600).unwrap();
        let r = diagnose(&mut bus, Some(&cal)).unwrap();
        let f = r.with_code(code::MOTOR_MISSING);
        // wrist_flex and wrist_roll missing, one more motor reported
        assert_eq!(f.len(), 3, "{:?}", codes(&r));
        assert!(
            f[2].message.contains("id 4 at 57600 baud"),
            "{}",
            f[2].message
        );
    }

    // None of ids 1-6 at 1 Mbaud, but other ids there: said without contradiction.
    #[test]
    fn no_so101_id_answering_names_what_does() {
        let (_arm, mut bus, _cal) = arm();
        bus.set_torque(false).unwrap();
        for id in 1..=6 {
            bus.change_id(id, id + 10).unwrap();
        }
        let r = diagnose(&mut bus, None).unwrap();
        assert_eq!(codes(&r), [(code::NO_ANSWER, HwSeverity::Error, None)]);
        let m = &r.findings[0].message;
        assert!(m.contains("none of the SO-101's motors (ids 1-6)"), "{m}");
        assert!(m.contains("id 11 at 1000000 baud"), "{m}");
    }

    #[test]
    fn a_missing_motor_may_be_a_new_one_hidden_as_id_1() {
        let (arm, mut bus, cal) = arm();
        arm.set_plugged(2, false);
        let r = diagnose(&mut bus, Some(&cal)).unwrap();
        let hint = r.with_code(code::MOTOR_MISSING)[0]
            .fix_hint
            .clone()
            .unwrap();
        assert!(hint.contains("between shoulder_lift and it"), "{hint}");
        assert!(hint.contains("still answers as id 1"), "{hint}");

        // with shoulder_pan gone too, id 1 hides nothing
        arm.set_plugged(0, false);
        let r = diagnose(&mut bus, Some(&cal)).unwrap();
        for f in r.with_code(code::MOTOR_MISSING) {
            assert!(!f.fix_hint.as_deref().unwrap().contains("id 1"), "{f:?}");
        }
    }
}
