//! The Feetech bus: `rustypot`'s [`Bus`] with a chain of STS3215 servos on it.
//!
//! Thin on purpose. The protocol, the control table and the sign-magnitude
//! encodings are rustypot's (the layer LeRobot runs on); this adds the SO-101's
//! ids, one-transaction state reads, retries for the corrupted status packets these
//! buses produce now and then, and errors that name the motor.

use std::collections::BTreeMap;
use std::time::Duration;

use rustypot::bus::Bus;
use rustypot::servo::RegisterError;
use rustypot::servo::feetech::sts3215;
use rustypot::{CommunicationErrorKind, SyncReadError};
use serialport::SerialPort;

use super::VirtualArm;
use crate::Error;

/// The SO-101's motor ids, in joint order: shoulder_pan, shoulder_lift,
/// elbow_flex, wrist_flex, wrist_roll, gripper (LeRobot's numbering).
pub const SO101_IDS: [u8; 6] = [1, 2, 3, 4, 5, 6];

/// The model number an STS3215 answers with.
pub const STS3215_MODEL: u16 = 777;

/// Read in one Sync Read: addresses 56–63, adjacent, so one transaction per cycle.
const STATE: [&str; 5] = [
    "present_position",
    "present_speed",
    "present_load",
    "present_voltage",
    "present_temperature",
];

/// Read timeout of a real port. A motor that does not answer costs this much. The
/// vendor SDKs allow 16 ms for the latency timer of a USB serial adapter, which can
/// hold a short answer that long before passing it on.
const PORT_TIMEOUT: Duration = Duration::from_millis(20);

/// The alarm bits a servo reports in every answer (the status packet's error byte,
/// which on a Feetech servo only reports alarms). Bits 1–3 as the
/// reverse-engineered STS3215 firmware sets them
/// (github.com/0o8o0-blip/sts3215-firmware), bit 0 as Feetech's table has it; not
/// yet checked on a real servo.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Alarms(pub u8);

impl Alarms {
    /// Supply voltage outside the servo's limits.
    pub fn voltage(self) -> bool {
        self.0 & 0x01 != 0
    }
    /// The magnetic encoder did not answer, or answered garbage.
    pub fn encoder(self) -> bool {
        self.0 & 0x02 != 0
    }
    pub fn overheating(self) -> bool {
        self.0 & 0x04 != 0
    }
    /// Overload protection: the current sat over its threshold too long.
    pub fn overload(self) -> bool {
        self.0 & 0x08 != 0
    }
    pub fn any(self) -> bool {
        self.0 & 0x7F != 0
    }
}

/// One servo's state, raw: steps, steps/s, per mille of max torque, 0.1 V, °C.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServoReading {
    pub id: u8,
    pub position: i64,
    pub speed: i64,
    pub load: i64,
    pub voltage_dv: i64,
    pub temperature_c: i64,
    pub alarms: Alarms,
}

/// A serial port present on this machine, as the operating system names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortInfo {
    /// The path to open (`/dev/ttyACM0`, `/dev/cu.usbmodem…`, `COM3`).
    pub name: String,
    /// The USB adapter's product or maker, when the port is a USB one.
    pub description: Option<String>,
}

/// The serial ports present on this machine. Each USB one says what it is, so the
/// arm's controller board can be told from other devices.
pub fn serial_ports() -> Result<Vec<PortInfo>, Error> {
    let ports = serialport::available_ports().map_err(|e| Error::Io(e.to_string()))?;
    Ok(shown_ports(
        ports
            .into_iter()
            .map(|p| match p.port_type {
                serialport::SerialPortType::UsbPort(u) => {
                    (p.port_name, true, u.product.or(u.manufacturer))
                }
                _ => (p.port_name, false, None),
            })
            .collect(),
    ))
}

/// The ports worth offering, from (name, is USB, description), USB ones first:
///
/// - Linux lists every legacy UART the kernel reserves (`/dev/ttyS0` to
///   `/dev/ttyS31`, mostly not there at all); an SO-101's board is a USB device
///   (`/dev/ttyACM*`, `/dev/ttyUSB*`), so a `ttyS` that is not USB is left out.
/// - macOS lists each device twice, `/dev/cu.X` and `/dev/tty.X`; the `cu` one is
///   the one to open (the `tty` one is the same device, for dial-in), so its
///   `tty` twin is left out.
fn shown_ports(ports: Vec<(String, bool, Option<String>)>) -> Vec<PortInfo> {
    let names: std::collections::BTreeSet<String> = ports.iter().map(|p| p.0.clone()).collect();
    let legacy_uart = |name: &str| {
        name.strip_prefix("/dev/ttyS")
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
    };
    let dial_in_twin = |name: &str| {
        name.strip_prefix("/dev/tty.")
            .is_some_and(|rest| names.contains(&format!("/dev/cu.{rest}")))
    };
    let mut shown: Vec<(bool, PortInfo)> = ports
        .into_iter()
        .filter(|(name, usb, _)| *usb || !legacy_uart(name))
        .filter(|(name, _, _)| !dial_in_twin(name))
        .map(|(name, usb, description)| (usb, PortInfo { name, description }))
        .collect();
    // stable: USB first, each group in the order the system gave
    shown.sort_by_key(|(usb, _)| !usb);
    shown.into_iter().map(|(_, p)| p).collect()
}

/// A chain of STS3215 servos on one serial port.
pub struct FeetechBus {
    bus: Bus,
    ids: Vec<u8>,
    retries: u32,
    baud: u32,
}

/// How one motor answered a single read (no retries): the doctor's probe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Probe {
    /// A clean answer, with its model number.
    Answers(u16),
    /// Nothing came back (or the port failed).
    Silent,
    /// Something came back, but not a clean answer: corrupted, or several motors
    /// answering as this id at once.
    Garbled,
}

impl std::fmt::Debug for FeetechBus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FeetechBus")
            .field("ids", &self.ids)
            .field("retries", &self.retries)
            .field("baud", &self.baud)
            .finish()
    }
}

impl FeetechBus {
    /// Open the serial port at `path` (e.g. `/dev/ttyACM0`, `/dev/cu.usbmodem…`).
    pub fn open(path: &str, baud: u32, ids: &[u8]) -> Result<Self, Error> {
        let port = serialport::new(path, baud)
            .timeout(PORT_TIMEOUT)
            .open()
            .map_err(|e| Error::Io(format!("{path}: {e}")))?;
        Ok(Self::with_port(port, ids))
    }

    /// The servos `ids` behind an already open port.
    pub fn with_port(port: Box<dyn SerialPort>, ids: &[u8]) -> Self {
        let baud = port.baud_rate().unwrap_or(1_000_000);
        // every id can be read (a new motor answers at its factory id); `ids` are those
        // the sync reads and writes cover
        let motors = (0..=253).map(|id| (id, sts3215::DEFINITION)).collect();
        FeetechBus {
            bus: Bus::new(port, motors),
            ids: ids.to_vec(),
            retries: 2,
            baud,
        }
    }

    /// The port's baud rate.
    pub fn baud(&self) -> u32 {
        self.baud
    }

    /// Switch the port to `baud` (the motors stay where they are).
    pub fn set_baud(&mut self, baud: u32) -> Result<(), Error> {
        self.bus.set_baudrate(baud).map_err(bus_err)?;
        self.baud = baud;
        Ok(())
    }

    /// The baud rates an STS3215 can be set to, fastest first.
    pub fn bauds() -> Vec<u32> {
        let mut b: Vec<u32> = sts3215::DEFINITION
            .info
            .baudrates
            .iter()
            .map(|&(r, _)| r)
            .collect();
        b.sort_unstable_by(|a, b| b.cmp(a));
        b
    }

    /// One read of motor `id`'s model number, not retried.
    pub fn probe(&mut self, id: u8) -> Probe {
        probe_of(self.bus.read_register(id, "model_number"))
    }

    /// Give motor `id` the id `new_id`, in EEPROM (its torque goes off and its lock
    /// open). It reaches motors the bus does not hold, such as a new one at id 1.
    pub fn change_id(&mut self, id: u8, new_id: u8) -> Result<(), Error> {
        self.bus
            .change_id(sts3215::DEFINITION, id, new_id)
            .map_err(bus_err)
    }

    /// Set motor `id` to talk at `baud`, in EEPROM (its torque goes off and its lock
    /// open). It answers at the old rate, then switches; the port stays where it is.
    pub fn change_baud(&mut self, id: u8, baud: u32) -> Result<(), Error> {
        self.bus
            .change_baudrate(sts3215::DEFINITION, id, baud)
            .map_err(bus_err)
    }

    /// Every id answering at the port's baud rate, with its model number: one
    /// broadcast ping (about 0.8 s at 1 Mbaud), then a read of each.
    pub fn broadcast_scan(&mut self) -> Result<BTreeMap<u8, u16>, Error> {
        self.bus
            .broadcast_scan_all(sts3215::DEFINITION)
            .map_err(bus_err)
    }

    /// The SO-101's six servos on a virtual arm's bus.
    pub fn virtual_so101(arm: &VirtualArm) -> Self {
        Self::with_port(Box::new(arm.port()), &SO101_IDS)
    }

    pub fn ids(&self) -> &[u8] {
        &self.ids
    }

    /// How many more times a failed read or write is tried (default 2, as LeRobot
    /// does for the corrupted status packets these buses produce now and then).
    pub fn set_retries(&mut self, retries: u32) {
        self.retries = retries;
    }

    pub fn retries(&self) -> u32 {
        self.retries
    }

    /// Which of `ids` answer, with their model number: a read of each, retried, under
    /// the port's own timeout (rustypot's `scan` waits only 5 ms at 1 Mbaud, which a
    /// USB adapter's latency can outlast). Reaches ids the bus does not hold (a new
    /// motor at its factory id). An absent id costs a timeout per try.
    pub fn scan(&mut self, ids: &[u8]) -> Result<BTreeMap<u8, u16>, Error> {
        Ok(ids
            .iter()
            .filter_map(|&id| {
                let m = self.read_register(id, "model_number").ok()?;
                Some((id, m as u16))
            })
            .collect())
    }

    /// Every servo's position, speed, load, voltage, temperature and alarms, in one
    /// Sync Read.
    pub fn read(&mut self) -> Result<Vec<ServoReading>, Error> {
        let ids = self.ids.clone();
        let rows = self
            .bus
            .with_retries(self.retries, |b| b.sync_read_block_with_error(&ids, &STATE))
            .map_err(bus_err)?;
        Ok(ids
            .iter()
            .zip(rows)
            .map(|(&id, (v, status))| ServoReading {
                id,
                position: v[0],
                speed: v[1],
                load: v[2],
                voltage_dv: v[3],
                temperature_c: v[4],
                alarms: Alarms(status.byte()),
            })
            .collect())
    }

    /// One register of one servo, by rustypot's register name.
    pub fn read_register(&mut self, id: u8, name: &str) -> Result<i64, Error> {
        self.bus
            .with_retries(self.retries, |b| b.read_register(id, name))
            .map_err(bus_err)
    }

    pub fn write_register(&mut self, id: u8, name: &str, value: i64) -> Result<(), Error> {
        self.bus
            .with_retries(self.retries, |b| b.write_register(id, name, value))
            .map_err(bus_err)
    }

    /// One register of every servo, in id order.
    pub fn sync_read_register(&mut self, name: &str) -> Result<Vec<i64>, Error> {
        let ids = self.ids.clone();
        self.bus
            .with_retries(self.retries, |b| b.sync_read_register(&ids, name))
            .map_err(bus_err)
    }

    /// One register of every servo, in id order (one Sync Write, no answers).
    pub fn sync_write_register(&mut self, name: &str, values: &[i64]) -> Result<(), Error> {
        let ids = self.ids.clone();
        self.sync_write_to(&ids, name, values)
    }

    /// One register of some motors, `values` in the order of `ids`, in one
    /// transaction. Unanswered: nothing says every motor got it.
    pub fn sync_write_to(&mut self, ids: &[u8], name: &str, values: &[i64]) -> Result<(), Error> {
        if values.len() != ids.len() {
            return Err(Error::DofMismatch {
                expected: ids.len(),
                got: values.len(),
            });
        }
        // no answers to check: a retry only covers a write the port refused
        self.bus
            .with_retries(self.retries, |b| b.sync_write_register(ids, name, values))
            .map_err(bus_err)
    }

    /// Goal positions, raw steps, in id order.
    pub fn write_goals(&mut self, raw: &[i64]) -> Result<(), Error> {
        self.sync_write_register("goal_position", raw)
    }

    /// Torque on or off on every servo. On Feetech servos the EEPROM lock follows:
    /// closed with the torque on, open with it off (rustypot's convention, LeRobot's).
    pub fn set_torque(&mut self, on: bool) -> Result<(), Error> {
        let ids = self.ids.clone();
        failures(self.bus.set_torque(&ids, on, self.retries))
    }

    /// Clear the turn count each servo carries in RAM (RESET, 0x0A). A joint moved by
    /// hand across its encoder's zero keeps a turn that its position controller uses,
    /// so the first goal after torque-on would drive it a full turn away (LeRobot
    /// issue #5324). Send with the torque off.
    pub fn reset_turn_count(&mut self) -> Result<(), Error> {
        let ids = self.ids.clone();
        failures(self.bus.reset_turn_count(&ids, self.retries))
    }

    /// The rustypot bus underneath, for what this wrapper does not cover.
    pub fn bus_mut(&mut self) -> &mut Bus {
        &mut self.bus
    }
}

fn failures(failed: BTreeMap<u8, Box<dyn std::error::Error>>) -> Result<(), Error> {
    if failed.is_empty() {
        return Ok(());
    }
    let what: Vec<String> = failed
        .iter()
        .map(|(id, e)| format!("motor {id}: {}", describe(&**e)))
        .collect();
    Err(Error::Io(what.join("; ")))
}

fn is_timeout(e: &(dyn std::error::Error + 'static)) -> bool {
    matches!(
        e.downcast_ref::<CommunicationErrorKind>(),
        Some(CommunicationErrorKind::TimeoutError)
    ) || e
        .downcast_ref::<std::io::Error>()
        .is_some_and(|io| io.kind() == std::io::ErrorKind::TimedOut)
}

/// What a model-number read says of the motor asked.
fn probe_of(read: Result<i64, Box<dyn std::error::Error>>) -> Probe {
    match read {
        Ok(m) => Probe::Answers(m as u16),
        Err(e) if is_garbled(&*e) => Probe::Garbled,
        Err(_) => Probe::Silent,
    }
}

/// An answer came back, but not a clean one of the id asked.
fn is_garbled(e: &(dyn std::error::Error + 'static)) -> bool {
    matches!(
        e.downcast_ref::<CommunicationErrorKind>(),
        Some(
            CommunicationErrorKind::ChecksumError
                | CommunicationErrorKind::ParsingError
                | CommunicationErrorKind::IncorrectId(..)
        )
    )
}

fn describe(e: &(dyn std::error::Error + 'static)) -> String {
    if is_timeout(e) {
        return "did not answer".into();
    }
    match e.downcast_ref::<CommunicationErrorKind>() {
        // In a Sync Read the motors answer in turn, so a silent one is usually seen
        // as the next motor's answer arriving in its place.
        Some(CommunicationErrorKind::ParsingError | CommunicationErrorKind::IncorrectId(..)) => {
            "no answer of its own (silent, or another motor answered in its place)".into()
        }
        Some(CommunicationErrorKind::ChecksumError) => "corrupted answer (bad checksum)".into(),
        _ => e.to_string(),
    }
}

fn bus_err(e: Box<dyn std::error::Error>) -> Error {
    if let Some(s) = e.downcast_ref::<SyncReadError>() {
        return Error::Io(format!("motor {}: {}", s.id, describe(&*s.cause)));
    }
    if is_timeout(&*e) {
        return Error::Timeout;
    }
    // a register name, value or id the servo definition refuses: our mistake, not
    // the bus's
    if e.downcast_ref::<RegisterError>().is_some() {
        return Error::Backend(e.to_string());
    }
    Error::Io(e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn so101() -> (VirtualArm, FeetechBus) {
        let arm = VirtualArm::so101();
        let bus = FeetechBus::virtual_so101(&arm);
        (arm, bus)
    }

    #[test]
    fn the_port_list_leaves_out_ghost_uarts_and_dial_in_twins() {
        let port = |n: &str, usb: bool, d: Option<&str>| (n.to_string(), usb, d.map(String::from));
        let shown = shown_ports(vec![
            // Linux: the reserved legacy UARTs, then the arm's board
            port("/dev/ttyS0", false, None),
            port("/dev/ttyS31", false, None),
            port("/dev/ttySAC0", false, None), // not a legacy UART name: kept
            port("/dev/ttyACM0", true, Some("USB Single Serial")),
            // macOS: each device twice
            port("/dev/cu.debug-console", false, None),
            port("/dev/tty.debug-console", false, None),
            port("/dev/tty.usbmodem5A7A", true, Some("USB Single Serial")),
            port("/dev/cu.usbmodem5A7A", true, Some("USB Single Serial")),
            port("/dev/tty.lonely", false, None), // no cu twin: kept
            port("COM3", true, None),
        ]);
        let names: Vec<&str> = shown.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "/dev/ttyACM0",
                "/dev/cu.usbmodem5A7A",
                "COM3",
                "/dev/ttySAC0",
                "/dev/cu.debug-console",
                "/dev/tty.lonely",
            ]
        );
        assert_eq!(shown[0].description.as_deref(), Some("USB Single Serial"));
        // a ttyS that is USB (some adapters) stays
        let usb_s = shown_ports(vec![port("/dev/ttyS4", true, None)]);
        assert_eq!(usb_s.len(), 1);
    }

    #[test]
    fn scan_finds_the_six_servos() {
        let (_arm, mut bus) = so101();
        let found = bus.scan(&[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        assert_eq!(found.keys().copied().collect::<Vec<_>>(), SO101_IDS);
        assert!(found.values().all(|&m| m == STS3215_MODEL));
    }

    #[test]
    fn scan_misses_unpowered_mute_and_wrong_baud_servos() {
        let (arm, mut bus) = so101();
        arm.set_plugged(2, false);
        arm.set_mute(4, true);
        bus.write_register(1, "baud_rate", 1).unwrap(); // id 1 moves to 500 kbaud
        let found: Vec<u8> = bus.scan(&SO101_IDS).unwrap().into_keys().collect();
        assert_eq!(found, [2, 4, 6]);
        bus.bus_mut().set_baudrate(500_000).unwrap();
        let found: Vec<u8> = bus.scan(&SO101_IDS).unwrap().into_keys().collect();
        assert_eq!(found, [1]);
    }

    #[test]
    fn read_reports_every_servo_in_one_transaction() {
        let (arm, mut bus) = so101();
        let before = arm.stats().instructions;
        let r = bus.read().unwrap();
        assert_eq!(arm.stats().instructions - before, 1);
        let pos: Vec<i64> = r.iter().map(|s| s.position).collect();
        assert_eq!(
            pos,
            [2100, 3900, 1500, 2600, 2048, 1800],
            "uncalibrated: the horns' encoder counts"
        );
        assert!(
            r.iter()
                .all(|s| s.voltage_dv == 74 && s.temperature_c == 25 && !s.alarms.any())
        );
    }

    #[test]
    fn read_follows_a_hand() {
        let (arm, mut bus) = so101();
        arm.hand_to(0, 30.0, 90.0);
        arm.step(0.5);
        let p = bus.read().unwrap()[0].position;
        assert!((p - (2100 + 341)).abs() <= 1, "{p}");
    }

    #[test]
    fn torque_on_at_the_present_position_holds() {
        let (arm, mut bus) = so101();
        // moved by hand first, so the power-on goal is not where the joints are
        let pose = [30.0, -40.0, 50.0, -20.0, 90.0, 25.0];
        for (slot, deg) in pose.into_iter().enumerate() {
            arm.hand_to(slot, deg, 120.0);
        }
        arm.step(1.0);
        for slot in 0..6 {
            arm.let_go(slot);
        }
        let present: Vec<i64> = bus.read().unwrap().iter().map(|s| s.position).collect();
        bus.write_goals(&present).unwrap();
        bus.set_torque(true).unwrap();
        arm.step(1.0);
        for (slot, deg) in pose.into_iter().enumerate() {
            assert!(
                (arm.joint_deg(slot) - deg).abs() < 0.1,
                "slot {slot}: {}",
                arm.joint_deg(slot)
            );
        }
    }

    #[test]
    fn a_goal_moves_the_joint_at_a_limited_speed() {
        let (arm, mut bus) = so101();
        bus.set_torque(true).unwrap();
        bus.write_register(1, "goal_position", 2100 + 455).unwrap(); // +40°
        arm.step(0.05);
        let early = arm.joint_deg(0);
        assert!(early > 1.0 && early < 14.0, "{early}");
        arm.step(0.5);
        assert!(
            (arm.joint_deg(0) - 40.0).abs() < 0.2,
            "{}",
            arm.joint_deg(0)
        );
    }

    /// LeRobot's half-turn homing (`set_half_turn_homings`): torque off, then the
    /// offset that brings the present position to 2047.
    fn home_like_lerobot(bus: &mut FeetechBus, id: u8) {
        bus.set_torque(false).unwrap();
        let present = bus.read_register(id, "present_position").unwrap();
        bus.write_register(id, "homing_offset", -(2047 - present))
            .unwrap();
        assert_eq!(bus.read_register(id, "present_position").unwrap(), 2047);
    }

    // LeRobot issue #5324, measured on an STS3215: a joint moved by hand across its
    // encoder's zero keeps a turn that homing does not clear, and the first goal
    // after torque-on drives it a full turn away. RESET before torque-on fixes it.
    #[test]
    fn a_retained_turn_drives_the_joint_into_its_stop() {
        let (arm, mut bus) = so101();
        arm.hand_to(1, 20.0, 60.0); // shoulder_lift: crosses the encoder's zero
        arm.step(1.0);
        arm.let_go(1);
        home_like_lerobot(&mut bus, 2);
        let before = arm.snapshot(1);
        assert_eq!(
            (before.present, before.turns),
            (2047, 1),
            "reads right, carries a turn"
        );
        bus.write_register(2, "goal_position", 2047).unwrap();
        bus.set_torque(true).unwrap();
        arm.step(1.0);
        let s = arm.snapshot(1);
        assert!(s.joint_deg < -100.0, "drove into its stop: {}", s.joint_deg);
        assert!(s.load.abs() > 900.0, "pushing at the cap: {}", s.load);
    }

    #[test]
    fn resetting_the_turn_count_before_torque_on_holds() {
        let (arm, mut bus) = so101();
        arm.hand_to(1, 20.0, 60.0);
        arm.step(1.0);
        arm.let_go(1);
        home_like_lerobot(&mut bus, 2);
        bus.reset_turn_count().unwrap();
        let present: Vec<i64> = bus.read().unwrap().iter().map(|s| s.position).collect();
        bus.write_goals(&present).unwrap();
        bus.set_torque(true).unwrap();
        arm.step(1.0);
        let s = arm.snapshot(1);
        assert_eq!(s.turns, 0);
        assert!((s.joint_deg - 20.0).abs() < 0.1, "held: {}", s.joint_deg);
    }

    // A goal turns the torque on (reverse-engineered firmware, position mode): a
    // goal written to a limp servo makes it drive. Writing the goal register in
    // another mode does not.
    #[test]
    fn a_goal_turns_the_torque_on() {
        let (arm, mut bus) = so101();
        bus.set_torque(false).unwrap();
        let start = arm.snapshot(0).present;
        bus.write_register(1, "goal_position", start + 100).unwrap();
        assert!(arm.snapshot(0).torque_on);
        arm.step(1.0);
        assert_eq!(arm.snapshot(0).present, start + 100);

        bus.set_torque(false).unwrap();
        bus.write_register(2, "operating_mode", 1).unwrap();
        bus.write_register(2, "goal_position", 100).unwrap();
        assert!(!arm.snapshot(1).torque_on, "not in velocity mode");
    }

    // RESET turns the torque off (the firmware's encoder_home_reset): a joint
    // holding a pose lets go at RESET, so RESET is only sent with the torque off.
    #[test]
    fn reset_turns_the_torque_off() {
        let (arm, mut bus) = so101();
        bus.set_torque(true).unwrap();
        bus.reset_turn_count().unwrap();
        assert!((0..6).all(|i| !arm.snapshot(i).torque_on));
    }

    #[test]
    fn the_eeprom_lock_follows_the_torque() {
        let (arm, mut bus) = so101();
        bus.set_torque(false).unwrap();
        assert!(!arm.snapshot(0).lock, "torque off opens it");
        bus.set_torque(true).unwrap();
        assert!(arm.snapshot(0).lock, "torque on closes it");
        bus.set_torque(false).unwrap();
        assert!(!arm.snapshot(0).lock);
        bus.write_register(1, "homing_offset", -300).unwrap();
        arm.power_cycle();
        assert_eq!(
            arm.snapshot(0).homing_offset,
            -300,
            "written unlocked: saved"
        );
    }

    #[test]
    fn a_corrupted_answer_is_retried() {
        let (arm, mut bus) = so101();
        arm.corrupt_next(1);
        assert_eq!(bus.read().unwrap().len(), 6);
        assert_eq!(arm.stats().corrupted, 1);
        bus.set_retries(0);
        arm.corrupt_next(1);
        assert!(bus.read().is_err());
    }

    #[test]
    fn a_silent_motor_is_named() {
        let (arm, mut bus) = so101();
        arm.set_mute(3, true);
        // motor 5 answers in motor 4's turn: the error names motor 4
        let e = bus.read().unwrap_err().to_string();
        assert!(e.contains("motor 4: no answer of its own"), "{e}");
        let e = bus.read_register(4, "present_position").unwrap_err();
        assert!(matches!(e, Error::Timeout), "{e}");
    }

    #[test]
    fn an_id_change_is_answered_from_the_old_id() {
        let (_arm, mut bus) = so101();
        bus.bus_mut().change_id(sts3215::DEFINITION, 1, 7).unwrap();
        let found: Vec<u8> = bus.scan(&[1, 7]).unwrap().into_keys().collect();
        assert_eq!(found, [7]);
    }

    // A joint homed with a positive offset, then moved past its encoder's zero: a
    // power cycle must leave its multi-turn position equal to the one-turn one (as
    // measured in #5324), or every SO-101 would jump at power-up.
    #[test]
    fn a_calibrated_joint_past_the_encoders_zero_holds_after_a_power_cycle() {
        let (arm, mut bus) = so101();
        home_like_lerobot(&mut bus, 2);
        assert_eq!(arm.snapshot(1).homing_offset, 3900 - 2047);
        arm.hand_to(1, 20.0, 60.0); // the encoder wraps; the homed position does not
        arm.step(1.0);
        arm.let_go(1);
        assert_eq!(arm.snapshot(1).turns, 0);
        arm.power_cycle();
        let s = arm.snapshot(1);
        // 20° = 227.6 steps past the middle (2047)
        assert_eq!((s.present, s.extended), (2274, 2274));
        let present: Vec<i64> = bus.read().unwrap().iter().map(|s| s.position).collect();
        bus.write_goals(&present).unwrap();
        bus.set_torque(true).unwrap();
        arm.step(1.0);
        assert!(
            (arm.joint_deg(1) - 20.0).abs() < 0.1,
            "{}",
            arm.joint_deg(1)
        );
    }

    // Only an answer that came back wrong is garbled: silence and a failing port
    // are not several motors answering.
    #[test]
    fn a_probe_tells_garbled_from_silent() {
        let err = |e: Box<dyn std::error::Error>| probe_of(Err(e));
        assert_eq!(probe_of(Ok(777)), Probe::Answers(777));
        for garbled in [
            CommunicationErrorKind::ChecksumError,
            CommunicationErrorKind::ParsingError,
        ] {
            assert_eq!(err(Box::new(garbled)), Probe::Garbled);
        }
        assert_eq!(
            err(Box::new(CommunicationErrorKind::TimeoutError)),
            Probe::Silent
        );
        let io = std::io::Error::new(std::io::ErrorKind::BrokenPipe, "unplugged");
        assert_eq!(err(Box::new(io)), Probe::Silent);
    }
}
