//! The virtual SO-101: six emulated Feetech STS3215 servos behind a serial port.
//!
//! [`VirtualPort`] implements [`serialport::SerialPort`]. What is written to it is
//! parsed as protocol-v1 instruction packets, and the servos' status packets are
//! queued for reading, so `rustypot`'s bus, and everything built on it, runs
//! unchanged. It never sleeps: a missing answer is an immediate `TimedOut`, and the
//! servos move only when [`VirtualArm::step`] is called (the HAL is tick-driven).
//!
//! What it models, and why:
//! - **The control table:** EEPROM + RAM at the STS3215 addresses, with its
//!   sign-magnitude encodings and the EEPROM lock. A write while `Lock` is 1 takes
//!   effect but is lost at the next power cycle.
//! - **The homing offset and the turn count:** `present = actual - offset`. The
//!   firmware counts whole turns in RAM from power-on, and its position controller
//!   uses them. A joint moved by hand across the encoder's zero therefore keeps a
//!   turn that a new homing offset does not clear, and the first goal after torque-on
//!   drives it a full turn away, into its mechanical stop (LeRobot issue #5324,
//!   measured on an STS3215). RESET (0x0A), a change of operating mode or a power
//!   cycle clears it; RESET also turns the torque off, as the reverse-engineered
//!   firmware's `encoder_home_reset` does.
//! - **A goal turns the torque on:** in position mode, writing a goal sets
//!   `torque_enable`, as the reverse-engineered firmware does. So a goal is never
//!   written to a servo meant to stay limp.
//! - **One joint per servo:** mechanical stops, a speed- and acceleration-limited
//!   position controller, load, a coarse temperature rise, and the voltage,
//!   overheating and overload alarms.
//! - **Faults:** an unpowered or mute servo, a wrong baud rate, duplicate ids (their
//!   answers collide), corrupted status packets.
//!
//! What it does not model: gravity, the real PID loop, the real thermal behaviour.
//! Its factory register values are plausible, not the vendor's.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

/// Encoder steps per turn of the STS3215.
pub(crate) const STEPS: i64 = 4096;
const STEPS_PER_DEG: f64 = STEPS as f64 / 360.0;
const MODEL: u16 = 777;
const BROADCAST: u8 = 0xFE;
/// Physics substep. The controller is stiff; 1 ms keeps it stable at any `dt`.
const SUBSTEP: f64 = 0.001;

/// STS3215 control-table addresses (the same as rustypot's `sts3215.rs` and
/// LeRobot's). EEPROM is everything below [`EEPROM_END`](reg::EEPROM_END).
pub(crate) mod reg {
    pub const FW_MAJOR: usize = 0;
    pub const FW_MINOR: usize = 1;
    pub const MODEL: usize = 3;
    pub const ID: usize = 5;
    pub const BAUD: usize = 6;
    pub const RETURN_DELAY: usize = 7;
    pub const STATUS_LEVEL: usize = 8;
    pub const MIN_LIMIT: usize = 9;
    pub const MAX_LIMIT: usize = 11;
    pub const MAX_TEMP: usize = 13;
    pub const MAX_VOLT: usize = 14;
    pub const MIN_VOLT: usize = 15;
    pub const MAX_TORQUE: usize = 16;
    pub const PHASE: usize = 18;
    pub const P: usize = 21;
    pub const D: usize = 22;
    pub const I: usize = 23;
    pub const PROTECTION_CURRENT: usize = 28;
    pub const HOMING: usize = 31;
    pub const MODE: usize = 33;
    pub const PROTECTIVE_TORQUE: usize = 34;
    pub const PROTECTION_TIME: usize = 35;
    pub const OVERLOAD_TORQUE: usize = 36;
    pub const EEPROM_END: usize = 40;
    pub const TORQUE: usize = 40;
    pub const ACCEL: usize = 41;
    pub const GOAL: usize = 42;
    pub const GOAL_SPEED: usize = 46;
    pub const TORQUE_LIMIT: usize = 48;
    pub const LOCK: usize = 55;
    pub const POSITION: usize = 56;
    pub const SPEED: usize = 58;
    pub const LOAD: usize = 60;
    pub const VOLTAGE: usize = 62;
    pub const TEMPERATURE: usize = 63;
    pub const STATUS: usize = 65;
    pub const MOVING: usize = 66;
    pub const CURRENT: usize = 69;
    /// Written by LeRobot at every connect; what the firmware does with it is
    /// unverified, so here it is only kept, in RAM.
    pub const MAX_ACCEL: usize = 85;
}

/// Baud rate by `Baud_Rate` register value.
const BAUDS: [u32; 8] = [
    1_000_000, 500_000, 250_000, 128_000, 115_200, 57_600, 38_400, 19_200,
];

// Error byte of a status packet and the Status register. On a Feetech servo it
// only reports alarms, never an instruction refused (rustypot's
// `status_alarms_only`). Bits as the reverse-engineered STS3215 firmware sets
// them (github.com/0o8o0-blip/sts3215-firmware: bit 1 encoder, bit 2
// temperature, bit 3 overload); bit 0 voltage as in Feetech's table. Not yet
// checked on a real servo.
const ALARM_VOLTAGE: u8 = 1 << 0;
const ALARM_OVERHEAT: u8 = 1 << 2;
const ALARM_OVERLOAD: u8 = 1 << 3;

/// The firmware counts a turn when its homed position jumps by more than this
/// between two reads (4096 - 20, as the reverse-engineered firmware does). A
/// homing-offset write is such a read too (its `uart_subsys.c` re-tracks on one),
/// so an offset that moves the homed position across 0/4095 counts a turn there,
/// as here.
const WRAP_THRESHOLD: i64 = 4076;

/// The fastest a shaft turns here, steps/s, driven or by hand: above an STS3215's
/// no-load speed (about 3000), and well under the 20 steps a substep at which the
/// turn tracking above would miss a wrap.
const MAX_SPEED: f64 = 6000.0;

// Instructions (protocol v1, Feetech).
const PING: u8 = 0x01;
const READ: u8 = 0x02;
const WRITE: u8 = 0x03;
const FACTORY_RESET: u8 = 0x06;
const REBOOT: u8 = 0x08;
const RESET_TURNS: u8 = 0x0A;
const SYNC_READ: u8 = 0x82;
const SYNC_WRITE: u8 = 0x83;

pub(crate) fn sm_encode(v: i64, bit: u32) -> u16 {
    let max = (1i64 << bit) - 1;
    let mag = v.abs().min(max) as u16;
    if v < 0 { mag | (1u16 << bit) } else { mag }
}

pub(crate) fn sm_decode(raw: u16, bit: u32) -> i64 {
    let mag = i64::from(raw & ((1u16 << bit) - 1));
    if raw & (1u16 << bit) != 0 { -mag } else { mag }
}

fn get16(m: &[u8], a: usize) -> u16 {
    u16::from_le_bytes([m[a], m[a + 1]])
}

fn put16(m: &mut [u8], a: usize, v: u16) {
    m[a..a + 2].copy_from_slice(&v.to_le_bytes());
}

fn checksum(bytes: &[u8]) -> u8 {
    !bytes.iter().fold(0u8, |acc, b| acc.wrapping_add(*b))
}

fn status_packet(id: u8, err: u8, params: &[u8]) -> Vec<u8> {
    let mut p = Vec::with_capacity(params.len() + 6);
    p.extend_from_slice(&[0xFF, 0xFF, id, (params.len() + 2) as u8, err]);
    p.extend_from_slice(params);
    p.push(checksum(&p[2..]));
    p
}

/// Where a servo sits in the arm: its horn's encoder count at the joint's
/// mechanical middle (wherever it happened to be at assembly) and the joint's
/// mechanical stops, in degrees from that middle.
#[derive(Clone, Copy, Debug)]
struct Joint {
    enc_mid: f64,
    lo_deg: f64,
    hi_deg: f64,
}

#[derive(Clone, Debug)]
struct Servo {
    mem: [u8; 256],
    flash: [u8; reg::EEPROM_END],
    joint: Joint,
    /// Shaft angle in encoder steps, continuous (never wrapped).
    theta: f64,
    /// Shaft speed, steps/s.
    omega: f64,
    /// The turn count the firmware keeps in RAM (#5324): whole turns its homed
    /// position has wrapped since power-on, RESET or a mode change.
    revs: i64,
    /// The homed one-turn position at the firmware's last read, 0..4095.
    last_homed: i64,
    /// A hand holding the joint (torque off): target `theta` and speed in steps/s.
    hand: Option<(f64, f64)>,
    /// Something in the joint's way: `theta` goes no lower.
    thing: Option<f64>,
    /// Signed load, per mille of the maximum torque.
    load: f64,
    temperature: f64,
    voltage_dv: u8,
    /// How long the load has sat at the cap, seconds.
    at_cap_s: f64,
    overloaded: bool,
    overheated: bool,
    /// Powered and on the bus.
    plugged: bool,
    /// Powered but neither hears nor answers (a broken data line).
    mute: bool,
    /// Sync writes this servo will miss (noise on the line).
    miss_sync: u32,
    /// Times its torque went off by a write (0 to its flag, or a RESET): each
    /// one left the joint limp.
    torque_offs: u64,
}

impl Servo {
    fn new(id: u8, joint: Joint) -> Self {
        let mut s = Servo {
            mem: [0; 256],
            flash: [0; reg::EEPROM_END],
            joint,
            theta: joint.enc_mid,
            omega: 0.0,
            revs: 0,
            last_homed: 0,
            hand: None,
            thing: None,
            load: 0.0,
            temperature: 25.0,
            voltage_dv: 74,
            at_cap_s: 0.0,
            overloaded: false,
            overheated: false,
            plugged: true,
            mute: false,
            miss_sync: 0,
            torque_offs: 0,
        };
        s.factory_eeprom(id);
        s.flash.copy_from_slice(&s.mem[..reg::EEPROM_END]);
        s.power_on();
        s
    }

    /// Factory EEPROM. Plausible values, not the vendor's.
    fn factory_eeprom(&mut self, id: u8) {
        let m = &mut self.mem;
        m[reg::FW_MAJOR] = 3;
        m[reg::FW_MINOR] = 10;
        put16(m, reg::MODEL, MODEL);
        m[reg::ID] = id;
        m[reg::BAUD] = 0;
        m[reg::RETURN_DELAY] = 250; // 500 µs, as LeRobot's configure_motors notes
        m[reg::STATUS_LEVEL] = 1;
        put16(m, reg::MIN_LIMIT, 0);
        put16(m, reg::MAX_LIMIT, 4095);
        m[reg::MAX_TEMP] = 70;
        m[reg::MAX_VOLT] = 140;
        m[reg::MIN_VOLT] = 45;
        put16(m, reg::MAX_TORQUE, 1000);
        m[reg::PHASE] = 12;
        m[reg::P] = 32;
        m[reg::D] = 32;
        m[reg::I] = 0;
        put16(m, reg::PROTECTION_CURRENT, 500);
        put16(m, reg::HOMING, 0);
        m[reg::MODE] = 0;
        m[reg::PROTECTIVE_TORQUE] = 20;
        m[reg::PROTECTION_TIME] = 200;
        m[reg::OVERLOAD_TORQUE] = 80;
    }

    /// What LeRobot's connect writes to EEPROM (`configure_motors` and the SO-101
    /// follower's `configure`), kept in flash.
    fn lerobot_configure(&mut self, gripper: bool) {
        let m = &mut self.mem;
        m[reg::RETURN_DELAY] = 0;
        m[reg::P] = 16;
        m[reg::I] = 0;
        m[reg::D] = 32;
        if gripper {
            put16(m, reg::MAX_TORQUE, 500);
            put16(m, reg::PROTECTION_CURRENT, 250);
            m[reg::OVERLOAD_TORQUE] = 25;
        }
        self.flash.copy_from_slice(&self.mem[..reg::EEPROM_END]);
        self.power_on();
    }

    /// Power-on: EEPROM from flash, RAM to its defaults, the turn count to zero and
    /// the goal to where the shaft is.
    fn power_on(&mut self) {
        self.mem[..reg::EEPROM_END].copy_from_slice(&self.flash);
        self.mem[reg::EEPROM_END..].fill(0);
        self.zero_turns();
        self.mem[reg::LOCK] = 1;
        let cap = get16(&self.mem, reg::MAX_TORQUE);
        put16(&mut self.mem, reg::TORQUE_LIMIT, cap);
        let p = self.present();
        put16(&mut self.mem, reg::GOAL, sm_encode(p, 15));
        self.omega = 0.0;
        self.load = 0.0;
        self.at_cap_s = 0.0;
        self.overloaded = false;
        self.overheated = false;
        self.refresh();
    }

    fn id(&self) -> u8 {
        self.mem[reg::ID]
    }

    fn baud(&self) -> u32 {
        BAUDS
            .get(usize::from(self.mem[reg::BAUD]))
            .copied()
            .unwrap_or(0)
    }

    fn floor_theta(&self) -> i64 {
        self.theta.floor() as i64
    }

    fn homing(&self) -> i64 {
        sm_decode(get16(&self.mem, reg::HOMING), 11)
    }

    /// The encoder less the homing offset, one turn: what the firmware tracks.
    fn homed(&self) -> i64 {
        (self.floor_theta() - self.homing()).rem_euclid(STEPS)
    }

    /// The firmware's turn tracking: a jump of the homed position by nearly a turn
    /// between two reads is a wrap. Run after every move and every register write.
    fn track_turns(&mut self) {
        let h = self.homed();
        let d = h - self.last_homed;
        if d > WRAP_THRESHOLD {
            self.revs -= 1;
        } else if d < -WRAP_THRESHOLD {
            self.revs += 1;
        }
        self.last_homed = h;
    }

    /// RESET, a mode change or power-on: the multi-turn position becomes the
    /// one-turn one.
    fn zero_turns(&mut self) {
        self.revs = 0;
        self.last_homed = self.homed();
    }

    /// What the position controller compares the goal with: the homed position plus
    /// the turns counted.
    fn extended(&self) -> i64 {
        self.last_homed + self.revs * STEPS
    }

    /// `Present_Position`: one turn, unless `Phase` bit 4 asks for the multi-turn value.
    fn present(&self) -> i64 {
        if self.mem[reg::PHASE] & 0x10 != 0 {
            self.extended()
        } else {
            self.last_homed
        }
    }

    fn turns(&self) -> i64 {
        self.revs
    }

    fn torque_on(&self) -> bool {
        self.mem[reg::TORQUE] != 0
    }

    fn stops(&self) -> (f64, f64) {
        let j = self.joint;
        (
            j.enc_mid + j.lo_deg * STEPS_PER_DEG,
            j.enc_mid + j.hi_deg * STEPS_PER_DEG,
        )
    }

    fn alarms(&self) -> u8 {
        let mut a = 0;
        if self.voltage_dv < self.mem[reg::MIN_VOLT] || self.voltage_dv > self.mem[reg::MAX_VOLT] {
            a |= ALARM_VOLTAGE;
        }
        if self.overheated {
            a |= ALARM_OVERHEAT;
        }
        if self.overloaded {
            a |= ALARM_OVERLOAD;
        }
        a
    }

    /// The read-only registers, from the shaft.
    fn refresh(&mut self) {
        let p = self.present();
        put16(&mut self.mem, reg::POSITION, sm_encode(p, 15));
        put16(
            &mut self.mem,
            reg::SPEED,
            sm_encode(self.omega.round() as i64, 15),
        );
        put16(
            &mut self.mem,
            reg::LOAD,
            sm_encode(self.load.round() as i64, 10),
        );
        self.mem[reg::VOLTAGE] = self.voltage_dv;
        self.mem[reg::TEMPERATURE] = self.temperature.round().clamp(0.0, 255.0) as u8;
        self.mem[reg::STATUS] = self.alarms();
        self.mem[reg::MOVING] = u8::from(self.omega.abs() > 5.0);
        put16(
            &mut self.mem,
            reg::CURRENT,
            (self.load.abs() * 0.4).round() as u16,
        );
    }

    fn write_byte(&mut self, addr: usize, b: u8) {
        match addr {
            // model and firmware are read-only
            reg::ID..reg::EEPROM_END => {
                if addr == reg::MODE && self.mem[addr] != b {
                    // a change of operating mode clears the turn count (#5324)
                    self.zero_turns();
                }
                self.mem[addr] = b;
                if self.mem[reg::LOCK] == 0 {
                    self.flash[addr] = b;
                }
            }
            reg::TORQUE => {
                self.mem[addr] = u8::from(b != 0);
                if b == 0 {
                    self.torque_offs += 1;
                    self.overloaded = false;
                    self.at_cap_s = 0.0;
                }
            }
            41..=reg::LOCK | reg::MAX_ACCEL => self.mem[addr] = b,
            // present values and unused addresses: ignored
            _ => {}
        }
    }

    /// Execute one instruction; the answer's error byte and parameters, or `None`
    /// when the servo does not answer it.
    fn execute(&mut self, ins: u8, params: &[u8]) -> Option<(u8, Vec<u8>)> {
        let answers_all = self.mem[reg::STATUS_LEVEL] != 0;
        match ins {
            PING => Some((self.alarms(), Vec::new())),
            READ => {
                let (addr, len) = match params {
                    [a, l, ..] => (usize::from(*a), usize::from(*l)),
                    _ => return Some((self.alarms(), Vec::new())),
                };
                // an answer's length byte (parameters + 2) caps a read at 253 bytes
                if len > 253 || addr + len > self.mem.len() {
                    return Some((self.alarms(), Vec::new()));
                }
                self.refresh();
                Some((self.alarms(), self.mem[addr..addr + len].to_vec()))
            }
            WRITE => {
                let Some((&addr, data)) = params.split_first() else {
                    return Some((self.alarms(), Vec::new()));
                };
                for (i, b) in data.iter().enumerate() {
                    if let Some(a) = usize::from(addr).checked_add(i).filter(|a| *a < 256) {
                        self.write_byte(a, *b);
                    }
                }
                // a new homing offset moves the homed position: the firmware's turn
                // tracking sees the jump at its next read
                self.track_turns();
                // a goal in position (or step) mode turns the torque on: the
                // reverse-engineered firmware's pid_compute sets torque_enable on
                // every goal update in those modes
                let goal = reg::GOAL..reg::GOAL + 2;
                let written = usize::from(addr)..usize::from(addr) + data.len();
                if written.start < goal.end
                    && goal.start < written.end
                    && matches!(self.mem[reg::MODE], 0 | 3)
                {
                    self.mem[reg::TORQUE] = 1;
                }
                answers_all.then(|| (self.alarms(), Vec::new()))
            }
            FACTORY_RESET => {
                let id = self.id();
                self.factory_eeprom(id);
                self.flash.copy_from_slice(&self.mem[..reg::EEPROM_END]);
                // the operating mode and the offset go back to the factory's: as
                // after any reset, no turns
                self.zero_turns();
                answers_all.then(|| (self.alarms(), Vec::new()))
            }
            REBOOT => {
                let a = answers_all.then(|| (self.alarms(), Vec::new()));
                self.power_on();
                a
            }
            RESET_TURNS => {
                // as the firmware's encoder_home_reset: the turns AND the torque
                self.zero_turns();
                if self.mem[reg::TORQUE] != 0 {
                    self.torque_offs += 1;
                }
                self.mem[reg::TORQUE] = 0;
                answers_all.then(|| (self.alarms(), Vec::new()))
            }
            _ => Some((self.alarms(), Vec::new())),
        }
    }

    fn step(&mut self, dt: f64) {
        if !self.plugged {
            self.omega = 0.0;
            self.load = 0.0;
            return;
        }
        // a whole number of equal substeps, none longer than SUBSTEP
        let n = (dt / SUBSTEP).ceil().max(1.0) as u64;
        let h = dt / n as f64;
        for _ in 0..n {
            self.substep(h);
        }
        self.refresh();
    }

    fn substep(&mut self, h: f64) {
        let (lo, hi) = self.stops();
        let cap_reg =
            f64::from(get16(&self.mem, reg::TORQUE_LIMIT).min(get16(&self.mem, reg::MAX_TORQUE)));
        let cap = if self.overloaded {
            cap_reg.min(10.0 * f64::from(self.mem[reg::OVERLOAD_TORQUE]))
        } else {
            cap_reg
        };
        // an overheated servo, or one allowed no torque, does not drive
        let driven =
            self.torque_on() && self.mem[reg::MODE] == 0 && !self.overheated && cap_reg > 0.0;
        let mut push = 0.0;
        if driven {
            let min = i64::from(get16(&self.mem, reg::MIN_LIMIT));
            let max = i64::from(get16(&self.mem, reg::MAX_LIMIT));
            let mut goal = sm_decode(get16(&self.mem, reg::GOAL), 15);
            if max > min {
                goal = goal.clamp(min, max);
            }
            let err = (goal - self.extended()) as f64;
            let speed = sm_decode(get16(&self.mem, reg::GOAL_SPEED), 15).abs() as f64;
            let vmax = if speed > 0.0 {
                speed.min(MAX_SPEED)
            } else {
                3000.0
            };
            let accel = f64::from(self.mem[reg::ACCEL]) * 100.0;
            let amax = if accel > 0.0 { accel } else { 60_000.0 };
            let v_des = (err * 40.0).clamp(-vmax, vmax);
            self.omega += (v_des - self.omega).clamp(-amax * h, amax * h);
            self.load = (err * 4.0).clamp(-cap, cap);
            push = err.signum();
        } else {
            self.load = 0.0;
            self.omega = match self.hand {
                Some((target, speed)) => ((target - self.theta) / h).clamp(-speed, speed),
                None => 0.0,
            };
        }
        let free = self.theta + self.omega * h;
        let theta = free.clamp(lo, hi);
        if theta != free {
            // into a mechanical stop: it stops there, and a driven servo pushes at its cap
            self.omega = 0.0;
            if driven {
                self.load = push * cap;
            }
        }
        // a thing in its way: it stops there too, but pushes as hard as the way to
        // its goal says (P alone, no I: LeRobot's settings)
        self.theta = match self.thing {
            Some(at) if theta < at => {
                self.omega = 0.0;
                at.min(hi)
            }
            _ => theta,
        };
        self.track_turns();
        // overload: at the cap for longer than the protection time (10 ms units)
        if driven && self.load.abs() >= 0.95 * cap && cap > 0.0 {
            self.at_cap_s += h;
            if self.at_cap_s >= f64::from(self.mem[reg::PROTECTION_TIME]) * 0.01 {
                self.overloaded = true;
            }
        } else {
            self.at_cap_s = 0.0;
        }
        // a coarse thermal model: heats with load squared, cools toward 25 °C
        self.temperature +=
            h * ((self.load / 1000.0).powi(2) * 1.5 - (self.temperature - 25.0) * 0.01);
        self.check_heat();
    }

    /// Overheating cuts the torque; the alarm clears 5 °C below the limit.
    fn check_heat(&mut self) {
        let max_t = f64::from(self.mem[reg::MAX_TEMP]);
        if !self.overheated && self.temperature >= max_t {
            self.overheated = true;
            self.mem[reg::TORQUE] = 0;
        } else if self.overheated && self.temperature < max_t - 5.0 {
            self.overheated = false;
        }
    }
}

/// What crossed the virtual wire.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WireStats {
    /// Instruction packets received.
    pub instructions: u64,
    /// Status packets sent.
    pub answers: u64,
    /// Answers sent corrupted (injected, or colliding duplicate ids).
    pub corrupted: u64,
    /// Instruction packets dropped for a bad checksum.
    pub dropped: u64,
    /// Write and sync-write packets received, whoever they reached.
    pub writes: u64,
}

#[derive(Debug)]
struct World {
    servos: Vec<Servo>,
    /// The next N answers go out with a bad checksum.
    corrupt_next: u32,
    /// Answers let through before `corrupt_next` starts.
    corrupt_skip: u32,
    stats: WireStats,
}

impl World {
    /// Servos that hear `id` at `baud`, in slot order.
    fn listening(&self, id: u8, baud: u32) -> Vec<usize> {
        (0..self.servos.len())
            .filter(|&i| {
                let s = &self.servos[i];
                s.plugged && !s.mute && s.baud() == baud && (id == BROADCAST || s.id() == id)
            })
            .collect()
    }

    fn emit(&mut self, out: &mut Vec<u8>, id: u8, err: u8, params: &[u8], collide: bool) {
        let mut p = status_packet(id, err, params);
        let corrupt = if self.corrupt_skip > 0 {
            self.corrupt_skip -= 1;
            false
        } else {
            self.corrupt_next > 0
        };
        if collide || corrupt {
            if !collide {
                self.corrupt_next -= 1;
            }
            let last = p.len() - 1;
            p[last] ^= 0x5A;
            self.stats.corrupted += 1;
        }
        self.stats.answers += 1;
        out.extend_from_slice(&p);
    }

    fn handle(&mut self, pkt: &[u8], baud: u32) -> Vec<u8> {
        self.stats.instructions += 1;
        let mut out = Vec::new();
        let n = pkt.len();
        if checksum(&pkt[2..n - 1]) != pkt[n - 1] {
            self.stats.dropped += 1;
            return out;
        }
        let (id, ins, params) = (pkt[2], pkt[4], &pkt[5..n - 1]);
        if matches!(ins, WRITE | SYNC_WRITE) {
            self.stats.writes += 1;
        }
        match ins {
            SYNC_READ => {
                let [addr, len, ids @ ..] = params else {
                    return out;
                };
                for &sid in ids {
                    let who = self.listening(sid, baud);
                    if who.is_empty() || sid == BROADCAST {
                        continue;
                    }
                    let mut answer = (0, Vec::new());
                    for &i in &who {
                        if let Some(a) = self.servos[i].execute(READ, &[*addr, *len]) {
                            answer = a;
                        }
                    }
                    self.emit(&mut out, sid, answer.0, &answer.1, who.len() > 1);
                }
            }
            SYNC_WRITE => {
                let [addr, len, rest @ ..] = params else {
                    return out;
                };
                let len = usize::from(*len);
                for chunk in rest.chunks(len + 1) {
                    if chunk.len() != len + 1 {
                        break;
                    }
                    let mut wp = vec![*addr];
                    wp.extend_from_slice(&chunk[1..]);
                    for i in self.listening(chunk[0], baud) {
                        let s = &mut self.servos[i];
                        if s.miss_sync > 0 {
                            s.miss_sync -= 1;
                            continue;
                        }
                        let _ = s.execute(WRITE, &wp);
                    }
                }
            }
            _ => {
                let who = self.listening(id, baud);
                let mut answers: Vec<(u8, u8, Vec<u8>)> = Vec::new();
                for &i in &who {
                    // answered from the id it was addressed by: a write that changes
                    // the id is answered from the old one (as rustypot expects)
                    let sid = self.servos[i].id();
                    if let Some((err, ps)) = self.servos[i].execute(ins, params) {
                        answers.push((sid, err, ps));
                    }
                }
                if id == BROADCAST {
                    // only a broadcast ping is answered, each servo in id order
                    if ins == PING {
                        answers.sort_by_key(|a| a.0);
                        let mut k = 0;
                        while k < answers.len() {
                            let same = answers[k..]
                                .iter()
                                .take_while(|a| a.0 == answers[k].0)
                                .count();
                            let (aid, err, ps) = answers[k].clone();
                            self.emit(&mut out, aid, err, &ps, same > 1);
                            k += same;
                        }
                    }
                } else if let Some((aid, err, ps)) = answers.first().cloned() {
                    self.emit(&mut out, aid, err, &ps, answers.len() > 1);
                }
            }
        }
        out
    }
}

fn lock(w: &Mutex<World>) -> MutexGuard<'_, World> {
    w.lock().unwrap_or_else(|e| e.into_inner())
}

/// A ground-truth view of one virtual servo, for tests and the app's "what is it
/// really doing" panel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ServoSnapshot {
    pub id: u8,
    pub plugged: bool,
    pub torque_on: bool,
    /// `Present_Position` as the servo reports it.
    pub present: i64,
    /// What its position controller uses: `present` plus any retained turn.
    pub extended: i64,
    /// Whole turns the firmware is carrying (#5324): 0 on a clean servo.
    pub turns: i64,
    pub homing_offset: i64,
    pub goal: i64,
    pub min_limit: i64,
    pub max_limit: i64,
    pub lock: bool,
    /// Signed load, per mille of the maximum torque.
    pub load: f64,
    pub temperature_c: f64,
    pub overloaded: bool,
    pub overheated: bool,
    /// The joint's true angle from its mechanical middle, degrees.
    pub joint_deg: f64,
    /// Times its torque went off by a write so far (0 to its flag, or a
    /// RESET): each one left the joint limp.
    pub torque_offs: u64,
}

/// The virtual SO-101 (or any set of virtual STS3215 servos). Cheap to clone: every
/// clone and every [`VirtualPort`] from it share the same servos.
#[derive(Clone, Debug)]
pub struct VirtualArm {
    world: Arc<Mutex<World>>,
}

impl VirtualArm {
    /// A virtual SO-101 as LeRobot leaves it after motor setup and a first connect:
    /// ids 1–6 at 1 Mbaud, LeRobot's settings written (P 16, I 0, D 32, return
    /// delay 0; the gripper's torque 500, protection current 250, overload torque
    /// 25), not calibrated (homing offsets 0, limits 0–4095), resting at the middle
    /// of every joint. The shoulder lift's horn sits where its travel crosses the encoder's
    /// zero, as happens on real arms. Slot order is id order: shoulder_pan,
    /// shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.
    pub fn so101() -> Self {
        Self::so101_with([
            (2100.0, -115.0, 115.0),
            (3900.0, -105.0, 105.0),
            (1500.0, -100.0, 100.0),
            (2600.0, -100.0, 100.0),
            (2048.0, -170.0, 170.0),
            (1800.0, -55.0, 55.0),
        ])
    }

    /// Another SO-101, to lead [`so101`](Self::so101): built with its horns and
    /// stops elsewhere, and a trigger that turns less than a gripper, as a real
    /// leader's. Neither its encoders nor its angles are the other arm's: only
    /// through both calibrations does one's pose become the other's.
    pub fn so101_leader() -> Self {
        Self::so101_with([
            (1700.0, -110.0, 100.0),
            (400.0, -96.0, 108.0),
            (2500.0, -92.0, 104.0),
            (900.0, -104.0, 94.0),
            (1200.0, -170.0, 170.0),
            (2900.0, -20.0, 32.0),
        ])
    }

    /// Joints in id order: the horn's count at the middle, and the stops, degrees.
    fn so101_with(joints: [(f64, f64, f64); 6]) -> Self {
        let servos = joints
            .iter()
            .enumerate()
            .map(|(i, &(enc_mid, lo_deg, hi_deg))| {
                let mut s = Servo::new(
                    (i + 1) as u8,
                    Joint {
                        enc_mid,
                        lo_deg,
                        hi_deg,
                    },
                );
                s.lerobot_configure(i == 5);
                s
            })
            .collect();
        Self::from_servos(servos)
    }

    /// A fresh kit: `n` factory servos, all id 1, none powered yet. Plug them one at a
    /// time with [`set_plugged`](Self::set_plugged), as a motor setup asks.
    pub fn fresh_kit(n: usize) -> Self {
        let servos = (0..n)
            .map(|i| {
                let mut s = Servo::new(
                    1,
                    Joint {
                        enc_mid: 1000.0 + 300.0 * i as f64,
                        lo_deg: -90.0,
                        hi_deg: 90.0,
                    },
                );
                s.plugged = false;
                s
            })
            .collect();
        Self::from_servos(servos)
    }

    fn from_servos(servos: Vec<Servo>) -> Self {
        VirtualArm {
            world: Arc::new(Mutex::new(World {
                servos,
                corrupt_next: 0,
                corrupt_skip: 0,
                stats: WireStats::default(),
            })),
        }
    }

    /// A serial port onto this arm's bus, at 1 Mbaud.
    pub fn port(&self) -> VirtualPort {
        VirtualPort {
            world: Arc::clone(&self.world),
            bufs: RefCell::default(),
            baud: BAUDS[0],
            timeout: Duration::from_millis(10),
        }
    }

    pub fn servo_count(&self) -> usize {
        lock(&self.world).servos.len()
    }

    /// Advance every servo by `dt` seconds.
    pub fn step(&self, dt: f64) {
        if !(dt.is_finite() && dt > 0.0) {
            return;
        }
        for s in &mut lock(&self.world).servos {
            s.step(dt);
        }
    }

    /// Move joint `slot` by hand toward `deg` degrees from its mechanical middle, at
    /// `deg_per_s`. A joint whose torque is on does not give way.
    pub fn hand_to(&self, slot: usize, deg: f64, deg_per_s: f64) {
        let mut w = lock(&self.world);
        let s = &mut w.servos[slot];
        let target = s.joint.enc_mid + deg * STEPS_PER_DEG;
        s.hand = Some((target, (deg_per_s.abs() * STEPS_PER_DEG).min(MAX_SPEED)));
    }

    /// Let go of joint `slot`.
    pub fn let_go(&self, slot: usize) {
        lock(&self.world).servos[slot].hand = None;
    }

    /// Move a joint's mechanical stops, in degrees from its middle: e.g. a joint
    /// whose travel is not symmetric about the middle, as some real ones are.
    pub fn set_stops(&self, slot: usize, lo_deg: f64, hi_deg: f64) {
        let mut w = lock(&self.world);
        let j = &mut w.servos[slot].joint;
        j.lo_deg = lo_deg;
        j.hi_deg = hi_deg;
    }

    /// Put something in the way of joint `slot`: it goes no lower than `deg` from
    /// its middle (`None`: taken away). For a gripper, a thing between the jaws.
    /// Unlike at a mechanical stop, where the servo is taken to push at its cap
    /// (the worst case), it pushes in proportion to the way left to its goal, as
    /// one with no integral term should. How hard a real one pushes for how much
    /// way has not been measured.
    pub fn put_in_the_way(&self, slot: usize, deg: Option<f64>) {
        let mut w = lock(&self.world);
        let s = &mut w.servos[slot];
        s.thing = deg.map(|d| s.joint.enc_mid + d * STEPS_PER_DEG);
    }

    /// Ground truth: joint `slot`'s angle from its mechanical middle, degrees.
    pub fn joint_deg(&self, slot: usize) -> f64 {
        let w = lock(&self.world);
        let s = &w.servos[slot];
        (s.theta - s.joint.enc_mid) / STEPS_PER_DEG
    }

    pub fn snapshot(&self, slot: usize) -> ServoSnapshot {
        let w = lock(&self.world);
        let s = &w.servos[slot];
        ServoSnapshot {
            id: s.id(),
            plugged: s.plugged,
            torque_on: s.torque_on(),
            present: s.present(),
            extended: s.extended(),
            turns: s.turns(),
            homing_offset: s.homing(),
            goal: sm_decode(get16(&s.mem, reg::GOAL), 15),
            min_limit: i64::from(get16(&s.mem, reg::MIN_LIMIT)),
            max_limit: i64::from(get16(&s.mem, reg::MAX_LIMIT)),
            lock: s.mem[reg::LOCK] != 0,
            load: s.load,
            temperature_c: s.temperature,
            overloaded: s.overloaded,
            overheated: s.overheated,
            joint_deg: (s.theta - s.joint.enc_mid) / STEPS_PER_DEG,
            torque_offs: s.torque_offs,
        }
    }

    /// Cut and restore the power of every servo: unsaved EEPROM writes are lost,
    /// the torque goes off and the turn counts clear.
    pub fn power_cycle(&self) {
        for s in &mut lock(&self.world).servos {
            if s.plugged {
                s.power_on();
            }
        }
    }

    /// Power servo `slot` and put it on the bus (it boots), or take it off.
    pub fn set_plugged(&self, slot: usize, plugged: bool) {
        let mut w = lock(&self.world);
        let s = &mut w.servos[slot];
        if plugged && !s.plugged {
            s.plugged = true;
            s.power_on();
        } else if !plugged {
            s.plugged = false;
        }
    }

    /// Servo `slot` stays powered but neither hears nor answers.
    pub fn set_mute(&self, slot: usize, mute: bool) {
        lock(&self.world).servos[slot].mute = mute;
    }

    /// Make servo `slot` another model: its model number, in ROM, as if a servo of
    /// another kind were plugged in its place.
    pub fn set_model(&self, slot: usize, model: u16) {
        let mut w = lock(&self.world);
        let s = &mut w.servos[slot];
        put16(&mut s.flash, reg::MODEL, model);
        put16(&mut s.mem, reg::MODEL, model);
    }

    /// Servo `slot`'s supply voltage.
    pub fn set_voltage(&self, slot: usize, volts: f64) {
        let mut w = lock(&self.world);
        let s = &mut w.servos[slot];
        s.voltage_dv = (volts * 10.0).round().clamp(0.0, 255.0) as u8;
        s.refresh();
    }

    /// Servo `slot`'s temperature, °C.
    pub fn set_temperature(&self, slot: usize, celsius: f64) {
        let mut w = lock(&self.world);
        let s = &mut w.servos[slot];
        s.temperature = celsius;
        s.check_heat();
        s.refresh();
    }

    /// The next `n` answers on the bus go out with a bad checksum.
    /// Servo `slot` misses the next `n` sync writes addressed to it, as noise on
    /// the line would make it: nothing answers a sync write, so nobody notices.
    pub fn miss_sync_writes(&self, slot: usize, n: u32) {
        lock(&self.world).servos[slot].miss_sync = n;
    }

    pub fn corrupt_next(&self, n: u32) {
        self.corrupt_after(0, n);
    }

    /// Let `skip` answers through, then corrupt the `n` after them.
    pub fn corrupt_after(&self, skip: u32, n: u32) {
        let mut w = lock(&self.world);
        w.corrupt_skip = skip;
        w.corrupt_next = n;
    }

    pub fn stats(&self) -> WireStats {
        lock(&self.world).stats
    }
}

/// Bytes a port holds unread before further answers are lost, as a USB serial
/// adapter's receive buffer overruns.
const RX_CAPACITY: usize = 4096;

#[derive(Debug, Default)]
struct PortBufs {
    out: VecDeque<u8>,
    pending: Vec<u8>,
}

/// A serial port onto a [`VirtualArm`]. Instruction packets written to it are
/// executed at once; the answers wait to be read. A read with nothing waiting fails
/// at once with `TimedOut`, as a real port does after its timeout.
#[derive(Debug)]
pub struct VirtualPort {
    world: Arc<Mutex<World>>,
    /// Answers not read yet, and a partial instruction. In a `RefCell` because
    /// `SerialPort::clear` takes `&self`.
    bufs: RefCell<PortBufs>,
    baud: u32,
    timeout: Duration,
}

impl io::Write for VirtualPort {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let PortBufs { out, pending } = self.bufs.get_mut();
        pending.extend_from_slice(buf);
        // parse with a cursor and drop what was consumed once, at the end: linear in
        // the bytes written, whatever they are
        let mut pos = 0;
        loop {
            // resynchronise on the next FF FF header
            match pending[pos..].windows(2).position(|w| w == [0xFF, 0xFF]) {
                Some(i) => pos += i,
                None => {
                    // a lone trailing FF may be the first half of the next header
                    let keep = usize::from(pending.len() > pos && pending.last() == Some(&0xFF));
                    pos = pending.len() - keep;
                    break;
                }
            }
            if pending.len() - pos < 4 {
                break;
            }
            // FF is not an id: an extra FF before the header's id is skipped
            if pending[pos + 2] == 0xFF {
                pos += 1;
                continue;
            }
            let total = 4 + usize::from(pending[pos + 3]);
            if total < 6 {
                pos += 2;
                continue;
            }
            if pending.len() - pos < total {
                break;
            }
            let answer = lock(&self.world).handle(&pending[pos..pos + total], self.baud);
            pos += total;
            let room = RX_CAPACITY.saturating_sub(out.len());
            out.extend(answer.into_iter().take(room));
        }
        pending.drain(..pos);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl io::Read for VirtualPort {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let out = &mut self.bufs.get_mut().out;
        if out.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "no answer on the virtual bus",
            ));
        }
        let n = buf.len().min(out.len());
        for (dst, src) in buf.iter_mut().zip(out.drain(..n)) {
            *dst = src;
        }
        Ok(n)
    }
}

impl serialport::SerialPort for VirtualPort {
    fn name(&self) -> Option<String> {
        Some("virtual SO-101".into())
    }
    fn baud_rate(&self) -> serialport::Result<u32> {
        Ok(self.baud)
    }
    fn data_bits(&self) -> serialport::Result<serialport::DataBits> {
        Ok(serialport::DataBits::Eight)
    }
    fn flow_control(&self) -> serialport::Result<serialport::FlowControl> {
        Ok(serialport::FlowControl::None)
    }
    fn parity(&self) -> serialport::Result<serialport::Parity> {
        Ok(serialport::Parity::None)
    }
    fn stop_bits(&self) -> serialport::Result<serialport::StopBits> {
        Ok(serialport::StopBits::One)
    }
    fn timeout(&self) -> Duration {
        self.timeout
    }
    fn set_baud_rate(&mut self, baud_rate: u32) -> serialport::Result<()> {
        self.baud = baud_rate;
        Ok(())
    }
    fn set_data_bits(&mut self, _: serialport::DataBits) -> serialport::Result<()> {
        Ok(())
    }
    fn set_flow_control(&mut self, _: serialport::FlowControl) -> serialport::Result<()> {
        Ok(())
    }
    fn set_parity(&mut self, _: serialport::Parity) -> serialport::Result<()> {
        Ok(())
    }
    fn set_stop_bits(&mut self, _: serialport::StopBits) -> serialport::Result<()> {
        Ok(())
    }
    fn set_timeout(&mut self, timeout: Duration) -> serialport::Result<()> {
        self.timeout = timeout;
        Ok(())
    }
    fn write_request_to_send(&mut self, _: bool) -> serialport::Result<()> {
        Ok(())
    }
    fn write_data_terminal_ready(&mut self, _: bool) -> serialport::Result<()> {
        Ok(())
    }
    fn read_clear_to_send(&mut self) -> serialport::Result<bool> {
        Ok(true)
    }
    fn read_data_set_ready(&mut self) -> serialport::Result<bool> {
        Ok(true)
    }
    fn read_ring_indicator(&mut self) -> serialport::Result<bool> {
        Ok(false)
    }
    fn read_carrier_detect(&mut self) -> serialport::Result<bool> {
        Ok(true)
    }
    fn bytes_to_read(&self) -> serialport::Result<u32> {
        Ok(self.bufs.borrow().out.len() as u32)
    }
    fn bytes_to_write(&self) -> serialport::Result<u32> {
        Ok(0)
    }
    fn clear(&self, which: serialport::ClearBuffer) -> serialport::Result<()> {
        use serialport::ClearBuffer::{All, Input, Output};
        let mut b = self.bufs.borrow_mut();
        if matches!(which, Input | All) {
            b.out.clear();
        }
        if matches!(which, Output | All) {
            b.pending.clear();
        }
        Ok(())
    }
    fn try_clone(&self) -> serialport::Result<Box<dyn serialport::SerialPort>> {
        Ok(Box::new(VirtualPort {
            world: Arc::clone(&self.world),
            bufs: RefCell::default(),
            baud: self.baud,
            timeout: self.timeout,
        }))
    }
    fn set_break(&self) -> serialport::Result<()> {
        Ok(())
    }
    fn clear_break(&self) -> serialport::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    fn roundtrip(port: &mut VirtualPort, tx: &[u8]) -> Vec<u8> {
        port.write_all(tx).unwrap();
        let mut rx = vec![0u8; port.bufs.get_mut().out.len()];
        if !rx.is_empty() {
            port.read_exact(&mut rx).unwrap();
        }
        rx
    }

    // A thing held is pushed on by how far the goal is past it; a mechanical stop
    // at the cap, and that trips the overload alarm.
    #[test]
    fn a_thing_is_pushed_on_by_the_way_to_the_goal() {
        let run = |thing: bool| {
            let arm = VirtualArm::so101();
            let mut bus = crate::backends::feetech::FeetechBus::virtual_so101(&arm);
            bus.set_torque(true).unwrap();
            let at = arm.snapshot(5).present;
            if thing {
                arm.put_in_the_way(5, Some(arm.joint_deg(5)));
            } else {
                arm.set_stops(5, arm.joint_deg(5), 60.0);
            }
            bus.write_register(6, "goal_position", at - 50).unwrap();
            arm.step(5.0);
            arm.snapshot(5)
        };
        let held = run(true);
        assert!((-204.0..=-196.0).contains(&held.load), "{held:?}");
        assert!(!held.overloaded);
        assert!(run(false).overloaded);
    }

    // Anchors captured on a physical STS3215 (LeRobot issue #5324's packet journal,
    // shoulder_lift = id 2), not written by us: RESET (0x0A) and its answer.
    #[test]
    fn answers_reset_like_the_captured_sts3215() {
        let arm = VirtualArm::so101();
        let mut port = arm.port();
        assert_eq!(
            roundtrip(&mut port, &[0xff, 0xff, 0x02, 0x02, 0x0a, 0xf1]),
            [0xff, 0xff, 0x02, 0x02, 0x00, 0xfb]
        );
    }

    // Same journal: READ 87 bytes from address 0 is answered with a 0x59-long packet
    // whose bytes 56-57 are Present_Position.
    #[test]
    fn answers_the_captured_full_table_read() {
        let arm = VirtualArm::so101();
        let mut port = arm.port();
        let rx = roundtrip(&mut port, &[0xff, 0xff, 0x02, 0x04, 0x02, 0x00, 0x57, 0xa0]);
        assert_eq!(&rx[..5], &[0xff, 0xff, 0x02, 0x59, 0x00]);
        assert_eq!(rx.len(), 4 + 0x59);
        let present = sm_decode(u16::from_le_bytes([rx[5 + 56], rx[5 + 57]]), 15);
        assert_eq!(present, arm.snapshot(1).present);
        assert_eq!(
            present, 3900,
            "uncalibrated: present = the horn's encoder count"
        );
    }

    #[test]
    fn sign_magnitude_matches_the_issue_numbers() {
        // #5324: Present_Position 0x1815 = 6165 and 0x0816 = 2070 (bit 15 clear)
        assert_eq!(sm_decode(0x1815, 15), 6165);
        assert_eq!(sm_decode(0x0816, 15), 2070);
        // a homing offset of -1772 has bit 11 set
        assert_eq!(sm_encode(-1772, 11), 0x0800 | 1772);
        assert_eq!(sm_decode(sm_encode(-1772, 11), 11), -1772);
    }

    #[test]
    fn drops_a_packet_with_a_bad_checksum() {
        let arm = VirtualArm::so101();
        let mut port = arm.port();
        assert!(roundtrip(&mut port, &[0xff, 0xff, 0x01, 0x02, 0x01, 0x00]).is_empty());
        assert_eq!(arm.stats().dropped, 1);
        // and resynchronises on the next header after garbage
        assert_eq!(
            roundtrip(&mut port, &[0x13, 0x37, 0xff, 0xff, 0x01, 0x02, 0x01, 0xfb]).len(),
            6
        );
    }

    #[test]
    fn a_hand_crossing_the_encoder_zero_leaves_a_turn() {
        let arm = VirtualArm::so101();
        assert_eq!(arm.snapshot(1).turns, 0);
        // shoulder_lift's horn is at 3900 at the joint's middle: +20° crosses 4095 -> 0
        arm.hand_to(1, 20.0, 60.0);
        arm.step(1.0);
        let s = arm.snapshot(1);
        assert!((s.joint_deg - 20.0).abs() < 0.2, "{}", s.joint_deg);
        assert_eq!(s.turns, 1);
        assert!(s.present < 4096 && s.extended == s.present + 4096);
        // RESET clears it; the reading does not move
        let mut port = arm.port();
        roundtrip(&mut port, &[0xff, 0xff, 0x02, 0x02, 0x0a, 0xf1]);
        let r = arm.snapshot(1);
        assert_eq!((r.turns, r.present, r.extended), (0, s.present, s.present));
    }

    #[test]
    fn eeprom_writes_under_lock_do_not_survive_a_power_cycle() {
        let arm = VirtualArm::so101();
        let mut port = arm.port();
        // write Homing_Offset = 100 to id 1 with the lock closed (its power-on state)
        let mut pkt = vec![0xff, 0xff, 0x01, 0x05, 0x03, 31, 100, 0];
        pkt.push(checksum(&pkt[2..]));
        roundtrip(&mut port, &pkt);
        assert_eq!(arm.snapshot(0).homing_offset, 100);
        arm.power_cycle();
        assert_eq!(arm.snapshot(0).homing_offset, 0);
        // open the lock, write again: it survives
        let mut unlock = vec![0xff, 0xff, 0x01, 0x04, 0x03, 55, 0];
        unlock.push(checksum(&unlock[2..]));
        roundtrip(&mut port, &unlock);
        roundtrip(&mut port, &pkt);
        arm.power_cycle();
        assert_eq!(arm.snapshot(0).homing_offset, 100);
    }

    #[test]
    fn duplicate_ids_collide() {
        let kit = VirtualArm::fresh_kit(2);
        kit.set_plugged(0, true);
        kit.set_plugged(1, true);
        let mut port = kit.port();
        let rx = roundtrip(&mut port, &[0xff, 0xff, 0x01, 0x02, 0x01, 0xfb]);
        assert_eq!(rx.len(), 6);
        assert_ne!(
            checksum(&rx[2..5]),
            rx[5],
            "two id-1 servos answering at once garble the answer"
        );
    }

    fn packet(id: u8, ins: u8, params: &[u8]) -> Vec<u8> {
        let mut p = vec![0xFF, 0xFF, id, params.len() as u8 + 2, ins];
        p.extend_from_slice(params);
        p.push(checksum(&p[2..]));
        p
    }

    #[test]
    fn a_read_too_long_for_one_answer_gets_an_empty_wellformed_answer() {
        let arm = VirtualArm::so101();
        let mut port = arm.port();
        let rx = roundtrip(&mut port, &packet(1, READ, &[0, 254]));
        assert_eq!(rx.len(), 6, "{rx:02x?}");
        assert_eq!(rx[3], 2, "length byte");
        assert_eq!(rx[4], 0, "a Feetech status reports alarms only");
        assert_eq!(rx[5], checksum(&rx[2..5]));
    }

    #[test]
    fn clear_drops_unread_answers_and_a_partial_instruction() {
        use serialport::{ClearBuffer, SerialPort};
        let arm = VirtualArm::so101();
        let mut port = arm.port();
        port.write_all(&packet(1, PING, &[])).unwrap();
        assert_eq!(port.bytes_to_read().unwrap(), 6);
        port.clear(ClearBuffer::Input).unwrap();
        assert_eq!(port.bytes_to_read().unwrap(), 0);
        let ping = packet(1, PING, &[]);
        port.write_all(&ping[..3]).unwrap();
        port.clear(ClearBuffer::Output).unwrap();
        // without the clear, the stale half would swallow the next header
        let rx = roundtrip(&mut port, &packet(2, PING, &[]));
        assert_eq!(&rx[..3], [0xFF, 0xFF, 2]);
    }

    #[test]
    fn unread_answers_are_capped_like_a_receive_buffer() {
        use serialport::SerialPort;
        let arm = VirtualArm::so101();
        let mut port = arm.port();
        let ping = packet(1, PING, &[]);
        for _ in 0..2000 {
            port.write_all(&ping).unwrap();
        }
        assert_eq!(port.bytes_to_read().unwrap() as usize, RX_CAPACITY);
    }

    #[test]
    fn a_flood_of_garbage_is_skipped_in_linear_time() {
        let arm = VirtualArm::so101();
        let mut port = arm.port();
        let mut tx = vec![0x00; 4 << 20];
        tx.push(0xFF); // a lone FF at the end: half a header, kept
        port.write_all(&tx).unwrap();
        let rx = roundtrip(&mut port, &packet(3, PING, &[])[1..]);
        assert_eq!(&rx[..3], [0xFF, 0xFF, 3]);
    }

    #[test]
    fn an_extra_ff_before_a_header_is_skipped() {
        let arm = VirtualArm::so101();
        let mut port = arm.port();
        let mut tx = vec![0xFF];
        tx.extend(packet(1, PING, &[]));
        let rx = roundtrip(&mut port, &tx);
        assert_eq!(&rx[..3], [0xFF, 0xFF, 1]);
    }

    #[test]
    fn a_flood_of_empty_headers_is_skipped_in_linear_time() {
        let arm = VirtualArm::so101();
        let mut port = arm.port();
        let tx: Vec<u8> = [0xFF, 0xFF, 0x00, 0x00].repeat(1 << 20);
        port.write_all(&tx).unwrap();
        let rx = roundtrip(&mut port, &packet(3, PING, &[]));
        assert_eq!(&rx[..3], [0xFF, 0xFF, 3]);
    }

    // The firmware counts turns on its homed position (the reverse-engineered
    // firmware's encoder tracking): a new homing offset keeps the count, and the
    // count changes only when the homed position wraps.
    #[test]
    fn a_new_homing_offset_keeps_the_turn_count() {
        let arm = VirtualArm::so101();
        arm.hand_to(1, 20.0, 60.0); // homing 0: the homed position wraps
        arm.step(1.0);
        assert_eq!(arm.snapshot(1).turns, 1);
        let mut port = arm.port();
        // unlock, then homing offset -2016 (sign-magnitude: bit 11 set)
        roundtrip(&mut port, &packet(2, WRITE, &[reg::LOCK as u8, 0]));
        let h = sm_encode(-2016, 11).to_le_bytes();
        roundtrip(
            &mut port,
            &packet(2, WRITE, &[reg::HOMING as u8, h[0], h[1]]),
        );
        let s = arm.snapshot(1);
        assert_eq!((s.present, s.turns, s.extended), (2047, 1, 2047 + 4096));
    }

    // A hand is not acceleration-limited, so it is what could outrun the turn
    // tracking (a driven joint tops out near 13 steps a substep on this arm).
    #[test]
    fn a_fast_hand_still_counts_its_turn() {
        let arm = VirtualArm::so101();
        arm.hand_to(1, 30.0, 5000.0); // shoulder_lift, homing 0: across the zero
        arm.step(0.5);
        let s = arm.snapshot(1);
        assert_eq!((s.turns, s.extended), (1, 3900 + 341), "{s:?}");
    }
}
