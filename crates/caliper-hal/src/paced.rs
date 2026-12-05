//! Wall-clock-paced runner for real hardware (audit 3e-1).
//!
//! Every other runner steps back to back: fine for a simulation, where a tick
//! IS `dt` of simulated time, but on hardware the rate limiter's `vmax·dt` per
//! tick then becomes `vmax·dt` per bus round-trip — a ramp as fast as the bus
//! answers. [`ControlLoop::run_paced`] issues tick `k+1` no earlier than `dt`
//! after tick `k` was issued, by an injected [`Clock`]. `step` itself stays
//! clock-free, so everything else (and every test) remains deterministic.
//!
//! Overruns: a tick that starts more than `max_late` after its slot means the
//! loop cannot keep up. Below that the next deadline is re-anchored on the
//! actual issue time — never a catch-up burst, which would be the same
//! over-speed bug. Above it the run stops (mode hold) with an "overran"
//! [`Error::Backend`].
//!
//! Cancel (the sink returns `false`) is a STOP here, unlike `run_stream`'s
//! pause: the arm is settled through the normal control law at its measured
//! pose with zero velocity for `settle` seconds, then given the mode's hold.

use crate::control::{ControlLoop, Frame};
use crate::setpoint::{HoldSetpoint, Setpoint};
use crate::{Error, RobotBackend};

/// Monotonic time source for [`ControlLoop::run_paced`]. Seconds from any origin.
pub trait Clock {
    fn now(&mut self) -> f64;
    /// Block until `now() >= t` (return at once if it already is).
    fn sleep_until(&mut self, t: f64);
}

/// The real clock: `std::time::Instant` + `thread::sleep`. The only wall-clock
/// use in the HAL.
pub struct WallClock {
    origin: std::time::Instant,
}

impl WallClock {
    pub fn new() -> Self {
        Self {
            origin: std::time::Instant::now(),
        }
    }
}

impl Default for WallClock {
    fn default() -> Self {
        Self::new()
    }
}

impl Clock for WallClock {
    fn now(&mut self) -> f64 {
        self.origin.elapsed().as_secs_f64()
    }
    fn sleep_until(&mut self, t: f64) {
        let wait = t - self.now();
        if wait > 0.0 {
            std::thread::sleep(std::time::Duration::from_secs_f64(wait));
        }
    }
}

/// Policy of [`ControlLoop::run_paced`].
#[derive(Clone, Copy, Debug)]
pub struct PacedOpts {
    /// A tick starting later than this after its slot (seconds) stops the run
    /// with an "overran" [`Error::Backend`]. `None` = two control periods.
    pub max_late: Option<f64>,
    /// How long (seconds) a cancel settles the arm before the final hold.
    pub settle: f64,
    /// When all `ticks` ran, settle (as on a cancel) and send the mode's hold
    /// (default `true`): otherwise the last command stays in force after the
    /// runner returns — in velocity mode the arm keeps moving, in torque mode
    /// it coasts. Turn off only to chain runs back to back.
    pub hold_at_end: bool,
}

impl Default for PacedOpts {
    fn default() -> Self {
        Self {
            max_late: None,
            settle: 0.5,
            hold_at_end: true,
        }
    }
}

/// What a paced run did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PacedReport {
    /// Ticks of the setpoint executed (the settle ticks are not counted).
    pub ticks: usize,
    /// The sink asked to stop; the arm was settled and held.
    pub cancelled: bool,
    /// Ticks that started after their slot (but within `max_late`).
    pub late_ticks: usize,
    /// Largest lateness seen (seconds).
    pub worst_late: f64,
}

impl<B: RobotBackend> ControlLoop<B> {
    /// Run up to `ticks` ticks of `sp`, paced by `clock` at the loop's `dt`.
    /// Every frame goes to `sink`; returning `false` cancels (settle + hold).
    /// On an error (backend, overrun) the mode's hold is sent and the error
    /// returned. This is the runner for [`real_time`](RobotBackend::real_time)
    /// backends; it works on any backend.
    pub fn run_paced(
        &mut self,
        sp: &mut dyn Setpoint,
        ticks: usize,
        clock: &mut dyn Clock,
        opts: &PacedOpts,
        sink: &mut dyn FnMut(&Frame) -> bool,
    ) -> Result<PacedReport, Error> {
        let dt = self.dt();
        let max_late = opts.max_late.unwrap_or(2.0 * dt);
        let mut report = PacedReport::default();
        let mut next = clock.now();
        for _ in 0..ticks {
            let frame = self.paced_step(sp, clock, &mut next, max_late, &mut report)?;
            report.ticks += 1;
            if !sink(&frame) {
                report.cancelled = true;
                self.settle(clock, &mut next, max_late, opts, &mut report)?;
                return Ok(report);
            }
        }
        if opts.hold_at_end {
            // same as a cancel: a torque-mode arm still moving at the end
            // would otherwise get gravity compensation only and coast
            self.settle(clock, &mut next, max_late, opts, &mut report)?;
        }
        Ok(report)
    }

    /// One paced tick. Waits for `*next`, steps, then sets `*next` to the
    /// END of this step plus `dt`: this tick's write happened before the step
    /// returned and the next one happens after `*next`, so consecutive writes
    /// are always at least `dt` apart, whatever the read/write latency does
    /// (anchoring on the step's start let a slow read followed by a fast one
    /// put two `vmax·dt` steps ~1 ms apart). A wake-up later than `max_late`,
    /// or a step that itself takes longer than `max_late`, stops the run.
    fn paced_step(
        &mut self,
        sp: &mut dyn Setpoint,
        clock: &mut dyn Clock,
        next: &mut f64,
        max_late: f64,
        report: &mut PacedReport,
    ) -> Result<Frame, Error> {
        clock.sleep_until(*next);
        let start = clock.now();
        let late = start - *next;
        if late > max_late {
            return Err(self.stop_after_error(Error::Backend(format!(
                "control loop overran: tick started {late:.4} s after its slot (limit {max_late:.4} s)"
            ))));
        }
        let frame = self.step_or_stop(sp, None)?;
        let end = clock.now();
        let took = end - start;
        // same budget as before the end-anchored schedule: a step may use its
        // own `dt` plus `max_late` (a longer one used to make the NEXT wake-up
        // later than `max_late`)
        if took > self.dt() + max_late {
            return Err(self.stop_after_error(Error::Backend(format!(
                "control loop overran: a tick took {took:.4} s (limit dt + {max_late:.4} s)"
            ))));
        }
        let over = late.max(took - self.dt());
        if over > 0.0 {
            report.late_ticks += 1;
            report.worst_late = report.worst_late.max(over);
        }
        *next = end + self.dt();
        Ok(frame)
    }

    /// Bring the arm to rest after a cancel: `opts.settle` seconds of paced
    /// ticks holding the measured pose with zero target velocity (the normal
    /// law damps the motion), then the mode's one-shot hold.
    fn settle(
        &mut self,
        clock: &mut dyn Clock,
        next: &mut f64,
        max_late: f64,
        opts: &PacedOpts,
        report: &mut PacedReport,
    ) -> Result<(), Error> {
        let dt = self.dt();
        let n = (opts.settle.max(0.0) / dt).ceil() as usize;
        if n == 0 {
            return self.hold().map_err(|e| self.stop_after_error(e));
        }
        let q_here = match self.backend_mut().read_state() {
            Ok(st) => st.q,
            Err(e) => return Err(self.stop_after_error(e)), // still stop the arm
        };
        let mut hold = HoldSetpoint::new(q_here);
        for _ in 0..n {
            self.paced_step(&mut hold, clock, next, max_late, report)?;
        }
        self.hold().map_err(|e| self.stop_after_error(e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::PhysicsSimBackend;
    use crate::setpoint::Target;
    use crate::{ControlMode, JointState, SimBackend};
    use caliper_model::Model;
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    fn model(name: &str) -> Arc<Model> {
        Arc::new(
            Model::from_urdf(Path::new(&format!(
                "{}/../../oracle/fixtures/robots/{name}",
                env!("CARGO_MANIFEST_DIR")
            )))
            .unwrap(),
        )
    }

    type Log = Arc<Mutex<Vec<(f64, Vec<f64>)>>>;

    /// Shared fake time: the clock reads it, the backend spends it.
    #[derive(Clone)]
    struct FakeTime(Arc<Mutex<f64>>);
    impl FakeTime {
        fn new() -> Self {
            Self(Arc::new(Mutex::new(0.0)))
        }
        fn get(&self) -> f64 {
            *self.0.lock().unwrap()
        }
        fn add(&self, d: f64) {
            *self.0.lock().unwrap() += d;
        }
    }
    impl Clock for FakeTime {
        fn now(&mut self) -> f64 {
            self.get()
        }
        fn sleep_until(&mut self, t: f64) {
            let mut g = self.0.lock().unwrap();
            if *g < t {
                *g = t;
            }
        }
    }

    /// A position backend whose every command costs `cost` seconds of fake
    /// time; logs (issue time, command). Optionally claims to be hardware.
    struct Timed {
        inner: SimBackend,
        time: FakeTime,
        cost: f64,
        log: Log,
        hw: bool,
        /// fake latency of successive `read_state` calls (cycled)
        reads: Vec<f64>,
        nread: usize,
    }
    impl RobotBackend for Timed {
        fn dof(&self) -> usize {
            self.inner.dof()
        }
        fn enable(&mut self) -> Result<(), Error> {
            self.inner.enable()
        }
        fn estop(&mut self) -> Result<(), Error> {
            self.inner.estop()
        }
        fn command_joint_positions(&mut self, q: &[f64]) -> Result<(), Error> {
            self.log.lock().unwrap().push((self.time.get(), q.to_vec()));
            self.time.add(self.cost);
            self.inner.command_joint_positions(q)
        }
        fn read_state(&mut self) -> Result<JointState, Error> {
            if !self.reads.is_empty() {
                self.time.add(self.reads[self.nread % self.reads.len()]);
                self.nread += 1;
            }
            self.inner.read_state()
        }
        fn joint_positions(&self) -> Vec<f64> {
            self.inner.joint_positions()
        }
        fn real_time(&self) -> bool {
            self.hw
        }
    }

    /// Joint 0 sweeps at a constant `v` rad/s (with its velocity feed-forward).
    struct Ramp {
        v: f64,
        n: usize,
    }
    impl Setpoint for Ramp {
        fn target(&mut self, _tick: u64, t: f64) -> Option<Target> {
            let mut q = vec![0.0; self.n];
            let mut qd = vec![0.0; self.n];
            q[0] = self.v * t;
            qd[0] = self.v;
            Some(Target {
                q,
                qd,
                qdd: vec![0.0; self.n],
            })
        }
        fn dof(&self) -> usize {
            self.n
        }
    }

    fn timed(cost: f64, hw: bool) -> (ControlLoop<Timed>, FakeTime, Log) {
        let time = FakeTime::new();
        let log = Arc::new(Mutex::new(Vec::new()));
        let b = Timed {
            inner: SimBackend::new(2),
            time: time.clone(),
            cost,
            log: log.clone(),
            hw,
            reads: Vec::new(),
            nread: 0,
        };
        let lp = ControlLoop::new(b, model("dyn_pendulum2.urdf"), 1e-3).unwrap();
        (lp, time, log)
    }

    #[test]
    fn a_fast_backend_is_paced_at_dt_never_faster() {
        let (mut lp, mut clock, log) = timed(0.0, true); // the bus answers instantly
        let mut sp = HoldSetpoint::new(vec![2.0, -2.0]); // far: rate-limited ramp
        let opts = PacedOpts {
            settle: 0.0,
            ..PacedOpts::default()
        };
        let rep = lp
            .run_paced(&mut sp, 200, &mut clock, &opts, &mut |_| true)
            .unwrap();
        assert_eq!(rep.ticks, 200);
        let log = log.lock().unwrap();
        // 200 tick commands, then the end-of-run hold (a stop, sent at once)
        assert_eq!(log.len(), 201);
        assert_eq!(log[200].1, log[199].1, "the hold re-sends the last target");
        let log = &log[..200];
        for w in log.windows(2) {
            assert!(
                w[1].0 - w[0].0 >= 1e-3 - 1e-12,
                "issued {} s apart",
                w[1].0 - w[0].0
            );
        }
        // so the ramp speed is vmax in WALL-CLOCK time (10 rad/s here)
        let (t0, q0) = &log[0];
        let (t1, q1) = &log[log.len() - 1];
        let speed = (q1[0] - q0[0]).abs() / (t1 - t0);
        assert!(speed <= 10.0 + 1e-9, "{speed} rad/s");
    }

    #[test]
    fn jittery_reads_never_put_two_writes_closer_than_dt() {
        // a slow read (0.9·dt) then a fast one, alternating: anchoring on the
        // step START put the writes 0.1·dt apart every other tick
        let (mut lp, mut clock, log) = timed(0.0, true);
        lp.backend_mut().reads = vec![0.9e-3, 0.0];
        let mut sp = HoldSetpoint::new(vec![2.0, -2.0]);
        let opts = PacedOpts {
            settle: 0.0,
            ..PacedOpts::default()
        };
        lp.run_paced(&mut sp, 100, &mut clock, &opts, &mut |_| true)
            .unwrap();
        let log = log.lock().unwrap();
        // 100 tick writes, then the end hold (re-sends the last target: a stop)
        assert_eq!(log.len(), 101);
        assert_eq!(log[100].1, log[99].1);
        let log = &log[..100];
        for w in log.windows(2) {
            assert!(
                w[1].0 - w[0].0 >= 1e-3 - 1e-12,
                "writes {} s apart",
                w[1].0 - w[0].0
            );
        }
    }

    #[test]
    fn a_step_within_its_dt_is_not_an_overrun_even_with_zero_lateness_allowed() {
        let (mut lp, mut clock, _log) = timed(0.0, true);
        lp.backend_mut().reads = vec![0.5e-3]; // half of dt per step
        let mut sp = HoldSetpoint::new(vec![0.1, 0.0]);
        let opts = PacedOpts {
            max_late: Some(0.0),
            settle: 0.0,
            ..PacedOpts::default()
        };
        let rep = lp
            .run_paced(&mut sp, 20, &mut clock, &opts, &mut |_| true)
            .unwrap();
        assert_eq!(rep.ticks, 20);
    }

    #[test]
    fn the_unpaced_runners_refuse_a_hardware_backend() {
        let (mut lp, _, _) = timed(0.0, true);
        let mut sp = HoldSetpoint::new(vec![0.0, 0.0]);
        assert!(lp.run_to(&mut sp, 10).is_err());
        assert!(lp.run_record(&mut sp, 10).is_err());
        assert!(lp.run_stream(&mut sp, 10, &mut |_| true).is_err());
        // a sim backend is unaffected
        let (mut sim, _, _) = timed(0.0, false);
        sim.run_to(&mut sp, 10).unwrap();
    }

    #[test]
    fn a_slow_tick_is_absorbed_without_a_catch_up_burst() {
        // each command costs 1.5·dt: every tick starts 0.5·dt late (< 2·dt)
        let (mut lp, mut clock, log) = timed(1.5e-3, true);
        let mut sp = HoldSetpoint::new(vec![2.0, -2.0]);
        let rep = lp
            .run_paced(&mut sp, 50, &mut clock, &PacedOpts::default(), &mut |_| {
                true
            })
            .unwrap();
        assert_eq!(rep.ticks, 50);
        assert!(rep.late_ticks > 0);
        let log = log.lock().unwrap();
        for w in log.windows(2) {
            assert!(w[1].0 - w[0].0 >= 1e-3 - 1e-12);
        }
    }

    #[test]
    fn an_overrun_stops_the_run_with_a_hold() {
        // a command that takes 3·dt makes the next tick 2·dt late: over a 1·dt limit
        let (mut lp, mut clock, log) = timed(3e-3, true);
        let mut sp = HoldSetpoint::new(vec![2.0, -2.0]);
        let opts = PacedOpts {
            max_late: Some(1e-3),
            ..PacedOpts::default()
        };
        let err = lp
            .run_paced(&mut sp, 50, &mut clock, &opts, &mut |_| true)
            .unwrap_err();
        assert!(err.to_string().contains("overran"), "{err}");
        let log = log.lock().unwrap();
        // tick 0, then the hold: the last safe target re-sent
        assert_eq!(log.len(), 2, "{log:?}");
        assert_eq!(log[1].1, log[0].1);
    }

    /// Swing joint 0 in torque mode, cancel at tick 300; returns (|qd| at the
    /// cancel, |qd| when `run_paced` returns).
    fn swing_and_cancel(settle: f64) -> (f64, f64) {
        let m = model("dyn_pendulum2.urdf");
        let mut b = PhysicsSimBackend::new(m.clone()).unwrap();
        b.set_state(&[0.0, 0.0], &[0.0, 0.0]).unwrap();
        b.set_mode(ControlMode::Torque).unwrap();
        let mut lp = ControlLoop::new(b, m, 1e-3).unwrap();
        let mut sp = Ramp { v: 1.5, n: 2 };
        let mut clock = FakeTime::new();
        let opts = PacedOpts {
            settle,
            ..PacedOpts::default()
        };
        let speed = |qd: &[f64]| qd.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let mut at_cancel = 0.0;
        let mut k = 0;
        let rep = lp
            .run_paced(&mut sp, 2000, &mut clock, &opts, &mut |f| {
                k += 1;
                if k == 300 {
                    at_cancel = speed(&f.measured_qd);
                    return false;
                }
                true
            })
            .unwrap();
        assert!(rep.cancelled);
        // the state at return; what happens AFTER the loop stops is the
        // caller's (a torque hold is one-shot gravity compensation)
        let st = lp.backend_mut().read_state().unwrap();
        (at_cancel, speed(&st.qd_or_zero()))
    }

    #[test]
    fn cancel_brings_a_moving_arm_to_rest() {
        let (at_cancel, after) = swing_and_cancel(PacedOpts::default().settle);
        assert!(at_cancel > 0.5, "not moving at cancel: {at_cancel}");
        assert!(
            after < 0.05 * at_cancel,
            "still moving: {after} rad/s (was {at_cancel})"
        );
        // contrast: without the settle the arm is still swinging at return
        let (at_cancel, unsettled) = swing_and_cancel(0.0);
        assert!(unsettled > 0.5 * at_cancel, "{unsettled} vs {at_cancel}");
    }

    #[test]
    fn run_stream_cancel_is_still_a_pause() {
        // cancel then resume == one uninterrupted run (frames identical)
        let fresh = || {
            let m = model("dyn_pendulum2.urdf");
            let mut b = PhysicsSimBackend::new(m.clone()).unwrap();
            b.set_state(&[0.5, -0.2], &[0.0, 0.0]).unwrap();
            ControlLoop::new(b, m, 1e-3).unwrap()
        };
        let mut a = fresh();
        let mut sp = HoldSetpoint::new(vec![0.0, 0.0]);
        let whole = a.run_record(&mut sp, 400).unwrap();
        let mut b = fresh();
        let mut sp = HoldSetpoint::new(vec![0.0, 0.0]);
        let mut got = Vec::new();
        let mut i = 0;
        b.run_stream(&mut sp, 400, &mut |f| {
            got.push(f.clone());
            i += 1;
            i < 150
        })
        .unwrap();
        b.run_stream(&mut sp, 400 - got.len(), &mut |f| {
            got.push(f.clone());
            true
        })
        .unwrap();
        assert_eq!(got.len(), whole.len());
        for (x, y) in got.iter().zip(&whole) {
            assert_eq!(x.measured, y.measured);
            assert_eq!(x.command, y.command);
        }
    }
}
