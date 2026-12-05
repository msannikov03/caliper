//! The deterministic control loop. Tick-driven, clock-free (`t == tick·dt`), and
//! monomorphized over the backend `B`. Each tick: read state → resolve a target
//! (gated through the [`SafetyMonitor`]) → compute a command for the backend's
//! control mode → write it → (in Torque mode) integrate → emit a [`Frame`].
//!
//! The command law per mode:
//! - **Position**: passthrough `q*` (the backend teleports / a servo tracks).
//! - **Velocity**: `qd* + kp·(q* − q)`.
//! - **Torque**: COMPUTED-TORQUE / inverse-dynamics control —
//!   `τ = M(q)·(q̈* + kp·(q*−q) + kd·(q̇*−q̇)) + (C(q,q̇)·q̇ + g(q))`,
//!   where `M = crba(q)` and `C·q̇ + g = rnea(q,q̇,0,g)`. This cancels the full
//!   nonlinear dynamics, so the closed-loop error obeys `ë + kd·ė + kp·e = 0` with
//!   UNIT effective inertia on every joint. One gain pair is therefore stable on
//!   any robot — a fixed PD instead diverges on low-inertia wrists (the explicit
//!   damping term `h·kd/I` exceeds the integrator's stability limit). Dropping or
//!   sign-flipping the `g(q)` term makes the regulation test fail.

use crate::setpoint::Setpoint;
use crate::{ControlMode, Error, RobotBackend, SafetyConfig, SafetyMonitor};
use caliper_dynamics::{GRAVITY_EARTH, crba, rnea};
use caliper_model::Model;
use nalgebra::{DVector, Vector3};
use std::sync::Arc;

/// Gains for the velocity and torque command laws, one set per mode (they
/// have different units). Position mode sends the target itself and uses none.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gains {
    /// Velocity mode: `q̇_cmd = q̇* + velocity_kp·e`, in 1/s. The default 100 is
    /// a 10 ms time constant: stiff, bounded by the velocity cap.
    pub velocity_kp: f64,
    /// Torque mode (computed torque): `a_des = q̈* + torque_kp·e + torque_kd·ė`,
    /// in 1/s². With `torque_kd`, the error dynamics `ë + kd·ė + kp·e = 0`:
    /// kp = ωn², kd = 2ζωn.
    pub torque_kp: f64,
    /// Torque-mode damping, in 1/s.
    pub torque_kd: f64,
}
impl Default for Gains {
    // Torque: ωn ≈ 10 rad/s, ζ = 1 (critically damped) → ~0.4 s settling,
    // robust on any robot. Velocity: the same 100, as before the split.
    fn default() -> Self {
        Gains {
            velocity_kp: 100.0,
            torque_kp: 100.0,
            torque_kd: 20.0,
        }
    }
}
impl Gains {
    /// Torque-mode gains `kp` (1/s²) and `kd` (1/s); velocity mode keeps its
    /// default.
    pub fn torque(kp: f64, kd: f64) -> Self {
        Gains {
            torque_kp: kp,
            torque_kd: kd,
            ..Gains::default()
        }
    }
}

/// One recorded control step. `measured` is the state read BEFORE the command
/// (LeRobot `observation.state`); `command` is the commanded target q (`action`).
#[derive(Clone, Debug)]
pub struct Frame {
    pub tick: u64,
    pub t: f64,
    pub measured: Vec<f64>,
    pub measured_qd: Vec<f64>,
    pub command: Vec<f64>,
    pub warn: bool,
}

/// Sink for recorded frames (the recorder, or a `VecSink` for tests/replay bake).
pub trait FrameSink {
    fn push(&mut self, f: &Frame);
}

/// A trivial in-memory sink.
#[derive(Default)]
pub struct VecSink {
    pub frames: Vec<Frame>,
}
impl FrameSink for VecSink {
    fn push(&mut self, f: &Frame) {
        self.frames.push(f.clone());
    }
}

const PRESENT: &str = "the backend is only taken by into_backend";

/// The loop's backend, borrowing only that field (so other fields stay usable
/// in the same expression).
macro_rules! be {
    ($s:expr) => {
        $s.backend.as_mut().expect(PRESENT)
    };
}

/// The deterministic control loop driving a single backend.
pub struct ControlLoop<B: RobotBackend> {
    /// `Some` for the loop's whole life; only [`into_backend`](Self::into_backend)
    /// takes it (so `Drop` knows not to send a hold on a handed-back backend).
    backend: Option<B>,
    model: Arc<Model>,
    gravity: Vector3<f64>,
    gains: Gains,
    monitor: SafetyMonitor,
    dt: f64,
    tick: u64,
    /// The last thing sent was the mode's hold (cleared by the next command),
    /// so `Drop` does not send it again.
    held: bool,
}

impl<B: RobotBackend> ControlLoop<B> {
    /// Build a loop, enabling the backend and anchoring the safety monitor at the
    /// current measured pose. `dt` is the fixed control period (seconds).
    pub fn new(mut backend: B, model: Arc<Model>, dt: f64) -> Result<Self, Error> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(Error::Backend(format!("control dt must be > 0, got {dt}")));
        }
        backend.enable()?;
        // Refuse to arm on a reading it cannot trust (NaN, wrong length): the
        // rate limiter's anchor must be where the arm REALLY is. The backend is
        // already enabled here, so a refusal disables it again before returning.
        let armed = backend
            .read_state()
            .and_then(|s| SafetyMonitor::anchored(SafetyConfig::from_model(&model), &s.q));
        let monitor = match armed {
            Ok(m) => m,
            Err(e) => {
                let _ = backend.disable();
                return Err(e);
            }
        };
        // Torque on hardware: every joint needs a cap, or a bad command (and
        // the gravity hold itself) would pass uncapped.
        if backend.real_time()
            && backend.mode() == ControlMode::Torque
            && let Some(i) = uncapped_joint(&monitor.config().effort, model.ndof)
        {
            let _ = backend.disable();
            return Err(no_effort_limit(&model, i));
        }
        Ok(Self {
            backend: Some(backend),
            model,
            gravity: GRAVITY_EARTH,
            gains: Gains::default(),
            monitor,
            dt,
            tick: 0,
            held: false,
        })
    }

    pub fn with_gains(mut self, gains: Gains) -> Self {
        self.gains = gains;
        self
    }
    pub fn with_gravity(mut self, g: Vector3<f64>) -> Self {
        self.gravity = g;
        self
    }
    pub fn with_monitor(mut self, m: SafetyMonitor) -> Self {
        self.monitor = m;
        self
    }

    pub fn dt(&self) -> f64 {
        self.dt
    }
    pub fn time(&self) -> f64 {
        self.tick as f64 * self.dt
    }
    pub fn tick(&self) -> u64 {
        self.tick
    }
    pub fn backend(&self) -> &B {
        self.backend.as_ref().expect(PRESENT)
    }
    /// Direct access can command the arm behind the loop's back, so it
    /// forgets that the last command was a hold: `Drop` then sends one again.
    pub fn backend_mut(&mut self) -> &mut B {
        self.held = false;
        self.backend.as_mut().expect(PRESENT)
    }
    /// Tear the loop down and hand the backend back. Lets a caller reseed the
    /// backend state and build a FRESH loop around the same backend (fresh
    /// tick/time and a safety monitor re-anchored at the new pose) — the clean
    /// reset path for a long-lived interactive session.
    pub fn into_backend(mut self) -> B {
        self.backend.take().expect(PRESENT) // no hold on drop: the caller has it
    }
    pub fn monitor(&self) -> &SafetyMonitor {
        &self.monitor
    }
    pub fn gravity(&self) -> Vector3<f64> {
        self.gravity
    }

    /// Latch an e-stop in both the monitor and the backend.
    pub fn estop(&mut self) -> Result<(), Error> {
        self.monitor.estop();
        be!(self).estop()
    }

    /// Advance one tick. Returns the recorded [`Frame`] and pushes it to `sink`.
    ///
    /// On an error `step` sends nothing more, so the previous command stays in
    /// force. A caller driving the loop tick by tick should call
    /// [`stop_after_error`](Self::stop_after_error), as the runners do.
    pub fn step(
        &mut self,
        sp: &mut dyn Setpoint,
        sink: Option<&mut dyn FrameSink>,
    ) -> Result<Frame, Error> {
        let n = self.model.ndof;
        let t = self.tick as f64 * self.dt;
        // A monitor installed with `with_monitor` may never have been
        // validated (`SafetyMonitor::new` does not): a NaN or inverted limit
        // makes the limit checks below all false, so feed-forward motion would
        // pass a joint whose target the monitor froze. Refuse the tick.
        self.monitor.config().validate()?;
        let measured = be!(self).read_state()?;
        // Computed torque damps with the MEASURED velocity (kd·ė, and the
        // Coriolis bias): taking an unmeasured one as zero would silently drop
        // the damping, so a moving arm is not slowed. Refuse instead.
        if measured.qd.is_none() && be!(self).mode() == ControlMode::Torque {
            return Err(Error::Backend(
                "torque mode needs the measured joint velocity, and the backend reported none"
                    .into(),
            ));
        }
        let q_now = measured.q.clone();
        let qd_now = measured.qd_or_zero();
        // A malformed backend state must not propagate into the dynamics / gate.
        crate::check_len(q_now.len(), n)?;
        crate::check_len(qd_now.len(), n)?;
        // Every tick, not just at arm time: NaN survives clamp() and would
        // reach the command.
        crate::check_finite("measured joint positions", &q_now)?;
        crate::check_finite("measured joint velocities", &qd_now)?;

        // Resolve the target through the safety gate, or hold via the watchdog.
        // A gated target is only PROPOSED here and committed as the new
        // rate-limit anchor once the command was actually written.
        let (target_q, target_qd, target_qdd, verdict, proposed) = match sp.target(self.tick, t) {
            Some(tg) => {
                let (safe, v) = self.monitor.propose(&tg.q, self.dt);
                let mut qd = if tg.qd.len() == n {
                    tg.qd
                } else {
                    vec![0.0; n]
                };
                let mut qdd = if tg.qdd.len() == n {
                    tg.qdd
                } else {
                    vec![0.0; n]
                };
                // A non-finite feed-forward contributes nothing (like a
                // non-finite target position, which holds): clamping +inf to
                // the velocity cap would command full speed.
                for v in qd.iter_mut().chain(qdd.iter_mut()) {
                    if !v.is_finite() {
                        *v = 0.0;
                    }
                }
                // A target at a position limit must not keep pushing outward
                // through its feed-forward (velocity/torque mode would drive
                // past the limit the clamp just enforced) — nor may an arm
                // that is already AT the limit be pushed further.
                let pos = &self.monitor.config().pos;
                for i in 0..n {
                    if let Some(Some((lo, hi))) = pos.get(i).copied() {
                        // beyond the limit, clamped onto it, or measured on it
                        let want = tg.q.get(i).copied().unwrap_or(0.0);
                        let at_hi = want > hi || safe[i] >= hi || q_now[i] >= hi;
                        let at_lo = want < lo || safe[i] <= lo || q_now[i] <= lo;
                        let outward = (at_hi && (qd[i] > 0.0 || qdd[i] > 0.0))
                            || (at_lo && (qd[i] < 0.0 || qdd[i] < 0.0));
                        if outward {
                            qd[i] = 0.0;
                            qdd[i] = 0.0;
                        }
                    }
                }
                if v.estopped {
                    self.monitor.gate(&tg.q, self.dt); // counts the refused tick
                }
                let proposal = (!v.estopped).then(|| safe.clone());
                (safe, qd, qdd, v, proposal)
            }
            None => {
                let v = self.monitor.tick_idle(self.dt);
                (
                    self.monitor.last().to_vec(),
                    vec![0.0; n],
                    vec![0.0; n],
                    v,
                    None,
                )
            }
        };
        let warn = !verdict.ok();

        // The safety core latched an e-stop (explicit, effort fault, or a watchdog
        // trip with `WatchdogAction::EStop`). De-energize the backend and short-
        // circuit the command write — for this tick and every subsequent one, since
        // the monitor stays latched until `clear_estop`. Otherwise the loop would
        // keep driving a backend it believes is stopped.
        if self.monitor.is_estopped() {
            be!(self).estop()?;
            let frame = Frame {
                tick: self.tick,
                t,
                measured: q_now,
                measured_qd: qd_now,
                command: target_q,
                warn: true,
            };
            if let Some(s) = sink {
                s.push(&frame);
            }
            self.tick += 1;
            return Ok(frame);
        }

        let mode = be!(self).mode();
        if mode == ControlMode::Torque
            && be!(self).real_time()
            && let Some(i) = uncapped_joint(&self.monitor.config().effort, self.model.ndof)
        {
            // switched to torque after arming (or a monitor without caps).
            // Like every step error this only refuses the tick; the runners
            // (step_or_stop) send the stop, exactly once.
            return Err(no_effort_limit(&self.model, i));
        }
        let mut cmd =
            self.compute_command(mode, &target_q, &target_qd, &target_qdd, &q_now, &qd_now)?;
        crate::check_finite("computed joint command", &cmd)?;
        if mode == ControlMode::Velocity {
            // An arm measured AT a limit is never driven further out — not by
            // the feed-forward (zeroed above), nor by the P term when the
            // rate-limited target still lies outside (an arm that started
            // beyond the limit and came back faster than the limiter walks).
            for (i, v) in cmd.iter_mut().enumerate() {
                if let Some(Some((lo, hi))) = self.monitor.config().pos.get(i).copied()
                    && ((q_now[i] >= hi && *v > 0.0) || (q_now[i] <= lo && *v < 0.0))
                {
                    *v = 0.0;
                }
            }
        }
        // Cleared before the write: a failed write may still have reached the
        // arm, so Drop must not assume the hold is in force.
        self.held = false;
        match mode {
            ControlMode::Torque => be!(self).command_joint_torques(&cmd)?,
            ControlMode::Position => be!(self).command_joint_positions(&cmd)?,
            ControlMode::Velocity => be!(self).command_joint_velocities(&cmd)?,
        }
        // The command is out: only now does the target become the anchor.
        if let Some(safe) = &proposed {
            self.monitor.commit(safe, &verdict);
        }
        if mode == ControlMode::Torque {
            be!(self).step(self.dt)?; // integrate AFTER setting torque
        }

        let frame = Frame {
            tick: self.tick,
            t,
            measured: q_now,
            measured_qd: qd_now,
            command: target_q,
            warn,
        };
        if let Some(s) = sink {
            s.push(&frame);
        }
        self.tick += 1;
        Ok(frame)
    }

    /// Run `n` ticks (no recording), back to back: no wall-clock pacing, a
    /// simulation runner. Refuses a [`real_time`](RobotBackend::real_time)
    /// backend. On an error the mode's hold is sent (see
    /// [`stop_after_error`](Self::stop_after_error)).
    pub fn run_to(&mut self, sp: &mut dyn Setpoint, n: usize) -> Result<(), Error> {
        self.refuse_unpaced()?;
        for _ in 0..n {
            self.step_or_stop(sp, None)?;
        }
        Ok(())
    }

    pub(crate) fn refuse_unpaced(&self) -> Result<(), Error> {
        if self.backend().real_time() {
            return Err(Error::Backend(
                "this backend drives real hardware: run_to/run_record/run_stream step back to \
                 back with no wall-clock pacing (a ramp as fast as the bus answers) — use \
                 run_paced"
                    .into(),
            ));
        }
        Ok(())
    }

    /// [`step`](Self::step), and on an error [`stop_after_error`](Self::stop_after_error).
    pub(crate) fn step_or_stop(
        &mut self,
        sp: &mut dyn Setpoint,
        sink: Option<&mut dyn FrameSink>,
    ) -> Result<Frame, Error> {
        self.step(sp, sink).map_err(|e| self.stop_after_error(e))
    }

    /// After a failed tick, make the arm stop instead of keeping its last
    /// command: send the mode's [`hold`](Self::hold) once, and if that fails
    /// too, latch the e-stop (monitor and backend). Returns `e` unchanged — a
    /// hold failure never masks the original error.
    pub fn stop_after_error(&mut self, e: Error) -> Error {
        if self.hold().is_err() {
            self.monitor.estop();
            let _ = be!(self).estop();
        }
        e
    }

    /// One-shot hold for the backend's mode: Position re-sends the last safe
    /// target; Velocity sends zeros; Torque sends the gravity torque `g(q)` at
    /// the last good reading, clamped to the effort caps (refused if a joint
    /// has none). A torque hold cancels gravity, not momentum: a moving arm is
    /// brought to rest by [`run_paced`](Self::run_paced)'s settle on cancel.
    pub fn hold(&mut self) -> Result<(), Error> {
        let r = self.send_hold();
        self.held = r.is_ok();
        r
    }

    fn send_hold(&mut self) -> Result<(), Error> {
        let n = self.model.ndof;
        match be!(self).mode() {
            ControlMode::Position => {
                let q = self.monitor.last().to_vec();
                be!(self).command_joint_positions(&q)
            }
            ControlMode::Velocity => be!(self).command_joint_velocities(&vec![0.0; n]),
            ControlMode::Torque => {
                let q = be!(self)
                    .read_state()
                    .ok()
                    .map(|s| s.q)
                    .filter(|q| q.len() == n && q.iter().all(|x| x.is_finite()))
                    .unwrap_or_else(|| self.monitor.last().to_vec());
                let zeros = vec![0.0; n];
                let g = rnea(&self.model, &q, &zeros, &zeros, &self.gravity)?;
                let cfg = self.monitor.config();
                let tau = (0..n)
                    .map(|i| match cfg.effort.get(i).copied().flatten() {
                        Some(c) if !c.is_nan() => Ok(g[i].clamp(-c.abs(), c.abs())),
                        _ => Err(Error::Backend(format!(
                            "no usable effort limit for joint {i}; refusing an unbounded hold torque"
                        ))),
                    })
                    .collect::<Result<Vec<f64>, Error>>()?;
                be!(self).command_joint_torques(&tau)
            }
        }
    }

    /// Run `n` ticks into a fresh [`VecSink`] and return the recorded frames.
    pub fn run_record(&mut self, sp: &mut dyn Setpoint, n: usize) -> Result<Vec<Frame>, Error> {
        self.refuse_unpaced()?;
        let mut sink = VecSink::default();
        for _ in 0..n {
            self.step_or_stop(sp, Some(&mut sink))?;
        }
        Ok(sink.frames)
    }

    fn compute_command(
        &self,
        mode: ControlMode,
        target_q: &[f64],
        target_qd: &[f64],
        target_qdd: &[f64],
        q: &[f64],
        qd: &[f64],
    ) -> Result<Vec<f64>, Error> {
        let n = self.model.ndof;
        let Gains {
            velocity_kp,
            torque_kp,
            torque_kd,
        } = self.gains;
        let at = |v: &[f64], i: usize| v.get(i).copied().unwrap_or(0.0);
        // Output magnitude caps from the SAME model limits the monitor enforces, so
        // the command itself — not just the position reference — is bounded. A large
        // tracking error (far setpoint, perturbed state) otherwise yields an
        // unbounded torque/velocity on the real-robot path.
        let cfg = self.monitor.config();
        // A missing per-joint cap on a real torque/velocity path is NOT "no limit" —
        // it would let a large tracking error drive an unbounded command into real
        // hardware. Refuse rather than pass through. (Position mode is a reference,
        // not a force/rate, so it stays an unconditional passthrough.)
        let cap = |x: f64, lim: Option<f64>, what: &'static str, i: usize| -> Result<f64, Error> {
            match lim {
                Some(c) if !c.is_nan() => Ok(x.clamp(-c.abs(), c.abs())),
                _ => Err(Error::Backend(format!(
                    "no usable {what} limit for joint {i}; refusing unbounded command"
                ))),
            }
        };
        match mode {
            ControlMode::Position => Ok(target_q.to_vec()),
            ControlMode::Velocity => (0..n)
                .map(|i| {
                    cap(
                        at(target_qd, i) + velocity_kp * (target_q[i] - q[i]),
                        cfg.vmax.get(i).copied().flatten(),
                        "velocity",
                        i,
                    )
                })
                .collect(),
            ControlMode::Torque => {
                // computed torque: τ = M·a_des + (C·q̇ + g),  a_des = q̈* + kp·e + kd·ė
                let (kp, kd) = (torque_kp, torque_kd);
                let a_des = DVector::from_iterator(
                    n,
                    (0..n).map(|i| {
                        at(target_qdd, i)
                            + kp * (target_q[i] - q[i])
                            + kd * (at(target_qd, i) - qd[i])
                    }),
                );
                let mmat = crba(&self.model, q)?;
                let bias = rnea(&self.model, q, qd, &vec![0.0; n], &self.gravity)?; // C·q̇ + g
                let tau = &mmat * &a_des + &bias;
                // saturate each joint torque to its effort limit (clamp; safety bound)
                (0..n)
                    .map(|i| cap(tau[i], cfg.effort.get(i).copied().flatten(), "effort", i))
                    .collect()
            }
        }
    }
}

/// The first of the model's `ndof` joints without a usable (finite, positive)
/// effort cap; a cap vector shorter than the model counts as missing ones.
fn uncapped_joint(effort: &[Option<f64>], ndof: usize) -> Option<usize> {
    (0..ndof)
        .find(|&i| !matches!(effort.get(i).copied().flatten(), Some(c) if c.is_finite() && c > 0.0))
}

fn no_effort_limit(model: &Model, i: usize) -> Error {
    let name = model.joint_names.get(i).map_or("?", String::as_str);
    Error::Backend(format!(
        "torque mode on a real-time backend needs an effort limit on every joint; \
         joint {i} (`{name}`) has none (or 0) — add <limit effort=...> to the URDF"
    ))
}

/// Dropping a loop that still owns a [`real_time`](RobotBackend::real_time)
/// backend sends the mode's hold, best effort (an e-stop if the hold fails):
/// otherwise the last command — a velocity, a torque — stays in force on the
/// hardware after its owner is gone. Simulated backends are left as they are,
/// and so is a backend handed back by [`ControlLoop::into_backend`] or one
/// already disabled or e-stopped (a stop that ran first has nothing to hold).
impl<B: RobotBackend> Drop for ControlLoop<B> {
    fn drop(&mut self) {
        let live = !self.held
            && self
                .backend
                .as_ref()
                .is_some_and(|b| b.real_time() && b.is_enabled() && !b.is_estopped());
        if live && self.hold().is_err() {
            let _ = be!(self).estop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::WatchdogAction;
    use crate::physics::PhysicsSimBackend;
    use crate::setpoint::{HoldSetpoint, Setpoint, Target, TrajectorySetpoint};
    use crate::sim::SimBackend;
    use caliper_motion::{MotionLimits, move_j};
    use std::path::Path;

    /// A source that always issues nothing, so the watchdog drives every tick.
    struct NoneSource(usize);
    impl Setpoint for NoneSource {
        fn target(&mut self, _tick: u64, _t: f64) -> Option<Target> {
            None
        }
        fn dof(&self) -> usize {
            self.0
        }
    }

    fn model(name: &str) -> Arc<Model> {
        Arc::new(
            Model::from_urdf(Path::new(&format!(
                "{}/../../oracle/fixtures/robots/{}",
                env!("CARGO_MANIFEST_DIR"),
                name
            )))
            .unwrap(),
        )
    }

    #[test]
    fn converges_to_setpoint_under_gravity() {
        // PRIMARY oracle: Torque-mode PD + gravity-FF on a physical 2-DOF pendulum
        // regulates to the setpoint with velocity → 0.
        let m = model("dyn_pendulum2.urdf");
        let mut backend = PhysicsSimBackend::new(m.clone()).unwrap();
        backend.set_state(&[0.6, -0.4], &[0.0, 0.0]).unwrap();
        let mut loopy = ControlLoop::new(backend, m, 1e-3).unwrap();
        let target = vec![0.2, 0.1];
        let mut sp = HoldSetpoint::new(target.clone());
        loopy.run_to(&mut sp, 6000).unwrap();
        let s = loopy.backend().joint_positions();
        let qd = loopy.backend_mut().read_state().unwrap().qd_or_zero();
        let qe = ((s[0] - target[0]).powi(2) + (s[1] - target[1]).powi(2)).sqrt();
        let ve = (qd[0] * qd[0] + qd[1] * qd[1]).sqrt();
        assert!(qe < 1e-3, "position error {qe:e}");
        assert!(ve < 1e-3, "velocity error {ve:e}");
    }

    #[test]
    fn gravity_ff_sign_matters() {
        // With gravity-FF FLIPPED, the loop must NOT hold (guards the Phase-4 sign
        // bug class). We emulate the flip by setting gravity to +g and checking the
        // arm diverges from the setpoint it would otherwise hold.
        let m = model("dyn_pendulum2.urdf");
        let mut backend = PhysicsSimBackend::new(m.clone()).unwrap();
        backend.set_state(&[0.2, 0.1], &[0.0, 0.0]).unwrap();
        // backend gravity stays correct; loop FF gravity is sign-flipped → double gravity
        let mut loopy = ControlLoop::new(backend, m, 1e-3)
            .unwrap()
            .with_gravity(-GRAVITY_EARTH);
        let mut sp = HoldSetpoint::new(vec![0.2, 0.1]);
        loopy.run_to(&mut sp, 2000).unwrap();
        let s = loopy.backend().joint_positions();
        let err = ((s[0] - 0.2).powi(2) + (s[1] - 0.1).powi(2)).sqrt();
        assert!(err > 1e-2, "wrong-sign FF should NOT hold, err={err:e}");
    }

    #[test]
    fn tracks_trajectory_on_kinematic_backend() {
        // Position-mode passthrough: the loop drives a SimBackend exactly along a
        // jerk-limited MOVE_J (rate limiter never bites because move_j respects vmax).
        let m = model("showcase6.urdf");
        let q0 = vec![0.0; 6];
        let q1 = vec![0.4, -0.3, 0.5, 0.2, -0.4, 0.1];
        let lim = MotionLimits {
            vmax: vec![1.0; 6],
            amax: vec![2.0; 6],
            jmax: vec![8.0; 6],
        };
        let traj = move_j(&m, &q0, &q1, &lim).unwrap();
        let dur = traj.duration();
        let backend = SimBackend::new(6).with_positions(&q0).unwrap();
        let mut loopy = ControlLoop::new(backend, m, 1e-3).unwrap();
        let mut sp = TrajectorySetpoint::new(traj.clone());
        let dt = loopy.dt();
        let n = (dur / dt).ceil() as usize + 100;
        let mut worst = 0.0f64;
        for _ in 0..n {
            let f = loopy.step(&mut sp, None).unwrap();
            let want = traj.q_at(f.t);
            let got = loopy.backend().joint_positions();
            for i in 0..6 {
                worst = worst.max((got[i] - want[i]).abs());
            }
        }
        assert!(worst < 5e-3, "tracking error {worst:e}");
        // settled at the goal
        let end = loopy.backend().joint_positions();
        for i in 0..6 {
            assert!((end[i] - q1[i]).abs() < 1e-6, "joint {i} not settled");
        }
    }

    #[test]
    fn deterministic_bitwise() {
        // Two identical runs produce bit-for-bit identical frames (no wall-clock).
        let run = || {
            let m = model("dyn_pendulum2.urdf");
            let mut b = PhysicsSimBackend::new(m.clone()).unwrap();
            b.set_state(&[0.5, -0.2], &[0.0, 0.0]).unwrap();
            let mut loopy = ControlLoop::new(b, m, 1e-3).unwrap();
            let mut sp = HoldSetpoint::new(vec![0.1, 0.0]);
            loopy.run_record(&mut sp, 500).unwrap()
        };
        let a = run();
        let b = run();
        assert_eq!(a.len(), b.len());
        for (fa, fb) in a.iter().zip(b.iter()) {
            assert_eq!(fa.tick, fb.tick);
            assert_eq!(fa.t.to_bits(), fb.t.to_bits());
            for i in 0..fa.measured.len() {
                assert_eq!(fa.measured[i].to_bits(), fb.measured[i].to_bits());
                assert_eq!(fa.command[i].to_bits(), fb.command[i].to_bits());
            }
        }
    }

    #[test]
    fn watchdog_estop_deenergizes_backend() {
        // No commands arrive → the watchdog (EStop action) trips, the monitor
        // latches, and the loop MUST call backend.estop() (not keep driving it).
        let m = model("dyn_pendulum2.urdf");
        let backend = SimBackend::new(2);
        let cfg = SafetyConfig::from_model(&m).with_watchdog(0.005, WatchdogAction::EStop);
        let monitor = SafetyMonitor::new(cfg, &[0.0, 0.0]);
        let mut loopy = ControlLoop::new(backend, m, 1e-3)
            .unwrap()
            .with_monitor(monitor);
        let mut sp = NoneSource(2);
        loopy.run_to(&mut sp, 20).unwrap(); // >5 ms of idle at 1 ms/tick
        assert!(loopy.monitor().is_estopped());
        assert!(
            loopy.backend().is_estopped(),
            "backend must be de-energized once the watchdog e-stops"
        );
    }

    #[test]
    fn torque_without_effort_cap_is_refused() {
        // A real torque command with no effort cap would be unbounded → refuse.
        let m = model("dyn_pendulum2.urdf");
        let mut backend = PhysicsSimBackend::new(m.clone()).unwrap();
        backend.set_state(&[0.3, 0.2], &[0.0, 0.0]).unwrap();
        let mut cfg = SafetyConfig::from_model(&m);
        cfg.effort = vec![None, None];
        let monitor = SafetyMonitor::new(cfg, &[0.3, 0.2]);
        let mut loopy = ControlLoop::new(backend, m, 1e-3)
            .unwrap()
            .with_monitor(monitor);
        let mut sp = HoldSetpoint::new(vec![0.3, 0.2]);
        assert!(
            matches!(loopy.step(&mut sp, None), Err(Error::Backend(_))),
            "missing effort cap must refuse the torque command"
        );
    }

    #[test]
    fn torque_saturates_to_effort_cap() {
        // Effort capped FAR below the gravity hold torque → the command is starved,
        // so the arm cannot hold its setpoint and sags. Proves the per-joint torque
        // is actually bounded by the effort limit (not just the position reference).
        let m = model("dyn_pendulum2.urdf");
        let mut cfg = SafetyConfig::from_model(&m);
        cfg.effort = vec![Some(0.05), Some(0.05)]; // 0.05 N·m ≪ gravity torque
        let hold = vec![0.4, 0.3];
        let mut backend = PhysicsSimBackend::new(m.clone()).unwrap();
        backend.set_state(&hold, &[0.0, 0.0]).unwrap();
        let monitor = SafetyMonitor::new(cfg, &hold);
        let mut loopy = ControlLoop::new(backend, m, 1e-3)
            .unwrap()
            .with_monitor(monitor);
        let mut sp = HoldSetpoint::new(hold.clone());
        loopy.run_to(&mut sp, 1500).unwrap();
        let q = loopy.backend().joint_positions();
        let moved = (q[0] - hold[0]).abs().max((q[1] - hold[1]).abs());
        assert!(
            moved > 0.05,
            "effort-starved arm should sag, moved={moved:e}"
        );
        // sanity: with the real (20 N·m) caps it holds instead
        let m2 = model("dyn_pendulum2.urdf");
        let mut b2 = PhysicsSimBackend::new(m2.clone()).unwrap();
        b2.set_state(&hold, &[0.0, 0.0]).unwrap();
        let mut l2 = ControlLoop::new(b2, m2, 1e-3).unwrap();
        l2.run_to(&mut HoldSetpoint::new(hold.clone()), 1500)
            .unwrap();
        let q2 = l2.backend().joint_positions();
        assert!(
            (q2[0] - hold[0]).abs().max((q2[1] - hold[1]).abs()) < 1e-2,
            "uncapped arm should hold"
        );
    }
}
