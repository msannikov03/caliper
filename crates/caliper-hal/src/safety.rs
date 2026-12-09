//! The single safety enforcement core. [`SafetyMonitor`] is PURE and clock-free:
//! `gate(desired, dt)` clamps a target to joint limits, rate-limits the per-tick
//! step to `vmax·dt`, and refuses motion while e-stopped; `tick_idle` advances a
//! command watchdog. The [`ControlLoop`](crate::ControlLoop) calls it inline;
//! [`SafetyBackend`] is the same logic as a decorator for loop-bypassing callers,
//! and also runs registered [`SafetyCheck`]s (the collision hook, kept rapier-free
//! because the check is an object-safe trait implemented in `caliper-collision`).

use crate::{ControlMode, Error, JointState, RobotBackend, check_finite};
use caliper_dynamics::rnea;
use caliper_model::Model;
use nalgebra::Vector3;

/// What the watchdog does when commands stop arriving.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WatchdogAction {
    /// Re-issue the last safe command (default — fail-safe hold).
    #[default]
    Hold,
    /// Latch an e-stop.
    EStop,
}

/// What a monitor does with a joint whose anchor lies outside its position
/// limits: an arm read where it rests, against a stop and so inside a soft
/// margin kept clear of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OutsideLimits {
    /// Walk it back inside at `vmax`, whatever the target asks.
    #[default]
    WalkIn,
    /// Leave it where it is unless the target takes it inward: the joint's
    /// limits widen to include the anchor, and narrow again as it comes in.
    /// Nothing moves that was not asked to, and nothing moves outward.
    HoldOrInward,
}

/// Per-joint safety envelope. `from_model` pulls position/velocity/effort limits
/// straight off the compiled [`Model`].
#[derive(Clone, Debug)]
pub struct SafetyConfig {
    pub pos: Vec<Option<(f64, f64)>>,
    pub vmax: Vec<Option<f64>>,
    pub effort: Vec<Option<f64>>,
    /// Watchdog timeout in seconds (`None`/≤0 disables). Trips after this much
    /// idle (no command) elapses.
    pub watchdog_timeout: Option<f64>,
    pub watchdog_action: WatchdogAction,
    /// A joint anchored outside its limits: see [`OutsideLimits`].
    pub outside: OutsideLimits,
}

impl SafetyConfig {
    pub fn from_model(model: &Model) -> Self {
        Self {
            pos: model.limits.clone(),
            vmax: model.vel_limit.clone(),
            effort: model.effort_limit.clone(),
            watchdog_timeout: None,
            watchdog_action: WatchdogAction::Hold,
            outside: OutsideLimits::WalkIn,
        }
    }
    /// Every limit must be usable before a monitor arms on it: position
    /// limits with `lo <= hi` (so neither is NaN; infinite bounds mean "no
    /// limit"), velocity and effort caps not NaN (an infinite cap means "no
    /// cap"). These are exactly the inputs that make `f64::clamp` panic.
    pub fn validate(&self) -> Result<(), Error> {
        for (i, p) in self.pos.iter().enumerate() {
            if let Some((lo, hi)) = *p
                && (lo.is_nan() || hi.is_nan() || lo > hi)
            {
                return Err(Error::Backend(format!(
                    "joint {i}: position limits [{lo}, {hi}] are not a range (lo <= hi)"
                )));
            }
        }
        for (what, caps) in [("velocity", &self.vmax), ("effort", &self.effort)] {
            if let Some(i) = caps.iter().position(|c| c.is_some_and(f64::is_nan)) {
                return Err(nan_cap(what, i));
            }
        }
        Ok(())
    }

    pub fn dof(&self) -> usize {
        self.pos.len()
    }
    pub fn with_watchdog(mut self, timeout: f64, action: WatchdogAction) -> Self {
        self.watchdog_timeout = (timeout > 0.0).then_some(timeout);
        self.watchdog_action = action;
        self
    }
    pub fn with_outside(mut self, outside: OutsideLimits) -> Self {
        self.outside = outside;
        self
    }
}

/// Outcome of a single `gate`/`tick_idle`. Booleans are per-call; the monitor
/// keeps a monotonic `warn_count` across calls.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Verdict {
    pub clamped_position: bool,
    pub limited_velocity: bool,
    pub estopped: bool,
    pub watchdog_tripped: bool,
}

impl Verdict {
    pub fn ok(&self) -> bool {
        !(self.clamped_position || self.limited_velocity || self.estopped || self.watchdog_tripped)
    }
}

/// A safety fault that maps to a hard backend error.
#[derive(thiserror::Error, Debug, Clone, PartialEq)]
pub enum SafetyError {
    #[error("emergency stop active")]
    EStop,
    #[error("effort fault at joint {joint}: |{tau:.3}| > cap {cap:.3}")]
    EffortFault { joint: usize, tau: f64, cap: f64 },
    #[error("safety check rejected: {0}")]
    Check(String),
}

impl From<SafetyError> for Error {
    fn from(e: SafetyError) -> Self {
        match e {
            SafetyError::EStop => Error::EStopActive,
            SafetyError::Check(r) => Error::Collision(r),
            other => Error::Backend(other.to_string()),
        }
    }
}

/// The pure safety core. Holds the last *sanitized* command as the rate-limit
/// anchor and the e-stop latch. No wall-clock, no I/O.
#[derive(Clone, Debug)]
pub struct SafetyMonitor {
    cfg: SafetyConfig,
    q_prev: Vec<f64>,
    estopped: bool,
    idle: f64,
    /// A speed every joint stays under, rad/s, on top of `cfg.vmax`.
    ceiling: Option<f64>,
    pub warn_count: u64,
}

impl SafetyMonitor {
    /// Anchor the rate limiter at `q0` (typically the initial measured pose). The
    /// anchor is built defensively at exactly `cfg.dof()` length: missing entries
    /// default to 0, non-finite values are sanitized, and every component is clamped
    /// into its position limit so a bad/short `q0` can never poison or panic `gate`.
    pub fn new(cfg: SafetyConfig, q0: &[f64]) -> Self {
        let n = cfg.dof();
        let mut q_prev = vec![0.0; n];
        for (i, slot) in q_prev.iter_mut().enumerate() {
            let mut qi = q0.get(i).copied().unwrap_or(0.0);
            if !qi.is_finite() {
                qi = 0.0;
            }
            // An unusable range (NaN, lo > hi) is left to `validate`/`propose`
            // rather than panicking inside clamp.
            if let Some(Some((lo, hi))) = cfg.pos.get(i).copied()
                && lo <= hi
            {
                qi = qi.clamp(lo, hi);
            }
            *slot = qi;
        }
        Self {
            q_prev,
            cfg,
            estopped: false,
            idle: 0.0,
            ceiling: None,
            warn_count: 0,
        }
    }
    /// Anchor the rate limiter at the MEASURED pose `q0`, refusing to arm on a
    /// reading it cannot trust: `q0` must have exactly `cfg.dof()` finite
    /// values. Unlike [`new`](Self::new) nothing is clamped or invented: an
    /// arm that starts outside a position limit is walked back into it at
    /// `vmax` (the first target is clamped, then rate-limited from where the
    /// arm really is), instead of being commanded to jump to the limit.
    pub fn anchored(cfg: SafetyConfig, q0: &[f64]) -> Result<Self, Error> {
        cfg.validate()?;
        crate::check_len(q0.len(), cfg.dof())?;
        crate::check_finite("initial joint state", q0)?;
        Ok(Self {
            q_prev: q0.to_vec(),
            cfg,
            estopped: false,
            idle: 0.0,
            ceiling: None,
            warn_count: 0,
        })
    }
    pub fn dof(&self) -> usize {
        self.cfg.dof()
    }
    pub fn config(&self) -> &SafetyConfig {
        &self.cfg
    }
    pub fn last(&self) -> &[f64] {
        &self.q_prev
    }
    /// How far a measured pose trails the last command: the joint furthest
    /// from it, and by how much. A joint that does not follow (blocked, or
    /// pushed against) lets the commands run ahead of it; when it frees, the
    /// servo closes the gap at its own speed, not at `vmax`. `None` for a
    /// reading of the wrong length or with a non-finite value.
    pub fn lag(&self, measured: &[f64]) -> Option<(usize, f64)> {
        if measured.len() != self.q_prev.len() || measured.iter().any(|x| !x.is_finite()) {
            return None;
        }
        self.q_prev
            .iter()
            .zip(measured)
            .map(|(c, m)| (c - m).abs())
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }
    pub fn is_estopped(&self) -> bool {
        self.estopped
    }
    /// A speed every joint stays under, rad/s, over each joint's own `vmax`
    /// (the lower wins); `None` leaves `vmax` alone. The anchor and the latch
    /// are untouched.
    pub fn set_ceiling(&mut self, ceiling: Option<f64>) -> Result<(), Error> {
        if let Some(c) = ceiling
            && !(c.is_finite() && c > 0.0)
        {
            return Err(Error::Backend(format!(
                "a speed ceiling of {c} rad/s is not one"
            )));
        }
        self.ceiling = ceiling;
        Ok(())
    }
    pub fn ceiling(&self) -> Option<f64> {
        self.ceiling
    }
    pub fn estop(&mut self) {
        self.estopped = true;
    }
    /// Unlatch. The anchor stays where it was: if the arm may have moved
    /// meanwhile, [`reanchor`](Self::reanchor) it at the measured pose first
    /// ([`SafetyBackend::clear_estop`] does).
    pub fn clear_estop(&mut self) {
        self.estopped = false;
        self.idle = 0.0;
    }
    /// Move the rate limiter's anchor to the MEASURED pose `q` (same checks as
    /// [`anchored`](Self::anchored)). Needed whenever the arm may have moved
    /// without this monitor commanding it — during an e-stop, while released
    /// — or the next target is rate-limited from the stale pose and the arm
    /// is pulled back toward where it was.
    pub fn reanchor(&mut self, q: &[f64]) -> Result<(), Error> {
        crate::check_len(q.len(), self.cfg.dof())?;
        crate::check_finite("measured joint state", q)?;
        self.q_prev = q.to_vec();
        self.idle = 0.0;
        Ok(())
    }

    /// Sanitize a desired target: clamp to position limits, then rate-limit the
    /// step to `vmax·dt` from the last sanitized command. Returns the safe target
    /// and a [`Verdict`]. While e-stopped, returns the held pose with no motion.
    ///
    /// `gate` = [`propose`](Self::propose) + [`commit`](Self::commit): the
    /// anchor moves at once. A caller that may still reject the target (a
    /// collision check) or fail to send it should propose, and commit only
    /// once the command was actually written.
    pub fn gate(&mut self, desired: &[f64], dt: f64) -> (Vec<f64>, Verdict) {
        let (safe, v) = self.propose(desired, dt);
        if v.estopped {
            self.warn_count += 1;
        } else {
            self.commit(&safe, &v);
        }
        (safe, v)
    }

    /// The safe target for `desired` (see [`gate`](Self::gate)) WITHOUT moving
    /// the rate-limit anchor or the watchdog.
    pub fn propose(&self, desired: &[f64], dt: f64) -> (Vec<f64>, Verdict) {
        let n = self.cfg.dof();
        let mut v = Verdict::default();
        if self.estopped {
            v.estopped = true;
            return (self.q_prev.clone(), v);
        }
        let mut out = vec![0.0; n];
        for (i, slot) in out.iter_mut().enumerate() {
            let mut target = desired.get(i).copied().unwrap_or(self.q_prev[i]);
            if !target.is_finite() {
                target = self.q_prev[i];
            }
            // 1) position clamp; an unusable range (NaN, lo > hi: possible
            // through `new`, which does not validate) freezes the joint
            if let Some(Some((lo, hi))) = self.cfg.pos.get(i).copied() {
                // a joint resting outside may stay there or come in, no further out
                let (lo, hi) = match self.cfg.outside {
                    OutsideLimits::HoldOrInward if lo <= hi => {
                        (lo.min(self.q_prev[i]), hi.max(self.q_prev[i]))
                    }
                    _ => (lo, hi),
                };
                let c = if lo <= hi {
                    target.clamp(lo, hi)
                } else {
                    self.q_prev[i]
                };
                if c != target {
                    v.clamped_position = true;
                }
                target = c;
            }
            // 2) velocity (per-tick step) clamp, under the ceiling too
            let vmax = match (self.cfg.vmax.get(i).copied().flatten(), self.ceiling) {
                (Some(v), Some(c)) if !v.is_nan() => Some(v.abs().min(c)),
                (None, c) => c,
                (v, _) => v,
            };
            if let Some(vmax) = vmax {
                // a NaN cap would compare false and disable the limit: freeze
                let max_step = if vmax.is_nan() {
                    0.0
                } else {
                    vmax.abs() * dt.max(0.0)
                };
                let delta = target - self.q_prev[i];
                if delta.abs() > max_step {
                    target = self.q_prev[i] + delta.signum() * max_step;
                    v.limited_velocity = true;
                }
            }
            *slot = target;
        }
        (out, v)
    }

    /// Record `safe` (from [`propose`](Self::propose)) as sent: it becomes the
    /// rate-limit anchor and resets the watchdog.
    pub fn commit(&mut self, safe: &[f64], verdict: &Verdict) {
        if verdict.clamped_position || verdict.limited_velocity {
            self.warn_count += 1;
        }
        for (slot, &x) in self.q_prev.iter_mut().zip(safe) {
            *slot = x;
        }
        self.idle = 0.0;
    }

    /// Advance the watchdog when a tick issues NO command. Returns a [`Verdict`]
    /// with `watchdog_tripped`/`estopped` set if the timeout elapsed. On a `Hold`
    /// the safe target to re-issue is [`last`](Self::last).
    pub fn tick_idle(&mut self, dt: f64) -> Verdict {
        let mut v = Verdict::default();
        if self.estopped {
            v.estopped = true;
            return v;
        }
        self.idle += dt.max(0.0);
        if let Some(timeout) = self.cfg.watchdog_timeout
            && self.idle > timeout
        {
            v.watchdog_tripped = true;
            self.warn_count += 1;
            if self.cfg.watchdog_action == WatchdogAction::EStop {
                self.estopped = true;
                v.estopped = true;
            }
        }
        v
    }

    /// Static effort check: predict the holding torque `rnea(q, 0, 0, g)` and
    /// latch an e-stop if any joint exceeds its effort cap. This is a STATIC
    /// (gravity-only) prediction — it does NOT catch dynamic/contact overload.
    pub fn check_effort(
        &mut self,
        model: &Model,
        q: &[f64],
        gravity: &Vector3<f64>,
    ) -> Result<(), SafetyError> {
        let zeros = vec![0.0; model.ndof];
        let tau = rnea(model, q, &zeros, &zeros, gravity)
            .map_err(|e| SafetyError::Check(e.to_string()))?;
        for i in 0..model.ndof {
            if let Some(Some(cap)) = self.cfg.effort.get(i).copied()
                && tau[i].abs() > cap
            {
                self.estopped = true;
                return Err(SafetyError::EffortFault {
                    joint: i,
                    tau: tau[i],
                    cap,
                });
            }
        }
        Ok(())
    }
}

/// An object-safe configuration check (e.g. collision) over a target pose.
/// Implemented by `caliper_collision::CollisionModel`, keeping caliper-hal
/// free of rapier/parry.
pub trait SafetyCheck: Send {
    /// `Ok(())` if `q` is acceptable, `Err(reason)` to reject the command.
    fn check(&self, q: &[f64]) -> Result<(), String>;
}

/// A [`RobotBackend`] decorator that gates every position command through a
/// [`SafetyMonitor`] and any registered [`SafetyCheck`]s before delegating.
pub struct SafetyBackend<B: RobotBackend> {
    inner: B,
    monitor: SafetyMonitor,
    checks: Vec<Box<dyn SafetyCheck>>,
    dt: f64,
}

impl<B: RobotBackend> SafetyBackend<B> {
    pub fn new(inner: B, monitor: SafetyMonitor, dt: f64) -> Self {
        Self {
            inner,
            monitor,
            checks: Vec::new(),
            dt,
        }
    }
    fn reanchor_measured(&mut self) -> Result<(), Error> {
        let q = self.inner.read_state()?.q;
        self.monitor.reanchor(&q)
    }
    pub fn add_check(&mut self, check: Box<dyn SafetyCheck>) {
        self.checks.push(check);
    }
    pub fn monitor(&self) -> &SafetyMonitor {
        &self.monitor
    }
    pub fn inner(&self) -> &B {
        &self.inner
    }
    /// The backend without its gate: for what never commands a goal (the
    /// calibration takes the bus back through it).
    pub fn into_inner(self) -> B {
        self.inner
    }
    /// For configuring the backend from this crate (a speed cap), never for
    /// commands: a command sent here is not gated.
    #[cfg(feature = "feetech")]
    pub(crate) fn inner_mut(&mut self) -> &mut B {
        &mut self.inner
    }
    #[cfg(feature = "feetech")]
    pub(crate) fn monitor_mut(&mut self) -> &mut SafetyMonitor {
        &mut self.monitor
    }
}

impl<B: RobotBackend> RobotBackend for SafetyBackend<B> {
    fn dof(&self) -> usize {
        self.inner.dof()
    }
    fn joint_names(&self) -> Vec<String> {
        self.inner.joint_names()
    }
    fn enable(&mut self) -> Result<(), Error> {
        self.inner.enable()?;
        // The arm may have moved while it was released: anchor where it IS.
        if let Err(e) = self.reanchor_measured() {
            let _ = self.inner.disable();
            return Err(e);
        }
        Ok(())
    }
    fn disable(&mut self) -> Result<(), Error> {
        self.inner.disable()
    }
    fn is_enabled(&self) -> bool {
        self.inner.is_enabled()
    }
    fn estop(&mut self) -> Result<(), Error> {
        self.monitor.estop();
        self.inner.estop()
    }
    fn clear_estop(&mut self) -> Result<(), Error> {
        // Anchor at the measured pose BEFORE un-latching anything: an arm that
        // moved during the e-stop must not be pulled back, and an untrusted
        // reading must leave the hardware latched too (a backend may resume
        // its last command the moment it is cleared).
        self.reanchor_measured()?;
        self.inner.clear_estop()?;
        self.monitor.clear_estop();
        Ok(())
    }
    fn is_estopped(&self) -> bool {
        self.monitor.is_estopped() || self.inner.is_estopped()
    }
    fn mode(&self) -> ControlMode {
        self.inner.mode()
    }
    fn set_mode(&mut self, mode: ControlMode) -> Result<(), Error> {
        self.inner.set_mode(mode)
    }
    fn command_joint_positions(&mut self, q: &[f64]) -> Result<(), Error> {
        // The anchor moves only once the command was actually written: a
        // rejected or failed command must not let the NEXT one jump several
        // vmax·dt steps at once.
        let (safe, verdict) = self.monitor.propose(q, self.dt);
        if verdict.estopped {
            return Err(Error::EStopActive);
        }
        for c in &self.checks {
            c.check(&safe).map_err(Error::Collision)?;
        }
        self.inner.command_joint_positions(&safe)?;
        self.monitor.commit(&safe, &verdict);
        Ok(())
    }
    fn command_joint_velocities(&mut self, qd: &[f64]) -> Result<(), Error> {
        // Mirror the position path: never let a non-position command bypass the
        // monitor. Reject while e-stopped, reject non-finite, then clamp each
        // joint to its velocity cap (where the model defines one) before delegating.
        if self.monitor.is_estopped() {
            return Err(Error::EStopActive);
        }
        check_finite("joint velocities", qd)?;
        let cfg = self.monitor.config();
        let safe: Vec<f64> = qd
            .iter()
            .enumerate()
            .map(|(i, &v)| match cfg.vmax.get(i).copied().flatten() {
                Some(c) if c.is_nan() => Err(nan_cap("velocity", i)),
                Some(c) => Ok(v.clamp(-c.abs(), c.abs())),
                None => Ok(v),
            })
            .collect::<Result<_, _>>()?;
        self.inner.command_joint_velocities(&safe)
    }
    fn command_joint_torques(&mut self, tau: &[f64]) -> Result<(), Error> {
        // Mirror the velocity path: clamp each joint to its effort cap where the
        // model defines one (a joint without a cap passes through).
        if self.monitor.is_estopped() {
            return Err(Error::EStopActive);
        }
        check_finite("joint torques", tau)?;
        let cfg = self.monitor.config();
        let safe: Vec<f64> = tau
            .iter()
            .enumerate()
            .map(|(i, &t)| match cfg.effort.get(i).copied().flatten() {
                Some(c) if c.is_nan() => Err(nan_cap("effort", i)),
                Some(c) => Ok(t.clamp(-c.abs(), c.abs())),
                None => Ok(t),
            })
            .collect::<Result<_, _>>()?;
        self.inner.command_joint_torques(&safe)
    }
    fn read_state(&mut self) -> Result<JointState, Error> {
        self.inner.read_state()
    }
    fn joint_positions(&self) -> Vec<f64> {
        self.inner.joint_positions()
    }
    fn step(&mut self, dt: f64) -> Result<(), Error> {
        self.inner.step(dt)
    }
    fn real_time(&self) -> bool {
        self.inner.real_time()
    }
}

fn nan_cap(what: &str, i: usize) -> Error {
    Error::Backend(format!(
        "joint {i}: the {what} cap is NaN; refusing the command"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use caliper_dynamics::GRAVITY_EARTH;
    use std::path::Path;

    fn cfg2() -> SafetyConfig {
        SafetyConfig {
            pos: vec![Some((-1.0, 1.0)), Some((-1.0, 1.0))],
            vmax: vec![Some(2.0), Some(2.0)],
            effort: vec![None, None],
            watchdog_timeout: None,
            watchdog_action: WatchdogAction::Hold,
            outside: OutsideLimits::WalkIn,
        }
    }

    // An arm read where it rests (a joint against its stop, inside the soft
    // margin): holding still moves nothing, and that joint may come in but
    // not go further out, while another joint is jogged.
    #[test]
    fn a_joint_resting_outside_holds_or_comes_in() {
        let cfg = cfg2().with_outside(OutsideLimits::HoldOrInward);
        let mut m = SafetyMonitor::anchored(cfg, &[1.2, 0.0]).unwrap();
        // hold, while the other joint moves
        let (q, v) = m.gate(&[1.2, 0.5], 0.1);
        assert_eq!(q, vec![1.2, 0.2]);
        assert!(!v.clamped_position, "holding is not clamped");
        // further out: refused, where it is
        let (q, v) = m.gate(&[1.5, 0.2], 0.1);
        assert_eq!(q[0], 1.2);
        assert!(v.clamped_position);
        // inward: at vmax, and the way back out closes behind it
        let (q, _) = m.gate(&[0.0, 0.2], 0.1);
        assert!((q[0] - 1.0).abs() < 1e-12);
        let (q, v) = m.gate(&[1.2, 0.2], 0.1);
        assert!((q[0] - 1.0).abs() < 1e-12 && v.clamped_position);
        // the low side too
        let cfg = cfg2().with_outside(OutsideLimits::HoldOrInward);
        let mut m = SafetyMonitor::anchored(cfg, &[-1.3, 0.0]).unwrap();
        assert_eq!(m.gate(&[-1.3, 0.0], 0.1).0, vec![-1.3, 0.0]);
        assert_eq!(m.gate(&[-2.0, 0.0], 0.1).0, vec![-1.3, 0.0]);
    }

    // The default: a joint anchored outside is walked back in, asked or not.
    #[test]
    fn by_default_a_joint_outside_is_walked_in() {
        let mut m = SafetyMonitor::anchored(cfg2(), &[1.2, 0.0]).unwrap();
        let (q, v) = m.gate(&[1.2, 0.0], 0.01);
        assert!((q[0] - 1.18).abs() < 1e-12);
        assert!(v.clamped_position);
    }

    // The ceiling holds a far target to it, under a looser vmax and where a
    // joint has none; the lower of the two wins.
    #[test]
    fn a_ceiling_limits_every_joint() {
        let mut cfg = cfg2();
        cfg.vmax = vec![Some(2.0), None];
        let mut m = SafetyMonitor::anchored(cfg, &[0.0, 0.0]).unwrap();
        m.set_ceiling(Some(0.5)).unwrap();
        let (q, v) = m.gate(&[1.0, 1.0], 0.1);
        assert!(
            (q[0] - 0.05).abs() < 1e-12 && (q[1] - 0.05).abs() < 1e-12,
            "{q:?}"
        );
        assert!(v.limited_velocity);
        m.set_ceiling(Some(5.0)).unwrap();
        let (q, _) = m.gate(&[1.0, 1.0], 0.1);
        assert!((q[0] - 0.25).abs() < 1e-12, "vmax is lower: {q:?}");
        assert!((q[1] - 0.55).abs() < 1e-12, "{q:?}");
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(m.set_ceiling(Some(bad)).is_err(), "{bad}");
        }
        assert_eq!(m.ceiling(), Some(5.0));
    }

    #[test]
    fn lag_is_the_joint_furthest_behind_the_last_command() {
        let mut m = SafetyMonitor::anchored(cfg2(), &[0.0, 0.0]).unwrap();
        m.gate(&[0.2, -0.2], 0.1);
        assert_eq!(m.lag(&[0.2, -0.2]).unwrap().1, 0.0, "following exactly");
        let (j, e) = m.lag(&[0.15, 0.1]).unwrap();
        assert_eq!(j, 1);
        assert!((e - 0.3).abs() < 1e-12);
        assert_eq!(m.lag(&[0.0]), None);
        assert_eq!(m.lag(&[0.0, f64::NAN]), None);
    }

    #[test]
    fn clamps_position() {
        let mut m = SafetyMonitor::new(cfg2(), &[0.0, 0.0]);
        let (q, v) = m.gate(&[5.0, -5.0], 1.0); // dt=1 → vmax step = 2.0
        // clamp to ±1 then rate-limit to ±2 from 0 → ±1 wins
        assert_eq!(q, vec![1.0, -1.0]);
        assert!(v.clamped_position);
        assert_eq!(m.warn_count, 1);
    }

    #[test]
    fn rate_limits_velocity() {
        let mut m = SafetyMonitor::new(cfg2(), &[0.0, 0.0]);
        let (q, v) = m.gate(&[0.9, 0.9], 0.1); // max step = 2.0*0.1 = 0.2
        assert!((q[0] - 0.2).abs() < 1e-12 && (q[1] - 0.2).abs() < 1e-12);
        assert!(v.limited_velocity && !v.clamped_position);
    }

    #[test]
    fn estop_is_sticky_and_holds() {
        let mut m = SafetyMonitor::new(cfg2(), &[0.3, -0.3]);
        m.estop();
        let (q, v) = m.gate(&[0.5, 0.5], 0.1);
        assert_eq!(q, vec![0.3, -0.3]); // held, no motion
        assert!(v.estopped);
        m.clear_estop();
        let (q2, _) = m.gate(&[0.35, -0.3], 0.1);
        assert!((q2[0] - 0.35).abs() < 1e-12);
    }

    #[test]
    fn watchdog_trips_and_estops() {
        let cfg = cfg2().with_watchdog(0.05, WatchdogAction::EStop);
        let mut m = SafetyMonitor::new(cfg, &[0.0, 0.0]);
        assert!(!m.tick_idle(0.03).watchdog_tripped); // 0.03 < 0.05
        let v = m.tick_idle(0.03); // total 0.06 > 0.05
        assert!(v.watchdog_tripped && v.estopped);
        assert!(m.is_estopped());
    }

    /// A minimal backend that accepts velocity/torque and records the last command,
    /// so we can prove the [`SafetyBackend`] gate (estop + finiteness + vmax clamp)
    /// runs BEFORE delegation on the non-position paths.
    #[derive(Default)]
    struct RecBackend {
        dof: usize,
        /// measured pose (zeros when empty)
        q: Vec<f64>,
        last_q: Vec<f64>,
        last_qd: Vec<f64>,
        last_tau: Vec<f64>,
        estopped: bool,
    }
    impl RobotBackend for RecBackend {
        fn real_time(&self) -> bool {
            false // simulated time: a tick is `dt` of model time, not wall time
        }
        fn dof(&self) -> usize {
            self.dof
        }
        fn estop(&mut self) -> Result<(), Error> {
            self.estopped = true;
            Ok(())
        }
        fn clear_estop(&mut self) -> Result<(), Error> {
            self.estopped = false;
            Ok(())
        }
        fn is_estopped(&self) -> bool {
            self.estopped
        }
        fn command_joint_positions(&mut self, q: &[f64]) -> Result<(), Error> {
            self.last_q = q.to_vec();
            Ok(())
        }
        fn command_joint_velocities(&mut self, qd: &[f64]) -> Result<(), Error> {
            self.last_qd = qd.to_vec();
            Ok(())
        }
        fn command_joint_torques(&mut self, tau: &[f64]) -> Result<(), Error> {
            self.last_tau = tau.to_vec();
            Ok(())
        }
        fn read_state(&mut self) -> Result<JointState, Error> {
            Ok(JointState {
                tick: 0,
                t: 0.0,
                q: if self.q.is_empty() {
                    vec![0.0; self.dof]
                } else {
                    self.q.clone()
                },
                qd: None,
                tau: None,
            })
        }
        fn joint_positions(&self) -> Vec<f64> {
            vec![0.0; self.dof]
        }
    }

    #[test]
    fn safety_backend_gates_velocity_and_torque() {
        let mut b = SafetyBackend::new(
            RecBackend {
                dof: 2,
                ..Default::default()
            },
            SafetyMonitor::new(cfg2(), &[0.0, 0.0]),
            0.1,
        );
        // velocity clamped to vmax (cfg2 vmax = 2.0)
        b.command_joint_velocities(&[5.0, -5.0]).unwrap();
        assert_eq!(b.inner().last_qd, vec![2.0, -2.0]);
        // non-finite rejected before delegation
        assert!(matches!(
            b.command_joint_velocities(&[f64::NAN, 0.0]),
            Err(Error::NonFinite { .. })
        ));
        assert!(matches!(
            b.command_joint_torques(&[0.0, f64::INFINITY]),
            Err(Error::NonFinite { .. })
        ));
        // after e-stop, both non-position paths are refused
        b.estop().unwrap();
        assert!(matches!(
            b.command_joint_velocities(&[0.1, 0.1]),
            Err(Error::EStopActive)
        ));
        assert!(matches!(
            b.command_joint_torques(&[0.1, 0.1]),
            Err(Error::EStopActive)
        ));
    }

    #[test]
    fn clear_estop_and_enable_anchor_at_the_measured_pose() {
        // cfg2: vmax 2 rad/s, dt 0.1 -> one step moves at most 0.2 rad
        let mut b = SafetyBackend::new(
            RecBackend {
                dof: 2,
                ..Default::default()
            },
            SafetyMonitor::new(cfg2(), &[0.0, 0.0]),
            0.1,
        );
        b.estop().unwrap();
        b.inner.q = vec![0.9, 0.0]; // moved by hand while e-stopped
        b.clear_estop().unwrap();
        b.command_joint_positions(&[0.9, 0.0]).unwrap();
        assert_eq!(b.inner().last_q, vec![0.9, 0.0], "pulled back toward 0");
        // same after a release: disable, move, enable
        b.disable().unwrap();
        b.inner.q = vec![-0.5, 0.3];
        b.enable().unwrap();
        b.command_joint_positions(&[-0.5, 0.3]).unwrap();
        assert_eq!(b.inner().last_q, vec![-0.5, 0.3]);
        // an untrusted reading keeps the e-stop latched
        b.estop().unwrap();
        b.inner.q = vec![f64::NAN, 0.0];
        assert!(b.clear_estop().is_err());
        assert!(b.is_estopped());
        assert!(b.inner.estopped, "the hardware latch must stay set too");
    }

    #[test]
    fn monitor_new_is_defensive() {
        // short, non-finite, out-of-limit q0 → anchored at dof length, sanitized & clamped
        let m = SafetyMonitor::new(cfg2(), &[5.0, f64::NAN]);
        assert_eq!(m.last(), &[1.0, 0.0]); // 5.0 clamped to +1.0; NaN→0.0 (within ±1)
        // gate must not panic with mismatched-length cfg vectors
        let mut cfg = cfg2();
        cfg.vmax = vec![Some(2.0)]; // shorter than pos (len 2)
        let mut m2 = SafetyMonitor::new(cfg, &[0.0, 0.0]);
        let (_q, _v) = m2.gate(&[0.1, 0.1], 0.1);
    }

    #[test]
    fn effort_fault_estops() {
        let model = Model::from_urdf(Path::new(&format!(
            "{}/../../oracle/fixtures/robots/dyn_pendulum2.urdf",
            env!("CARGO_MANIFEST_DIR")
        )))
        .unwrap();
        // A tiny effort cap is exceeded by the gravity hold torque on a tilted arm.
        let mut cfg = SafetyConfig::from_model(&model);
        cfg.effort = vec![Some(1e-4); model.ndof];
        let mut m = SafetyMonitor::new(cfg, &vec![0.0; model.ndof]);
        let err = m
            .check_effort(&model, &[0.6, 0.4], &GRAVITY_EARTH)
            .unwrap_err();
        assert!(matches!(err, SafetyError::EffortFault { .. }));
        assert!(m.is_estopped());
    }
}
