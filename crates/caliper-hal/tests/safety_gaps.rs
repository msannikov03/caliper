//! Audit 3e: safety gaps of the control path, each pinned by a sim test
//! against a recording mock backend (no hardware exists yet).

use caliper_hal::{
    Clock, ControlLoop, ControlMode, Error, Gains, HoldSetpoint, JointState, PacedOpts,
    RobotBackend, SafetyBackend, SafetyCheck, SafetyConfig, SafetyMonitor, Setpoint, Target,
    WatchdogAction,
};
use caliper_model::Model;
use std::path::Path;
use std::sync::{Arc, Mutex};

fn pendulum() -> Arc<Model> {
    Arc::new(
        Model::from_urdf(Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../oracle/fixtures/robots/dyn_pendulum2.urdf"
        )))
        .unwrap(),
    )
}

/// What a mock backend was asked to do, in order.
#[derive(Clone, Debug, PartialEq)]
enum Cmd {
    Pos(Vec<f64>),
    Vel(Vec<f64>),
    Tau(Vec<f64>),
    EStop,
    Disable,
}

/// A backend that reports a fixed state and records every command. `fail_from`
/// makes every command from that (0-based) index on fail.
struct Mock {
    mode: ControlMode,
    q: Vec<f64>,
    log: Arc<Mutex<Vec<Cmd>>>,
    fail_from: Option<usize>,
    estopped: bool,
    /// plays a hardware backend (`real_time()`)
    rt: bool,
    enabled: bool,
    /// reports no measured velocity
    no_qd: bool,
}

impl Mock {
    fn new(mode: ControlMode, q: Vec<f64>) -> (Self, Arc<Mutex<Vec<Cmd>>>) {
        let log = Arc::new(Mutex::new(Vec::new()));
        let m = Mock {
            mode,
            q,
            log: log.clone(),
            fail_from: None,
            estopped: false,
            rt: false,
            enabled: true,
            no_qd: false,
        };
        (m, log)
    }
    fn record(&mut self, c: Cmd) -> Result<(), Error> {
        let mut log = self.log.lock().unwrap();
        let idx = log
            .iter()
            .filter(|c| !matches!(c, Cmd::EStop | Cmd::Disable))
            .count();
        log.push(c);
        match self.fail_from {
            Some(k) if idx >= k => Err(Error::Backend("bus write failed".into())),
            _ => Ok(()),
        }
    }
}

impl RobotBackend for Mock {
    fn real_time(&self) -> bool {
        self.rt
    }
    fn dof(&self) -> usize {
        self.q.len()
    }
    fn mode(&self) -> ControlMode {
        self.mode
    }
    fn set_mode(&mut self, mode: ControlMode) -> Result<(), Error> {
        self.mode = mode;
        Ok(())
    }
    fn disable(&mut self) -> Result<(), Error> {
        self.enabled = false;
        self.log.lock().unwrap().push(Cmd::Disable);
        Ok(())
    }
    fn is_enabled(&self) -> bool {
        self.enabled
    }
    fn estop(&mut self) -> Result<(), Error> {
        self.estopped = true;
        self.log.lock().unwrap().push(Cmd::EStop);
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
        self.record(Cmd::Pos(q.to_vec()))
    }
    fn command_joint_velocities(&mut self, qd: &[f64]) -> Result<(), Error> {
        self.record(Cmd::Vel(qd.to_vec()))
    }
    fn command_joint_torques(&mut self, tau: &[f64]) -> Result<(), Error> {
        self.record(Cmd::Tau(tau.to_vec()))
    }
    fn read_state(&mut self) -> Result<JointState, Error> {
        Ok(JointState {
            tick: 0,
            t: 0.0,
            q: self.q.clone(),
            qd: (!self.no_qd).then(|| vec![0.0; self.q.len()]),
            tau: None,
        })
    }
    fn joint_positions(&self) -> Vec<f64> {
        self.q.clone()
    }
}

/// A setpoint that always asks for the same target with feed-forward.
struct Fixed(Target);
impl Setpoint for Fixed {
    fn target(&mut self, _tick: u64, _t: f64) -> Option<Target> {
        Some(self.0.clone())
    }
    fn dof(&self) -> usize {
        self.0.q.len()
    }
}

fn last(log: &Arc<Mutex<Vec<Cmd>>>) -> Cmd {
    log.lock().unwrap().last().cloned().expect("a command")
}

// ---- 3e-6: a clamped target must not keep pushing outward via feed-forward ----

#[test]
fn feed_forward_never_pushes_past_a_position_limit() {
    let m = pendulum();
    let hi = m.limits[0].unwrap().1;
    // velocity mode, the arm already AT the upper limit, the setpoint asking for
    // beyond it while still moving outward
    let (b, log) = Mock::new(ControlMode::Velocity, vec![hi, 0.0]);
    let mut lp = ControlLoop::new(b, m, 1e-3).unwrap();
    let mut sp = Fixed(Target {
        q: vec![hi + 0.5, 0.0],
        qd: vec![1.0, 0.0],
        qdd: vec![0.0, 0.0],
    });
    lp.step(&mut sp, None).unwrap();
    let Cmd::Vel(v) = last(&log) else {
        panic!("expected a velocity command")
    };
    assert!(v[0] <= 1e-12, "commands {} rad/s past the limit", v[0]);
}

#[test]
fn a_target_resting_on_the_limit_does_not_creep_past_it() {
    let m = pendulum();
    let lo = m.limits[0].unwrap().0;
    let (b, log) = Mock::new(ControlMode::Velocity, vec![lo, 0.0]);
    let mut lp = ControlLoop::new(b, m, 1e-3).unwrap();
    let mut sp = Fixed(Target {
        q: vec![lo, 0.0],
        qd: vec![-1.0, 0.0],
        qdd: vec![0.0, 0.0],
    });
    lp.step(&mut sp, None).unwrap();
    let Cmd::Vel(v) = last(&log) else {
        panic!("expected a velocity command")
    };
    assert!(v[0] >= -1e-12, "commands {} rad/s past the limit", v[0]);
}

// ---- 3e-4: refuse to arm on an invalid state; never invent the anchor ----

#[test]
fn a_non_finite_initial_state_refuses_to_arm() {
    let (b, log) = Mock::new(ControlMode::Position, vec![f64::NAN, 0.0]);
    assert!(ControlLoop::new(b, pendulum(), 1e-3).is_err());
    // it was enabled before the reading: the refusal disables it again
    assert_eq!(log.lock().unwrap().last(), Some(&Cmd::Disable));
}

#[test]
fn an_arm_already_at_the_limit_is_not_pushed_further() {
    let m = pendulum();
    let hi = m.limits[0].unwrap().1;
    let (b, log) = Mock::new(ControlMode::Velocity, vec![hi, 0.0]);
    let mut lp = ControlLoop::new(b, m, 1e-3).unwrap();
    // target just INSIDE the limit, outward velocity feed-forward
    let mut sp = Fixed(Target {
        q: vec![hi - 0.001, 0.0],
        qd: vec![1.0, 0.0],
        qdd: vec![0.0, 0.0],
    });
    lp.step(&mut sp, None).unwrap();
    let Cmd::Vel(v) = last(&log) else {
        panic!("expected a velocity command")
    };
    assert!(v[0] <= 1e-12, "commands {} rad/s past the limit", v[0]);
}

#[test]
fn an_arm_back_at_the_limit_is_not_pushed_out_by_a_stale_anchor() {
    // armed OUTSIDE the limit (the limiter walks it back at vmax), then the
    // arm came back to the limit faster: the rate-limited target is still
    // outside, so the P term alone would command outward motion
    let m = pendulum();
    let hi = m.limits[0].unwrap().1;
    let (b, log) = Mock::new(ControlMode::Velocity, vec![hi + 0.5, 0.0]);
    let mut lp = ControlLoop::new(b, m, 1e-3).unwrap();
    lp.backend_mut().q = vec![hi, 0.0];
    let mut sp = Fixed(Target::hold(vec![hi, 0.0]));
    lp.step(&mut sp, None).unwrap();
    let Cmd::Vel(v) = last(&log) else {
        panic!("expected a velocity command")
    };
    assert!(v[0] <= 0.0, "commands {} rad/s past the limit", v[0]);
}

#[test]
fn an_infinite_feed_forward_is_not_turned_into_full_speed() {
    let (b, log) = Mock::new(ControlMode::Velocity, vec![0.0, 0.0]);
    let mut lp = ControlLoop::new(b, pendulum(), 1e-3).unwrap();
    let mut sp = Fixed(Target {
        q: vec![0.0, 0.0],
        qd: vec![f64::INFINITY, 0.0],
        qdd: vec![0.0, 0.0],
    });
    lp.step(&mut sp, None).unwrap();
    let Cmd::Vel(v) = last(&log) else {
        panic!("expected a velocity command")
    };
    assert!(v[0].abs() <= 1e-12, "commands {} rad/s", v[0]);
}

#[test]
fn a_non_finite_reading_mid_run_stops_the_step() {
    let (b, log) = Mock::new(ControlMode::Position, vec![0.0, 0.0]);
    let mut lp = ControlLoop::new(b, pendulum(), 1e-3).unwrap();
    lp.backend_mut().q = vec![f64::NAN, 0.0];
    let mut sp = HoldSetpoint::new(vec![0.1, 0.0]);
    assert!(lp.step(&mut sp, None).is_err());
    assert!(
        log.lock()
            .unwrap()
            .iter()
            .all(|c| !matches!(c, Cmd::Pos(_)))
    );
}

#[test]
fn an_out_of_limit_start_walks_back_at_vmax() {
    let m = pendulum();
    let hi = m.limits[0].unwrap().1;
    let vmax = m.vel_limit[0].unwrap();
    let dt = 1e-3;
    let start = hi + 0.3;
    let (b, log) = Mock::new(ControlMode::Position, vec![start, 0.0]);
    let mut lp = ControlLoop::new(b, m, dt).unwrap();
    let mut sp = HoldSetpoint::new(vec![0.0, 0.0]);
    lp.step(&mut sp, None).unwrap();
    let Cmd::Pos(q) = last(&log) else {
        panic!("expected a position command")
    };
    assert!(
        (q[0] - start).abs() <= vmax * dt + 1e-12,
        "first command jumps {} rad from the measured pose",
        (q[0] - start).abs()
    );
}

// ---- 3e-3: the rate-limit anchor only moves when a command is actually sent ----

struct RejectAll;
impl SafetyCheck for RejectAll {
    fn check(&self, _q: &[f64]) -> Result<(), String> {
        Err("in collision".into())
    }
}

fn cfg() -> SafetyConfig {
    SafetyConfig {
        pos: vec![Some((-1.0, 1.0)), Some((-1.0, 1.0))],
        vmax: vec![Some(1.0), Some(1.0)],
        effort: vec![Some(5.0), Some(5.0)],
        watchdog_timeout: None,
        watchdog_action: WatchdogAction::Hold,
        outside: caliper_hal::OutsideLimits::WalkIn,
    }
}

#[test]
fn rejected_commands_do_not_advance_the_rate_limit_anchor() {
    let (b, log) = Mock::new(ControlMode::Position, vec![0.0, 0.0]);
    let dt = 0.01; // vmax·dt = 0.01 rad per command
    let mut sb = SafetyBackend::new(b, SafetyMonitor::new(cfg(), &[0.0, 0.0]), dt);
    sb.add_check(Box::new(RejectAll));
    for _ in 0..10 {
        assert!(sb.command_joint_positions(&[0.5, 0.0]).is_err());
    }
    assert_eq!(
        sb.monitor().last(),
        &[0.0, 0.0],
        "anchor moved on rejections"
    );
    assert!(log.lock().unwrap().is_empty());
}

#[test]
fn a_failed_write_does_not_advance_the_rate_limit_anchor() {
    let (mut b, _) = Mock::new(ControlMode::Position, vec![0.0, 0.0]);
    b.fail_from = Some(0);
    let mut sb = SafetyBackend::new(b, SafetyMonitor::new(cfg(), &[0.0, 0.0]), 0.01);
    for _ in 0..5 {
        assert!(sb.command_joint_positions(&[0.5, 0.0]).is_err());
    }
    assert_eq!(
        sb.monitor().last(),
        &[0.0, 0.0],
        "anchor moved on failed writes"
    );
}

// ---- 3e-2: torque commands are effort-capped by the safety decorator ----

#[test]
fn the_safety_decorator_caps_torques_at_the_effort_limit() {
    let (b, log) = Mock::new(ControlMode::Torque, vec![0.0, 0.0]);
    let mut sb = SafetyBackend::new(b, SafetyMonitor::new(cfg(), &[0.0, 0.0]), 0.01);
    sb.command_joint_torques(&[100.0, -100.0]).unwrap();
    assert_eq!(last(&log), Cmd::Tau(vec![5.0, -5.0]));
}

// ---- 3e-5: a backend error stops the arm (mode hold), never just returns ----

#[test]
fn an_error_mid_run_sends_the_mode_hold() {
    let (mut b, log) = Mock::new(ControlMode::Velocity, vec![0.0, 0.0]);
    b.fail_from = Some(3); // the 4th velocity write fails ...
    let mut lp = ControlLoop::new(b, pendulum(), 1e-3).unwrap();
    lp.backend_mut().fail_from = Some(3);
    let mut sp = HoldSetpoint::new(vec![0.2, 0.0]);
    let err = lp.run_to(&mut sp, 50).unwrap_err();
    assert!(err.to_string().contains("bus write failed"), "{err}");
    // ... and the next thing the loop does is a zero-velocity hold (which also
    // fails on this bus, so the e-stop latches)
    let log = log.lock().unwrap();
    assert_eq!(log[4], Cmd::Vel(vec![0.0, 0.0]), "{log:?}");
    assert_eq!(log.last(), Some(&Cmd::EStop), "{log:?}");
    assert!(lp.monitor().is_estopped());
}

// ---- 3e-1/3e-5: a paced run that completes leaves the arm stopped ----

struct FakeClock(f64);
impl Clock for FakeClock {
    fn now(&mut self) -> f64 {
        self.0
    }
    fn sleep_until(&mut self, t: f64) {
        self.0 = self.0.max(t);
    }
}

#[test]
fn a_completed_paced_run_ends_with_the_mode_hold() {
    let (b, log) = Mock::new(ControlMode::Velocity, vec![0.0, 0.0]);
    let mut lp = ControlLoop::new(b, pendulum(), 1e-3).unwrap();
    let mut sp = HoldSetpoint::new(vec![0.2, 0.0]);
    let mut clock = FakeClock(0.0);
    let no_settle = PacedOpts {
        settle: 0.0,
        ..PacedOpts::default()
    };
    lp.run_paced(&mut sp, 10, &mut clock, &no_settle, &mut |_| true)
        .unwrap();
    {
        let log = log.lock().unwrap();
        assert_eq!(log.len(), 11, "{log:?}"); // 10 ticks + the hold
        assert!(matches!(&log[9], Cmd::Vel(v) if v[0] > 0.0), "{log:?}");
        assert_eq!(log[10], Cmd::Vel(vec![0.0, 0.0]));
    }
    // by default the run settles first (0.5 s of ticks), then holds
    let (b, log) = Mock::new(ControlMode::Velocity, vec![0.0, 0.0]);
    let mut lp = ControlLoop::new(b, pendulum(), 1e-3).unwrap();
    lp.run_paced(&mut sp, 10, &mut clock, &PacedOpts::default(), &mut |_| {
        true
    })
    .unwrap();
    {
        let log = log.lock().unwrap();
        assert_eq!(log.len(), 10 + 500 + 1, "settle ticks + hold");
        assert_eq!(log.last(), Some(&Cmd::Vel(vec![0.0, 0.0])));
    }
    // opting out (to chain runs) leaves the last command in force
    drop(log);
    let (b, log) = Mock::new(ControlMode::Velocity, vec![0.0, 0.0]);
    let mut lp = ControlLoop::new(b, pendulum(), 1e-3).unwrap();
    let opts = PacedOpts {
        hold_at_end: false,
        ..PacedOpts::default()
    };
    lp.run_paced(&mut sp, 10, &mut clock, &opts, &mut |_| true)
        .unwrap();
    assert_eq!(log.lock().unwrap().len(), 10);
}

// ---- decision 8: dropping a loop on hardware leaves no command in force ----

#[test]
fn dropping_a_loop_on_hardware_sends_the_hold() {
    let drive = |rt: bool| {
        let (mut b, log) = Mock::new(ControlMode::Velocity, vec![0.0, 0.0]);
        b.rt = rt;
        let mut lp = ControlLoop::new(b, pendulum(), 1e-3).unwrap();
        lp.step(&mut HoldSetpoint::new(vec![0.2, 0.0]), None)
            .unwrap();
        assert!(matches!(last(&log), Cmd::Vel(v) if v[0] > 0.0));
        (lp, log)
    };
    let (lp, log) = drive(true);
    drop(lp);
    assert_eq!(
        last(&log),
        Cmd::Vel(vec![0.0, 0.0]),
        "hardware: hold on drop"
    );

    let (lp, log) = drive(false);
    let n = log.lock().unwrap().len();
    drop(lp);
    assert_eq!(log.lock().unwrap().len(), n, "a sim is left as it is");

    let (lp, log) = drive(true);
    let n = log.lock().unwrap().len();
    let _backend = lp.into_backend();
    assert_eq!(
        log.lock().unwrap().len(),
        n,
        "a handed-back backend is the caller's"
    );

    let (mut lp, log) = drive(true);
    lp.backend_mut().disable().unwrap();
    let n = log.lock().unwrap().len();
    drop(lp);
    assert_eq!(
        log.lock().unwrap().len(),
        n,
        "a disabled arm gets no hold and no e-stop"
    );
}

// ---- decision 9: torque on hardware needs every joint capped ----

#[test]
fn torque_on_hardware_needs_an_effort_limit_on_every_joint() {
    let mut m = (*pendulum()).clone();
    m.effort_limit[1] = None;
    let m = Arc::new(m);
    let (mut b, log) = Mock::new(ControlMode::Torque, vec![0.0, 0.0]);
    b.rt = true;
    let err = ControlLoop::new(b, m.clone(), 1e-3)
        .err()
        .expect("refused to arm");
    assert!(err.to_string().contains("effort limit"), "{err}");
    assert_eq!(log.lock().unwrap().last(), Some(&Cmd::Disable));
    // a simulation may still drive an uncapped joint
    let (b, _) = Mock::new(ControlMode::Torque, vec![0.0, 0.0]);
    assert!(ControlLoop::new(b, m, 1e-3).is_ok());
}

// ---- review of decisions 8/9 (Codex, 5 Dec) ----

fn count(log: &Arc<Mutex<Vec<Cmd>>>, pred: impl Fn(&Cmd) -> bool) -> usize {
    log.lock().unwrap().iter().filter(|c| pred(c)).count()
}

#[test]
fn a_switch_to_uncapped_torque_stops_exactly_once() {
    let mut m = (*pendulum()).clone();
    m.effort_limit[1] = None;
    let (mut b, log) = Mock::new(ControlMode::Position, vec![0.0, 0.0]);
    b.rt = true;
    let mut lp = ControlLoop::new(b, Arc::new(m), 1e-3).unwrap();
    lp.backend_mut().set_mode(ControlMode::Torque).unwrap();
    let err = lp
        .run_paced(
            &mut HoldSetpoint::new(vec![0.1, 0.0]),
            5,
            &mut FakeClock(0.0),
            &PacedOpts::default(),
            &mut |_| true,
        )
        .unwrap_err();
    assert!(err.to_string().contains("effort limit"), "{err}");
    // the torque hold is refused too (joint 1 has no cap), so: one e-stop,
    // and no torque ever sent
    assert_eq!(count(&log, |c| *c == Cmd::EStop), 1);
    assert_eq!(count(&log, |c| matches!(c, Cmd::Tau(_))), 0);
}

#[test]
fn a_nan_effort_cap_is_refused_not_a_panic() {
    let m = pendulum();
    let mut cfg = SafetyConfig::from_model(&m);
    cfg.effort[0] = Some(f64::NAN);
    assert!(cfg.validate().is_err());
    assert!(SafetyMonitor::anchored(cfg.clone(), &[0.0, 0.0]).is_err());
    // a monitor built without validation still cannot make the loop panic
    let (b, log) = Mock::new(ControlMode::Torque, vec![0.0, 0.0]);
    let mut lp = ControlLoop::new(b, m, 1e-3)
        .unwrap()
        .with_monitor(SafetyMonitor::new(cfg, &[0.0, 0.0]));
    assert!(
        lp.step(&mut HoldSetpoint::new(vec![0.1, 0.0]), None)
            .is_err()
    );
    assert!(lp.hold().is_err());
    drop(lp);
    assert_eq!(count(&log, |c| matches!(c, Cmd::Tau(_))), 0);
}

#[test]
fn an_effort_vector_shorter_than_the_model_counts_as_missing_caps() {
    let mut m = (*pendulum()).clone();
    m.effort_limit.truncate(1);
    let (mut b, _log) = Mock::new(ControlMode::Torque, vec![0.0, 0.0]);
    b.rt = true;
    let err = ControlLoop::new(b, Arc::new(m), 1e-3)
        .err()
        .expect("refused");
    assert!(err.to_string().contains("joint 1"), "{err}");
}

#[test]
fn dropping_right_after_a_completed_paced_run_sends_no_second_hold() {
    let (mut b, log) = Mock::new(ControlMode::Velocity, vec![0.0, 0.0]);
    b.rt = true;
    let mut lp = ControlLoop::new(b, pendulum(), 1e-3).unwrap();
    let opts = PacedOpts {
        settle: 0.0,
        ..PacedOpts::default()
    };
    lp.run_paced(
        &mut HoldSetpoint::new(vec![0.2, 0.0]),
        10,
        &mut FakeClock(0.0),
        &opts,
        &mut |_| true,
    )
    .unwrap();
    let n = log.lock().unwrap().len();
    assert_eq!(last(&log), Cmd::Vel(vec![0.0, 0.0]));
    drop(lp);
    assert_eq!(log.lock().unwrap().len(), n, "the hold already went out");
}

#[test]
fn a_command_through_backend_mut_after_a_hold_is_held_again_on_drop() {
    let (mut b, log) = Mock::new(ControlMode::Velocity, vec![0.0, 0.0]);
    b.rt = true;
    let mut lp = ControlLoop::new(b, pendulum(), 1e-3).unwrap();
    lp.hold().unwrap();
    lp.backend_mut()
        .command_joint_velocities(&[0.3, 0.0])
        .unwrap();
    drop(lp);
    assert_eq!(
        last(&log),
        Cmd::Vel(vec![0.0, 0.0]),
        "the stray command is held"
    );
}

#[test]
fn infinite_position_limits_still_arm() {
    let m = pendulum();
    let mut cfg = SafetyConfig::from_model(&m);
    cfg.pos[0] = Some((f64::NEG_INFINITY, f64::INFINITY));
    assert!(cfg.validate().is_ok());
    cfg.pos[1] = Some((1.0, -1.0));
    assert!(cfg.validate().is_err());
}

#[test]
fn a_failed_write_after_a_hold_still_gets_the_drop_hold() {
    let (mut b, log) = Mock::new(ControlMode::Velocity, vec![0.0, 0.0]);
    b.rt = true;
    b.fail_from = Some(1); // the hold goes out, the next write "fails" after sending
    let mut lp = ControlLoop::new(b, pendulum(), 1e-3).unwrap();
    lp.hold().unwrap();
    assert!(
        lp.step(&mut HoldSetpoint::new(vec![0.2, 0.0]), None)
            .is_err()
    );
    drop(lp);
    // the drop tried the hold (it fails on this bus too), then e-stopped
    assert_eq!(last(&log), Cmd::EStop);
}

#[test]
fn an_unvalidated_monitor_freezes_joints_with_unusable_limits() {
    let m = pendulum();
    let mut cfg = SafetyConfig::from_model(&m);
    cfg.pos[0] = Some((1.0, -1.0));
    cfg.vmax[1] = Some(f64::NAN);
    let mon = SafetyMonitor::new(cfg, &[0.0, 0.0]); // no panic
    let (q, v) = mon.propose(&[0.5, 0.5], 1e-3);
    assert_eq!(q, vec![0.0, 0.0]);
    assert!(v.clamped_position && v.limited_velocity);
}

#[test]
fn torque_mode_without_a_measured_velocity_is_refused() {
    let (mut b, log) = Mock::new(ControlMode::Torque, vec![0.0, 0.0]);
    b.no_qd = true;
    let mut lp = ControlLoop::new(b, pendulum(), 1e-3).unwrap();
    let err = lp
        .step(&mut HoldSetpoint::new(vec![0.2, 0.0]), None)
        .unwrap_err();
    assert!(err.to_string().contains("velocity"), "{err}");
    assert_eq!(count(&log, |c| matches!(c, Cmd::Tau(_))), 0);
}

#[test]
fn velocity_and_torque_gains_are_separate() {
    let vel_cmd = |g: Gains| {
        let (b, log) = Mock::new(ControlMode::Velocity, vec![0.0, 0.0]);
        let mut lp = ControlLoop::new(b, pendulum(), 1e-3).unwrap().with_gains(g);
        lp.step(&mut HoldSetpoint::new(vec![0.2, 0.0]), None)
            .unwrap();
        match last(&log) {
            Cmd::Vel(v) => v[0],
            c => panic!("{c:?}"),
        }
    };
    let base = vel_cmd(Gains::default());
    assert!(base > 0.0);
    // retuning the torque law leaves velocity mode alone ...
    assert_eq!(vel_cmd(Gains::torque(1.0, 1.0)), base);
    // ... and the velocity gain scales the velocity command
    let half = vel_cmd(Gains {
        velocity_kp: 50.0,
        ..Gains::default()
    });
    assert!((half - base / 2.0).abs() < 1e-12, "{half} vs {base}");
}

#[test]
fn an_unvalidated_monitor_with_a_nan_limit_refuses_the_tick() {
    // Codex pre-0.3.0: the monitor froze the target, but a velocity
    // feed-forward still drove the joint (every NaN comparison is false)
    let m = pendulum();
    let mut cfg = SafetyConfig::from_model(&m);
    cfg.pos[0] = Some((f64::NAN, 10.0));
    let (b, log) = Mock::new(ControlMode::Velocity, vec![0.0, 0.0]);
    let mut lp = ControlLoop::new(b, m, 1e-3)
        .unwrap()
        .with_monitor(SafetyMonitor::new(cfg, &[0.0, 0.0]));
    let err = lp
        .step(&mut HoldSetpoint::new(vec![0.0, 0.0]), None)
        .unwrap_err();
    assert!(err.to_string().contains("position limits"), "{err}");
    assert_eq!(count(&log, |c| matches!(c, Cmd::Vel(_))), 0);
}
