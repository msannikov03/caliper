//! Python bindings (`import caliper`) — the scripting / analysis face.
use caliper::dynamics::{self, DynError, GRAVITY_EARTH};
use caliper::hal::{
    ControlLoop as EngineLoop, DatasetReader as EngineReader, DatasetSpec, Frame, Gains,
    HoldSetpoint, JointMap, LeaderFollowerSource, PhysicsSimBackend, Recorder as EngineRecorder,
    RobotBackend, SafetyConfig, SafetyMonitor as EngineMonitor, SimBackend,
};
use caliper::ik::{IkOpts, RedundancyOpts, ik, nullspace_step, resolved_rate};
use caliper::kinematics::{JacFrame, Jacobian, SingularityKind, SingularityParams, jacobian};
use caliper::model::Model;
use caliper::motion::{
    CartesianMoveOpts, MotionLimits as EngineLimits, MotionLimitsConfig, Trajectory as EngineTraj,
    move_c, move_j, move_l, retime_time_optimal,
};
use caliper::planning::reach::{ReachChecker as EngineReach, ReachConfig, ReachStatus};
use caliper::planning::{PlanError, Planner as EnginePlanner, PlannerConfig};
use caliper::spatial::{Se3, Twist, rotation_from_matrix};
use caliper_collision::{CollisionError, CollisionModel as EngineCollision, WorldScene};
use caliper_dataset::{
    DatasetReader as EngineReaderV3, DatasetSpec as DatasetSpecV3, DatasetWriter as EngineWriterV3,
    FeatureSpec,
};
use caliper_sim_mujoco::mjcf::{
    Actuation, ContactMaterial, MjcfOptions, PropSpec, mjcf_from_model,
};
use caliper_sim_mujoco::task::TaskProp;
use nalgebra::{DMatrix, Matrix3, Vector3};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::sync::{Arc, Mutex};

/// Engine version string.
#[pyfunction]
fn version() -> &'static str {
    caliper::VERSION
}

/// A robot model loaded from URDF.
#[pyclass]
struct Robot {
    inner: caliper::model::Robot,
}

#[pymethods]
impl Robot {
    /// Load a robot from a URDF file.
    #[staticmethod]
    fn from_urdf(path: &str) -> PyResult<Self> {
        caliper::model::Robot::from_urdf(std::path::Path::new(path))
            .map(|inner| Robot { inner })
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[getter]
    fn ndof(&self) -> usize {
        self.inner.ndof()
    }

    #[getter]
    fn joint_names(&self) -> Vec<String> {
        self.inner.joint_names.clone()
    }

    /// Per-joint position limits as `(lo, hi)` tuples; `None` for an unbounded
    /// (continuous) joint. Length = ndof.
    #[getter]
    fn joint_limits(&self) -> Vec<Option<(f64, f64)>> {
        self.inner.model.limits.clone()
    }

    /// Name of the default tip frame (the last-registered link frame).
    fn tip_frame(&self) -> String {
        let model = &self.inner.model;
        model.frame_name(model.tip_frame()).to_string()
    }

    /// Names of every queryable link frame, in registration order.
    fn frame_names(&self) -> Vec<String> {
        self.inner
            .model
            .frames
            .iter()
            .map(|f| f.name.clone())
            .collect()
    }

    /// Forward kinematics: world pose of `frame` (default = tip frame) at `q`,
    /// returned as a 4×4 row-major homogeneous matrix.
    #[pyo3(signature = (q, frame=None))]
    fn fk(&self, q: Vec<f64>, frame: Option<&str>) -> PyResult<Vec<Vec<f64>>> {
        let model = &self.inner.model;
        if q.len() != model.ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "q has length {}, expected ndof={}",
                q.len(),
                model.ndof
            )));
        }
        let f = resolve_frame(model, frame)?;
        let pose = caliper::kinematics::fk_frame(model, &q, f);
        let r = pose.rotation();
        let t = pose.translation();
        Ok(vec![
            vec![r[(0, 0)], r[(0, 1)], r[(0, 2)], t[0]],
            vec![r[(1, 0)], r[(1, 1)], r[(1, 2)], t[1]],
            vec![r[(2, 0)], r[(2, 1)], r[(2, 2)], t[2]],
            vec![0.0, 0.0, 0.0, 1.0],
        ])
    }

    /// Geometric Jacobian (6×ndof, rows `[v; ω]`) of `frame` (default = tip) at
    /// `q`. `reference` is `"world"` (default, LOCAL_WORLD_ALIGNED) or `"body"`
    /// (LOCAL). Returned as a 6×N row-major matrix.
    #[pyo3(signature = (q, frame=None, reference=None))]
    fn jacobian(
        &self,
        q: Vec<f64>,
        frame: Option<&str>,
        reference: Option<&str>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let model = &self.inner.model;
        if q.len() != model.ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "q has length {}, expected ndof={}",
                q.len(),
                model.ndof
            )));
        }
        let f = resolve_frame(model, frame)?;
        let jframe = match reference.unwrap_or("world") {
            "world" => caliper::kinematics::JacFrame::World,
            "body" => caliper::kinematics::JacFrame::Body,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "unknown reference frame `{other}` (expected \"world\" or \"body\")"
                )));
            }
        };
        let (_, jac) = caliper::kinematics::jacobian(model, &q, f, jframe);
        let (rows, cols) = (jac.nrows(), jac.ncols());
        let mut out = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut row = Vec::with_capacity(cols);
            for c in 0..cols {
                row.push(jac[(r, c)]);
            }
            out.push(row);
        }
        Ok(out)
    }

    /// Inverse kinematics. `target` is a 4×4 COLUMN-MAJOR homogeneous matrix
    /// (outer Vec = 4 columns, each length 4; `target[col][row]`) or the flat
    /// 16-element column-major equivalent — the ONE pose convention shared by
    /// every pose-accepting method. NOTE fk() returns ROW-MAJOR — to feed fk()
    /// into ik() you must transpose. Returns a dict {success, q, residual,
    /// iters, restarts_used}. residual is the SE(3) log6 norm (mixed
    /// linear+angular), not metres.
    #[pyo3(signature = (target, seed, frame=None))]
    fn ik(
        &self,
        py: Python<'_>,
        target: PoseInput,
        seed: Vec<f64>,
        frame: Option<&str>,
    ) -> PyResult<Py<PyDict>> {
        let model = &self.inner.model;
        if seed.len() != model.ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "seed has length {}, expected ndof={}",
                seed.len(),
                model.ndof
            )));
        }
        finite_or_err("seed", &seed)?;
        let target_se3 = se3_from_pose("target", &target)?;
        let f = resolve_frame(model, frame)?;
        let res = ik(model, f, &target_se3, &seed, &IkOpts::default());
        let d = PyDict::new(py);
        d.set_item("success", res.success)?;
        d.set_item("q", res.q)?;
        d.set_item("residual", res.residual)?;
        d.set_item("iters", res.iters)?;
        d.set_item("restarts_used", res.restarts_used)?;
        Ok(d.into())
    }

    /// Closed-form (analytic) inverse kinematics for a canonical spherical-wrist
    /// 6R arm. `target` is a 4×4 COLUMN-MAJOR homogeneous matrix or flat-16
    /// (same convention as `ik()`: `target[col][row]`; the rotation block is
    /// projected onto SO(3)).
    /// `seed` (optional, length ndof) places the branch nearest the seed first.
    /// Returns `None` when the model is NOT a recognised spherical-wrist 6R (fall
    /// back to the numeric `ik()`); otherwise the list of branch configs (each
    /// length ndof, seed-nearest first), or `[]` when recognised-but-unreachable.
    #[pyo3(signature = (target, seed=None, frame=None))]
    fn analytic_ik(
        &self,
        target: PoseInput,
        seed: Option<Vec<f64>>,
        frame: Option<&str>,
    ) -> PyResult<Option<Vec<Vec<f64>>>> {
        let model = &self.inner.model;
        let target_se3 = se3_from_pose("target", &target)?;
        if let Some(s) = &seed {
            if s.len() != model.ndof {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "seed has length {}, expected ndof={}",
                    s.len(),
                    model.ndof
                )));
            }
            finite_or_err("seed", s)?;
        }
        let f = resolve_frame(model, frame)?;
        Ok(caliper::ik::analytic_ik_6r(
            model,
            f,
            &target_se3,
            seed.as_deref(),
        ))
    }

    /// Singularity analysis at `q` (World / LOCAL_WORLD_ALIGNED). Dict with every
    /// SingularityReport field. `kind` is lowercase: "none"|"wrist"|"elbow"|"boundary".
    #[pyo3(signature = (q, frame=None))]
    fn analyze(&self, py: Python<'_>, q: Vec<f64>, frame: Option<&str>) -> PyResult<Py<PyDict>> {
        let model = &self.inner.model;
        if q.len() != model.ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "q has length {}, expected ndof={}",
                q.len(),
                model.ndof
            )));
        }
        finite_or_err("q", &q)?;
        let f = resolve_frame(model, frame)?;
        let (_, jac) = jacobian(model, &q, f, JacFrame::World);
        let rep = Jacobian(jac).analyze(&SingularityParams::default());
        let d = PyDict::new(py);
        d.set_item("manipulability", rep.manipulability)?;
        d.set_item("condition_number", rep.condition_number)?;
        d.set_item("sigma_min", rep.sigma_min)?;
        d.set_item("kind", kind_str(rep.kind))?;
        d.set_item("offending_joints", rep.offending_joints)?;
        d.set_item("nullspace_basis", dmatrix_to_rows(&rep.nullspace_basis))?;
        d.set_item(
            "escape_direction",
            rep.escape_direction.iter().copied().collect::<Vec<f64>>(),
        )?;
        d.set_item("sigma", rep.sigma.to_vec())?;
        Ok(d.into())
    }

    /// Yoshikawa manipulability (∏σ) at `q` (World frame).
    #[pyo3(signature = (q, frame=None))]
    fn manipulability(&self, q: Vec<f64>, frame: Option<&str>) -> PyResult<f64> {
        let model = &self.inner.model;
        if q.len() != model.ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "q has length {}, expected ndof={}",
                q.len(),
                model.ndof
            )));
        }
        finite_or_err("q", &q)?;
        let f = resolve_frame(model, frame)?;
        let (_, jac) = jacobian(model, &q, f, JacFrame::World);
        Ok(Jacobian(jac).manipulability())
    }

    /// Translational manipulability ellipsoid at the frame origin, WORLD coords.
    /// Returns (axes, radii): `axes` is 3×3 with COLUMN c = the c-th principal
    /// axis (unit eigenvector of Jv·Jvᵀ); `radii[c]` = sqrt(eigenvalue) = the
    /// singular value along that axis. Order is eigen-order (unsorted, paired).
    #[pyo3(signature = (q, frame=None))]
    fn ellipsoid(&self, q: Vec<f64>, frame: Option<&str>) -> PyResult<(Vec<Vec<f64>>, Vec<f64>)> {
        let model = &self.inner.model;
        if q.len() != model.ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "q has length {}, expected ndof={}",
                q.len(),
                model.ndof
            )));
        }
        finite_or_err("q", &q)?;
        let f = resolve_frame(model, frame)?;
        let (_, jac) = jacobian(model, &q, f, JacFrame::World);
        let jv = jac.rows(0, 3).into_owned(); // 3 × N
        // STATIC Matrix3 core (no DMatrix→Matrix3 .into(), which is absent in 0.35).
        let a = Matrix3::from_fn(|r, c| jv.row(r).dot(&jv.row(c)));
        let eig = nalgebra::SymmetricEigen::new(a);
        let mut axes = vec![vec![0.0_f64; 3]; 3];
        let mut radii = vec![0.0_f64; 3];
        for c in 0..3 {
            let v = eig.eigenvectors.column(c);
            axes[0][c] = v[0];
            axes[1][c] = v[1];
            axes[2][c] = v[2];
            radii[c] = eig.eigenvalues[c].max(0.0).sqrt();
        }
        Ok((axes, radii))
    }

    /// Rest-to-rest jerk-limited time-synchronized joint move.
    #[pyo3(signature = (q_start, q_goal, limits=None))]
    fn move_j(
        &self,
        q_start: Vec<f64>,
        q_goal: Vec<f64>,
        limits: Option<MotionLimits>,
    ) -> PyResult<Trajectory> {
        let model = &self.inner.model;
        if q_start.len() != model.ndof || q_goal.len() != model.ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "q_start/q_goal must have length ndof={}",
                model.ndof
            )));
        }
        finite_or_err("q_start", &q_start)?;
        finite_or_err("q_goal", &q_goal)?;
        let lim = motion_limits(model, limits)?;
        move_j(model, &q_start, &q_goal, &lim)
            .map(|inner| Trajectory { inner })
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Cartesian straight line (MOVE_L) from q_start to a 4×4 COLUMN-MAJOR
    /// target (same convention as ik(): target[col][row], or flat-16).
    #[pyo3(signature = (q_start, target, frame=None, limits=None))]
    fn move_l(
        &self,
        q_start: Vec<f64>,
        target: PoseInput,
        frame: Option<&str>,
        limits: Option<MotionLimits>,
    ) -> PyResult<Trajectory> {
        let model = &self.inner.model;
        if q_start.len() != model.ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "q_start length must be ndof={}",
                model.ndof
            )));
        }
        finite_or_err("q_start", &q_start)?;
        let goal = se3_from_pose("target", &target)?;
        let f = resolve_frame(model, frame)?;
        let lim = motion_limits(model, limits)?;
        let opts = CartesianMoveOpts::defaults(lim);
        move_l(model, f, &q_start, &goal, &opts)
            .map(|inner| Trajectory { inner })
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Cartesian circular arc (MOVE_C) from q_start THROUGH the `via` point
    /// ([x, y, z], meters) to a 4×4 COLUMN-MAJOR end pose (same convention as
    /// move_l(): target[col][row], or flat-16). The arc is the unique circle
    /// through the start/via/end tip positions, swept the short way so it
    /// passes the via en route to the end; orientation slerps start→end.
    #[pyo3(signature = (q_start, via, target, frame=None, limits=None))]
    fn move_c(
        &self,
        q_start: Vec<f64>,
        via: Vec<f64>,
        target: PoseInput,
        frame: Option<&str>,
        limits: Option<MotionLimits>,
    ) -> PyResult<Trajectory> {
        let model = &self.inner.model;
        if q_start.len() != model.ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "q_start length must be ndof={}",
                model.ndof
            )));
        }
        if via.len() != 3 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "via must be [x, y, z] (3 values, m), got {} value(s)",
                via.len()
            )));
        }
        finite_or_err("q_start", &q_start)?;
        finite_or_err("via", &via)?;
        let goal = se3_from_pose("target", &target)?;
        let f = resolve_frame(model, frame)?;
        let lim = motion_limits(model, limits)?;
        let opts = CartesianMoveOpts::defaults(lim);
        move_c(
            model,
            f,
            &q_start,
            &Vector3::new(via[0], via[1], via[2]),
            &goal,
            &opts,
        )
        .map(|inner| Trajectory { inner })
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Time-optimal (acceleration-limited, corner-stop bang-bang TOPP) retiming
    /// of a waypoint path (each row length = ndof). `vmax`/`amax` are per-joint
    /// bounds (pass both or neither; default = model limits). Jerk is NOT
    /// limited — bang-bang has step accelerations, so `jerk_limit` reports inf.
    #[pyo3(signature = (waypoints, vmax=None, amax=None, dt=1e-3))]
    fn retime_time_optimal(
        &self,
        waypoints: Vec<Vec<f64>>,
        vmax: Option<Vec<f64>>,
        amax: Option<Vec<f64>>,
        dt: f64,
    ) -> PyResult<Trajectory> {
        let model = &self.inner.model;
        for (i, w) in waypoints.iter().enumerate() {
            if w.len() != model.ndof {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "waypoint {i} has length {}, expected ndof={}",
                    w.len(),
                    model.ndof
                )));
            }
            finite_or_err("waypoints", w)?;
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "dt must be a finite number of seconds > 0, got {dt}"
            )));
        }
        let mut lim = match (vmax, amax) {
            (None, None) => motion_limits(model, None)?,
            (Some(v), Some(a)) => {
                for (label, xs) in [("vmax", &v), ("amax", &a)] {
                    if xs.len() != model.ndof {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "{label} has length {}, expected ndof={}",
                            xs.len(),
                            model.ndof
                        )));
                    }
                    if xs.iter().any(|x| !x.is_finite() || *x <= 0.0) {
                        return Err(pyo3::exceptions::PyValueError::new_err(format!(
                            "{label} must be finite and > 0"
                        )));
                    }
                }
                EngineLimits {
                    vmax: v,
                    amax: a,
                    jmax: vec![],
                }
            }
            (v, _) => {
                let got = if v.is_some() {
                    "only vmax"
                } else {
                    "only amax"
                };
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "pass both vmax and amax, or neither (got {got}); the pair replaces the model limits together"
                )));
            }
        };
        // TOPP is jerk-unlimited; report that honestly through Trajectory.jerk_limit.
        lim.jmax = vec![f64::INFINITY; model.ndof];
        retime_time_optimal(&waypoints, &lim, dt)
            .map(|inner| Trajectory { inner })
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Resolved-rate (operational-space) control: joint velocities `qd` realizing
    /// the desired end-effector spatial velocity `v` (length-6 `[v; ω]`, world-
    /// aligned) at `q`, via the manipulability-gated damped pseudo-inverse.
    #[pyo3(signature = (q, v, frame=None))]
    fn resolved_rate(&self, q: Vec<f64>, v: Vec<f64>, frame: Option<&str>) -> PyResult<Vec<f64>> {
        let model = &self.inner.model;
        self.check_redundancy_args(&q, &v)?;
        let f = resolve_frame(model, frame)?;
        Ok(resolved_rate(model, f, &q, &v, &RedundancyOpts::default()))
    }

    /// Resolved-rate with a null-space secondary objective:
    /// `qd = J⁺·v + (I − J⁺J)·z`. `z` (length ndof) is a desired joint velocity
    /// for a secondary goal; only its component inside ker(J) is applied, so the
    /// secondary motion leaves the end-effector velocity unchanged.
    #[pyo3(signature = (q, v, z, frame=None))]
    fn nullspace_step(
        &self,
        q: Vec<f64>,
        v: Vec<f64>,
        z: Vec<f64>,
        frame: Option<&str>,
    ) -> PyResult<Vec<f64>> {
        let model = &self.inner.model;
        self.check_redundancy_args(&q, &v)?;
        if z.len() != model.ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "z has length {}, expected ndof={}",
                z.len(),
                model.ndof
            )));
        }
        finite_or_err("z", &z)?;
        let f = resolve_frame(model, frame)?;
        Ok(nullspace_step(
            model,
            f,
            &q,
            &v,
            &z,
            &RedundancyOpts::default(),
        ))
    }

    /// Inverse dynamics (RNEA): tau = ID(q,qd,qdd) incl. gravity + Coriolis (ndof).
    #[pyo3(signature = (q, qd, qdd, gravity=None))]
    fn rnea(
        &self,
        q: Vec<f64>,
        qd: Vec<f64>,
        qdd: Vec<f64>,
        gravity: Option<[f64; 3]>,
    ) -> PyResult<Vec<f64>> {
        let m = &self.inner.model;
        for (l, x) in [("q", &q), ("qd", &qd), ("qdd", &qdd)] {
            if x.len() != m.ndof {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{l} length {} != ndof {}",
                    x.len(),
                    m.ndof
                )));
            }
            finite_or_err(l, x)?;
        }
        dynamics::rnea(m, &q, &qd, &qdd, &grav(gravity))
            .map(|t| t.as_slice().to_vec())
            .map_err(dyn_err)
    }

    /// Joint-space mass matrix M(q) (CRBA): ndof×ndof symmetric PD, row-major.
    fn crba(&self, q: Vec<f64>) -> PyResult<Vec<Vec<f64>>> {
        let m = &self.inner.model;
        if q.len() != m.ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "q length {} != ndof {}",
                q.len(),
                m.ndof
            )));
        }
        finite_or_err("q", &q)?;
        dynamics::crba(m, &q)
            .map(|mm| dmatrix_to_rows(&mm))
            .map_err(dyn_err)
    }

    /// Forward dynamics: qdd = M(q)⁻¹ (tau − C(q,qd)qd − g(q)) (ndof).
    #[pyo3(signature = (q, qd, tau, gravity=None))]
    fn forward_dynamics(
        &self,
        q: Vec<f64>,
        qd: Vec<f64>,
        tau: Vec<f64>,
        gravity: Option<[f64; 3]>,
    ) -> PyResult<Vec<f64>> {
        let m = &self.inner.model;
        for (l, x) in [("q", &q), ("qd", &qd), ("tau", &tau)] {
            if x.len() != m.ndof {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{l} length {} != ndof {}",
                    x.len(),
                    m.ndof
                )));
            }
            finite_or_err(l, x)?;
        }
        dynamics::forward_dynamics(m, &q, &qd, &tau, &grav(gravity))
            .map(|a| a.as_slice().to_vec())
            .map_err(dyn_err)
    }

    /// Gravity torque only: g(q) = rnea(q,0,0,gravity) (ndof).
    #[pyo3(signature = (q, gravity=None))]
    fn gravity_torque(&self, q: Vec<f64>, gravity: Option<[f64; 3]>) -> PyResult<Vec<f64>> {
        let m = &self.inner.model;
        if q.len() != m.ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "q length {} != ndof {}",
                q.len(),
                m.ndof
            )));
        }
        finite_or_err("q", &q)?;
        let z = vec![0.0; m.ndof];
        dynamics::rnea(m, &q, &z, &z, &grav(gravity))
            .map(|t| t.as_slice().to_vec())
            .map_err(dyn_err)
    }

    /// Mass-weighted world center of mass `[x,y,z]` at `q` (metres). Sums the
    /// movable links (fixed base excluded), matching Pinocchio's `centerOfMass`.
    fn center_of_mass(&self, q: Vec<f64>) -> PyResult<[f64; 3]> {
        let m = &self.inner.model;
        if q.len() != m.ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "q length {} != ndof {}",
                q.len(),
                m.ndof
            )));
        }
        finite_or_err("q", &q)?;
        dynamics::center_of_mass(m, &q)
            .map(|c| [c.x, c.y, c.z])
            .map_err(dyn_err)
    }

    /// Total mass of the movable mechanism (kg); fixed base excluded, matching
    /// the sum of Pinocchio's movable-body masses.
    #[getter]
    fn total_mass(&self) -> f64 {
        dynamics::total_mass(&self.inner.model)
    }

    /// True iff the URDF carried `<inertial>` on every link (dynamics available).
    #[getter]
    fn has_inertia(&self) -> bool {
        self.inner.model.has_inertia
    }

    fn __repr__(&self) -> String {
        format!(
            "Robot(name='{}', ndof={})",
            self.inner.name,
            self.inner.ndof()
        )
    }
}

impl Robot {
    /// Shared validation for the redundancy-resolution entry points: `q` is a
    /// finite config of length ndof, `v` a finite length-6 spatial velocity.
    /// (The engine silently returns zeros on bad input; the FFI boundary errors.)
    fn check_redundancy_args(&self, q: &[f64], v: &[f64]) -> PyResult<()> {
        let ndof = self.inner.model.ndof;
        if q.len() != ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "q has length {}, expected ndof={ndof}",
                q.len()
            )));
        }
        if v.len() != 6 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "v has length {}, expected 6 ([v; omega])",
                v.len()
            )));
        }
        finite_or_err("q", q)?;
        finite_or_err("v", v)
    }
}

/// A planned trajectory you can sample (MATLAB-style for plotting).
#[pyclass]
struct Trajectory {
    inner: EngineTraj,
}

#[pymethods]
impl Trajectory {
    #[getter]
    fn duration(&self) -> f64 {
        self.inner.duration()
    }
    #[getter]
    fn ndof(&self) -> usize {
        self.inner.ndof()
    }
    #[getter]
    fn completed(&self) -> bool {
        self.inner.completed
    }
    #[getter]
    fn reached(&self) -> f64 {
        self.inner.reached
    }
    #[getter]
    fn vel_limit(&self) -> Vec<f64> {
        self.inner.limits().vmax.clone()
    }
    #[getter]
    fn accel_limit(&self) -> Vec<f64> {
        self.inner.limits().amax.clone()
    }
    #[getter]
    fn jerk_limit(&self) -> Vec<f64> {
        self.inner.limits().jmax.clone()
    }

    /// (q, qd, qdd) at time t (clamped to [0,duration]).
    fn sample(&self, t: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let s = self.inner.sample(t);
        (s.q, s.qd, s.qdd)
    }
    fn q_at(&self, t: f64) -> Vec<f64> {
        self.inner.q_at(t)
    }

    /// (times, q[N][ndof], qd[N][ndof], qdd[N][ndof]); times[0]=0, last=duration.
    #[allow(clippy::type_complexity)]
    fn sample_uniform(
        &self,
        dt: f64,
    ) -> PyResult<(Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        // clamp: dt<=0/NaN would make n overflow / allocate unbounded.
        let dt = if dt.is_finite() && dt > 1e-4 {
            dt.min(10.0)
        } else {
            1e-2
        };
        let dur = self.inner.duration();
        // A non-finite duration (e.g. an inf duration from a degenerate plan)
        // makes `(dur/dt).ceil() as usize` overflow → panic across FFI. dt is
        // finite & > 0 by the clamp above; guard dur before the cast.
        if !dur.is_finite() || dur < 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "trajectory duration is not finite; cannot sample uniformly",
            ));
        }
        let n = ((dur / dt).ceil() as usize).max(1) + 1;
        let mut times = Vec::with_capacity(n);
        let (mut q, mut qd, mut qdd) = (vec![], vec![], vec![]);
        for k in 0..n {
            let t = (k as f64 * dt).min(dur);
            let s = self.inner.sample(t);
            times.push(t);
            q.push(s.q);
            qd.push(s.qd);
            qdd.push(s.qdd);
        }
        Ok((times, q, qd, qdd))
    }
    fn __repr__(&self) -> String {
        format!(
            "Trajectory(ndof={}, duration={:.3}s, completed={})",
            self.inner.ndof(),
            self.inner.duration(),
            self.inner.completed
        )
    }
}

/// Per-joint motion limits (vel/accel/jerk) — MATLAB-friendly override.
#[pyclass(from_py_object)]
#[derive(Clone)]
struct MotionLimits {
    inner: EngineLimits,
}

#[pymethods]
impl MotionLimits {
    #[new]
    fn new(vel: Vec<f64>, accel: Vec<f64>, jerk: Vec<f64>) -> PyResult<Self> {
        if vel.len() != accel.len() || vel.len() != jerk.len() {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "vel/accel/jerk must all have one value per joint, got lengths {}/{}/{}",
                vel.len(),
                accel.len(),
                jerk.len()
            )));
        }
        // Unlike other entry points, the engine never re-validates these — a
        // non-finite or non-positive limit makes planning produce an inf/NaN
        // duration, which later overflows the integer step count (see B4). Guard
        // here so the FFI boundary never admits an unphysical limit.
        for (label, xs) in [("vel", &vel), ("accel", &accel), ("jerk", &jerk)] {
            if xs.iter().any(|x| !x.is_finite() || *x <= 0.0) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{label} must be finite and > 0"
                )));
            }
        }
        Ok(MotionLimits {
            inner: EngineLimits {
                vmax: vel,
                amax: accel,
                jmax: jerk,
            },
        })
    }
    #[staticmethod]
    #[pyo3(signature = (robot, accel_ratio=5.0, jerk_ratio=10.0, vel_scale=1.0, default_vel=1.0))]
    fn from_robot(
        robot: &Robot,
        accel_ratio: f64,
        jerk_ratio: f64,
        vel_scale: f64,
        default_vel: f64,
    ) -> PyResult<Self> {
        let cfg = MotionLimitsConfig {
            default_vel,
            accel_ratio,
            jerk_ratio,
            vel_scale,
            overrides: vec![],
        };
        EngineLimits::from_model(&robot.inner.model, &cfg)
            .map(|inner| MotionLimits { inner })
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }
    #[getter]
    fn vel(&self) -> Vec<f64> {
        self.inner.vmax.clone()
    }
    #[getter]
    fn accel(&self) -> Vec<f64> {
        self.inner.amax.clone()
    }
    #[getter]
    fn jerk(&self) -> Vec<f64> {
        self.inner.jmax.clone()
    }
}

/// Resolve the limits arg: an explicit MotionLimits, or defaults from the model.
fn motion_limits(
    model: &caliper::model::Model,
    limits: Option<MotionLimits>,
) -> PyResult<EngineLimits> {
    match limits {
        // Caller-built limits must match THIS robot: the engine indexes them
        // per joint, so a short array used to panic across PyO3.
        Some(l) if l.inner.vmax.len() != model.ndof => {
            Err(pyo3::exceptions::PyValueError::new_err(format!(
                "limits have {} joint(s) but the robot has ndof={}",
                l.inner.vmax.len(),
                model.ndof
            )))
        }
        Some(l) => Ok(l.inner),
        None => EngineLimits::from_model(model, &MotionLimitsConfig::default())
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string())),
    }
}

/// Resolve a frame name to its index, defaulting to the tip frame.
fn resolve_frame(model: &caliper::model::Model, frame: Option<&str>) -> PyResult<usize> {
    match frame {
        None => Ok(model.tip_frame()),
        Some(name) => model.frame_id(name).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("unknown frame `{name}`"))
        }),
    }
}

/// A frame argument at the FFI boundary: a frame NAME (the unified
/// convention), or a raw frame index where an integer was already accepted
/// pre-unification (`Planner.plan_to_pose`, `ReachChecker`) — back-compat.
#[derive(FromPyObject)]
enum FrameArg {
    Index(usize),
    Name(String),
}

/// Resolve an optional [`FrameArg`] to a frame index, defaulting to the tip.
fn resolve_frame_arg(model: &caliper::model::Model, frame: Option<&FrameArg>) -> PyResult<usize> {
    match frame {
        None => Ok(model.tip_frame()),
        Some(FrameArg::Name(name)) => resolve_frame(model, Some(name.as_str())),
        Some(FrameArg::Index(i)) => {
            if *i >= model.frames.len() {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "frame index {i} out of range ({} frames)",
                    model.frames.len()
                )));
            }
            Ok(*i)
        }
    }
}

/// Lowercase kind tag for the Python dict (idiomatic snake on the Python side).
fn kind_str(k: SingularityKind) -> &'static str {
    match k {
        SingularityKind::None => "none",
        SingularityKind::Wrist => "wrist",
        SingularityKind::Elbow => "elbow",
        SingularityKind::Boundary => "boundary",
    }
}

fn grav(g: Option<[f64; 3]>) -> Vector3<f64> {
    g.map(|a| Vector3::new(a[0], a[1], a[2]))
        .unwrap_or(GRAVITY_EARTH)
}
fn dyn_err(e: DynError) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(e.to_string())
}
fn hal_err(e: caliper::hal::Error) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(e.to_string())
}
fn col_err(e: CollisionError) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(e.to_string())
}
fn ds_err(e: caliper_dataset::Error) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(e.to_string())
}
fn plan_err(e: PlanError) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(e.to_string())
}
fn world_scene(ground: Option<f64>, boxes: Option<Vec<([f64; 3], [f64; 3])>>) -> WorldScene {
    let mut s = WorldScene::new();
    if let Some(z) = ground {
        s = s.with_ground(z);
    }
    for (c, h) in boxes.unwrap_or_default() {
        s = s.add_box(c, h);
    }
    s
}
/// A Cartesian pose argument at the FFI boundary. Every pose-accepting entry
/// point takes the SAME two forms: a 4×4 COLUMN-MAJOR nested list (outer =
/// 4 columns, each length 4; `pose[col][row]` — the convention `ik()` always
/// used) or its flat 16-element column-major equivalent.
/// (`Planner.plan_to_pose` additionally grandfathers the legacy flat
/// 12-element row-major form — see [`se3_from_pose_or_legacy12`].)
#[derive(FromPyObject)]
enum PoseInput {
    /// 4×4 nested, column-major: `pose[col][row]`.
    Nested(Vec<Vec<f64>>),
    /// Flat column-major: 16 values (column 0 rows 0..4, column 1, …).
    Flat(Vec<f64>),
}

/// The ONE pose extractor behind every pose-accepting method: [`PoseInput`]
/// → `Se3`. The rotation block is projected onto SO(3) by
/// [`rotation_from_matrix`] (closed form; slightly non-orthonormal bases are
/// projected, exact half-turns stay exact). The homogeneous part must read
/// `[0, 0, 0, 1]` in the column-major layout: a ROW-major matrix (e.g. the
/// output of `fk()`) is rejected with a hint instead of being silently
/// transposed into a different target.
fn se3_from_pose(label: &str, pose: &PoseInput) -> PyResult<Se3> {
    let shape_err = || {
        pyo3::exceptions::PyValueError::new_err(format!(
            "{label} must be a 4x4 column-major matrix (4 columns of length 4) \
             or a flat 16-element column-major list"
        ))
    };
    // Normalize both forms to flat column-major, then read `at(col, row)`.
    let flat: Vec<f64> = match pose {
        PoseInput::Nested(cols) => {
            if cols.len() != 4 || cols.iter().any(|c| c.len() != 4) {
                return Err(shape_err());
            }
            cols.iter().flatten().copied().collect()
        }
        PoseInput::Flat(v) => {
            if v.len() != 16 {
                return Err(shape_err());
            }
            v.clone()
        }
    };
    finite_or_err(label, &flat)?;
    let at = |col: usize, row: usize| flat[4 * col + row];
    let rot = Matrix3::new(
        at(0, 0),
        at(1, 0),
        at(2, 0),
        at(0, 1),
        at(1, 1),
        at(2, 1),
        at(0, 2),
        at(1, 2),
        at(2, 2),
    );
    let trans = Vector3::new(at(3, 0), at(3, 1), at(3, 2));
    let bottom = [at(0, 3), at(1, 3), at(2, 3), at(3, 3)];
    let tol = 1e-6;
    if bottom[..3].iter().any(|v| v.abs() > tol) || (bottom[3] - 1.0).abs() > tol {
        let looks_row_major = at(3, 0).abs() <= tol
            && at(3, 1).abs() <= tol
            && at(3, 2).abs() <= tol
            && (at(3, 3) - 1.0).abs() <= tol;
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{label}: the homogeneous row must be [0, 0, 0, 1] in the COLUMN-major layout \
             (pose[3] = [tx, ty, tz, 1]); got bottom row {bottom:?}{}",
            if looks_row_major {
                ". This looks like a ROW-major matrix (fk() returns row-major): pass its \
                 transpose, e.g. numpy `pose.T` or `[list(c) for c in zip(*pose)]`"
            } else {
                ""
            }
        )));
    }
    let q = rotation_from_matrix(&rot)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("{label}: {e}")))?;
    Ok(Se3::from_parts(trans, q))
}

/// `Planner.plan_to_pose`'s pose extractor: the unified forms of
/// [`se3_from_pose`], plus the LEGACY pre-unification flat 12-element
/// ROW-MAJOR form (kept for back-compat; new code should pass column-major).
fn se3_from_pose_or_legacy12(label: &str, pose: &PoseInput) -> PyResult<Se3> {
    match pose {
        PoseInput::Flat(v) if v.len() == 12 => se3_from_12(v),
        _ => se3_from_pose(label, pose),
    }
}

/// LEGACY: 12 numbers (9 row-major rotation, then tx,ty,tz) → `Se3`. Only
/// `plan_to_pose` still accepts this form (via [`se3_from_pose_or_legacy12`]).
fn se3_from_12(t: &[f64]) -> PyResult<Se3> {
    if t.len() != 12 || !t.iter().all(|x| x.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "target needs 12 finite values (9 row-major R then tx,ty,tz); got {} value(s){}",
            t.len(),
            if t.iter().all(|x| x.is_finite()) {
                ""
            } else {
                ", including a non-finite (NaN/Inf)"
            }
        )));
    }
    let rot = Matrix3::new(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8]);
    let q = rotation_from_matrix(&rot)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("target: {e}")))?;
    Ok(Se3::from_parts(Vector3::new(t[9], t[10], t[11]), q))
}

/// A torque-driven gravity simulator (fixed-base, no contact).
#[pyclass]
struct Simulator {
    inner: dynamics::Simulator,
    dt: f64,
}

#[pymethods]
impl Simulator {
    #[new]
    #[pyo3(signature = (robot, dt=1e-3, gravity=None, damping=0.0, substeps=4))]
    fn new(
        robot: &Robot,
        dt: f64,
        gravity: Option<[f64; 3]>,
        damping: f64,
        substeps: usize,
    ) -> PyResult<Self> {
        if !(damping.is_finite() && damping >= 0.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "damping must be finite and >= 0 (negative damping injects energy), got {damping}"
            )));
        }
        if !(dt.is_finite() && dt > 0.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "dt must be finite and > 0, got {dt}"
            )));
        }
        let substeps = substeps.max(1);
        let model = std::sync::Arc::new(robot.inner.model.clone());
        let mut inner = dynamics::Simulator::new(model).map_err(dyn_err)?;
        inner.set_gravity(grav(gravity));
        inner
            .set_damping(&vec![damping; robot.inner.model.ndof])
            .map_err(dyn_err)?;
        inner.h_max = (dt / substeps as f64).max(1e-6);
        // One `step()` of `dt` needs `substeps` micro-steps: the engine's
        // substep budget must allow that, or every step is refused (it used to
        // be a fixed 64, so substeps=65 could never step).
        inner.max_substeps = inner.max_substeps.max(substeps);
        Ok(Simulator { inner, dt })
    }
    fn step(&mut self) -> PyResult<()> {
        self.inner.step(self.dt).map_err(dyn_err)
    }
    fn step_n(&mut self, n: usize) -> PyResult<()> {
        for _ in 0..n {
            self.inner.step(self.dt).map_err(dyn_err)?;
        }
        Ok(())
    }
    #[getter]
    fn q(&self) -> Vec<f64> {
        self.inner.q().to_vec()
    }
    #[getter]
    fn qd(&self) -> Vec<f64> {
        self.inner.qd().to_vec()
    }
    #[getter]
    fn time(&self) -> f64 {
        self.inner.time()
    }
    #[getter]
    fn energy(&self) -> f64 {
        self.inner.total_energy()
    }
    fn set_torque(&mut self, tau: Vec<f64>) -> PyResult<()> {
        finite_or_err("tau", &tau)?;
        self.inner.set_torque(&tau).map_err(dyn_err)
    }
    fn set_gravity(&mut self, g: [f64; 3]) {
        self.inner.set_gravity(Vector3::new(g[0], g[1], g[2]));
    }
    fn set_damping(&mut self, d: Vec<f64>) -> PyResult<()> {
        if let Some((i, bad)) = d
            .iter()
            .enumerate()
            .find(|(_, x)| !x.is_finite() || **x < 0.0)
        {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "damping must be finite and >= 0 (negative damping injects energy); damping[{i}] = {bad}"
            )));
        }
        self.inner.set_damping(&d).map_err(dyn_err)
    }
    #[pyo3(signature = (q0=None, qd0=None))]
    fn reset(&mut self, q0: Option<Vec<f64>>, qd0: Option<Vec<f64>>) -> PyResult<()> {
        match (q0, qd0) {
            (None, None) => {
                self.inner.reset();
                Ok(())
            }
            (q, v) => {
                let n = self.inner.ndof();
                let q = q.unwrap_or_else(|| vec![0.0; n]);
                let v = v.unwrap_or_else(|| vec![0.0; n]);
                finite_or_err("q0", &q)?;
                finite_or_err("qd0", &v)?;
                self.inner.reset_to(&q, &v).map_err(dyn_err)
            }
        }
    }
    /// Bake a rollout: (times[N], q[N][ndof], qd[N][ndof]) over `horizon`.
    #[pyo3(signature = (horizon, sample_dt=None))]
    #[allow(clippy::type_complexity)]
    fn rollout(
        &mut self,
        horizon: f64,
        sample_dt: Option<f64>,
    ) -> PyResult<(Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        if !(horizon.is_finite() && horizon > 0.0 && horizon <= 600.0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "horizon must be finite, > 0, and <= 600 s",
            ));
        }
        let sdt = sample_dt.unwrap_or(self.dt).max(1e-4);
        let n = ((horizon / sdt).ceil() as usize).max(1);
        // Advance each sample interval in pieces of at most `dt`, so a coarse
        // sample_dt integrates exactly like stepping at `dt` (same micro-step
        // size, same substep budget) instead of asking the engine for one huge
        // step it must refuse ("diverged" at sample_dt = 0.02 with dt = 1e-3).
        let pieces = ((sdt / self.dt).ceil() as usize).max(1);
        let piece = sdt / pieces as f64;
        let (mut ts, mut qs, mut qds) = (vec![], vec![], vec![]);
        ts.push(self.inner.time());
        qs.push(self.inner.q().to_vec());
        qds.push(self.inner.qd().to_vec());
        for _ in 0..n {
            for _ in 0..pieces {
                self.inner.step(piece).map_err(dyn_err)?;
            }
            ts.push(self.inner.time());
            qs.push(self.inner.q().to_vec());
            qds.push(self.inner.qd().to_vec());
        }
        Ok((ts, qs, qds))
    }
    fn __repr__(&self) -> String {
        let qdmax = self.inner.qd().iter().fold(0.0f64, |a, &x| a.max(x.abs()));
        format!(
            "Simulator(ndof={}, t={:.3}s, |qd|max={:.3})",
            self.inner.ndof(),
            self.inner.time(),
            qdmax
        )
    }
}

/// Reject non-finite inputs (NaN/Inf) before they reach nalgebra's SVD, which
/// does not terminate on a non-finite matrix.
fn finite_or_err(label: &str, xs: &[f64]) -> PyResult<()> {
    if xs.iter().any(|x| !x.is_finite()) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{label} contains a non-finite value (NaN/Inf)"
        )));
    }
    Ok(())
}

fn dmatrix_to_rows(m: &DMatrix<f64>) -> Vec<Vec<f64>> {
    (0..m.nrows())
        .map(|r| (0..m.ncols()).map(|c| m[(r, c)]).collect())
        .collect()
}

// ===== Phase 5: control loop, dataset, collision, safety, teleop =====

/// A deterministic computed-torque control loop over a physical sim backend.
#[pyclass]
struct ControlLoop {
    inner: EngineLoop<PhysicsSimBackend>,
    ndof: usize,
    last_warn: bool,
}

#[pymethods]
impl ControlLoop {
    #[new]
    #[pyo3(signature = (robot, dt=1e-3, kp=100.0, kd=20.0, gravity=None, start=None))]
    fn new(
        robot: &Robot,
        dt: f64,
        kp: f64,
        kd: f64,
        gravity: Option<[f64; 3]>,
        start: Option<Vec<f64>>,
    ) -> PyResult<Self> {
        let m = &robot.inner.model;
        if !m.has_inertia {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "robot has no <inertial> data; control needs dynamics",
            ));
        }
        // A negative kp drives away from the goal; a non-finite gain makes tau NaN
        // and propagates NaN through the backend. Reject before building Gains.
        if !kp.is_finite() || kp < 0.0 || !kd.is_finite() || kd < 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "kp/kd must be finite and >= 0, got kp={kp}, kd={kd}"
            )));
        }
        let model = Arc::new(m.clone());
        let mut backend = PhysicsSimBackend::new(model.clone()).map_err(hal_err)?;
        if let Some(q0) = start {
            if q0.len() != m.ndof {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "start length {} != ndof {}",
                    q0.len(),
                    m.ndof
                )));
            }
            finite_or_err("start", &q0)?;
            backend
                .set_state(&q0, &vec![0.0; m.ndof])
                .map_err(hal_err)?;
        }
        let mut inner = EngineLoop::new(backend, model, dt)
            .map_err(hal_err)?
            .with_gains(Gains::torque(kp, kd));
        if let Some(g) = gravity {
            inner = inner.with_gravity(grav(Some(g)));
        }
        Ok(ControlLoop {
            inner,
            ndof: m.ndof,
            last_warn: false,
        })
    }

    /// Regulate to `goal` for `ticks` steps (no recording).
    fn run_to(&mut self, goal: Vec<f64>, ticks: usize) -> PyResult<()> {
        self.check_goal(&goal)?;
        let mut sp = HoldSetpoint::new(goal);
        self.inner.run_to(&mut sp, ticks).map_err(hal_err)
    }

    /// Regulate to `goal`, recording each tick. Returns (times, states, actions),
    /// where `states` = measured q (observation.state) and `actions` = commanded q.
    #[allow(clippy::type_complexity)]
    fn rollout_to(
        &mut self,
        goal: Vec<f64>,
        ticks: usize,
    ) -> PyResult<(Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        self.check_goal(&goal)?;
        let mut sp = HoldSetpoint::new(goal);
        let frames = self.inner.run_record(&mut sp, ticks).map_err(hal_err)?;
        let times = frames.iter().map(|f| f.t).collect();
        let states = frames.iter().map(|f| f.measured.clone()).collect();
        let actions = frames.iter().map(|f| f.command.clone()).collect();
        Ok((times, states, actions))
    }

    /// Regulate to `goal` for `ticks` steps, calling `callback(frame)` on every
    /// `emit_every`-th tick with a dict {tick, t, measured, measured_qd, command,
    /// warn}. The streamed frames are bit-identical to the `rollout_to` /
    /// `run_record` sequence (same computation; decimation only thins emission —
    /// every tick is still stepped). The callback returns False to cancel
    /// cooperatively (None / any other value continues). Returns the number of
    /// ticks actually executed (== ticks on a full run, fewer on a cancel).
    #[pyo3(signature = (goal, ticks, callback, emit_every=1))]
    fn run_stream(
        &mut self,
        py: Python<'_>,
        goal: Vec<f64>,
        ticks: usize,
        callback: Bound<'_, PyAny>,
        emit_every: usize,
    ) -> PyResult<usize> {
        self.check_goal(&goal)?;
        let mut sp = HoldSetpoint::new(goal);
        // The engine sink can't carry a PyErr; stash it and cancel, then re-raise.
        let mut cb_err: Option<PyErr> = None;
        let mut sink = |f: &Frame| -> bool {
            let call = || -> PyResult<bool> {
                let d = PyDict::new(py);
                d.set_item("tick", f.tick)?;
                d.set_item("t", f.t)?;
                d.set_item("measured", f.measured.clone())?;
                d.set_item("measured_qd", f.measured_qd.clone())?;
                d.set_item("command", f.command.clone())?;
                d.set_item("warn", f.warn)?;
                let ret = callback.call1((d,))?;
                if ret.is_none() {
                    return Ok(true);
                }
                ret.is_truthy()
            };
            match call() {
                Ok(cont) => cont,
                Err(e) => {
                    cb_err = Some(e);
                    false
                }
            }
        };
        let executed = self
            .inner
            .run_stream_every(&mut sp, ticks, emit_every, &mut sink)
            .map_err(hal_err)?;
        match cb_err {
            Some(e) => Err(e),
            None => Ok(executed),
        }
    }

    /// Step the loop ONE tick toward `action` (a joint-space target) and return the
    /// post-step measured q (the next observation). The policy-deployment primitive:
    /// `obs -> policy.predict -> step_with_target -> obs`. Routes through the safety
    /// gate like any command; if the action was clamped/rate-limited, `last_warn`
    /// latches true for this step (so a deploy loop can observe saturation).
    fn step_with_target(&mut self, action: Vec<f64>) -> PyResult<Vec<f64>> {
        self.check_goal(&action)?;
        let mut sp = HoldSetpoint::new(action);
        let frame = self.inner.step(&mut sp, None).map_err(hal_err)?;
        self.last_warn = frame.warn;
        Ok(self.inner.backend().joint_positions())
    }

    /// Latch an e-stop (loop + backend).
    fn estop(&mut self) -> PyResult<()> {
        self.inner.estop().map_err(hal_err)
    }

    #[getter]
    fn q(&self) -> Vec<f64> {
        self.inner.backend().joint_positions()
    }
    #[getter]
    fn qd(&mut self) -> PyResult<Vec<f64>> {
        Ok(self
            .inner
            .backend_mut()
            .read_state()
            .map_err(hal_err)?
            .qd_or_zero())
    }
    #[getter]
    fn time(&self) -> f64 {
        self.inner.time()
    }
    #[getter]
    fn tick(&self) -> u64 {
        self.inner.tick()
    }
    /// True iff the most recent `step_with_target` saturated the command (the safety
    /// gate clamped position or rate-limited velocity) — an out-of-distribution policy
    /// output signal for the deploy loop.
    #[getter]
    fn last_warn(&self) -> bool {
        self.last_warn
    }
    fn __repr__(&self) -> String {
        format!(
            "ControlLoop(ndof={}, t={:.3}s)",
            self.ndof,
            self.inner.time()
        )
    }
}

impl ControlLoop {
    fn check_goal(&self, goal: &[f64]) -> PyResult<()> {
        if goal.len() != self.ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "goal length {} != ndof {}",
                goal.len(),
                self.ndof
            )));
        }
        finite_or_err("goal", goal)
    }
}

/// `caliper.RecorderV21`: writes a LeRobotDataset v2.1 episode to disk.
/// Legacy, kept for the 0.3 series: current lerobot (codebase v3.0) refuses
/// v2.1 datasets without a conversion. `caliper.Recorder` is the v3.0 writer.
#[pyclass(name = "RecorderV21")]
struct Recorder {
    inner: Option<EngineRecorder>,
}

#[pymethods]
impl Recorder {
    #[new]
    #[pyo3(signature = (robot, out, fps=30))]
    fn new(py: Python<'_>, robot: &Robot, out: &str, fps: u32) -> PyResult<Self> {
        PyErr::warn(
            py,
            &py.get_type::<pyo3::exceptions::PyDeprecationWarning>(),
            c"caliper.RecorderV21 writes the legacy LeRobot v2.1 layout, which current lerobot \
              (codebase v3.0) refuses to load without a conversion; use caliper.Recorder \
              (the v3.0 writer, also named RecorderV3)",
            1,
        )?;
        let spec = DatasetSpec::from_model(&robot.inner.model, fps);
        let inner = EngineRecorder::create(out, spec).map_err(hal_err)?;
        Ok(Recorder { inner: Some(inner) })
    }
    fn start_episode(&mut self, task: &str) -> PyResult<()> {
        self.get()?.start_episode(task).map_err(hal_err)
    }
    fn append(&mut self, state: Vec<f64>, action: Vec<f64>, t: f64) -> PyResult<()> {
        finite_or_err("state", &state)?;
        finite_or_err("action", &action)?;
        self.get()?
            .append_frame(&state, &action, t)
            .map_err(hal_err)
    }
    fn finalize_episode(&mut self) -> PyResult<()> {
        self.get()?.finalize_episode().map_err(hal_err)
    }
    /// Finalize the dataset (writes meta/) and return its path. Consumes the recorder.
    fn close(&mut self) -> PyResult<String> {
        let rec = self
            .inner
            .take()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("recorder already closed"))?;
        rec.close()
            .map(|p| p.display().to_string())
            .map_err(hal_err)
    }
}

impl Recorder {
    fn get(&mut self) -> PyResult<&mut EngineRecorder> {
        self.inner
            .as_mut()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("recorder is closed"))
    }
}

/// Reads a LeRobotDataset v2.1 from disk.
#[pyclass]
struct DatasetReader {
    inner: EngineReader,
}

#[pymethods]
impl DatasetReader {
    #[staticmethod]
    fn open(path: &str) -> PyResult<Self> {
        EngineReader::open(path)
            .map(|inner| DatasetReader { inner })
            .map_err(hal_err)
    }
    #[getter]
    fn total_episodes(&self) -> usize {
        self.inner.total_episodes
    }
    #[getter]
    fn ndof(&self) -> usize {
        self.inner.ndof
    }
    #[getter]
    fn fps(&self) -> u32 {
        self.inner.fps
    }
    /// Read an episode → (states, actions, timestamps).
    #[allow(clippy::type_complexity)]
    fn read_episode(&self, episode: usize) -> PyResult<(Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>)> {
        let e = self.inner.read_episode(episode).map_err(hal_err)?;
        Ok((e.states, e.actions, e.timestamps))
    }
}

/// Shared spec for the v3.0 recording faces: `observation.state` + `action`,
/// one element per joint, named after the model's joints.
fn dataset_spec_v3(model: &Model, fps: u32) -> DatasetSpecV3 {
    let names = Some(model.joint_names.clone());
    DatasetSpecV3::new(
        fps,
        model.name.clone(),
        vec![
            FeatureSpec::vector("observation.state", model.ndof, names.clone()),
            FeatureSpec::vector("action", model.ndof, names),
        ],
    )
}

/// One `video_features` entry as python passes it:
/// `(name, height, width, channels, codec, pix_fmt)`.
type VideoFeatureArg = (String, usize, usize, usize, String, String);

/// Writes a LeRobotDataset **v3.0** to disk — the native layout of lerobot
/// >= 0.4, loadable by `LeRobotDataset` directly (no converter). Same episode
/// lifecycle as the legacy v2.1 `Recorder`.
#[pyclass]
struct RecorderV3 {
    // Mutex only to satisfy pyo3 0.29's static Send+Sync pyclass bound (the
    // streaming parquet writer is not Sync); pymethods' &mut self already
    // serializes access, so the lock is never contended.
    inner: Mutex<Option<EngineWriterV3>>,
    task: Option<String>,
}

#[pymethods]
impl RecorderV3 {
    /// `image_features` declares camera streams as lerobot `dtype: "image"`
    /// features: a list of `(name, height, width, channels)` tuples (e.g.
    /// `("observation.images.cam", 96, 96, 3)`). Frames for them are passed
    /// to `append(..., images=...)` as PRE-ENCODED PNG bytes — encode
    /// Python-side (PIL/cv2); the writer validates each frame by decoding and
    /// stores the bytes verbatim in the native lerobot image layout.
    ///
    /// `video_features` declares them as lerobot `dtype: "video"` instead:
    /// `(name, height, width, channels, codec, pix_fmt)` tuples (e.g.
    /// `("observation.images.cam", 96, 96, 3, "av1", "yuv420p")` —
    /// `codec` is the CONTAINER canonical name, not the encoder's). Those
    /// frames never reach `append()`: the caller writes the mp4s (see
    /// `caliper_learn.video.VideoRecorder`) and calls
    /// `register_episode_video()` per episode plus `set_video_stats()` before
    /// `close()`.
    #[new]
    #[pyo3(signature = (robot, out, fps=30, image_features=None, video_features=None, commit_every_episode=true))]
    fn new(
        robot: &Robot,
        out: &str,
        fps: u32,
        image_features: Option<Vec<(String, usize, usize, usize)>>,
        video_features: Option<Vec<VideoFeatureArg>>,
        commit_every_episode: bool,
    ) -> PyResult<Self> {
        let mut spec = dataset_spec_v3(&robot.inner.model, fps);
        for (name, height, width, channels) in image_features.unwrap_or_default() {
            spec.features
                .push(FeatureSpec::image(name, height, width, channels));
        }
        for (name, height, width, channels, codec, pix_fmt) in video_features.unwrap_or_default() {
            spec.features.push(FeatureSpec::video(
                name, height, width, channels, codec, pix_fmt,
            ));
        }
        let mut inner = EngineWriterV3::create(out, spec).map_err(ds_err)?;
        // Live recording: every finalize_episode lands on disk (data file
        // sealed + meta rewritten), so a crash loses only the open take. Bulk
        // generators opt out (one file per episode, meta rewritten each time).
        inner.set_commit_every_episode(commit_every_episode);
        Ok(RecorderV3 {
            inner: Mutex::new(Some(inner)),
            task: None,
        })
    }
    fn start_episode(&mut self, task: &str) -> PyResult<()> {
        self.check_open()?;
        if self.task.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "episode already open; call finalize_episode() before start_episode()",
            ));
        }
        self.task = Some(task.to_string());
        Ok(())
    }
    /// Append one frame. Datasets declared with `image_features` must pass
    /// `images`: a dict mapping EVERY image feature name to that frame's
    /// pre-encoded PNG bytes.
    #[pyo3(signature = (state, action, t, images=None))]
    fn append(
        &mut self,
        state: Vec<f64>,
        action: Vec<f64>,
        t: f64,
        images: Option<std::collections::BTreeMap<String, Vec<u8>>>,
    ) -> PyResult<()> {
        finite_or_err("state", &state)?;
        finite_or_err("action", &action)?;
        if self.task.is_none() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "no open episode; call start_episode(task) before append()",
            ));
        }
        let images = images.unwrap_or_default();
        let image_refs: Vec<(&str, &[u8])> = images
            .iter()
            .map(|(name, png)| (name.as_str(), png.as_slice()))
            .collect();
        self.with_writer(|w| {
            w.add_frame_at_with_images(
                &[
                    ("observation.state", state.as_slice()),
                    ("action", action.as_slice()),
                ],
                &image_refs,
                t,
            )
        })
    }
    /// Declare where the OPEN episode's frames live in the mp4 layout of the
    /// `dtype: "video"` feature `key`: the four `videos/{key}/...` columns of
    /// `meta/episodes` (lerobot decodes at `from_timestamp + frame_timestamp`
    /// inside `videos/{key}/chunk-XXX/file-XXX.mp4`).
    ///
    /// Call once per video feature per episode, after that episode's mp4 is
    /// written and before `finalize_episode()`.
    fn register_episode_video(
        &mut self,
        key: &str,
        chunk_index: u64,
        file_index: u64,
        from_timestamp: f64,
        to_timestamp: f64,
    ) -> PyResult<()> {
        if self.task.is_none() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "no open episode; call start_episode(task) before register_episode_video()",
            ));
        }
        self.with_writer(|w| {
            w.register_episode_video(key, chunk_index, file_index, from_timestamp, to_timestamp)
        })
    }
    /// Whole-dataset pixel stats for the `dtype: "video"` feature `key`, on
    /// lerobot's [0, 1] scale: per-channel `min`/`max`/`mean`/`std` plus
    /// `count = [total_frames]`. They land in `meta/stats.json` with the
    /// `(c, 1, 1)` nesting lerobot's normalization broadcasts against CHW
    /// tensors. Required before `close()` — the writer decodes no video, so
    /// nobody else can compute them.
    #[pyo3(signature = (key, *, min, max, mean, std, count))]
    fn set_video_stats(
        &mut self,
        key: &str,
        min: Vec<f64>,
        max: Vec<f64>,
        mean: Vec<f64>,
        std: Vec<f64>,
        count: Vec<u64>,
    ) -> PyResult<()> {
        self.with_writer(|w| {
            w.set_video_stats(
                key,
                caliper_dataset::FeatureStats {
                    min,
                    max,
                    mean,
                    std,
                    count,
                },
            )
        })
    }
    fn finalize_episode(&mut self) -> PyResult<()> {
        let task = self.task.clone().ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(
                "no open episode; call start_episode(task) before finalize_episode()",
            )
        })?;
        // Only close the episode once the writer accepted it: a refused save
        // (unregistered video, no frames) leaves the buffered frames in the
        // writer, so the episode must stay open for the caller to fix and
        // retry — dropping the task here would strand them.
        let before = self.with_writer(|w| Ok(w.total_episodes()))?;
        let saved = self.with_writer(|w| w.save_episode(&task));
        // A per-episode disk commit can fail AFTER the episode was accepted
        // (e.g. disk full while rewriting meta/): it is saved, so close it.
        if saved.is_ok() || self.with_writer(|w| Ok(w.total_episodes()))? > before {
            self.task = None;
        }
        saved
    }
    /// Finalize the dataset (writes meta/) and return its path. Consumes the recorder.
    fn close(&mut self) -> PyResult<String> {
        if self.task.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "episode still open; call finalize_episode() before close()",
            ));
        }
        let rec = self
            .inner
            .get_mut()
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("recorder lock poisoned"))?
            .take()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("recorder already closed"))?;
        rec.finalize()
            .map(|p| p.display().to_string())
            .map_err(ds_err)
    }
}

impl RecorderV3 {
    fn check_open(&mut self) -> PyResult<()> {
        self.with_writer(|_| Ok(()))
    }
    /// Run `f` on the live writer; errors if closed. The lock is uncontended
    /// (pyo3 serializes &mut self); it exists for the static Sync bound only.
    fn with_writer<T>(
        &mut self,
        f: impl FnOnce(&mut EngineWriterV3) -> Result<T, caliper_dataset::Error>,
    ) -> PyResult<T> {
        let guard = self
            .inner
            .get_mut()
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("recorder lock poisoned"))?;
        let w = guard
            .as_mut()
            .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("recorder is closed"))?;
        f(w).map_err(ds_err)
    }
}

/// Reads a LeRobotDataset **v3.0** from disk (this engine's writer OR
/// lerobot's own tooling, e.g. the official v2.1->v3.0 converter output).
#[pyclass]
struct DatasetReaderV3 {
    inner: EngineReaderV3,
}

#[pymethods]
impl DatasetReaderV3 {
    #[staticmethod]
    fn open(path: &str) -> PyResult<Self> {
        EngineReaderV3::open(path)
            .map(|inner| DatasetReaderV3 { inner })
            .map_err(ds_err)
    }
    #[getter]
    fn total_episodes(&self) -> usize {
        self.inner.total_episodes()
    }
    #[getter]
    fn ndof(&self) -> usize {
        ["action", "observation.state"]
            .iter()
            .find_map(|k| self.inner.info().features.get(*k))
            .and_then(|f| f.shape.first().copied())
            .unwrap_or(0) as usize
    }
    #[getter]
    fn fps(&self) -> u32 {
        self.inner.fps()
    }
    /// Task strings ordered by task_index.
    #[getter]
    fn tasks(&self) -> Vec<String> {
        self.inner.tasks().to_vec()
    }
    /// Task strings of one episode.
    fn episode_tasks(&self, episode: usize) -> PyResult<Vec<String>> {
        self.inner
            .episodes()
            .get(episode)
            .map(|e| e.tasks.clone())
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "episode {episode} of {}",
                    self.inner.total_episodes()
                ))
            })
    }
    /// Read an episode → (states, actions, timestamps). Requires the dataset
    /// to carry `observation.state` and `action` features (both Caliper faces
    /// and lerobot's converter output do).
    #[allow(clippy::type_complexity)]
    fn read_episode(&self, episode: usize) -> PyResult<(Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>)> {
        let e = self.inner.read_episode(episode).map_err(ds_err)?;
        let take = |name: &str| -> PyResult<Vec<Vec<f64>>> {
            let rows = e.features.get(name).ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "dataset has no '{name}' feature (found: {:?})",
                    e.features.keys().collect::<Vec<_>>()
                ))
            })?;
            Ok(rows
                .iter()
                .map(|r| r.iter().map(|&x| f64::from(x)).collect())
                .collect())
        };
        let states = take("observation.state")?;
        let actions = take("action")?;
        Ok((states, actions, e.timestamps))
    }
    /// Names of the dataset's `dtype: "image"` features (sorted). Empty for
    /// image-less datasets.
    #[getter]
    fn image_features(&self) -> Vec<String> {
        self.inner
            .info()
            .features
            .iter()
            .filter(|(_, f)| f.dtype == "image")
            .map(|(name, _)| name.clone())
            .collect()
    }
    /// Read one episode's camera frames → dict mapping each image feature
    /// name to a list of per-frame encoded image bytes (PNG for datasets
    /// written by Caliper or lerobot). Empty dict for image-less datasets.
    fn read_episode_images(&self, py: Python<'_>, episode: usize) -> PyResult<Py<PyDict>> {
        let e = self.inner.read_episode(episode).map_err(ds_err)?;
        let d = PyDict::new(py);
        for (name, frames) in &e.images {
            let list: Vec<Bound<'_, PyBytes>> =
                frames.iter().map(|png| PyBytes::new(py, png)).collect();
            d.set_item(name, list)?;
        }
        Ok(d.into())
    }
}

/// Configuration-space collision checker (self + world).
#[pyclass]
struct CollisionModel {
    inner: EngineCollision,
}

#[pymethods]
impl CollisionModel {
    #[new]
    #[pyo3(signature = (robot, ground=None, boxes=None, margin=0.0))]
    fn new(
        robot: &Robot,
        ground: Option<f64>,
        boxes: Option<Vec<([f64; 3], [f64; 3])>>,
        margin: f64,
    ) -> PyResult<Self> {
        let model = Arc::new(robot.inner.model.clone());
        let mut scene = WorldScene::new();
        if let Some(z) = ground {
            scene = scene.with_ground(z);
        }
        for (c, h) in boxes.unwrap_or_default() {
            scene = scene.add_box(c, h);
        }
        Ok(CollisionModel {
            inner: EngineCollision::new(model, scene, margin),
        })
    }
    #[getter]
    fn num_colliders(&self) -> usize {
        self.inner.num_colliders()
    }
    #[getter]
    fn uncovered_frames(&self) -> usize {
        self.inner.uncovered_frames()
    }
    /// Query at `q` → dict(collision, self_pairs, world_hits, colliding_frames).
    fn query(&self, py: Python<'_>, q: Vec<f64>) -> PyResult<Py<PyDict>> {
        finite_or_err("q", &q)?;
        let r = self.inner.query(&q).map_err(col_err)?;
        let d = PyDict::new(py);
        d.set_item("collision", r.has_collision())?;
        let pairs: Vec<(usize, usize)> = r.self_pairs.clone();
        d.set_item("self_pairs", pairs)?;
        d.set_item("world_hits", r.world_hits.clone())?;
        d.set_item("colliding_frames", r.colliding_frames.clone())?;
        Ok(d.into())
    }
    /// Penetration contacts (EPA) for every self-colliding link pair at `q`.
    /// Returns a list of `(frame_a, frame_b, {normal: [3], depth: float,
    /// witness: [3]})` with `frame_a < frame_b` (indices, as in `query()`'s
    /// `self_pairs`); translate A by `-depth * normal` to separate the pair.
    /// World geometry (ground/boxes) is not included — see `query()`.
    #[allow(clippy::type_complexity)]
    fn contacts(&self, py: Python<'_>, q: Vec<f64>) -> PyResult<Vec<(usize, usize, Py<PyDict>)>> {
        finite_or_err("q", &q)?;
        let cs = self.inner.contacts(&q).map_err(col_err)?;
        cs.into_iter()
            .map(|(a, b, c)| {
                let d = PyDict::new(py);
                d.set_item("normal", [c.normal.x, c.normal.y, c.normal.z])?;
                d.set_item("depth", c.depth)?;
                d.set_item("witness", [c.witness.x, c.witness.y, c.witness.z])?;
                Ok((a, b, d.into()))
            })
            .collect()
    }
}

/// The pure safety monitor: position clamp, velocity rate-limit, e-stop latch.
#[pyclass]
struct SafetyMonitor {
    inner: EngineMonitor,
    dt: f64,
}

#[pymethods]
impl SafetyMonitor {
    #[new]
    #[pyo3(signature = (robot, q0, dt=1e-3))]
    fn new(robot: &Robot, q0: Vec<f64>, dt: f64) -> PyResult<Self> {
        if q0.len() != robot.inner.model.ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "q0 has length {}, expected ndof={} (one value per joint)",
                q0.len(),
                robot.inner.model.ndof
            )));
        }
        finite_or_err("q0", &q0)?;
        let cfg = SafetyConfig::from_model(&robot.inner.model);
        Ok(SafetyMonitor {
            inner: EngineMonitor::new(cfg, &q0),
            dt,
        })
    }
    /// Sanitize a desired target → (safe_q, dict(clamped_position, limited_velocity, estopped, ok)).
    fn gate(&mut self, py: Python<'_>, desired: Vec<f64>) -> PyResult<(Vec<f64>, Py<PyDict>)> {
        finite_or_err("desired", &desired)?;
        let (safe, v) = self.inner.gate(&desired, self.dt);
        let d = PyDict::new(py);
        d.set_item("clamped_position", v.clamped_position)?;
        d.set_item("limited_velocity", v.limited_velocity)?;
        d.set_item("estopped", v.estopped)?;
        d.set_item("ok", v.ok())?;
        Ok((safe, d.into()))
    }
    fn estop(&mut self) {
        self.inner.estop();
    }
    /// Unlatch. Pass the MEASURED pose `q` when the arm may have moved during
    /// the e-stop: the rate limiter is re-anchored there first (otherwise the
    /// next target is limited from the old pose and pulls the arm back).
    #[pyo3(signature = (q=None))]
    fn clear_estop(&mut self, q: Option<Vec<f64>>) -> PyResult<()> {
        if let Some(q) = q {
            self.inner.reanchor(&q).map_err(hal_err)?;
        }
        self.inner.clear_estop();
        Ok(())
    }
    /// Move the rate limiter's anchor to the MEASURED pose `q`.
    fn reanchor(&mut self, q: Vec<f64>) -> PyResult<()> {
        self.inner.reanchor(&q).map_err(hal_err)
    }
    #[getter]
    fn is_estopped(&self) -> bool {
        self.inner.is_estopped()
    }
    #[getter]
    fn warn_count(&self) -> u64 {
        self.inner.warn_count
    }
}

/// Leader-follower teleop in pure sim: a follower control loop tracks a leader.
/// `unsendable` because it holds a `Box<dyn RobotBackend>` (Send but not Sync);
/// the object is GIL-bound, which is fine for a single-threaded teleop demo.
#[pyclass(unsendable)]
struct LeaderFollower {
    loopy: EngineLoop<SimBackend>,
    src: LeaderFollowerSource,
    ndof: usize,
}

#[pymethods]
impl LeaderFollower {
    #[new]
    #[pyo3(signature = (robot, dt=1e-3))]
    fn new(robot: &Robot, dt: f64) -> PyResult<Self> {
        let n = robot.inner.model.ndof;
        let model = Arc::new(robot.inner.model.clone());
        let follower = SimBackend::new(n);
        let leader = Box::new(SimBackend::new(n));
        let src = LeaderFollowerSource::new(leader, JointMap::identity(n));
        let loopy = EngineLoop::new(follower, model, dt).map_err(hal_err)?;
        Ok(LeaderFollower {
            loopy,
            src,
            ndof: n,
        })
    }
    /// Move the leader to `lead`, step the follower once, return the follower q.
    fn step(&mut self, lead: Vec<f64>) -> PyResult<Vec<f64>> {
        if lead.len() != self.ndof {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "lead has length {}, expected ndof={} (one value per joint)",
                lead.len(),
                self.ndof
            )));
        }
        finite_or_err("lead", &lead)?;
        self.src
            .leader_mut()
            .command_joint_positions(&lead)
            .map_err(hal_err)?;
        self.loopy.step(&mut self.src, None).map_err(hal_err)?;
        Ok(self.loopy.backend().joint_positions())
    }
}

/// Collision-aware RRT-Connect motion planner (Phase 6).
#[pyclass]
struct Planner {
    inner: EnginePlanner,
    model: Arc<Model>,
}

#[pymethods]
impl Planner {
    #[new]
    #[pyo3(signature = (robot, ground=None, boxes=None, seed=0xCA11, step=0.3, margin=0.0))]
    fn new(
        robot: &Robot,
        ground: Option<f64>,
        boxes: Option<Vec<([f64; 3], [f64; 3])>>,
        seed: u64,
        step: f64,
        margin: f64,
    ) -> PyResult<Self> {
        let model = Arc::new(robot.inner.model.clone());
        let scene = world_scene(ground, boxes);
        let cfg = PlannerConfig {
            seed,
            step,
            margin,
            ..PlannerConfig::default()
        };
        Ok(Planner {
            inner: EnginePlanner::new(model.clone(), scene, cfg),
            model,
        })
    }
    #[getter]
    fn uncovered_frames(&self) -> usize {
        self.inner.uncovered_frames()
    }
    /// Plan a collision-free waypoint path to a joint goal.
    fn plan(&self, py: Python<'_>, start: Vec<f64>, goal: Vec<f64>) -> PyResult<Vec<Vec<f64>>> {
        finite_or_err("start", &start)?;
        finite_or_err("goal", &goal)?;
        // native search: release the GIL so other Python threads run meanwhile
        py.detach(|| self.inner.plan(&start, &goal))
            .map_err(plan_err)
    }
    /// Plan an asymptotically-optimal (RRT*) collision-free, shortcut-smoothed
    /// joint-space waypoint path from `start` to `goal` within `iters` samples.
    /// Like `plan()` but converges toward shorter paths with more iterations;
    /// deterministic for a given seed/iters.
    fn plan_optimal(
        &self,
        py: Python<'_>,
        start: Vec<f64>,
        goal: Vec<f64>,
        iters: usize,
    ) -> PyResult<Vec<Vec<f64>>> {
        finite_or_err("start", &start)?;
        finite_or_err("goal", &goal)?;
        py.detach(|| self.inner.plan_optimal(&start, &goal, iters))
            .map_err(plan_err)
    }
    /// Plan a collision-free, smoothed path with a PRM (Probabilistic RoadMap):
    /// rejection-samples `samples` free milestones, wires each to its `k` nearest
    /// free neighbours, then returns the shortest roadmap path (Dijkstra),
    /// shortcut-smoothed. Deterministic for a given seed/samples/k; raises
    /// ValueError if the roadmap fails to connect (try more samples / larger k).
    fn plan_prm(
        &self,
        start: Vec<f64>,
        goal: Vec<f64>,
        samples: usize,
        k: usize,
    ) -> PyResult<Vec<Vec<f64>>> {
        finite_or_err("start", &start)?;
        finite_or_err("goal", &goal)?;
        self.inner
            .plan_prm(&start, &goal, samples, k)
            .map_err(plan_err)
    }
    /// Plan to a Cartesian goal pose — a 4×4 COLUMN-MAJOR matrix (nested
    /// `target[col][row]` or flat-16, the same convention as `Robot.ik()`).
    /// The LEGACY flat 12-element row-major form (9 R then tx,ty,tz) is still
    /// accepted for back-compat. `frame` is a frame name (or a raw index,
    /// back-compat), defaulting to the tip.
    #[pyo3(signature = (start, target, frame=None))]
    fn plan_to_pose(
        &self,
        start: Vec<f64>,
        target: PoseInput,
        frame: Option<FrameArg>,
    ) -> PyResult<Vec<Vec<f64>>> {
        finite_or_err("start", &start)?;
        let se3 = se3_from_pose_or_legacy12("target", &target)?;
        let f = resolve_frame_arg(&self.model, frame.as_ref())?;
        self.inner
            .plan_to_pose(&start, &se3, f, &start)
            .map_err(plan_err)
    }
    /// Plan + retime → (times, q[N][ndof], qd[N][ndof]).
    #[pyo3(signature = (start, goal, dt=0.02))]
    #[allow(clippy::type_complexity)]
    fn plan_trajectory(
        &self,
        start: Vec<f64>,
        goal: Vec<f64>,
        dt: f64,
    ) -> PyResult<(Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        finite_or_err("start", &start)?;
        finite_or_err("goal", &goal)?;
        // dt flows into retime (nsteps = total/dt) and the local sampling cast
        // below; a non-finite or non-positive dt overflows the step count.
        if !dt.is_finite() || dt <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "dt must be a finite number of seconds > 0, got {dt}"
            )));
        }
        let limits = EngineLimits::from_model(&self.model, &MotionLimitsConfig::default())
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let traj = self
            .inner
            .plan_trajectory(&start, &goal, &limits, dt)
            .map_err(plan_err)?;
        let dur = traj.duration();
        if !dur.is_finite() || dur < 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "trajectory duration is not finite",
            ));
        }
        let n = ((dur / dt).ceil() as usize).max(1);
        let (mut ts, mut qs, mut qds) = (vec![], vec![], vec![]);
        for k in 0..=n {
            let t = (k as f64 * dt).min(dur);
            let s = traj.sample(t);
            ts.push(t);
            qs.push(s.q);
            qds.push(s.qd);
        }
        Ok((ts, qs, qds))
    }
    /// Independently re-verify a path is collision-free (finer resolution).
    fn verify(&self, py: Python<'_>, path: Vec<Vec<f64>>) -> bool {
        py.detach(|| self.inner.verify_path(&path))
    }
}

/// Collision-aware reachability checker (Phase 6).
#[pyclass]
struct ReachChecker {
    inner: EngineReach,
}

#[pymethods]
impl ReachChecker {
    /// `frame` is a frame name (or a raw index, back-compat); default = tip.
    #[new]
    #[pyo3(signature = (robot, ground=None, boxes=None, frame=None, seeds=8))]
    fn new(
        robot: &Robot,
        ground: Option<f64>,
        boxes: Option<Vec<([f64; 3], [f64; 3])>>,
        frame: Option<FrameArg>,
        seeds: usize,
    ) -> PyResult<Self> {
        let frame = match &frame {
            None => None,
            Some(arg) => Some(resolve_frame_arg(&robot.inner.model, Some(arg))?),
        };
        let model = Arc::new(robot.inner.model.clone());
        let scene = world_scene(ground, boxes);
        let cfg = ReachConfig {
            frame,
            seeds,
            ..ReachConfig::default()
        };
        Ok(ReachChecker {
            inner: EngineReach::new(model, scene, cfg),
        })
    }
    /// Reachability of a Cartesian pose — a 4×4 COLUMN-MAJOR matrix (nested
    /// `target[col][row]` or flat-16, the same convention as `Robot.ik()`) →
    /// dict(status: "reachable"|"blocked"|"unreachable", residual, q).
    fn status(&self, py: Python<'_>, target: PoseInput) -> PyResult<Py<PyDict>> {
        let se3 = se3_from_pose("target", &target)?;
        let v = self.inner.status(&se3);
        let d = PyDict::new(py);
        d.set_item(
            "status",
            match v.status {
                ReachStatus::Reachable => "reachable",
                ReachStatus::Blocked => "blocked",
                ReachStatus::Unreachable => "unreachable",
            },
        )?;
        d.set_item("residual", v.residual)?;
        match v.q {
            Some(q) => d.set_item("q", q)?,
            None => d.set_item("q", py.None())?,
        }
        Ok(d.into())
    }
    /// True iff the pose (same convention as `status()`) is reachable.
    fn reachable(&self, target: PoseInput) -> PyResult<bool> {
        Ok(self.inner.reachable(&se3_from_pose("target", &target)?))
    }
}

// ===== Phase 8: graph executor face =====

/// Build a Python dict from graph [`Diagnostics`].
fn diagnostics_dict(py: Python<'_>, d: &caliper::graph::Diagnostics) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    out.set_item("ok", d.is_ok())?;
    out.set_item("topo_order", d.topo_order.clone())?;
    out.set_item("cycle", d.cycle.clone())?;
    let node_errors = PyList::empty(py);
    for e in &d.node_errors {
        let ne = PyDict::new(py);
        ne.set_item("node_id", e.node_id.clone())?;
        ne.set_item("message", e.message.clone())?;
        node_errors.append(ne)?;
    }
    out.set_item("node_errors", node_errors)?;
    let edge_errors = PyList::empty(py);
    for e in &d.edge_errors {
        let ee = PyDict::new(py);
        ee.set_item("edge_index", e.edge_index)?;
        ee.set_item("message", e.message.clone())?;
        edge_errors.append(ee)?;
    }
    out.set_item("edge_errors", edge_errors)?;
    Ok(out.into())
}

/// Map a [`GraphError`] to a `PyValueError` (validation diagnostics or node id/message).
fn graph_err(e: caliper::graph::GraphError) -> PyErr {
    match e {
        caliper::graph::GraphError::Validation { diagnostics } => {
            let nodes: Vec<String> = diagnostics
                .node_errors
                .iter()
                .map(|n| format!("{}: {}", n.node_id, n.message))
                .collect();
            let edges: Vec<String> = diagnostics
                .edge_errors
                .iter()
                .map(|n| format!("edge {}: {}", n.edge_index, n.message))
                .collect();
            let mut parts = nodes;
            parts.extend(edges);
            if !diagnostics.cycle.is_empty() {
                parts.push(format!("cycle: {}", diagnostics.cycle.join(" -> ")));
            }
            pyo3::exceptions::PyValueError::new_err(format!(
                "graph validation failed: {}",
                parts.join("; ")
            ))
        }
        caliper::graph::GraphError::Node { node_id, message } => {
            pyo3::exceptions::PyValueError::new_err(format!("node `{node_id}` failed: {message}"))
        }
    }
}

/// Parse a `.caliper-graph.json` document, mapping a serde error to `PyValueError`.
fn parse_graph(graph_json: &str) -> PyResult<caliper::graph::GraphDoc> {
    serde_json::from_str(graph_json)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("invalid graph JSON: {e}")))
}

/// Execute a Caliper compute graph against `robot`. Returns a dict with
/// `terminal_clip` ({times, qs, qds} or None), `scopes` (list of
/// {node_id, signal, t, y}), and `diagnostics`.
#[pyfunction]
fn run_graph(py: Python<'_>, robot: &Robot, graph_json: &str) -> PyResult<Py<PyDict>> {
    let doc = parse_graph(graph_json)?;
    let res = caliper::graph::run(&doc, &robot.inner).map_err(graph_err)?;
    let out = PyDict::new(py);
    match res.terminal_clip {
        Some(c) => {
            let clip = PyDict::new(py);
            clip.set_item("times", c.times)?;
            clip.set_item("qs", c.qs)?;
            clip.set_item("qds", c.qds)?;
            out.set_item("terminal_clip", clip)?;
        }
        None => out.set_item("terminal_clip", py.None())?,
    }
    let scopes = PyList::empty(py);
    for s in res.scopes {
        let sd = PyDict::new(py);
        sd.set_item("node_id", s.node_id)?;
        sd.set_item("signal", s.signal)?;
        sd.set_item("t", s.t)?;
        sd.set_item("y", s.y)?;
        scopes.append(sd)?;
    }
    out.set_item("scopes", scopes)?;
    out.set_item("diagnostics", diagnostics_dict(py, &res.diagnostics)?)?;
    Ok(out.into())
}

/// Validate a Caliper compute graph against `robot` without executing it.
/// Returns the diagnostics dict ({ok, topo_order, cycle, node_errors, edge_errors}).
#[pyfunction]
fn validate_graph(py: Python<'_>, robot: &Robot, graph_json: &str) -> PyResult<Py<PyDict>> {
    let doc = parse_graph(graph_json)?;
    let diag = caliper::graph::validate(&doc, &robot.inner.model);
    diagnostics_dict(py, &diag)
}

// ===== SE(3) log/exp (module functions, for external cross-validation) =====

/// SE(3) log map. `m` is a 4×4 ROW-MAJOR homogeneous transform (same layout as
/// `Robot.fk()` returns): outer Vec = 4 rows, each length 4; `m[row][col]`. The
/// 3×3 rotation block is projected onto SO(3) (like the `ik()` path), so a
/// slightly non-orthonormal basis is tolerated. Returns the 6-vector twist
/// `[v; ω]` (linear first, angular last) matching the engine / Pinocchio
/// `log6` convention, so the result is an element-wise comparison against
/// `pinocchio.log6(SE3(...)).vector`.
#[pyfunction]
fn log6(m: Vec<Vec<f64>>) -> PyResult<Vec<f64>> {
    if m.len() != 4 || m.iter().any(|r| r.len() != 4) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "m must be a 4x4 row-major homogeneous matrix (4 rows of length 4)",
        ));
    }
    for row in &m {
        finite_or_err("m", row)?;
    }
    // row-major: m[row][col]
    let rot = Matrix3::new(
        m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2],
    );
    let trans = Vector3::new(m[0][3], m[1][3], m[2][3]);
    // Closed-form projection onto SO(3) (exact on half-turns), same as ik().
    let quat = rotation_from_matrix(&rot)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("m: {e}")))?;
    let se3 = Se3::from_parts(trans, quat);
    Ok(se3.log().0.as_slice().to_vec())
}

/// SE(3) exp map (inverse of [`log6`]). `twist` is the length-6 screw `[v; ω]`
/// (linear first, angular last). Returns the 4×4 ROW-MAJOR homogeneous transform
/// (same layout as `Robot.fk()`). Round-trips with `log6` away from θ=π.
#[pyfunction]
fn exp6(twist: Vec<f64>) -> PyResult<Vec<Vec<f64>>> {
    if twist.len() != 6 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "twist must have length 6 ([v; omega], linear then angular)",
        ));
    }
    finite_or_err("twist", &twist)?;
    let t = Twist(nalgebra::Vector6::new(
        twist[0], twist[1], twist[2], twist[3], twist[4], twist[5],
    ));
    let se3 = Se3::exp(&t);
    let r = se3.rotation();
    let p = se3.translation();
    Ok(vec![
        vec![r[(0, 0)], r[(0, 1)], r[(0, 2)], p[0]],
        vec![r[(1, 0)], r[(1, 1)], r[(1, 2)], p[1]],
        vec![r[(2, 0)], r[(2, 1)], r[(2, 2)], p[2]],
        vec![0.0, 0.0, 0.0, 1.0],
    ])
}

// ===== LeRobotDataset v3.0 offline edit ops (module functions) =====
//
// Thin wrappers over `caliper_dataset::edit` — every op rewrites the dataset
// through the native v3.0 writer into a sibling temp dir and swaps atomically,
// so the result is always lerobot-loadable (the oracle proves it).

/// Delete episodes (by index) from a v3.0 dataset at `root`, renumbering the
/// survivors densely (episode/global indices, task remap dropping now-unused
/// tasks, stats recomputed, tags remapped). Refuses to delete every episode.
#[pyfunction]
fn dataset_delete_episodes(root: &str, episodes: Vec<usize>) -> PyResult<()> {
    caliper_dataset::edit::delete_episodes(root, &episodes).map_err(ds_err)
}

/// Split episode `episode` of the v3.0 dataset at `root` into two adjacent
/// episodes at local frame `frame` (must satisfy `0 < frame < length`). Both
/// halves keep the task and tags; the second half's timestamps restart at 0.
#[pyfunction]
fn dataset_split_episode(root: &str, episode: usize, frame: usize) -> PyResult<()> {
    caliper_dataset::edit::split_episode(root, episode, frame).map_err(ds_err)
}

/// Merge two ADJACENT episodes (`second == first + 1`) of the v3.0 dataset at
/// `root` into one. Tasks are unioned (each frame keeps its own task_index);
/// the second episode's timestamps continue 1/fps after the first's.
#[pyfunction]
fn dataset_merge_episodes(root: &str, first: usize, second: usize) -> PyResult<()> {
    caliper_dataset::edit::merge_episodes(root, first, second).map_err(ds_err)
}

/// Read the caliper tags sidecar (`meta/caliper_tags.json`) of the dataset at
/// `root` → dict mapping episode index to its tag list. Missing file = {}.
/// lerobot ignores the sidecar entirely.
#[pyfunction]
fn dataset_read_tags(root: &str) -> PyResult<std::collections::BTreeMap<u64, Vec<String>>> {
    caliper_dataset::edit::read_tags(root).map_err(ds_err)
}

/// Write the caliper tags sidecar of the dataset at `root` (episodes with an
/// empty tag list are omitted). Edit ops remap tags automatically.
#[pyfunction]
fn dataset_write_tags(
    root: &str,
    tags: std::collections::BTreeMap<u64, Vec<String>>,
) -> PyResult<()> {
    caliper_dataset::edit::write_tags(root, &tags).map_err(ds_err)
}

// ===== Kinematic calibration (module function) =====

/// Estimate per-joint zero offsets `δ` so that `FK(qₖ + δ) ≈ Tₖ` for every
/// observation, by damped Gauss–Newton. `observations` is a list of
/// `(q, pose)` pairs, where `q` is a length-ndof configuration and `pose` is a
/// 4×4 COLUMN-MAJOR homogeneous matrix (same convention as `Robot.ik()`:
/// `pose[col][row]`, or flat-16; rotation projected onto SO(3)). `frame` is
/// the measured frame name (default = tip frame). Returns a dict
/// `{offsets, rms_residual, iters, converged}`.
#[pyfunction]
#[pyo3(signature = (robot, observations, frame=None, max_iters=50, lambda_=1e-9, tol_step=1e-12, tol_residual=1e-12, **kwargs))]
#[allow(clippy::too_many_arguments)]
fn calibrate_joint_offsets(
    py: Python<'_>,
    robot: &Robot,
    observations: Vec<(Vec<f64>, PoseInput)>,
    frame: Option<&str>,
    max_iters: usize,
    lambda_: f64,
    tol_step: f64,
    tol_residual: f64,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyDict>> {
    // `lambda` is a Python keyword, so the regularizer is named `lambda_`
    // (same positional slot). The old spelling still works via
    // `**{"lambda": x}`; anything else unknown is a TypeError as before.
    let mut lambda = lambda_;
    if let Some(kw) = kwargs {
        for (k, v) in kw.iter() {
            let key: String = k.extract()?;
            if key == "lambda" {
                lambda = v.extract()?;
            } else {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "calibrate_joint_offsets() got an unexpected keyword argument '{key}'"
                )));
            }
        }
    }
    let model = &robot.inner.model;
    let f = resolve_frame(model, frame)?;
    let mut obs: Vec<(Vec<f64>, Se3)> = Vec::with_capacity(observations.len());
    for (i, (q, pose)) in observations.into_iter().enumerate() {
        finite_or_err("observation q", &q)?;
        let se3 = se3_from_pose(&format!("observation {i} pose"), &pose)?;
        obs.push((q, se3));
    }
    let opts = caliper::calib::CalibOptions {
        max_iters,
        lambda,
        tol_step,
        tol_residual,
    };
    let res = caliper::calib::calibrate_joint_offsets(model, f, &obs, opts)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let d = PyDict::new(py);
    d.set_item("offsets", res.offsets)?;
    d.set_item("rms_residual", res.rms_residual)?;
    d.set_item("iters", res.iters)?;
    d.set_item("converged", res.converged)?;
    Ok(d.into())
}

// ===== MJCF export (module function) =====

/// A contact material at the FFI boundary: a preset NAME, or a custom dict
/// of the three raw MuJoCo per-geom solver knobs.
#[derive(FromPyObject)]
enum MaterialInput {
    /// Preset name: `"rigid" | "rubber" | "foam" | "steel" | "wood"`
    /// (case-insensitive).
    Name(String),
    /// Raw knobs: `{"solref": (timeconst, dampratio), "solimp": (dmin, dmax,
    /// width), "friction": (slide, torsion, roll)}` — all three keys required.
    Custom(std::collections::BTreeMap<String, Vec<f64>>),
}

/// [`MaterialInput`] → engine [`ContactMaterial`]. Shape errors (unknown
/// preset, missing/unknown keys, wrong tuple lengths) are rejected here;
/// VALUE errors (non-finite, out-of-range) are rejected by the generator's
/// own `Custom` validation, so both faces share one rulebook.
fn contact_material(m: &MaterialInput) -> PyResult<ContactMaterial> {
    let err = pyo3::exceptions::PyValueError::new_err;
    match m {
        MaterialInput::Name(name) => match name.to_ascii_lowercase().as_str() {
            "rigid" => Ok(ContactMaterial::Rigid),
            "rubber" => Ok(ContactMaterial::Rubber),
            "foam" => Ok(ContactMaterial::Foam),
            "steel" => Ok(ContactMaterial::Steel),
            "wood" => Ok(ContactMaterial::Wood),
            other => Err(err(format!(
                "unknown material preset `{other}` — expected one of rigid, rubber, foam, \
                 steel, wood, or a custom dict {{solref, solimp, friction}}"
            ))),
        },
        MaterialInput::Custom(map) => {
            for k in map.keys() {
                if !matches!(k.as_str(), "solref" | "solimp" | "friction") {
                    return Err(err(format!(
                        "unknown material key `{k}` — a custom material takes exactly \
                         solref, solimp, friction"
                    )));
                }
            }
            let get = |key: &str, len: usize| -> PyResult<&[f64]> {
                let v = map
                    .get(key)
                    .ok_or_else(|| err(format!("custom material is missing `{key}`")))?;
                if v.len() != len {
                    return Err(err(format!(
                        "material {key} needs {len} values, got {}",
                        v.len()
                    )));
                }
                Ok(v.as_slice())
            };
            let solref = get("solref", 2)?;
            let solimp = get("solimp", 3)?;
            let friction = get("friction", 3)?;
            Ok(ContactMaterial::Custom {
                solref: (solref[0], solref[1]),
                solimp: (solimp[0], solimp[1], solimp[2]),
                friction: (friction[0], friction[1], friction[2]),
            })
        }
    }
}

/// A python value as JSON, so a prop dict can be handed to the ONE Rust
/// rulebook that already reads props ([`TaskProp`], the `*.caliper-task.json`
/// prop type) instead of a second hand-written copy of it living here.
///
/// Only the shapes a prop spec can contain are accepted: `None`, bool, int,
/// float, str, dict, and any iterable (so tuples and numpy arrays work
/// wherever a list does). Non-finite numbers are refused HERE rather than
/// becoming JSON `null` — a NaN half-extent must not arrive at the generator
/// disguised as a missing key.
fn json_from_py(v: &Bound<'_, PyAny>) -> PyResult<serde_json::Value> {
    let err = pyo3::exceptions::PyValueError::new_err;
    if v.is_none() {
        return Ok(serde_json::Value::Null);
    }
    // bool BEFORE int: in Python `bool` is a subclass of `int`.
    if let Ok(b) = v.cast::<pyo3::types::PyBool>() {
        return Ok(serde_json::Value::Bool(b.is_true()));
    }
    if let Ok(i) = v.extract::<i64>() {
        return Ok(serde_json::Value::from(i));
    }
    if let Ok(f) = v.extract::<f64>() {
        return serde_json::Number::from_f64(f)
            .map(serde_json::Value::Number)
            .ok_or_else(|| {
                err(format!(
                    "non-finite number {f} in a prop spec — positions, dimensions, \
                     masses and colors must all be finite"
                ))
            });
    }
    // str BEFORE the iterable fallback (a str iterates into characters).
    if let Ok(s) = v.extract::<String>() {
        return Ok(serde_json::Value::String(s));
    }
    if let Ok(d) = v.cast::<PyDict>() {
        let mut map = serde_json::Map::new();
        for (k, val) in d.iter() {
            let key: String = k
                .extract()
                .map_err(|_| err("prop spec keys must be strings".to_string()))?;
            map.insert(key, json_from_py(&val)?);
        }
        return Ok(serde_json::Value::Object(map));
    }
    if let Ok(items) = v.try_iter() {
        let mut out = Vec::new();
        for item in items {
            out.push(json_from_py(&item?)?);
        }
        return Ok(serde_json::Value::Array(out));
    }
    Err(err(
        "a prop spec takes dicts, lists, numbers, strings and None only".to_string(),
    ))
}

/// Python prop dicts → engine [`PropSpec`]s via [`TaskProp`]: the same field
/// spelling, the same defaults (mass 0.1) and the same rulebook a task file
/// gets, so `props=[…]` and a `*.caliper-task.json` scene cannot drift.
/// Unknown keys raise — a `halfExtent` typo must not silently produce a
/// default-sized box.
fn prop_specs(props: &Bound<'_, PyAny>) -> PyResult<Vec<PropSpec>> {
    let err = pyo3::exceptions::PyValueError::new_err;
    let value = json_from_py(props)?;
    let items = value.as_array().ok_or_else(|| {
        err(
            "props must be a list of prop dicts, e.g. [{\"name\": \"cube\", \"kind\": \"box\", \
             \"halfExtents\": [.025, .025, .025], \"pos\": [0.3, 0, 0.025]}]"
                .to_string(),
        )
    })?;
    items
        .iter()
        .enumerate()
        .map(|(i, item)| {
            let prop: TaskProp = serde_json::from_value(item.clone())
                .map_err(|e| err(format!("props[{i}]: {e}")))?;
            prop.to_prop_spec()
                .map_err(|e| err(format!("props[{i}]: {e}")))
        })
        .collect()
}

/// Generate a minimal MuJoCo MJCF document (an XML string) from a robot
/// model: kinematic tree, hinge/slide joints, inertials, primitive collision
/// geoms, optional ground plane. Pure string generation — nothing here links
/// or requires MuJoCo; feed the result to `mujoco.MjModel.from_xml_string`.
///
/// `ground` adds an infinite ground plane at that world height. `extra_xml`
/// is injected VERBATIM inside `<worldbody>` (after the ground plane, before
/// the robot bodies) — the hook for `<camera>`/`<geom>`/`<light>` elements,
/// e.g. an over-the-shoulder camera:
/// `<camera name="ots" pos="1.1 -1.1 0.9" xyaxes="0.707 0.707 0 -0.4 0.4 0.825"/>`.
///
/// Convex-hull (mesh) colliders are not exported to MJCF; if the model has
/// any, a `UserWarning` reports the reduced MuJoCo collision coverage.
///
/// `material` stamps a contact material (`solref`/`solimp`/`friction`) on
/// every emitted geom: a preset name (`"rigid"`, `"rubber"`, `"foam"`,
/// `"steel"`, `"wood"`) or a custom dict
/// `{"solref": (timeconst, dampratio), "solimp": (dmin, dmax, width),
/// "friction": (slide, torsion, roll)}`. `None` (the default) emits no
/// contact attributes at all — plain MuJoCo defaults, byte-identical to the
/// material-less output.
///
/// `actuators=True` emits one `<position>` servo per joint (`kp`/`kv`
/// gains — `ctrl` then holds target joint positions) instead of the default
/// torque-direct (actuator-less) document, mirroring the CLI's
/// `mjcf --actuators`.
///
/// `props` adds free-floating primitive bodies — the objects a manipulation
/// task moves. Each is a dict in the `*.caliper-task.json` prop spelling:
/// `{"name", "kind": "box"|"sphere"|"cylinder", "halfExtents"|"radius"|
/// "length", "pos", "quat"?, "mass"?, "rgba"?, "material"?}` (quaternions
/// w-first; `mass` defaults to 0.1 kg; `material` takes the same two forms as
/// the `material` kwarg and overrides it for that prop). Each prop becomes a
/// `<freejoint>` body with an explicit COM inertial computed from its mass and
/// shape, emitted AFTER the robot bodies — so the robot keeps the `qpos` /
/// `qvel` PREFIX and every prop adds 7 qpos / 6 qvel behind it. Unknown keys
/// and impossible dimensions raise; `extra_xml` still composes (it is injected
/// before the robot bodies, props after).
#[pyfunction]
#[pyo3(signature = (robot, ground=None, extra_xml=None, timestep=1e-3, joint_damping=0.0, material=None, actuators=false, kp=100.0, kv=10.0, props=None, hull_meshes=false))]
#[allow(clippy::too_many_arguments)]
fn model_to_mjcf(
    py: Python<'_>,
    robot: &Robot,
    ground: Option<f64>,
    extra_xml: Option<String>,
    timestep: f64,
    joint_damping: f64,
    material: Option<MaterialInput>,
    actuators: bool,
    kp: f64,
    kv: f64,
    props: Option<&Bound<'_, PyAny>>,
    hull_meshes: bool,
) -> PyResult<String> {
    let opt = MjcfOptions {
        export_hull_meshes: hull_meshes,
        timestep,
        joint_damping,
        ground_plane: ground,
        extra_worldbody_xml: extra_xml,
        actuation: if actuators {
            Actuation::PositionServo { kp, kv }
        } else {
            Actuation::TorqueDirect
        },
        default_material: material.as_ref().map(contact_material).transpose()?,
        props: props.map(prop_specs).transpose()?.unwrap_or_default(),
        ..Default::default()
    };
    let doc = mjcf_from_model(&robot.inner.model, &opt)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    if doc.skipped_hull_colliders > 0 {
        let msg = std::ffi::CString::new(format!(
            "model_to_mjcf: {} convex-hull (mesh) collider(s) were NOT exported — the MuJoCo \
             model has less collision coverage than caliper on the same robot (pass \
             hull_meshes=True to export them)",
            doc.skipped_hull_colliders
        ))
        .expect("no NUL in message");
        PyErr::warn(
            py,
            &py.get_type::<pyo3::exceptions::PyUserWarning>(),
            &msg,
            1,
        )?;
    }
    Ok(doc.xml)
}

// ===== Asset doctor / dataset doctor / trajectory lint (module functions) =====

fn doc_err(e: caliper_doctor::DoctorError) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(e.to_string())
}

/// Lowercase severity tag for the asset-doctor dicts. `"warning"` (not
/// `"warn"`) — ONE spelling across the Python doctor surface: the dataset
/// doctor and the trajectory lint already said `"warning"`, and the asset
/// doctor was unified to match pre-1.0 (0.1.x is the window for this rename).
fn doctor_severity_str(s: caliper_doctor::Severity) -> &'static str {
    match s {
        caliper_doctor::Severity::Error => "error",
        caliper_doctor::Severity::Warn => "warning",
        caliper_doctor::Severity::Info => "info",
    }
}

/// [`caliper_doctor::DoctorReport`] → the report dict (findings + counts).
fn doctor_report_dict<'py>(
    py: Python<'py>,
    rep: &caliper_doctor::DoctorReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let findings = PyList::empty(py);
    for f in &rep.findings {
        let fd = PyDict::new(py);
        fd.set_item("code", &f.code)?;
        fd.set_item("severity", doctor_severity_str(f.severity))?;
        fd.set_item("message", &f.message)?;
        fd.set_item("fix_hint", f.fix_hint.as_deref())?;
        fd.set_item("auto_fixable", f.auto_fixable)?;
        findings.append(fd)?;
    }
    d.set_item("findings", findings)?;
    d.set_item("errors", rep.errors)?;
    d.set_item("warnings", rep.warnings)?;
    d.set_item("infos", rep.infos)?;
    d.set_item("clean", rep.is_clean())?;
    Ok(d)
}

/// One applied/skipped repair as a `{code, target, detail}` dict.
fn repair_action_dict<'py>(
    py: Python<'py>,
    a: &caliper_doctor::RepairAction,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("code", &a.code)?;
    d.set_item("target", &a.target)?;
    d.set_item("detail", &a.detail)?;
    Ok(d)
}

/// Diagnose (and optionally repair) the URDF / xacro robot description at
/// `path`: missing or implausible inertials, unresolvable meshes, duplicate
/// mesh basenames, missing colliders, unusable limits, bad axes, mimic
/// defects, xacro leftovers (stable codes A001–A014).
///
/// Returns a dict `{findings, errors, warnings, infos, clean, repair}` where
/// each finding is `{code, severity ("error"|"warning"|"info"), message,
/// fix_hint, auto_fixable}`. Findings are data, never exceptions; a
/// `ValueError` means the file could not even be inspected.
///
/// With `repair=True` every mechanical repair is applied (computed inertials
/// at `density` kg/m^3, normalized axes, deduped mesh basenames, conservative
/// limits) and the repaired COPY is written to `out` (default:
/// `<input>.repaired.urdf` next to the input, where relative mesh references
/// keep resolving) — the input file is never modified. `repair` is then the
/// dict `{out, applied, skipped, mesh_copies}`; without `repair=True` it is
/// `None`. The reported findings always describe the ORIGINAL file —
/// re-run `doctor(out)` to verify the repaired copy.
#[pyfunction]
#[pyo3(signature = (path, repair=false, out=None, density=1000.0))]
fn doctor(
    py: Python<'_>,
    path: &str,
    repair: bool,
    out: Option<String>,
    density: f64,
) -> PyResult<Py<PyDict>> {
    let p = std::path::Path::new(path);
    let report = caliper_doctor::diagnose(p).map_err(doc_err)?;
    let d = doctor_report_dict(py, &report)?;
    if !repair {
        if out.is_some() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "out only applies together with repair=True",
            ));
        }
        d.set_item("repair", py.None())?;
        return Ok(d.into());
    }
    if !(density.is_finite() && density > 0.0) {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "density must be finite and > 0 kg/m^3, got {density}"
        )));
    }
    let opts = caliper_doctor::RepairOpts {
        density,
        ..caliper_doctor::RepairOpts::all()
    };
    let outcome = caliper_doctor::repair(p, &opts).map_err(doc_err)?;
    let out_path = match out {
        Some(s) => std::path::PathBuf::from(s),
        None => {
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("robot");
            p.with_file_name(format!("{stem}.repaired.urdf"))
        }
    };
    std::fs::write(&out_path, &outcome.repaired_urdf).map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "failed to write `{}`: {e}",
            out_path.display()
        ))
    })?;
    // The engine emits a copy PLAN for deduped meshes; performing the copies
    // is the face's job.
    let copies = PyList::empty(py);
    for c in &outcome.mesh_copies {
        std::fs::copy(&c.from, &c.to).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "mesh copy `{}` -> `{}` failed: {e}",
                c.from.display(),
                c.to.display()
            ))
        })?;
        let cd = PyDict::new(py);
        cd.set_item("from", c.from.to_string_lossy())?;
        cd.set_item("to", c.to.to_string_lossy())?;
        copies.append(cd)?;
    }
    let applied = PyList::empty(py);
    for a in &outcome.applied {
        applied.append(repair_action_dict(py, a)?)?;
    }
    let skipped = PyList::empty(py);
    for s in &outcome.skipped {
        skipped.append(repair_action_dict(py, s)?)?;
    }
    let rd = PyDict::new(py);
    rd.set_item("out", out_path.to_string_lossy())?;
    rd.set_item("applied", applied)?;
    rd.set_item("skipped", skipped)?;
    rd.set_item("mesh_copies", copies)?;
    d.set_item("repair", rd)?;
    Ok(d.into())
}

/// Pre-training diagnostics over the LeRobotDataset v3.0 at `root`: variance
/// collapse, stale stats, saturated/echo/tiny/contradictory actions, coverage
/// holes, corridor-shaped data, length/timestamp anomalies, frozen tails,
/// dead cameras, duplicate episodes, joints that rest beside their command,
/// takes that stand out (stable codes D001–D019, engineering default
/// thresholds — a healthy dataset reports no errors or warnings).
///
/// Returns `{root, total_episodes, total_frames, fps, features, findings,
/// review_first, clean}`; each finding is `{code, severity ("error"|"warning"|"info"),
/// feature, episode, dof, frame, message, fix_hint}` (anchors are None when the
/// finding is dataset-wide), and `features` maps every float32 vector feature
/// to its recomputed `{dim, mean, std, min, max, bin_occupancy}`.
/// `review_first` lists the takes to watch first, furthest out first:
/// `{episode, score, reasons, motionless}`. Findings
/// are data, never exceptions; a `ValueError` means the dataset itself could
/// not be read. Deterministic: repeated runs return the same dict.
#[pyfunction]
fn data_doctor(py: Python<'_>, root: &str) -> PyResult<Py<PyDict>> {
    let rep = caliper_dataset::analyze(root, caliper_dataset::AnalyzeOptions::default())
        .map_err(ds_err)?;
    let d = PyDict::new(py);
    d.set_item("root", &rep.root)?;
    d.set_item("total_episodes", rep.total_episodes)?;
    d.set_item("total_frames", rep.total_frames)?;
    d.set_item("fps", rep.fps)?;
    let feats = PyDict::new(py);
    for (name, s) in &rep.features {
        let fd = PyDict::new(py);
        fd.set_item("dim", s.dim)?;
        fd.set_item("mean", s.mean.clone())?;
        fd.set_item("std", s.std.clone())?;
        fd.set_item("min", s.min.clone())?;
        fd.set_item("max", s.max.clone())?;
        fd.set_item("bin_occupancy", s.bin_occupancy.clone())?;
        feats.set_item(name, fd)?;
    }
    d.set_item("features", feats)?;
    let findings = PyList::empty(py);
    for f in &rep.findings {
        let fd = PyDict::new(py);
        fd.set_item("code", &f.code)?;
        fd.set_item("severity", f.severity.to_string())?;
        fd.set_item("feature", f.feature.as_deref())?;
        fd.set_item("episode", f.episode)?;
        fd.set_item("dof", f.dof)?;
        // frame inside `episode` when the check localizes one (D006/D010/D011)
        fd.set_item("frame", f.frame)?;
        fd.set_item("message", &f.message)?;
        fd.set_item("fix_hint", &f.fix_hint)?;
        findings.append(fd)?;
    }
    d.set_item("findings", findings)?;
    let first = PyList::empty(py);
    for r in &rep.review_first {
        let rd = PyDict::new(py);
        rd.set_item("episode", r.episode)?;
        rd.set_item("score", r.score)?;
        rd.set_item("reasons", r.reasons.clone())?;
        rd.set_item("motionless", r.motionless)?;
        first.append(rd)?;
    }
    d.set_item("review_first", first)?;
    d.set_item("clean", rep.findings.is_empty())?;
    Ok(d.into())
}

/// Lint a sampled trajectory against `robot`'s limits: typed findings T001
/// (position limit violated), T002/T003 (velocity/acceleration utilization
/// over 100%), T004 (sustained near-limit dwell), T005 (wrap-around detour),
/// T006 (jerk spikes), T007 (singular corridor) — engineering-default
/// thresholds, one Jacobian SVD per sample.
///
/// `times`/`q`/`qd`/`qdd` are parallel per-sample rows, exactly the shape
/// `Trajectory.sample_uniform(dt)` returns (`times` non-decreasing, each row
/// length ndof). `limits` defaults to the model's own `MotionLimits`;
/// `frame` (default = tip) anchors the singularity check.
///
/// Returns a list of finding dicts `{code, severity ("error"|"warning"),
/// message, fix_hint, joint, time, value}`, errors first; an empty list means
/// the trajectory lints clean. Collision linting is CLI-side
/// (`caliper report`) — use `CollisionModel.query` for scripted checks.
#[pyfunction]
#[pyo3(signature = (robot, times, q, qd, qdd, limits=None, frame=None))]
#[allow(clippy::too_many_arguments)]
fn lint_path(
    py: Python<'_>,
    robot: &Robot,
    times: Vec<f64>,
    q: Vec<Vec<f64>>,
    qd: Vec<Vec<f64>>,
    qdd: Vec<Vec<f64>>,
    limits: Option<MotionLimits>,
    frame: Option<&str>,
) -> PyResult<Py<PyList>> {
    let model = &robot.inner.model;
    let ns = times.len();
    if q.len() != ns || qd.len() != ns || qdd.len() != ns {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "times/q/qd/qdd must have one row per sample, got lengths {ns}/{}/{}/{}",
            q.len(),
            qd.len(),
            qdd.len()
        )));
    }
    finite_or_err("times", &times)?;
    if times.windows(2).any(|w| w[1] < w[0]) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "times must be non-decreasing (the linter finite-differences on a monotone clock)",
        ));
    }
    for (label, rows) in [("q", &q), ("qd", &qd), ("qdd", &qdd)] {
        for (k, row) in rows.iter().enumerate() {
            if row.len() != model.ndof {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "{label}[{k}] has length {}, expected ndof={}",
                    row.len(),
                    model.ndof
                )));
            }
            finite_or_err(label, row)?;
        }
    }
    let f = resolve_frame(model, frame)?;
    let lim = motion_limits(model, limits)?;
    let rows = caliper::kinematics::PathRows {
        times: &times,
        q: &q,
        qd: &qd,
        qdd: &qdd,
    };
    let findings = caliper::kinematics::lint_path(
        model,
        f,
        &rows,
        &caliper::kinematics::LintLimits {
            vmax: &lim.vmax,
            amax: &lim.amax,
            jmax: &lim.jmax,
        },
        &caliper::kinematics::LintOptions::default(),
    )
    .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("lint_path: {e}")))?;
    let out = PyList::empty(py);
    for fnd in findings {
        let fd = PyDict::new(py);
        fd.set_item("code", fnd.code)?;
        fd.set_item(
            "severity",
            match fnd.severity {
                caliper::kinematics::LintSeverity::Error => "error",
                caliper::kinematics::LintSeverity::Warning => "warning",
            },
        )?;
        fd.set_item("message", fnd.message)?;
        fd.set_item("fix_hint", fnd.fix_hint)?;
        fd.set_item("joint", fnd.joint)?;
        fd.set_item("time", fnd.time)?;
        fd.set_item("value", fnd.value)?;
        out.append(fd)?;
    }
    Ok(out.into())
}

#[pymodule]
fn _caliper(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", caliper::VERSION)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(run_graph, m)?)?;
    m.add_function(wrap_pyfunction!(validate_graph, m)?)?;
    m.add_function(wrap_pyfunction!(log6, m)?)?;
    m.add_function(wrap_pyfunction!(exp6, m)?)?;
    m.add_function(wrap_pyfunction!(calibrate_joint_offsets, m)?)?;
    m.add_function(wrap_pyfunction!(model_to_mjcf, m)?)?;
    m.add_function(wrap_pyfunction!(dataset_delete_episodes, m)?)?;
    m.add_function(wrap_pyfunction!(dataset_split_episode, m)?)?;
    m.add_function(wrap_pyfunction!(dataset_merge_episodes, m)?)?;
    m.add_function(wrap_pyfunction!(dataset_read_tags, m)?)?;
    m.add_function(wrap_pyfunction!(dataset_write_tags, m)?)?;
    m.add_function(wrap_pyfunction!(doctor, m)?)?;
    m.add_function(wrap_pyfunction!(data_doctor, m)?)?;
    m.add_function(wrap_pyfunction!(lint_path, m)?)?;
    m.add_class::<Robot>()?;
    m.add_class::<Trajectory>()?;
    m.add_class::<MotionLimits>()?;
    m.add_class::<Simulator>()?;
    m.add_class::<ControlLoop>()?;
    m.add_class::<Recorder>()?;
    m.add_class::<DatasetReader>()?;
    m.add_class::<RecorderV3>()?;
    m.add_class::<DatasetReaderV3>()?;
    m.add_class::<CollisionModel>()?;
    m.add_class::<SafetyMonitor>()?;
    m.add_class::<LeaderFollower>()?;
    m.add_class::<Planner>()?;
    m.add_class::<ReachChecker>()?;
    Ok(())
}
