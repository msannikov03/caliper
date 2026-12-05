//! SE(3) / SO(3) spatial math for Caliper.
//!
//! Convention: a twist / screw axis is stored as a 6-vector in **`[v; ω]`** order
//! (linear part first, angular last), matching Pinocchio's `Motion` / `log6` / `exp6`
//! so cross-validation is an element-wise comparison. (Modern Robotics uses `[ω; v]`;
//! swap blocks when porting those formulas.)
use nalgebra::{
    Isometry3, Matrix3, Matrix6, Rotation3, Translation3, UnitQuaternion, Vector3, Vector6,
};

/// Small-angle threshold on θ = ‖ω‖. Chosen so the (θ²-corrected) Taylor branch
/// and the closed forms are *both* accurate across the crossover — the closed
/// forms (1−cosθ)/θ² etc. lose precision to catastrophic cancellation well above
/// 1e-8, so the threshold must be ~1e-4, not 1e-8.
const EPS: f64 = 1e-4;

/// A twist / screw axis in se(3), stored `[v; ω]` (linear 0..3, angular 3..6).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Twist(pub Vector6<f64>);

impl Twist {
    #[inline]
    pub fn from_vw(v: Vector3<f64>, w: Vector3<f64>) -> Self {
        Twist(Vector6::new(v.x, v.y, v.z, w.x, w.y, w.z))
    }
    #[inline]
    pub fn v(&self) -> Vector3<f64> {
        self.0.fixed_rows::<3>(0).into()
    }
    #[inline]
    pub fn w(&self) -> Vector3<f64> {
        self.0.fixed_rows::<3>(3).into()
    }
}

/// A rigid transform in SE(3). Newtype over nalgebra's quaternion-backed `Isometry3`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Se3(pub Isometry3<f64>);

impl Se3 {
    pub fn identity() -> Self {
        Se3(Isometry3::identity())
    }
    pub fn from_parts(t: Vector3<f64>, r: UnitQuaternion<f64>) -> Self {
        Se3(Isometry3::from_parts(Translation3::from(t), r))
    }
    #[inline]
    pub fn rotation(&self) -> Matrix3<f64> {
        self.0.rotation.to_rotation_matrix().into_inner()
    }
    #[inline]
    pub fn translation_vec(&self) -> Vector3<f64> {
        self.0.translation.vector
    }
    pub fn translation(&self) -> [f64; 3] {
        let t = self.0.translation.vector;
        [t.x, t.y, t.z]
    }
    #[inline]
    pub fn inverse(&self) -> Se3 {
        Se3(self.0.inverse())
    }
    #[inline]
    pub fn compose(&self, rhs: &Se3) -> Se3 {
        Se3(self.0 * rhs.0)
    }

    /// SE(3) exponential `exp([S])`, where `s` holds the full screw (θ pre-multiplied in).
    pub fn exp(s: &Twist) -> Se3 {
        let (v, phi) = (s.v(), s.w());
        let theta = phi.norm();
        let wx = skew(&phi);
        let rot = UnitQuaternion::from_scaled_axis(phi);
        let vmat = if theta < EPS {
            // V Taylor: a = ½ − θ²/24, b = 1/6 − θ²/120
            let a = 0.5 - theta * theta / 24.0;
            let b = 1.0 / 6.0 - theta * theta / 120.0;
            Matrix3::identity() + a * wx + b * (wx * wx)
        } else {
            let a = (1.0 - theta.cos()) / (theta * theta); // (1-cosθ)/θ²
            let b = (theta - theta.sin()) / theta.powi(3); // (θ-sinθ)/θ³
            Matrix3::identity() + a * wx + b * (wx * wx)
        };
        Se3::from_parts(vmat * v, rot)
    }

    /// SE(3) log: the full screw with θ absorbed, so `Se3::exp(&t.log()) == t` (away from θ=π).
    pub fn log(&self) -> Twist {
        let p = self.translation_vec();
        let phi = self.0.rotation.scaled_axis(); // = ω·θ (SO(3) log, 0 at identity)
        let theta = phi.norm();
        let wx = skew(&phi);
        let vinv = if theta < EPS {
            // V⁻¹ Taylor: c = 1/12 + θ²/720
            let c = 1.0 / 12.0 + theta * theta / 720.0;
            Matrix3::identity() - 0.5 * wx + c * (wx * wx)
        } else {
            let c = 1.0 / (theta * theta) - (1.0 + theta.cos()) / (2.0 * theta * theta.sin());
            Matrix3::identity() - 0.5 * wx + c * (wx * wx)
        };
        Twist::from_vw(vinv * p, phi)
    }

    /// 6×6 adjoint mapping twists in `[v;ω]`: `ξ_a = Ad(T) ξ_b`. `Ad = [[R, [p]×R],[0, R]]`.
    pub fn adjoint(&self) -> Matrix6<f64> {
        let r = self.rotation();
        let p = self.translation_vec();
        let mut ad = Matrix6::zeros();
        ad.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
        ad.fixed_view_mut::<3, 3>(0, 3).copy_from(&(skew(&p) * r));
        ad.fixed_view_mut::<3, 3>(3, 3).copy_from(&r);
        ad
    }

    /// Inverse adjoint (exact, cheaper than inverting the 6×6): `[[Rᵀ, -Rᵀ[p]×],[0, Rᵀ]]`.
    pub fn adjoint_inv(&self) -> Matrix6<f64> {
        let rt = self.rotation().transpose();
        let p = self.translation_vec();
        let mut ad = Matrix6::zeros();
        ad.fixed_view_mut::<3, 3>(0, 0).copy_from(&rt);
        ad.fixed_view_mut::<3, 3>(0, 3)
            .copy_from(&(-(rt * skew(&p))));
        ad.fixed_view_mut::<3, 3>(3, 3).copy_from(&rt);
        ad
    }
}

impl std::ops::Mul for Se3 {
    type Output = Se3;
    fn mul(self, r: Se3) -> Se3 {
        Se3(self.0 * r.0)
    }
}
impl Default for Se3 {
    fn default() -> Self {
        Self::identity()
    }
}

/// The 3×3 skew-symmetric (cross-product) matrix of `w`.
#[inline]
pub fn skew(w: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -w.z, w.y, w.z, 0.0, -w.x, -w.y, w.x, 0.0)
}

/// Lie-bracket adjoint `ad_ξ` for `[v;ω]`: `[[[ω], [v]],[0, [ω]]]` (used by dynamics later).
pub fn small_adjoint(s: &Twist) -> Matrix6<f64> {
    let (v, w) = (s.v(), s.w());
    let mut a = Matrix6::zeros();
    a.fixed_view_mut::<3, 3>(0, 0).copy_from(&skew(&w));
    a.fixed_view_mut::<3, 3>(0, 3).copy_from(&skew(&v));
    a.fixed_view_mut::<3, 3>(3, 3).copy_from(&skew(&w));
    a
}

/// Local transform of a revolute joint rotating by `q` about unit `axis` through its origin.
pub fn exp_revolute(axis: &Vector3<f64>, q: f64) -> Se3 {
    Se3::exp(&Twist::from_vw(Vector3::zeros(), axis * q))
}

/// Local transform of a prismatic joint translating by `q` along unit `axis`.
pub fn exp_prismatic(axis: &Vector3<f64>, q: f64) -> Se3 {
    Se3::exp(&Twist::from_vw(axis * q, Vector3::zeros()))
}

/// 6×6 spatial (rigid-body) inertia in **[v;ω]** block order, matching `Twist`.
/// `G = [[ m·I₃, −m·[c]× ], [ m·[c]×, I_o ]]`, symmetric. Kinetic energy is
/// `½·ξᵀ·G·ξ` for a body twist `ξ = [v;ω]` in this frame.
#[derive(Clone, Copy, Debug)]
pub struct SpatialInertia(pub Matrix6<f64>);

impl SpatialInertia {
    pub fn zero() -> Self {
        SpatialInertia(Matrix6::zeros())
    }

    /// Build from mass, COM offset `c` (link frame), and the 3×3 inertia tensor
    /// already expressed about the COM in LINK axes (caller did `Rc·Icom·Rcᵀ`).
    /// Parallel-axis to the link origin: `I_o = i_com − m·[c]×[c]×`.
    pub fn from_mass_com_inertia(m: f64, c: Vector3<f64>, i_com: Matrix3<f64>) -> Self {
        let cx = skew(&c);
        let i_o = i_com - m * (cx * cx);
        let mut g = Matrix6::zeros();
        g.fixed_view_mut::<3, 3>(0, 0)
            .copy_from(&(m * Matrix3::identity()));
        g.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-(m * cx)));
        g.fixed_view_mut::<3, 3>(3, 0).copy_from(&(m * cx));
        g.fixed_view_mut::<3, 3>(3, 3).copy_from(&i_o);
        SpatialInertia(g)
    }

    /// Re-express in a frame related by `X` (covariant congruence):
    /// `G' = Ad(X)⁻ᵀ · G · Ad(X)⁻¹`. With `X = T_{parent←link}` this folds a
    /// child link's inertia into the parent (anchor) frame.
    pub fn transform(&self, x: &Se3) -> Self {
        let adi = x.adjoint_inv();
        SpatialInertia(adi.transpose() * self.0 * adi)
    }
    #[inline]
    pub fn matrix(&self) -> &Matrix6<f64> {
        &self.0
    }
    #[inline]
    pub fn add(&self, o: &SpatialInertia) -> SpatialInertia {
        SpatialInertia(self.0 + o.0)
    }
    #[inline]
    pub fn mass(&self) -> f64 {
        self.0[(0, 0)]
    }
}

/// Why a 3×3 matrix could not be turned into a rotation by [`rotation_from_matrix`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotationError {
    /// An entry is NaN or infinite.
    NonFinite,
    /// The matrix is (numerically) rank-deficient, so no nearest rotation is defined.
    Degenerate,
    /// The determinant is negative: the matrix is a reflection, not a rotation.
    Reflection,
}

impl std::fmt::Display for RotationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RotationError::NonFinite => "rotation block has a non-finite entry",
            RotationError::Degenerate => "rotation block is rank-deficient (not a rotation)",
            RotationError::Reflection => {
                "rotation block has a negative determinant (a reflection, not a rotation)"
            }
        })
    }
}

impl std::error::Error for RotationError {}

/// Nearest rotation to `m` (projection onto SO(3) by SVD), as a unit quaternion.
///
/// This is the one conversion every pose entry point should use. It is closed
/// form: the SVD projection `U·Vᵀ` followed by the trace-branching quaternion
/// extraction of [`UnitQuaternion::from_rotation_matrix`]. nalgebra's
/// `UnitQuaternion::from_matrix` is an *iterative* projection started at the
/// identity and can stall there on an exact half-turn (e.g. `diag(-1, 1, -1)`,
/// a tool-down target), silently returning the identity rotation.
///
/// Slightly non-orthonormal input (rounded or hand-typed bases) is projected,
/// as before. Non-finite, rank-deficient and reflecting matrices are rejected.
pub fn rotation_from_matrix(m: &Matrix3<f64>) -> Result<UnitQuaternion<f64>, RotationError> {
    if m.iter().any(|v| !v.is_finite()) {
        return Err(RotationError::NonFinite);
    }
    let svd = m.svd(true, true);
    let (u, v_t) = match (svd.u, svd.v_t) {
        (Some(u), Some(v_t)) => (u, v_t),
        _ => return Err(RotationError::Degenerate),
    };
    let s_max = svd.singular_values.max();
    let s_min = svd.singular_values.min();
    if s_max <= 0.0 || s_min <= s_max * 1e-9 {
        return Err(RotationError::Degenerate);
    }
    if m.determinant() < 0.0 {
        return Err(RotationError::Reflection);
    }
    let r = u * v_t;
    Ok(UnitQuaternion::from_rotation_matrix(
        &Rotation3::from_matrix_unchecked(r),
    ))
}

impl Se3 {
    /// `Se3` from a translation and a (near-)rotation matrix, via
    /// [`rotation_from_matrix`].
    pub fn try_from_rotation_matrix(
        t: Vector3<f64>,
        r: &Matrix3<f64>,
    ) -> Result<Self, RotationError> {
        Ok(Se3::from_parts(t, rotation_from_matrix(r)?))
    }
}

#[cfg(test)]
mod rotation_from_matrix_tests {
    use super::*;

    fn half_turn(axis: Vector3<f64>) -> Matrix3<f64> {
        let a = axis.normalize();
        2.0 * a * a.transpose() - Matrix3::identity()
    }

    fn angle_between(a: &Matrix3<f64>, b: &Matrix3<f64>) -> f64 {
        let e = a.transpose() * b;
        let s = Vector3::new(
            e[(2, 1)] - e[(1, 2)],
            e[(0, 2)] - e[(2, 0)],
            e[(1, 0)] - e[(0, 1)],
        )
        .norm()
            / 2.0;
        let c = (e.trace() - 1.0) / 2.0;
        s.atan2(c)
    }

    #[test]
    fn exact_half_turns_are_not_collapsed_to_identity() {
        let mut axes = vec![
            Vector3::x(),
            Vector3::y(),
            Vector3::z(),
            -Vector3::y(),
            Vector3::new(1.0, 1.0, 0.0),
            Vector3::new(1.0, 0.0, 1.0),
            Vector3::new(0.0, 1.0, 1.0),
            Vector3::new(1.0, 1.0, 1.0),
        ];
        // deterministic pseudo-random axes (no rand dev-dependency needed)
        let mut x = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..500 {
            let mut c = [0.0; 3];
            for v in c.iter_mut() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                *v = (x as f64 / u64::MAX as f64) * 2.0 - 1.0;
            }
            axes.push(Vector3::new(c[0], c[1], c[2]));
        }
        for a in axes {
            let r = half_turn(a);
            let q = rotation_from_matrix(&r).unwrap();
            let got = q.to_rotation_matrix().into_inner();
            assert!(
                angle_between(&got, &r) < 1e-12,
                "half-turn about {a:?} came back {} rad off",
                angle_between(&got, &r)
            );
        }
    }

    #[test]
    fn tool_down_is_exact() {
        let r = Matrix3::from_diagonal(&Vector3::new(-1.0, 1.0, -1.0));
        let got = rotation_from_matrix(&r)
            .unwrap()
            .to_rotation_matrix()
            .into_inner();
        assert!((got - r).abs().max() < 1e-15);
    }

    #[test]
    fn near_orthonormal_input_is_projected() {
        let r = UnitQuaternion::from_euler_angles(0.3, -0.2, 1.1)
            .to_rotation_matrix()
            .into_inner();
        let noisy = r * 1.0001 + Matrix3::new(1e-5, 0.0, 0.0, 0.0, -2e-5, 0.0, 3e-6, 0.0, 0.0);
        let got = rotation_from_matrix(&noisy)
            .unwrap()
            .to_rotation_matrix()
            .into_inner();
        assert!(angle_between(&got, &r) < 1e-4);
    }

    #[test]
    fn invalid_matrices_are_rejected() {
        let mut nan = Matrix3::identity();
        nan[(1, 2)] = f64::NAN;
        assert_eq!(rotation_from_matrix(&nan), Err(RotationError::NonFinite));
        assert_eq!(
            rotation_from_matrix(&Matrix3::zeros()),
            Err(RotationError::Degenerate)
        );
        let flat = Matrix3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0);
        assert_eq!(rotation_from_matrix(&flat), Err(RotationError::Degenerate));
        let mirror = Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, -1.0));
        assert_eq!(
            rotation_from_matrix(&mirror),
            Err(RotationError::Reflection)
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    /// Minimal SplitMix64 → [0,1) so tests stay dependency-free.
    struct Rng(u64);
    impl Rng {
        fn f(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            (z >> 11) as f64 / ((1u64 << 53) as f64)
        }
        fn unit(&mut self) -> f64 {
            self.f() * 2.0 - 1.0
        }
        fn twist(&mut self) -> Twist {
            let ax = Vector3::new(self.unit(), self.unit(), self.unit()).normalize();
            let angle = 1e-9 + self.f() * (PI - 2e-9); // full range incl. small + near-π
            let v = Vector3::new(self.unit(), self.unit(), self.unit());
            Twist::from_vw(v, ax * angle)
        }
    }

    fn se3_diff(a: &Se3, b: &Se3) -> f64 {
        (a.0.to_homogeneous() - b.0.to_homogeneous()).norm()
    }

    #[test]
    fn exp_log_roundtrip() {
        let mut r = Rng(0x1234_5678);
        for _ in 0..1000 {
            let t = r.twist();
            let big_t = Se3::exp(&t);
            assert!(se3_diff(&Se3::exp(&big_t.log()), &big_t) < 1e-11);
            assert!((big_t.log().0 - t.0).norm() < 1e-9);
        }
    }

    #[test]
    fn small_angle_branch() {
        let t = Twist::from_vw(
            Vector3::new(0.3, -0.2, 0.1),
            Vector3::new(1e-10, -1e-10, 5e-11),
        );
        let big_t = Se3::exp(&t);
        assert!(se3_diff(&Se3::exp(&big_t.log()), &big_t) < 1e-12);
    }

    #[test]
    fn small_angle_band_sweep() {
        // log-spaced θ across the band that exposed the old EPS threshold bug
        let axis = Vector3::new(0.3, -0.5, 0.8).normalize();
        let v = Vector3::new(0.7, -0.2, 0.4);
        let mut th = 1e-9;
        while th < 1e-2 {
            let t = Twist::from_vw(v, axis * th);
            let big_t = Se3::exp(&t);
            assert!(
                se3_diff(&Se3::exp(&big_t.log()), &big_t) < 1e-12,
                "θ={th:e}"
            );
            assert!((big_t.log().0 - t.0).norm() < 1e-10, "θ={th:e}");
            th *= 3.0;
        }
    }

    #[test]
    fn near_pi_roundtrip() {
        let axis = Vector3::new(1.0, 0.2, -0.3).normalize();
        let v = Vector3::new(0.5, 0.1, -0.4);
        for d in [1e-2, 1e-4, 1e-6] {
            let t = Twist::from_vw(v, axis * (PI - d));
            let big_t = Se3::exp(&t);
            assert!(
                se3_diff(&Se3::exp(&big_t.log()), &big_t) < 1e-9,
                "θ=π−{d:e}"
            );
        }
    }

    #[test]
    fn prismatic_translates() {
        let axis = Vector3::new(0.0, 0.0, 1.0);
        let t = exp_prismatic(&axis, 0.37);
        assert!((Vector3::from(t.translation()) - axis * 0.37).norm() < 1e-15);
        assert!((t.rotation() - Matrix3::identity()).norm() < 1e-15);
    }

    #[test]
    fn adjoint_inverse_identity() {
        let mut r = Rng(0xABCD);
        let i6 = Matrix6::<f64>::identity();
        for _ in 0..200 {
            let t = Se3::exp(&r.twist());
            assert!((t.adjoint() * t.adjoint_inv() - i6).norm() < 1e-10);
        }
    }

    #[test]
    fn adjoint_homomorphism() {
        let mut r = Rng(0xFEED);
        for _ in 0..200 {
            let a = Se3::exp(&r.twist());
            let b = Se3::exp(&r.twist());
            assert!(((a * b).adjoint() - a.adjoint() * b.adjoint()).norm() < 1e-10);
        }
    }

    #[test]
    fn conjugation_identity() {
        // exp([Ad_T ξ]) == T · exp([ξ]) · T⁻¹
        let mut r = Rng(0x5A5A);
        for _ in 0..200 {
            let big_t = Se3::exp(&r.twist());
            let xi = r.twist();
            let lhs = Se3::exp(&Twist(big_t.adjoint() * xi.0));
            let rhs = big_t * Se3::exp(&xi) * big_t.inverse();
            assert!(se3_diff(&lhs, &rhs) < 1e-9);
        }
    }

    #[test]
    fn revolute_traces_circle() {
        let offset = Se3::from_parts(Vector3::new(1.0, 0.0, 0.0), UnitQuaternion::identity());
        let p = (exp_revolute(&Vector3::z(), PI / 2.0) * offset).translation();
        assert!((p[0]).abs() < 1e-12 && (p[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn spatial_inertia_transform_preserves_ke() {
        // ½ξᵀGξ is frame-invariant under the physical twist re-expression ξ→Ad(X)⁻¹ξ.
        let mut r = Rng(0x5111);
        let g = SpatialInertia::from_mass_com_inertia(
            2.3,
            Vector3::new(0.1, -0.2, 0.05),
            Matrix3::from_diagonal(&Vector3::new(0.04, 0.05, 0.03)),
        );
        let x = Se3::exp(&r.twist());
        let gp = g.transform(&x);
        let xi = r.twist().0; // twist in the parent frame
        let xi_child = x.adjoint_inv() * xi; // same physical twist in child frame
        let ke_parent = 0.5 * (xi.transpose() * gp.0 * xi)[(0, 0)];
        let ke_child = 0.5 * (xi_child.transpose() * g.0 * xi_child)[(0, 0)];
        assert!((ke_parent - ke_child).abs() < 1e-9);
    }
}

/// Property-based (fuzz) tests over bounded, finite random twists/poses.
#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    fn se3_diff(a: &Se3, b: &Se3) -> f64 {
        (a.0.to_homogeneous() - b.0.to_homogeneous()).norm()
    }

    /// Build a finite twist with `‖ω‖ = theta` along a (guarded) unit axis. `theta`
    /// is kept strictly below π by the caller, away from the multivalued log branch.
    fn twist_from(v: [f64; 3], ax: [f64; 3], theta: f64) -> Twist {
        let raw = Vector3::new(ax[0], ax[1], ax[2]);
        let n = raw.norm();
        let axis = if n < 1e-6 { Vector3::z() } else { raw / n };
        Twist::from_vw(Vector3::new(v[0], v[1], v[2]), axis * theta)
    }

    proptest! {
        /// exp(log(T)) == T and log(exp(ξ)) == ξ over random screws. The angle is
        /// bounded to [1e-6, 3.0] (< π) so the SO(3) log is single-valued — the
        /// θ=π branch is deliberately skipped (it is multivalued there).
        #[test]
        fn exp_log_roundtrip(
            vx in -2.0f64..2.0, vy in -2.0f64..2.0, vz in -2.0f64..2.0,
            ax in -1.0f64..1.0, ay in -1.0f64..1.0, az in -1.0f64..1.0,
            theta in 1e-6f64..3.0,
        ) {
            let xi = twist_from([vx, vy, vz], [ax, ay, az], theta);
            let t = Se3::exp(&xi);
            // exp(log(T)) == T
            prop_assert!(se3_diff(&Se3::exp(&t.log()), &t) < 1e-9);
            // log(exp(ξ)) == ξ (unique below θ=π)
            prop_assert!((t.log().0 - xi.0).norm() < 1e-7);
        }

        /// adjoint(T) · adjoint(T⁻¹) == I₆ (the adjoint is a group homomorphism).
        #[test]
        fn adjoint_inverse_is_identity(
            vx in -2.0f64..2.0, vy in -2.0f64..2.0, vz in -2.0f64..2.0,
            ax in -1.0f64..1.0, ay in -1.0f64..1.0, az in -1.0f64..1.0,
            theta in 1e-6f64..3.0,
        ) {
            let t = Se3::exp(&twist_from([vx, vy, vz], [ax, ay, az], theta));
            let prod = t.adjoint() * t.inverse().adjoint();
            prop_assert!((prod - Matrix6::<f64>::identity()).norm() < 1e-9);
        }
    }
}
