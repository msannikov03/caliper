//! Robot model: parse URDF (or a minimal-xacro `.xacro`, expanded in-process —
//! see [`xacro`]), compile to a frozen struct-of-arrays kinematic model.
//!
//! The editable URDF tree is compiled once into a [`Model`]: movable joints in
//! topological order (parent index < own index), fixed joints folded away, and
//! every link exposed as a queryable/renderable frame. Algorithms (FK, Jacobian,
//! IK) are free functions over `(&Model, &[f64])`.
use caliper_spatial::{Se3, SpatialInertia};
use nalgebra::{Isometry3, Matrix3, Point3, Translation3, UnitQuaternion, Vector3};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub mod gripper;
pub mod hull;
pub mod stl;
pub mod xacro;

/// Movable joint type (Phase 1). `Fixed` joints are folded out at compile time;
/// `Continuous` is treated as `Revolute` without limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointKind {
    Revolute,
    Prismatic,
}

#[derive(thiserror::Error, Debug)]
pub enum CompileError {
    #[error("urdf parse: {0}")]
    Parse(String),
    #[error("joint references unknown link `{0}`")]
    DanglingLink(String),
    #[error("unsupported joint type `{0}` (Phase 1: revolute/continuous/prismatic/fixed)")]
    UnsupportedJoint(String),
    #[error("link `{0}` has multiple parent joints (not a tree)")]
    MultiParent(String),
    #[error("no root link found")]
    NoRoot,
    #[error("multiple root links (forest not supported)")]
    MultiRoot,
    #[error("joint `{0}` has a zero-length axis")]
    ZeroAxis(String),
    #[error("link `{0}` is unreachable from the root (cycle or disconnected subtree)")]
    Disconnected(String),
    #[error("joint `{joint}` mimics unknown movable joint `{src_joint}`")]
    MimicUnknownSource { joint: String, src_joint: String },
    #[error(
        "joint `{joint}` mimics `{src_joint}`, which is itself a mimic (mimic chains not supported)"
    )]
    MimicOfMimic { joint: String, src_joint: String },
    #[error("mimic on joint `{0}` is only supported for revolute/continuous/prismatic joints")]
    MimicUnsupportedJoint(String),
    #[error("xacro: {0}")]
    Xacro(#[from] xacro::XacroError),
}

/// A URDF `<mimic>` constraint on a movable joint: `q_this = multiplier * q[source] + offset`.
/// The mimicking joint remains a FULL-SPACE dof (see [`Model::mimic`]); this struct only
/// records the constraint so reduced-space helpers/wrappers can enforce it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MimicInfo {
    /// Full-space movable-joint index of the DRIVING joint (never itself a mimic).
    pub source: usize,
    /// URDF `multiplier` (default `1.0`).
    pub multiplier: f64,
    /// URDF `offset` (default `0.0`).
    pub offset: f64,
}

/// A renderable / queryable link frame, hung off its nearest movable joint.
#[derive(Clone, Debug)]
pub struct LinkFrame {
    pub name: String,
    /// Movable joint this frame rides on (`None` = root / world).
    pub anchor: Option<usize>,
    /// Anchor-joint frame → this link frame (the folded fixed chain).
    pub offset: Se3,
}

/// A collision shape, in the shape's own local frame. Box/sphere/cylinder/capsule
/// are exact primitives; a `<mesh>` collision is loaded (STL), scaled, and reduced
/// to a [`CollisionShape::ConvexHull`] of its vertices (see `parse_collisions`).
/// Not `Copy` because `ConvexHull` owns a `Vec`; clone explicitly.
#[derive(Clone, Debug, PartialEq)]
pub enum CollisionShape {
    /// Axis-aligned box; `half` are the half-extents (URDF `size`/2).
    Box {
        half: Vector3<f64>,
    },
    Sphere {
        radius: f64,
    },
    /// Z-aligned cylinder (URDF convention).
    Cylinder {
        radius: f64,
        length: f64,
    },
    /// Z-aligned capsule (URDF convention): a cylinder of `length` (the core
    /// segment, from `-length/2` to `+length/2` along local Z) capped by a
    /// hemisphere of `radius` at each end. The total tip-to-tip extent is
    /// `length + 2*radius`. Checked as a swept sphere (segment ⊕ sphere).
    Capsule {
        radius: f64,
        length: f64,
    },
    /// Convex hull of a `<mesh>`'s (scaled) vertices, in the link-local frame.
    /// `points` are the hull vertices; a collider checks against their convex
    /// hull (GJK), which is exact for the support-function test.
    ConvexHull {
        points: Vec<Point3<f64>>,
    },
}

/// A collision primitive attached to a link [`LinkFrame`]. Its world pose is
/// `fk_frame(model, q, frame) · origin` — the frame already carries any folded
/// fixed-chain offset, so collision needs no separate fold.
#[derive(Clone, Debug)]
pub struct CollisionGeom {
    pub frame: usize,
    pub origin: Se3,
    pub shape: CollisionShape,
}

/// A RENDER-ONLY visual shape, in the shape's own local frame (mirrors
/// [`CollisionShape`] for primitives). Unlike a collision `<mesh>` (which is
/// loaded and hulled), a visual `<mesh>` is NOT loaded here — only its filename
/// is resolved to an absolute on-disk path so a renderer (Studio) can load it
/// itself. `path: None` means unresolvable: the visual is still KEPT so the
/// renderer can fall back to a procedural placeholder.
#[derive(Clone, Debug, PartialEq)]
pub enum VisualShape {
    /// `half` are the half-extents (URDF `size`/2), like [`CollisionShape::Box`].
    Box {
        half: Vector3<f64>,
    },
    Sphere {
        radius: f64,
    },
    /// Z-aligned (URDF convention).
    Cylinder {
        radius: f64,
        length: f64,
    },
    /// Z-aligned (URDF convention); `length` is the core segment, tip-to-tip
    /// extent is `length + 2*radius` (see [`CollisionShape::Capsule`]).
    Capsule {
        radius: f64,
        length: f64,
    },
    Mesh {
        /// RESOLVED absolute path (existed at parse time); `None` if the raw
        /// filename could not be resolved (see [`resolve_mesh_path`]).
        path: Option<PathBuf>,
        /// The raw URDF `filename` attribute, verbatim, for diagnostics/fallback.
        raw: String,
        /// Per-axis mesh scale (URDF `scale`, default `[1, 1, 1]`).
        scale: [f64; 3],
    },
}

/// A render-only visual attached to a link [`LinkFrame`]. Its world pose is
/// `fk_frame(model, q, frame) · origin`, exactly like [`CollisionGeom`] — the
/// frame already carries any folded fixed-chain offset.
#[derive(Clone, Debug)]
pub struct VisualGeom {
    pub frame: usize,
    pub origin: Se3,
    pub shape: VisualShape,
    /// RGBA in `[0, 1]`: the visual's inline `<material><color>` if present,
    /// else the color of the named top-level `<material>` it references, else `None`.
    pub color: Option<[f32; 4]>,
}

/// Frozen, struct-of-arrays kinematic model. Movable joints are in topological
/// order (`parent[i] < i`).
#[derive(Clone, Debug)]
pub struct Model {
    pub name: String,
    pub ndof: usize,
    pub joint_names: Vec<String>,
    pub kind: Vec<JointKind>,
    pub parent: Vec<Option<usize>>,
    /// Parent-movable frame → this joint frame (fixed, baked at compile time).
    pub parent_to_joint: Vec<Se3>,
    /// Normalized, joint-local axis.
    pub axis: Vec<Vector3<f64>>,
    pub limits: Vec<Option<(f64, f64)>>,
    /// URDF velocity limit per dof (rad/s revolute | m/s prismatic). `None` when
    /// the joint is continuous or the URDF omitted a positive velocity.
    pub vel_limit: Vec<Option<f64>>,
    /// URDF effort limit per dof. Parsed for later dynamics; UNUSED in Phase 3.
    pub effort_limit: Vec<Option<f64>>,
    pub frames: Vec<LinkFrame>,
    pub frame_index: HashMap<String, usize>,
    /// Per-movable-link spatial inertia (len == ndof), expressed in that joint's
    /// OWN frame at q=0, with all fixed-welded descendant links folded in (a
    /// fixed link without `<inertial>` folds in as massless). Zero for a movable
    /// link whose own `<inertial>` was absent and that carries no welded mass.
    pub inertia: Vec<SpatialInertia>,
    /// True iff every movable link carried a real `<inertial>` (mass>0) of its
    /// own. Fixed links without one are massless frames and do not affect this.
    /// Dynamics entry points (and MJCF export) gate on this.
    pub has_inertia: bool,
    /// Parsed `<collision>` geometry — box/sphere/cylinder/capsule primitives plus
    /// mesh colliders loaded as a [`CollisionShape::ConvexHull`] — each attached to
    /// a link frame. Mesh filenames resolve through [`resolve_mesh_path`]
    /// (relative/absolute/`file://`/`package://`), same as visuals. ⚠ A `<mesh>`
    /// that could not be loaded (unresolvable, non-STL, unparsable, degenerate)
    /// is still
    /// SKIPPED: that link carries NO collider for the dropped part and is NOT
    /// collision-checked there. Callers should surface the uncovered count
    /// (`caliper_collision::CollisionModel::uncovered_frames`). Empty when absent.
    pub collision: Vec<CollisionGeom>,
    /// Frame indices of link frames that had a `<collision>` whose geometry was
    /// DROPPED (an unloadable mesh). Such a frame may carry other
    /// colliders too, so it is only PARTIALLY covered — a query can still report
    /// "clear" for its dropped part. Callers must treat these as not-fully-covered
    /// (see `caliper_collision::CollisionModel::uncovered_frames`).
    pub dropped_collider_frames: Vec<usize>,
    /// Parsed `<visual>` geometry — RENDER-ONLY, never consulted by kinematics,
    /// collision, or dynamics. Primitives carry exact dims; a `<mesh>` carries a
    /// resolved absolute path (or `None` when unresolvable — the visual is KEPT
    /// so a renderer can fall back to a procedural shape). Visual parsing can
    /// never fail `compile()`. Empty when the URDF has no `<visual>` elements.
    pub visuals: Vec<VisualGeom>,
    /// Per-movable-joint URDF `<mimic>` constraint (len == ndof; `None` = independent).
    ///
    /// ⚠ Mimic joints stay in the full-space arrays: `ndof`, `q`, and EVERY existing
    /// API remain FULL-SPACE, exactly as without mimics. A `Some(MimicInfo)` entry only
    /// RECORDS the constraint `q[i] = m * q[source] + b`; nothing here enforces it.
    /// Callers that want the constraint enforced work in the REDUCED space via
    /// [`Model::expand_mimic`] / [`Model::reduce_config`] and the `*_reduced` wrappers
    /// in `caliper-kinematics`. Mimic chains (a mimic whose source is a mimic) are
    /// rejected at compile time, so one expansion pass is always sufficient.
    pub mimic: Vec<Option<MimicInfo>>,
}

impl Model {
    /// Load from a `.urdf` file — or a xacro one (a `.xacro` extension, or a
    /// root `<robot xmlns:xacro=..>`), which is first expanded in-process by
    /// the vendored minimal expander (see [`xacro`] for the exact supported
    /// subset; unsupported constructs fail loudly as [`CompileError::Xacro`]).
    pub fn from_urdf(path: &Path) -> Result<Self, CompileError> {
        compile(&RobotTree::from_urdf(path)?)
    }
    pub fn frame_id(&self, name: &str) -> Option<usize> {
        self.frame_index.get(name).copied()
    }
    /// The last-registered link frame — a reasonable default tool/tip frame.
    pub fn tip_frame(&self) -> usize {
        self.frames.len() - 1
    }
    pub fn frame_name(&self, f: usize) -> &str {
        &self.frames[f].name
    }
    /// Clamp a configuration to joint limits, in place.
    pub fn clamp(&self, q: &mut [f64]) {
        for (i, lim) in self.limits.iter().enumerate() {
            if let Some((lo, hi)) = lim {
                q[i] = q[i].clamp(*lo, *hi);
            }
        }
    }

    // ===== mimic-joint helpers (reduced <-> full configuration mapping) =====
    //
    // The full space is UNCHANGED by mimics: every API on `Model` and every
    // algorithm crate keeps taking `q.len() == ndof`. The reduced space contains
    // only the independent joints, in full-space order; these helpers map between
    // the two so reduced-space wrappers can be built on the validated full-space math.

    /// True iff any movable joint carries a `<mimic>` constraint.
    pub fn has_mimic(&self) -> bool {
        self.mimic.iter().any(|m| m.is_some())
    }

    /// Number of INDEPENDENT dofs (`ndof` minus the mimic joints).
    pub fn ndof_independent(&self) -> usize {
        self.mimic.iter().filter(|m| m.is_none()).count()
    }

    /// Full-space indices of the independent joints, in full-space order. The k-th
    /// entry is the full-space dof that reduced coordinate k drives.
    pub fn independent_dofs(&self) -> Vec<usize> {
        (0..self.ndof)
            .filter(|&i| self.mimic[i].is_none())
            .collect()
    }

    /// Expand a reduced configuration (`q_red.len() == ndof_independent()`, ordered
    /// as [`Model::independent_dofs`]) to the full space: independents are placed
    /// by order, then every mimic is filled as `m * q_full[source] + b`. Sources are
    /// never mimics themselves (chains are rejected at compile), so one pass suffices.
    pub fn expand_mimic(&self, q_red: &[f64]) -> Vec<f64> {
        debug_assert_eq!(q_red.len(), self.ndof_independent());
        let mut q = vec![0.0; self.ndof];
        let mut k = 0;
        for (qi, mi) in q.iter_mut().zip(&self.mimic) {
            if mi.is_none() {
                *qi = q_red[k];
                k += 1;
            }
        }
        for i in 0..self.ndof {
            if let Some(mi) = &self.mimic[i] {
                q[i] = mi.multiplier * q[mi.source] + mi.offset;
            }
        }
        q
    }

    /// Project a full configuration onto the independent dofs (drops the mimic
    /// entries; it does NOT check that they satisfied their constraints).
    pub fn reduce_config(&self, q_full: &[f64]) -> Vec<f64> {
        debug_assert_eq!(q_full.len(), self.ndof);
        (0..self.ndof)
            .filter(|&i| self.mimic[i].is_none())
            .map(|i| q_full[i])
            .collect()
    }
}

/// Back-compatible facade used by the faces (CLI / Python / Studio).
#[derive(Clone, Debug)]
pub struct Robot {
    pub name: String,
    pub joint_names: Vec<String>,
    pub model: Model,
}

impl Robot {
    pub fn from_urdf(path: &Path) -> Result<Self, CompileError> {
        let model = Model::from_urdf(path)?;
        Ok(Robot {
            name: model.name.clone(),
            joint_names: model.joint_names.clone(),
            model,
        })
    }
    pub fn ndof(&self) -> usize {
        self.model.ndof
    }
}

// ===== editable tree (mirror of URDF, index-addressed) =====

#[derive(Clone, Copy, Debug)]
enum RawKind {
    Revolute,
    Prismatic,
    Fixed,
}

struct EditJoint {
    name: String,
    kind: RawKind,
    parent: usize,
    child: usize,
    origin: Se3,
    axis: Vector3<f64>,
    limits: Option<(f64, f64)>,
    vel: Option<f64>,
    effort: Option<f64>,
    /// Raw `<mimic>`: (source joint NAME, multiplier, offset); defaults m=1, b=0.
    mimic: Option<(String, f64, f64)>,
}

#[derive(Default)]
struct RobotTree {
    name: String,
    links: Vec<String>,
    /// Parallel to `links`: parsed `<inertial>` (None when absent).
    link_inertia: Vec<Option<SpatialInertia>>,
    /// Parallel to `links`: parsed `<collision>` primitives (link-frame local).
    link_collision: Vec<Vec<(Se3, CollisionShape)>>,
    /// Parallel to `links`: true if the link had a `<collision>` whose geometry
    /// was DROPPED (an unloadable mesh) — that link is only partially covered.
    link_dropped: Vec<bool>,
    /// Parallel to `links`: parsed render-only `<visual>` shapes
    /// `(link-frame-local origin, shape, rgba)`.
    link_visual: Vec<Vec<ParsedVisual>>,
    joints: Vec<EditJoint>,
    link_index: HashMap<String, usize>,
}

impl RobotTree {
    fn from_urdf(path: &Path) -> Result<Self, CompileError> {
        let text = std::fs::read_to_string(path).map_err(|e| CompileError::Parse(e.to_string()))?;
        // A xacro file (`.xacro` extension or root xmlns:xacro) is expanded to
        // plain URDF first; anything else goes to urdf-rs verbatim (identical
        // to the previous `read_file` path, which was read_to_string + parse).
        let base_dir = path.parent();
        let text = if xacro::is_xacro(path, &text) {
            xacro::expand(&text, base_dir)?
        } else {
            text
        };
        let u = urdf_rs::read_from_string(&text).map_err(|e| CompileError::Parse(e.to_string()))?;
        // Mesh `<collision filename=...>` is resolved relative to the URDF's
        // directory. One hull cache per load: repeated identical meshes (real
        // robots reuse one servo STL across many links) are hulled once.
        let mut hulls = HullCache::default();
        // Convex hulling dominates load time on mesh-heavy real robots (so101:
        // ~13 of ~17 ms release, ~2.6 of ~2.7 s debug), and each mesh is an
        // independent pure computation — so fill the cache in parallel FIRST and
        // let the serial link walk below read hits (see `prime_hull_cache`).
        prime_hull_cache(&u.links, base_dir, &mut hulls);
        let mut t = RobotTree {
            name: u.name.clone(),
            ..Default::default()
        };
        for l in &u.links {
            t.link_index.insert(l.name.clone(), t.links.len());
            t.links.push(l.name.clone());
            t.link_inertia.push(parse_inertial(&l.inertial));
            let (geoms, dropped) = parse_collisions(l, base_dir, &mut hulls);
            t.link_collision.push(geoms);
            t.link_dropped.push(dropped);
            t.link_visual.push(parse_visuals(l, &u.materials, base_dir));
        }
        for j in &u.joints {
            let parent = *t
                .link_index
                .get(&j.parent.link)
                .ok_or_else(|| CompileError::DanglingLink(j.parent.link.clone()))?;
            let child = *t
                .link_index
                .get(&j.child.link)
                .ok_or_else(|| CompileError::DanglingLink(j.child.link.clone()))?;
            let (kind, limits) = match &j.joint_type {
                urdf_rs::JointType::Revolute => {
                    (RawKind::Revolute, valid_limit(j.limit.lower, j.limit.upper))
                }
                urdf_rs::JointType::Continuous => (RawKind::Revolute, None),
                urdf_rs::JointType::Prismatic => (
                    RawKind::Prismatic,
                    valid_limit(j.limit.lower, j.limit.upper),
                ),
                urdf_rs::JointType::Fixed => (RawKind::Fixed, None),
                other => return Err(CompileError::UnsupportedJoint(format!("{other:?}"))),
            };
            // Velocity/effort: 0.0 ⇒ absent (mirrors valid_limit's lower==upper guard).
            // A present <limit> missing velocity= hard-errors in urdf-rs (no per-field
            // default) → surfaces as CompileError::Parse, which is correct.
            let vel = (j.limit.velocity > 0.0).then_some(j.limit.velocity);
            let effort = (j.limit.effort > 0.0).then_some(j.limit.effort);
            // <mimic>: only meaningful on a 1-dof movable joint (urdf-rs defaults:
            // multiplier=1, offset=0 when the attributes are omitted).
            let mimic = match &j.mimic {
                Some(mm) => {
                    if matches!(kind, RawKind::Fixed) {
                        return Err(CompileError::MimicUnsupportedJoint(j.name.clone()));
                    }
                    Some((
                        mm.joint.clone(),
                        mm.multiplier.unwrap_or(1.0),
                        mm.offset.unwrap_or(0.0),
                    ))
                }
                None => None,
            };
            let a = j.axis.xyz.0;
            t.joints.push(EditJoint {
                name: j.name.clone(),
                kind,
                parent,
                child,
                origin: pose_to_se3(&j.origin),
                axis: Vector3::new(a[0], a[1], a[2]),
                limits,
                vel,
                effort,
                mimic,
            });
        }
        Ok(t)
    }
}

/// URDF `<origin>` (fixed-axis rpy) → SE(3). `from_euler_angles(r,p,y)` = Rz(y)Ry(p)Rx(r) = URDF rpy.
fn pose_to_se3(p: &urdf_rs::Pose) -> Se3 {
    let [x, y, z] = p.xyz.0;
    let [r, pi, ya] = p.rpy.0;
    Se3(Isometry3::from_parts(
        Translation3::new(x, y, z),
        UnitQuaternion::from_euler_angles(r, pi, ya),
    ))
}

/// Parse a urdf-rs `<inertial>` into a link-frame `SpatialInertia`, or `None` when
/// the block was absent. urdf-rs defaults a MISSING `<inertial>` to mass=0 + zero
/// tensor (`Link.inertial` is non-Option, `#[serde(default)]`) — so `mass<=0` means
/// "absent", which is exactly what gates `has_inertia`.
fn parse_inertial(inr: &urdf_rs::Inertial) -> Option<SpatialInertia> {
    let m = inr.mass.value;
    if !(m.is_finite() && m > 0.0) {
        return None; // missing, NaN, or non-physical mass → treat as absent
    }
    let [cx, cy, cz] = inr.origin.xyz.0;
    let [rr, rp, ry] = inr.origin.rpy.0;
    let com = Vector3::new(cx, cy, cz);
    let i = &inr.inertia;
    // tensor about the COM, in the COM-rpy-rotated axes
    let i_com = Matrix3::new(
        i.ixx, i.ixy, i.ixz, i.ixy, i.iyy, i.iyz, i.ixz, i.iyz, i.izz,
    );
    // rotate into LINK axes: Ic = Rc · Icom · Rcᵀ
    let rc = UnitQuaternion::from_euler_angles(rr, rp, ry).to_rotation_matrix();
    let i_link = rc.into_inner() * i_com * rc.into_inner().transpose();
    Some(SpatialInertia::from_mass_com_inertia(m, com, i_link))
}

/// Parse a link's `<collision>` primitives into `(link-local origin, shape)`.
/// Box/sphere/cylinder/capsule are exact; a `<mesh>` is loaded (STL), scaled, and
/// reduced to a [`CollisionShape::ConvexHull`]. A mesh that cannot be loaded
/// (unresolvable path, non-STL, unparsable STL, degenerate hull) is SKIPPED
/// (no collider; `dropped=true`) — the pre-existing, safe-by-omission
/// behavior (see the `Model::collision` note).
fn parse_collisions(
    link: &urdf_rs::Link,
    base_dir: Option<&Path>,
    cache: &mut HullCache,
) -> (Vec<(Se3, CollisionShape)>, bool) {
    let mut out = Vec::new();
    let mut dropped = false;
    for c in &link.collision {
        let origin = pose_to_se3(&c.origin);
        let shape = match &c.geometry {
            urdf_rs::Geometry::Box { size } => {
                let [x, y, z] = size.0;
                CollisionShape::Box {
                    half: Vector3::new(x / 2.0, y / 2.0, z / 2.0),
                }
            }
            urdf_rs::Geometry::Sphere { radius } => CollisionShape::Sphere { radius: *radius },
            urdf_rs::Geometry::Cylinder { radius, length } => CollisionShape::Cylinder {
                radius: *radius,
                length: *length,
            },
            urdf_rs::Geometry::Capsule { radius, length } => CollisionShape::Capsule {
                radius: *radius,
                length: *length,
            },
            urdf_rs::Geometry::Mesh { filename, scale } => {
                match load_mesh_hull(filename, scale.as_ref(), base_dir, cache) {
                    Some(points) => CollisionShape::ConvexHull { points },
                    None => {
                        dropped = true; // unloadable mesh → keep DROPPED (safe)
                        continue;
                    }
                }
            }
        };
        out.push((origin, shape));
    }
    (out, dropped)
}

/// Parse a link's `<visual>` list into `(link-local origin, shape, rgba)` —
/// RENDER-ONLY, infallible (an unresolvable mesh is KEPT with `path: None`,
/// see [`VisualShape::Mesh`]). Color: the visual's inline material color wins;
/// else a named material is resolved against the robot's top-level `materials`;
/// else `None`.
/// A parsed `<visual>` before frame attachment: `(link-local origin, shape, rgba)`.
type ParsedVisual = (Se3, VisualShape, Option<[f32; 4]>);

fn parse_visuals(
    link: &urdf_rs::Link,
    materials: &[urdf_rs::Material],
    base_dir: Option<&Path>,
) -> Vec<ParsedVisual> {
    link.visual
        .iter()
        .map(|v| {
            let origin = pose_to_se3(&v.origin);
            let shape = match &v.geometry {
                urdf_rs::Geometry::Box { size } => {
                    let [x, y, z] = size.0;
                    VisualShape::Box {
                        half: Vector3::new(x / 2.0, y / 2.0, z / 2.0),
                    }
                }
                urdf_rs::Geometry::Sphere { radius } => VisualShape::Sphere { radius: *radius },
                urdf_rs::Geometry::Cylinder { radius, length } => VisualShape::Cylinder {
                    radius: *radius,
                    length: *length,
                },
                urdf_rs::Geometry::Capsule { radius, length } => VisualShape::Capsule {
                    radius: *radius,
                    length: *length,
                },
                urdf_rs::Geometry::Mesh { filename, scale } => VisualShape::Mesh {
                    path: resolve_mesh_path(filename, base_dir),
                    raw: filename.clone(),
                    scale: scale.as_ref().map(|s| s.0).unwrap_or([1.0; 3]),
                },
            };
            (
                origin,
                shape,
                resolve_visual_color(v.material.as_ref(), materials),
            )
        })
        .collect()
}

/// The rgba for a visual's material: inline `<color>` wins; else the referenced
/// top-level named `<material>`'s color; else `None`.
fn resolve_visual_color(
    mat: Option<&urdf_rs::Material>,
    named: &[urdf_rs::Material],
) -> Option<[f32; 4]> {
    let m = mat?;
    let color = m.color.as_ref().or_else(|| {
        named
            .iter()
            .find(|n| n.name == m.name)
            .and_then(|n| n.color.as_ref())
    })?;
    let [r, g, b, a] = color.rgba.0;
    Some([r as f32, g as f32, b as f32, a as f32])
}

/// Resolve a URDF `<mesh filename=...>` to an absolute on-disk path, or `None`.
/// The ONE resolver shared by visual meshes ([`parse_visuals`]) and collision
/// meshes ([`load_mesh_hull`]). Search order:
/// - `file://` prefix is stripped first;
/// - a plain relative path: `urdf_dir/<raw>` if it exists;
/// - an absolute path: itself, if it exists;
/// - `package://<pkg>/<rest>`: `urdf_dir/<rest>`; then for every search root
///   `A` from [`package_search_dirs`] (the urdf dir + up to 6 ancestor levels,
///   then each `CALIPER_PACKAGE_PATH` root): `A/<pkg>/<rest>` and `A/<rest>`.
///   First existing file wins.
pub(crate) fn resolve_mesh_path(raw: &str, urdf_dir: Option<&Path>) -> Option<PathBuf> {
    let name = raw.strip_prefix("file://").unwrap_or(raw);
    if let Some(pkg_rest) = name.strip_prefix("package://") {
        let (pkg, rest) = pkg_rest.split_once('/')?;
        if pkg.is_empty() || rest.is_empty() {
            return None;
        }
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(dir) = urdf_dir {
            candidates.push(dir.join(rest));
        }
        for a in package_search_dirs(urdf_dir) {
            candidates.push(a.join(pkg).join(rest));
            candidates.push(a.join(rest));
        }
        return candidates.into_iter().find(|c| c.is_file()).map(absolutize);
    }
    let p = Path::new(name);
    let cand = if p.is_absolute() {
        p.to_path_buf()
    } else {
        urdf_dir?.join(p)
    };
    cand.is_file().then(|| absolutize(cand))
}

/// The `package://` / `$(find ..)` search roots, in resolution order: the URDF
/// dir's ancestors (itself first, then up to 6 parent levels), then every root
/// in `CALIPER_PACKAGE_PATH` (colon-separated). The ONE list shared by
/// [`resolve_mesh_path`] and the xacro expander's `$(find <pkg>)`, so both
/// resolve packages identically.
pub(crate) fn package_search_dirs(urdf_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(dir) = urdf_dir {
        // ancestors() yields `dir` itself first, then up to 6 parent levels.
        dirs.extend(dir.ancestors().take(7).map(Path::to_path_buf));
    }
    if let Ok(roots) = std::env::var("CALIPER_PACKAGE_PATH") {
        dirs.extend(
            roots
                .split(':')
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
        );
    }
    dirs
}

/// Best-effort absolute form of an existing path (canonicalize, falling back to
/// the path itself — it was just checked to exist, so this normally succeeds).
pub(crate) fn absolutize(p: PathBuf) -> PathBuf {
    std::fs::canonicalize(&p).unwrap_or(p)
}

/// Per-load cache of collision-mesh hull results, keyed by the RAW `<mesh
/// filename>` attribute + scale bits (one load has ONE base dir, so an equal
/// raw string resolves identically every time). Real descriptions reuse a
/// single mesh across many links — so101 carries the sts3215 servo STL on 5
/// links — and each unique `(filename, scale)` now pays the resolve + read +
/// STL parse + convex hull exactly once per `Model::from_urdf`. `None`
/// (unloadable) results are cached too, so a repeated bad mesh is not
/// re-searched. Purely an intra-load memoization: outputs are bit-identical
/// to the uncached path.
/// Cache key: raw mesh filename + per-axis scale bits (scale participates so
/// a rescaled reuse of the same file is a distinct entry).
type HullKey = (String, [u64; 3]);
/// Cached outcome: the hull point set, or `None` for an unloadable mesh.
type HullEntry = Option<Vec<Point3<f64>>>;

#[derive(Default)]
struct HullCache {
    map: HashMap<HullKey, HullEntry>,
    /// Uncached (expensive) runs — read in tests to prove hits happen.
    #[cfg_attr(not(test), allow(dead_code))]
    misses: usize,
}

/// Resolve a `<mesh>` filename, load its STL, apply the URDF per-axis `scale`,
/// and reduce to a convex hull of vertices — memoized through `cache` (see
/// [`HullCache`]). `None` on any failure (the caller then keeps the mesh
/// dropped).
fn load_mesh_hull(
    filename: &str,
    scale: Option<&urdf_rs::Vec3>,
    base_dir: Option<&Path>,
    cache: &mut HullCache,
) -> Option<Vec<Point3<f64>>> {
    let scale_xyz = scale.map(|s| s.0).unwrap_or([1.0; 3]);
    let key = (filename.to_string(), scale_xyz.map(f64::to_bits));
    if let Some(hit) = cache.map.get(&key) {
        return hit.clone();
    }
    cache.misses += 1;
    let hull = load_mesh_hull_uncached(filename, scale_xyz, base_dir);
    cache.map.insert(key, hull.clone());
    hull
}

/// Compute every DISTINCT collision-mesh hull of `links` up front, on several
/// threads, and seed `cache` with the results so the serial link walk in
/// [`RobotTree::from_urdf`] only takes cache hits.
///
/// THREADING (the only threads this crate spawns): [`load_mesh_hull_uncached`] is
/// pure — resolve path, read the file, parse the STL, hull the cloud — with no
/// shared mutable state, so the per-mesh work is embarrassingly parallel. Output
/// is bit-identical to the serial path and INDEPENDENT of thread count or
/// completion order: each mesh is hulled by the same function on its own inputs,
/// jobs are keyed and re-assembled in first-encounter order, and the model itself
/// is still assembled serially by link index afterwards. Scoped threads borrow
/// `links`/`base_dir` directly, so nothing is cloned and no thread outlives this
/// call. Fewer than two distinct meshes → no threads at all (the serial path is
/// already optimal); a worker panic leaves the cache untouched so the serial walk
/// simply recomputes.
fn prime_hull_cache(links: &[urdf_rs::Link], base_dir: Option<&Path>, cache: &mut HullCache) {
    // One job per distinct (raw filename, scale) — the SAME key `load_mesh_hull`
    // uses — in first-encounter order.
    let mut jobs: Vec<(HullKey, &str, [f64; 3])> = Vec::new();
    for l in links {
        for c in &l.collision {
            if let urdf_rs::Geometry::Mesh { filename, scale } = &c.geometry {
                let scale_xyz = scale.as_ref().map(|s| s.0).unwrap_or([1.0; 3]);
                let key = (filename.clone(), scale_xyz.map(f64::to_bits));
                if !jobs.iter().any(|(k, _, _)| *k == key) {
                    jobs.push((key, filename.as_str(), scale_xyz));
                }
            }
        }
    }
    if jobs.len() < 2 {
        return;
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(jobs.len());
    if threads < 2 {
        return;
    }
    // Each worker pulls the next job index off a shared cursor rather than taking a
    // fixed slice: per-mesh hull cost spans an order of magnitude (a 4k-vertex
    // bracket vs a 160k-vertex wrist), so static chunks would leave threads idle
    // behind one heavy mesh. Results carry their job index and are sorted back into
    // job order, so the outcome does NOT depend on who finished first.
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut done: Vec<(usize, HullEntry)> = Vec::with_capacity(jobs.len());
    let complete = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut mine: Vec<(usize, HullEntry)> = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some((_, filename, scale_xyz)) = jobs.get(i) else {
                            return mine;
                        };
                        mine.push((i, load_mesh_hull_uncached(filename, *scale_xyz, base_dir)));
                    }
                })
            })
            .collect();
        for w in workers {
            match w.join() {
                Ok(mine) => done.extend(mine),
                // A worker panicked (a bug, not an input error): the partial set can
                // no longer be trusted to cover every job, so seed nothing.
                Err(_) => return false,
            }
        }
        true
    });
    if !complete {
        return; // the serial walk below recomputes everything, correctly
    }
    debug_assert_eq!(done.len(), jobs.len(), "every job hulled exactly once");
    done.sort_unstable_by_key(|(i, _)| *i);
    for ((key, _, _), (_, hull)) in jobs.into_iter().zip(done) {
        cache.misses += 1;
        cache.map.insert(key, hull);
    }
}

/// The uncached body of [`load_mesh_hull`]. Resolution goes through
/// [`resolve_mesh_path`] — the SAME resolver visuals use — so
/// relative/absolute/`file://` AND `package://` (urdf-dir ancestor search +
/// `CALIPER_PACKAGE_PATH`) all work.
fn load_mesh_hull_uncached(
    filename: &str,
    scale: [f64; 3],
    base_dir: Option<&Path>,
) -> Option<Vec<Point3<f64>>> {
    let path = resolve_mesh_path(filename, base_dir)?;
    // Only STL is supported by the pure-Rust loader.
    let is_stl = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("stl"))
        .unwrap_or(false);
    if !is_stl {
        return None;
    }
    let bytes = std::fs::read(&path).ok()?;
    let mut verts = stl::parse_stl(&bytes)?;
    if scale != [1.0; 3] {
        let [sx, sy, sz] = scale;
        for v in &mut verts {
            v.coords.component_mul_assign(&Vector3::new(sx, sy, sz));
        }
    }
    let hull = hull::convex_hull(&verts);
    // need at least a triangle to be a meaningful collider
    (hull.len() >= 3).then_some(hull)
}

/// A URDF limit is meaningful only when `lower < upper`; otherwise treat the
/// joint as unbounded (a missing limit serializes as `0,0`).
fn valid_limit(lo: f64, hi: f64) -> Option<(f64, f64)> {
    (lo < hi).then_some((lo, hi))
}

fn normalize_axis(a: &Vector3<f64>) -> Option<Vector3<f64>> {
    let n = a.norm();
    (n > 1e-12).then(|| a / n)
}

fn register_frame(m: &mut Model, name: &str, anchor: Option<usize>, offset: Se3) {
    m.frame_index.insert(name.to_string(), m.frames.len());
    m.frames.push(LinkFrame {
        name: name.to_string(),
        anchor,
        offset,
    });
}

/// Compile the editable tree into the frozen [`Model`]: single-root check,
/// topological DFS (parent before child), fold fixed joints, assign dof indices.
fn compile(t: &RobotTree) -> Result<Model, CompileError> {
    let nlinks = t.links.len();
    let mut incoming: Vec<Option<usize>> = vec![None; nlinks];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); nlinks];
    for (ji, j) in t.joints.iter().enumerate() {
        if incoming[j.child].is_some() {
            return Err(CompileError::MultiParent(t.links[j.child].clone()));
        }
        incoming[j.child] = Some(ji);
        children[j.parent].push(ji);
    }
    let roots: Vec<usize> = (0..nlinks).filter(|&l| incoming[l].is_none()).collect();
    let root = match roots.as_slice() {
        [r] => *r,
        [] => return Err(CompileError::NoRoot),
        _ => return Err(CompileError::MultiRoot),
    };

    let mut m = Model {
        name: t.name.clone(),
        ndof: 0,
        joint_names: vec![],
        kind: vec![],
        parent: vec![],
        parent_to_joint: vec![],
        axis: vec![],
        limits: vec![],
        vel_limit: vec![],
        effort_limit: vec![],
        frames: vec![],
        frame_index: HashMap::new(),
        inertia: vec![],
        has_inertia: false,
        collision: vec![],
        dropped_collider_frames: vec![],
        visuals: vec![],
        mimic: vec![],
    };
    // per-MOVABLE-joint raw mimic spec (source NAME, m, b) gathered during the DFS;
    // resolved to full-space indices once all movable joints are numbered.
    let mut mimic_raw: Vec<Option<(String, f64, f64)>> = Vec::new();
    // per link: (nearest movable-joint ancestor, accumulated fixed offset from it)
    let mut anchor: Vec<(Option<usize>, Se3)> = vec![(None, Se3::identity()); nlinks];
    // per-MOVABLE-joint composite spatial inertia in that joint's frame, summed over
    // the movable link itself + every fixed-welded descendant (folded). Grows with ndof.
    let mut inertia_accum: Vec<SpatialInertia> = Vec::new();
    register_frame(&mut m, &t.links[root], None, Se3::identity());

    let mut stack = vec![root];
    while let Some(link) = stack.pop() {
        let (anc, fold) = anchor[link];
        for &ji in &children[link] {
            let j = &t.joints[ji];
            let placement = fold.compose(&j.origin); // anchor frame → joint frame
            match j.kind {
                RawKind::Fixed => {
                    anchor[j.child] = (anc, placement);
                    register_frame(&mut m, &t.links[j.child], anc, placement);
                    // fold this fixed link's inertia onto its movable anchor (if any);
                    // anc == None means a fixed chain off the world → dropped (fixed-base).
                    // A fixed link without <inertial> is massless (URDF semantics: a
                    // tool0 / sensor frame) and folds in as zero — it does NOT gate
                    // dynamics; only a massless MOVING link does (singular M, and
                    // MuJoCo rejects massless moving bodies).
                    if let (Some(ai), Some(g)) = (anc, t.link_inertia[j.child]) {
                        inertia_accum[ai] = inertia_accum[ai].add(&g.transform(&placement))
                    }
                }
                RawKind::Revolute | RawKind::Prismatic => {
                    let mi = m.ndof;
                    let axis = normalize_axis(&j.axis)
                        .ok_or_else(|| CompileError::ZeroAxis(j.name.clone()))?;
                    let kind = match j.kind {
                        RawKind::Prismatic => JointKind::Prismatic,
                        _ => JointKind::Revolute,
                    };
                    m.joint_names.push(j.name.clone());
                    m.kind.push(kind);
                    m.parent.push(anc);
                    m.parent_to_joint.push(placement);
                    m.axis.push(axis);
                    m.limits.push(j.limits);
                    m.vel_limit.push(j.vel);
                    m.effort_limit.push(j.effort);
                    mimic_raw.push(j.mimic.clone());
                    anchor[j.child] = (Some(mi), Se3::identity());
                    register_frame(&mut m, &t.links[j.child], Some(mi), Se3::identity());
                    // seed this movable joint's composite with its own child link
                    // (placement is identity in the joint's own frame).
                    inertia_accum
                        .push(t.link_inertia[j.child].unwrap_or_else(SpatialInertia::zero));
                    m.ndof += 1;
                }
            }
            stack.push(j.child);
        }
    }
    // Every link must have been reached: otherwise a cycle or a disconnected
    // subtree silently truncated the model.
    if m.frames.len() != nlinks {
        let orphan = (0..nlinks)
            .find(|&l| !m.frame_index.contains_key(&t.links[l]))
            .map(|l| t.links[l].clone())
            .unwrap_or_default();
        return Err(CompileError::Disconnected(orphan));
    }
    // Dynamics need every moving body to have mass. A body is the moving link
    // PLUS everything welded to it, so a moving link without its own
    // <inertial> is fine when a welded descendant carries mass (gen3_lite's
    // end_effector_link + gripper); only a composite with no mass is singular
    // (and MuJoCo rejects massless moving bodies; MJCF exports the composite).
    let full_inertia = inertia_accum
        .iter()
        .all(|g| g.mass().is_finite() && g.mass() > 0.0);
    m.inertia = inertia_accum;
    m.has_inertia = full_inertia && m.ndof > 0;
    // Resolve mimic sources to full-space movable-joint indices. Chains (a mimic
    // whose source is itself a mimic, including self-mimic) are rejected so that a
    // single expand_mimic pass is always correct.
    let jname_index: HashMap<&str, usize> = m
        .joint_names
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    m.mimic = mimic_raw
        .iter()
        .enumerate()
        .map(|(i, raw)| match raw {
            None => Ok(None),
            Some((src, mult, off)) => {
                let source = *jname_index.get(src.as_str()).ok_or_else(|| {
                    CompileError::MimicUnknownSource {
                        joint: m.joint_names[i].clone(),
                        src_joint: src.clone(),
                    }
                })?;
                if mimic_raw[source].is_some() {
                    return Err(CompileError::MimicOfMimic {
                        joint: m.joint_names[i].clone(),
                        src_joint: src.clone(),
                    });
                }
                Ok(Some(MimicInfo {
                    source,
                    multiplier: *mult,
                    offset: *off,
                }))
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Attach parsed collisions to their link frames (every link is a frame, so the
    // frame's offset already encodes any folded fixed chain — no separate fold).
    for (li, geoms) in t.link_collision.iter().enumerate() {
        if let Some(&frame) = m.frame_index.get(&t.links[li]) {
            for (origin, shape) in geoms {
                m.collision.push(CollisionGeom {
                    frame,
                    origin: *origin,
                    shape: shape.clone(),
                });
            }
            if t.link_dropped.get(li).copied().unwrap_or(false) {
                m.dropped_collider_frames.push(frame);
            }
        }
    }
    // Attach render-only visuals to their link frames, exactly like collision.
    for (li, vis) in t.link_visual.iter().enumerate() {
        if let Some(&frame) = m.frame_index.get(&t.links[li]) {
            for (origin, shape, color) in vis {
                m.visuals.push(VisualGeom {
                    frame,
                    origin: *origin,
                    shape: shape.clone(),
                    color: *color,
                });
            }
        }
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> String {
        format!(
            "{}/../../oracle/fixtures/robots/{}",
            env!("CARGO_MANIFEST_DIR"),
            name
        )
    }
    fn load(name: &str) -> Model {
        Model::from_urdf(Path::new(&fixture(name))).unwrap()
    }
    fn toy() -> Model {
        load("toy.urdf")
    }

    #[test]
    fn compiles_toy() {
        let m = toy();
        assert_eq!(m.ndof, 2);
        assert_eq!(m.joint_names, vec!["j1", "j2"]);
        assert_eq!(m.parent, vec![None, Some(0)]);
        assert_eq!(m.kind, vec![JointKind::Revolute, JointKind::Revolute]);
        assert!((m.axis[0] - Vector3::new(0.0, 0.0, 1.0)).norm() < 1e-12);
        assert!((m.axis[1] - Vector3::new(0.0, 1.0, 0.0)).norm() < 1e-12);
        assert_eq!(m.parent_to_joint[0].translation(), [0.0, 0.0, 0.1]);
        // every link is a frame; the tip is l2
        assert_eq!(m.frame_name(m.tip_frame()), "l2");
        assert!(m.frame_id("base").is_some());
    }

    #[test]
    fn parses_velocity_limits() {
        assert_eq!(toy().vel_limit, vec![Some(3.0), Some(3.0)]);
        assert_eq!(load("redundant7.urdf").vel_limit, vec![Some(1.0); 7]);
        let p = load("prismatic.urdf");
        assert_eq!(p.vel_limit, vec![Some(3.0), Some(1.0)]);
        assert_eq!(p.effort_limit, vec![Some(10.0), Some(10.0)]);
    }

    #[test]
    fn inertia_does_not_change_kinematics() {
        // adding <inertial> to showcase6 leaves every kinematic array intact.
        let m = load("showcase6.urdf");
        assert_eq!(m.ndof, 6);
        assert_eq!(m.joint_names, vec!["j1", "j2", "j3", "j4", "j5", "j6"]);
        assert_eq!(
            m.parent,
            vec![None, Some(0), Some(1), Some(2), Some(3), Some(4)]
        );
        assert!(
            m.has_inertia,
            "showcase6 must carry inertial data after Phase 4"
        );
        assert_eq!(m.inertia.len(), 6);
        for g in &m.inertia {
            assert!(g.mass() > 0.0);
        }
    }

    #[test]
    fn bare_fixture_reports_no_inertia() {
        let m = load("toy.urdf");
        assert!(!m.has_inertia);
        assert_eq!(m.inertia.len(), m.ndof);
        for g in &m.inertia {
            assert_eq!(g.mass(), 0.0);
        }
    }

    #[test]
    fn a_massless_moving_link_with_a_welded_massive_body_has_dynamics() {
        // gen3_lite's shape: joint_6 moves end_effector_link (no <inertial>),
        // and the gripper base is welded to it with mass
        let urdf = r#"<robot name="w">
  <link name="base"><inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="ee"/>
  <link name="grip"><inertial><origin xyz="0 0 0.05"/><mass value="0.4"/><inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="j" type="revolute"><parent link="base"/><child link="ee"/><axis xyz="1 0 0"/><limit lower="-1" upper="1" effort="10" velocity="1"/></joint>
  <joint name="w" type="fixed"><parent link="ee"/><child link="grip"/><origin xyz="0 0 0.1"/></joint>
</robot>"#;
        let dir = std::env::temp_dir().join(format!("caliper_model_weld_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("w.urdf");
        std::fs::write(&path, urdf).unwrap();
        let m = Model::from_urdf(&path).unwrap();
        assert!(
            m.has_inertia,
            "the welded gripper gives joint j's body mass"
        );
        assert!((m.inertia[0].mass() - 0.4).abs() < 1e-12);
        // with nothing welded on, the moving link is still massless
        std::fs::write(
            &path,
            urdf.replace("<mass value=\"0.4\"/>", "<mass value=\"0\"/>"),
        )
        .unwrap();
        assert!(!Model::from_urdf(&path).unwrap().has_inertia);
    }

    #[test]
    fn fold_conserves_mass() {
        // dyn_welded folds l2 (m=0.5) onto j1's composite with l1 (m=1.0) → 1.5.
        let m = load("dyn_welded.urdf");
        assert_eq!(m.ndof, 1);
        assert!(m.has_inertia);
        assert!((m.inertia[0].mass() - 1.5).abs() < 1e-12, "folded mass");
    }

    #[test]
    fn clamp_respects_limits() {
        let m = toy();
        let mut q = vec![10.0, -10.0];
        m.clamp(&mut q);
        assert!(q[0] <= 3.1401 && q[1] >= -3.1401);
    }

    #[test]
    fn prismatic_compiles() {
        let m = load("prismatic.urdf");
        assert_eq!(m.ndof, 2);
        assert_eq!(m.kind, vec![JointKind::Revolute, JointKind::Prismatic]);
        assert_eq!(m.limits[1], Some((0.0, 0.5)));
    }

    #[test]
    fn branched_compiles_with_folded_fixed() {
        let m = load("branched.urdf");
        assert_eq!(m.ndof, 3);
        for n in ["j1", "j2", "j3"] {
            assert!(m.joint_names.iter().any(|x| x == n), "missing {n}");
        }
        // the fixed joint f1 becomes a queryable frame, not a dof
        assert!(m.frame_id("fixmid").is_some());
        assert!(m.frame_id("tipA").is_some() && m.frame_id("tipB").is_some());
    }

    #[test]
    fn fixed_only_is_zero_dof() {
        let m = load("fixed_only.urdf");
        assert_eq!(m.ndof, 0);
        assert_eq!(m.frame_name(m.tip_frame()), "tip");
    }

    #[test]
    fn redundant7_compiles() {
        let m = load("redundant7.urdf");
        assert_eq!(m.ndof, 7);
        // topological invariant: parent index strictly less than own index
        for (i, p) in m.parent.iter().enumerate() {
            if let Some(p) = p {
                assert!(*p < i);
            }
        }
    }

    #[test]
    fn parses_box_collisions() {
        let m = load("collide_arm.urdf");
        assert_eq!(m.collision.len(), 3, "three box colliders");
        for g in &m.collision {
            match &g.shape {
                CollisionShape::Box { half } => {
                    assert!((half.x - 0.06).abs() < 1e-12); // size 0.12 → half 0.06
                    assert!((half.z - 0.15).abs() < 1e-12); // size 0.3  → half 0.15
                }
                other => panic!("expected box, got {other:?}"),
            }
            // origin is the collision <origin> (z=0.15), in the link frame
            assert!((g.origin.translation()[2] - 0.15).abs() < 1e-12);
        }
    }

    #[test]
    fn parses_shapes_and_skips_mesh() {
        let m = load("collide_shapes.urdf");
        // sphere + cylinder parsed; mesh skipped → 2 colliders
        assert_eq!(m.collision.len(), 2);
        let mut saw_sphere = false;
        let mut saw_cyl = false;
        for g in &m.collision {
            match &g.shape {
                CollisionShape::Sphere { radius } => {
                    saw_sphere = true;
                    assert!((radius - 0.1).abs() < 1e-12);
                }
                CollisionShape::Cylinder { radius, length } => {
                    saw_cyl = true;
                    assert!((radius - 0.05).abs() < 1e-12 && (length - 0.2).abs() < 1e-12);
                    // cylinder rides the fixed-welded l2 frame (folded z=0.5 offset)
                    let f = &m.frames[g.frame];
                    assert!(
                        (f.offset.translation()[2] - 0.5).abs() < 1e-12,
                        "folded offset"
                    );
                }
                other => panic!("only sphere + cylinder here, got {other:?}"),
            }
        }
        assert!(saw_sphere && saw_cyl);
    }

    #[test]
    fn no_collision_geometry_is_empty() {
        assert!(load("toy.urdf").collision.is_empty());
    }

    #[test]
    fn parses_capsule_collision_not_dropped() {
        // <capsule radius=0.1 length=0.4> on l1 must now parse into a
        // CollisionShape::Capsule (NOT be dropped), closing the silent-drop gap.
        let m = load("collide_capsule.urdf");
        assert_eq!(m.collision.len(), 1, "the capsule became one collider");
        assert!(
            m.dropped_collider_frames.is_empty(),
            "a parsed capsule must NOT be reported as dropped"
        );
        match &m.collision[0].shape {
            CollisionShape::Capsule { radius, length } => {
                assert!((radius - 0.1).abs() < 1e-12);
                assert!((length - 0.4).abs() < 1e-12);
            }
            other => panic!("expected Capsule, got {other:?}"),
        }
        assert_eq!(m.collision[0].frame, m.frame_id("l1").unwrap());
    }

    #[test]
    fn loads_mesh_as_convex_hull() {
        // unit_cube.stl → ConvexHull of its 8 corners; the link is now COVERED
        // (NOT dropped), closing the silent-drop gap for mesh colliders.
        let m = load("collide_mesh.urdf");
        assert_eq!(m.collision.len(), 1, "the mesh became one collider");
        assert!(
            m.dropped_collider_frames.is_empty(),
            "a loaded mesh must NOT be reported as dropped"
        );
        match &m.collision[0].shape {
            CollisionShape::ConvexHull { points } => {
                assert_eq!(points.len(), 8, "unit cube hull = 8 corners");
                for p in points {
                    // every corner sits at +/-0.5 on all three axes
                    assert!(p.coords.iter().all(|c| (c.abs() - 0.5).abs() < 1e-9));
                }
            }
            other => panic!("expected ConvexHull, got {other:?}"),
        }
        // the mesh collider rides the l1 frame
        assert_eq!(m.collision[0].frame, m.frame_id("l1").unwrap());
    }

    #[test]
    fn mesh_scale_is_applied_before_hull() {
        let m = load("collide_mesh_scaled.urdf");
        match &m.collision[0].shape {
            CollisionShape::ConvexHull { points } => {
                assert_eq!(points.len(), 8);
                // scale 2 → corners at +/-1.0 on all three axes
                for p in points {
                    assert!(p.coords.iter().all(|c| (c.abs() - 1.0).abs() < 1e-9));
                }
            }
            other => panic!("expected ConvexHull, got {other:?}"),
        }
    }

    #[test]
    fn missing_mesh_file_stays_dropped() {
        // collide_shapes.urdf references a NON-existent hand.stl → must remain
        // DROPPED (safe-by-omission), preserving the pre-mesh-loader behavior.
        let m = load("collide_shapes.urdf");
        assert_eq!(
            m.collision.len(),
            2,
            "sphere + cylinder only; mesh unloadable"
        );
        assert!(
            m.collision
                .iter()
                .all(|g| !matches!(g.shape, CollisionShape::ConvexHull { .. })),
            "no convex hull from a missing file"
        );
        assert_eq!(
            m.dropped_collider_frames.len(),
            1,
            "the unloadable mesh frame is still tracked as dropped"
        );
    }

    #[test]
    fn package_collision_mesh_resolves_via_ancestor_search() {
        // l1's collider is package://demo_pkg/meshes/part.stl — resolvable via
        // the urdf-dir ancestor search (fixtures/demo_pkg/... sits one level
        // above robots/). Before collision resolution was unified with
        // `resolve_mesh_path`, package:// colliders were REJECTED outright and
        // silently dropped; now the mesh must LOAD as a ConvexHull.
        let m = load("collide_pkg_mesh.urdf");
        assert_eq!(m.collision.len(), 1, "the package mesh became one collider");
        match &m.collision[0].shape {
            CollisionShape::ConvexHull { points } => {
                // part.stl is a single triangle (coplanar → full cloud kept)
                assert_eq!(points.len(), 3, "triangle hull = 3 vertices");
                for p in points {
                    assert!(p.z.abs() < 1e-12, "part.stl lies in the z=0 plane");
                }
            }
            other => panic!("expected ConvexHull, got {other:?}"),
        }
        let l1 = m.frame_id("l1").unwrap();
        assert_eq!(m.collision[0].frame, l1);
        assert!(
            !m.dropped_collider_frames.contains(&l1),
            "a RESOLVED package:// collider must no longer be dropped"
        );
    }

    #[test]
    fn unresolvable_package_collision_mesh_stays_dropped() {
        // l2's collider is package://ghost_pkg/... — no such package anywhere
        // (ancestors or CALIPER_PACKAGE_PATH) → still DROPPED loudly.
        let m = load("collide_pkg_mesh.urdf");
        let l2 = m.frame_id("l2").unwrap();
        assert_eq!(
            m.dropped_collider_frames,
            vec![l2],
            "exactly the ghost-package frame is dropped"
        );
        assert!(
            m.collision.iter().all(|g| g.frame != l2),
            "no collider was invented for the unresolvable mesh"
        );
    }

    #[test]
    fn rejects_disconnected() {
        let err = Model::from_urdf(Path::new(&fixture("disconnected.urdf"))).unwrap_err();
        assert!(matches!(err, CompileError::Disconnected(_)), "got {err:?}");
    }

    // ===== render-only <visual> parsing =====

    fn visuals_on<'a>(m: &'a Model, link: &str) -> Vec<&'a VisualGeom> {
        let f = m.frame_id(link).unwrap();
        m.visuals.iter().filter(|v| v.frame == f).collect()
    }

    #[test]
    fn parses_visual_primitives_with_colors() {
        let m = load("visual_arm.urdf");
        assert_eq!(m.ndof, 2, "visuals must not change kinematics");
        assert_eq!(m.visuals.len(), 6, "box + cylinder + sphere + 3 meshes");

        // base: box, inline material rgba, origin z=0.05
        let base = visuals_on(&m, "base");
        assert_eq!(base.len(), 1);
        match &base[0].shape {
            VisualShape::Box { half } => {
                assert!((half.x - 0.1).abs() < 1e-12); // size 0.2 → half 0.1
                assert!((half.z - 0.05).abs() < 1e-12); // size 0.1 → half 0.05
            }
            other => panic!("expected box, got {other:?}"),
        }
        assert!((base[0].origin.translation()[2] - 0.05).abs() < 1e-12);
        assert_eq!(base[0].color, Some([0.9, 0.1, 0.1, 1.0]), "inline rgba");

        // l1: cylinder with NAMED top-level material, plus a bare sphere
        let l1 = visuals_on(&m, "l1");
        assert_eq!(l1.len(), 2);
        match &l1[0].shape {
            VisualShape::Cylinder { radius, length } => {
                assert!((radius - 0.04).abs() < 1e-12 && (length - 0.3).abs() < 1e-12);
            }
            other => panic!("expected cylinder, got {other:?}"),
        }
        assert_eq!(
            l1[0].color,
            Some([0.2, 0.4, 0.8, 1.0]),
            "named material `steel` resolved against Robot.materials"
        );
        match &l1[1].shape {
            VisualShape::Sphere { radius } => assert!((radius - 0.05).abs() < 1e-12),
            other => panic!("expected sphere, got {other:?}"),
        }
        assert!((l1[1].origin.translation()[2] - 0.3).abs() < 1e-12);
        assert_eq!(l1[1].color, None, "no material → no color");
    }

    #[test]
    fn visual_mesh_paths_resolve() {
        let m = load("visual_arm.urdf");
        let l2 = visuals_on(&m, "l2");
        assert_eq!(l2.len(), 3, "all three meshes KEPT, resolvable or not");

        // relative path → absolute existing file, with scale
        match &l2[0].shape {
            VisualShape::Mesh { path, raw, scale } => {
                let p = path.as_ref().expect("relative mesh must resolve");
                assert!(p.is_absolute() && p.is_file(), "resolved: {p:?}");
                assert!(p.ends_with("visual_hand.stl"));
                assert_eq!(raw, "visual_hand.stl");
                assert_eq!(*scale, [2.0, 2.0, 2.0]);
            }
            other => panic!("expected mesh, got {other:?}"),
        }
        // package://demo_pkg/... → resolved via the urdf-dir ancestor search
        match &l2[1].shape {
            VisualShape::Mesh { path, raw, scale } => {
                let p = path.as_ref().expect("package mesh must resolve");
                assert!(p.is_absolute() && p.is_file(), "resolved: {p:?}");
                assert!(p.ends_with("demo_pkg/meshes/part.stl"), "got {p:?}");
                assert_eq!(raw, "package://demo_pkg/meshes/part.stl");
                assert_eq!(*scale, [1.0; 3], "default scale");
            }
            other => panic!("expected mesh, got {other:?}"),
        }
        // unresolvable → KEPT with path None; compile already succeeded above
        match &l2[2].shape {
            VisualShape::Mesh { path, raw, .. } => {
                assert!(path.is_none(), "ghost mesh must not resolve");
                assert_eq!(raw, "ghost_missing.stl");
            }
            other => panic!("expected mesh, got {other:?}"),
        }
    }

    #[test]
    fn package_path_env_resolution() {
        // With NO urdf dir, package:// can only resolve through CALIPER_PACKAGE_PATH.
        let raw = "package://demo_pkg/meshes/part.stl";
        // SAFETY: see below — this test is the only writer of this variable.
        unsafe { std::env::remove_var("CALIPER_PACKAGE_PATH") }; // hermetic start
        assert_eq!(resolve_mesh_path(raw, None), None, "no dir, no env → None");
        let fixtures = format!("{}/../../oracle/fixtures", env!("CARGO_MANIFEST_DIR"));
        // SAFETY: single-threaded mutation scoped to this test; the var is only
        // a FALLBACK for other tests (their meshes resolve earlier or are
        // non-package paths), so a concurrent read cannot change their result.
        unsafe { std::env::set_var("CALIPER_PACKAGE_PATH", &fixtures) };
        let p = resolve_mesh_path(raw, None);
        unsafe { std::env::remove_var("CALIPER_PACKAGE_PATH") };
        let p = p.expect("env root must resolve R/<pkg>/<rest>");
        assert!(p.is_absolute() && p.is_file(), "resolved: {p:?}");
        assert!(p.ends_with("demo_pkg/meshes/part.stl"));
    }

    // ===== mimic joints =====

    /// Compile a URDF from a literal string via a scratch temp file (bad-input
    /// cases don't warrant committed fixtures).
    fn compile_str(tag: &str, urdf: &str) -> Result<Model, CompileError> {
        let dir = std::env::temp_dir().join("caliper_mimic_tests");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(format!("{tag}_{}.urdf", std::process::id()));
        std::fs::write(&p, urdf).unwrap();
        let r = Model::from_urdf(&p);
        let _ = std::fs::remove_file(&p);
        r
    }

    #[test]
    fn parses_mimic_constraints() {
        let m = load("gripper_mimic.urdf");
        // full space is untouched: 4 movable joints, all arrays len 4
        assert_eq!(m.ndof, 4);
        assert_eq!(m.joint_names, vec!["arm", "wrist", "finger1", "finger2"]);
        assert_eq!(m.mimic.len(), 4);
        assert!(m.has_mimic());
        assert_eq!(m.mimic[0], None);
        assert_eq!(
            m.mimic[1],
            Some(MimicInfo {
                source: 0,
                multiplier: 0.5,
                offset: 0.1
            }),
            "wrist mimics arm"
        );
        assert_eq!(m.mimic[2], None);
        assert_eq!(
            m.mimic[3],
            Some(MimicInfo {
                source: 2,
                multiplier: -1.0,
                offset: 0.0
            }),
            "finger2 mimics finger1; omitted offset defaults to 0"
        );
        assert_eq!(m.ndof_independent(), 2);
        assert_eq!(m.independent_dofs(), vec![0, 2]);
    }

    #[test]
    fn mimic_defaults_multiplier_one_offset_zero() {
        let m = compile_str(
            "defaults",
            r#"<robot name="d">
                 <link name="a"/><link name="b"/><link name="c"/>
                 <joint name="j1" type="revolute">
                   <parent link="a"/><child link="b"/><axis xyz="0 0 1"/>
                   <limit lower="-1" upper="1" effort="1" velocity="1"/>
                 </joint>
                 <joint name="j2" type="revolute">
                   <parent link="b"/><child link="c"/><axis xyz="0 0 1"/>
                   <limit lower="-1" upper="1" effort="1" velocity="1"/>
                   <mimic joint="j1"/>
                 </joint>
               </robot>"#,
        )
        .unwrap();
        assert_eq!(
            m.mimic[1],
            Some(MimicInfo {
                source: 0,
                multiplier: 1.0,
                offset: 0.0
            })
        );
    }

    #[test]
    fn expand_reduce_round_trip() {
        let m = load("gripper_mimic.urdf");
        let q_red = [0.7, 0.03];
        let q_full = m.expand_mimic(&q_red);
        assert_eq!(q_full.len(), 4);
        assert_eq!(q_full[0], 0.7);
        assert!(
            (q_full[1] - (0.5 * 0.7 + 0.1)).abs() < 1e-15,
            "wrist = 0.5*arm + 0.1"
        );
        assert_eq!(q_full[2], 0.03);
        assert!((q_full[3] - (-0.03)).abs() < 1e-15, "finger2 = -finger1");
        assert_eq!(m.reduce_config(&q_full), q_red.to_vec());
    }

    #[test]
    fn no_mimic_helpers_degrade_to_identity() {
        let m = load("showcase6.urdf");
        assert!(!m.has_mimic());
        assert!(m.mimic.iter().all(|x| x.is_none()));
        assert_eq!(m.mimic.len(), m.ndof);
        assert_eq!(m.ndof_independent(), m.ndof);
        assert_eq!(m.independent_dofs(), (0..m.ndof).collect::<Vec<_>>());
        let q = [0.3, -0.4, 0.6, 0.2, -0.5, 0.1];
        assert_eq!(m.expand_mimic(&q), q.to_vec());
        assert_eq!(m.reduce_config(&q), q.to_vec());
    }

    #[test]
    fn rejects_mimic_of_mimic_and_unknown_source() {
        let base = |mimic2: &str| {
            format!(
                r#"<robot name="bad">
                     <link name="a"/><link name="b"/><link name="c"/><link name="d"/>
                     <joint name="j1" type="revolute">
                       <parent link="a"/><child link="b"/><axis xyz="0 0 1"/>
                       <limit lower="-1" upper="1" effort="1" velocity="1"/>
                     </joint>
                     <joint name="j2" type="revolute">
                       <parent link="b"/><child link="c"/><axis xyz="0 0 1"/>
                       <limit lower="-1" upper="1" effort="1" velocity="1"/>
                       <mimic joint="j1"/>
                     </joint>
                     <joint name="j3" type="revolute">
                       <parent link="c"/><child link="d"/><axis xyz="0 0 1"/>
                       <limit lower="-1" upper="1" effort="1" velocity="1"/>
                       <mimic joint="{mimic2}"/>
                     </joint>
                   </robot>"#
            )
        };
        let err = compile_str("chain", &base("j2")).unwrap_err();
        assert!(
            matches!(&err, CompileError::MimicOfMimic { joint, src_joint }
                if joint == "j3" && src_joint == "j2"),
            "got {err:?}"
        );
        let err = compile_str("unknown", &base("ghost")).unwrap_err();
        assert!(
            matches!(&err, CompileError::MimicUnknownSource { joint, src_joint }
                if joint == "j3" && src_joint == "ghost"),
            "got {err:?}"
        );
    }

    #[test]
    fn rejects_mimic_on_fixed_joint() {
        let err = compile_str(
            "fixedmimic",
            r#"<robot name="bad">
                 <link name="a"/><link name="b"/><link name="c"/>
                 <joint name="j1" type="revolute">
                   <parent link="a"/><child link="b"/><axis xyz="0 0 1"/>
                   <limit lower="-1" upper="1" effort="1" velocity="1"/>
                 </joint>
                 <joint name="jf" type="fixed">
                   <parent link="b"/><child link="c"/>
                   <mimic joint="j1"/>
                 </joint>
               </robot>"#,
        )
        .unwrap_err();
        assert!(
            matches!(&err, CompileError::MimicUnsupportedJoint(j) if j == "jf"),
            "got {err:?}"
        );
    }

    #[test]
    fn existing_fixtures_visuals_and_kinematics_unchanged() {
        // fixtures without <visual> stay empty; kinematics untouched
        for name in ["toy.urdf", "collide_arm.urdf", "collide_shapes.urdf"] {
            assert!(load(name).visuals.is_empty(), "{name} has no <visual>");
        }
        let toy = load("toy.urdf");
        assert_eq!(toy.ndof, 2);
        assert_eq!(toy.joint_names, vec!["j1", "j2"]);
        // showcase6 carries 7 render-only visuals; ndof/joints unchanged
        let m = load("showcase6.urdf");
        assert_eq!(m.ndof, 6);
        assert_eq!(m.visuals.len(), 7);
        assert!(m.visuals.iter().all(|v| v.color.is_none()));
        assert!(m.visuals.iter().all(|v| v.frame < m.frames.len()));
    }

    // ===== xacro expansion =====

    fn assert_se3_close(a: &Se3, b: &Se3, what: &str) {
        let d = a.0.inverse() * b.0;
        assert!(
            d.translation.vector.norm() < 1e-9 && d.rotation.angle() < 1e-9,
            "{what}: {a:?} vs {b:?}"
        );
    }

    /// The xacro fixture (properties, include, macro/block param, if/unless,
    /// and `$(find ..)`) and its hand-expanded URDF twin must compile to the
    /// SAME model. Every array FK consumes (topology, joint placements, axes,
    /// frame offsets) is compared, so equality here ⇒ identical FK for every
    /// frame at every q.
    #[test]
    fn xacro_fixture_matches_plain_urdf_twin() {
        let x = load("xacro_arm.xacro");
        let u = load("xacro_arm_expected.urdf");
        assert_eq!(x.name, u.name);
        assert_eq!(x.ndof, u.ndof);
        assert_eq!(x.joint_names, u.joint_names);
        assert_eq!(x.kind, u.kind);
        assert_eq!(x.parent, u.parent);
        for i in 0..x.ndof {
            assert_se3_close(
                &x.parent_to_joint[i],
                &u.parent_to_joint[i],
                &x.joint_names[i],
            );
            assert!((x.axis[i] - u.axis[i]).norm() < 1e-12, "axis {i}");
            match (x.limits[i], u.limits[i]) {
                (Some((a, b)), Some((c, d))) => {
                    assert!((a - c).abs() < 1e-12 && (b - d).abs() < 1e-12, "limits {i}");
                }
                (a, b) => assert_eq!(a, b, "limits {i}"),
            }
            assert_eq!(x.vel_limit[i], u.vel_limit[i]);
            assert_eq!(x.effort_limit[i], u.effort_limit[i]);
        }
        // frames line up too (incl. the fixed-folded tool; the <xacro:unless>
        // arm must NOT have emitted its never_emitted link)
        assert_eq!(x.frames.len(), u.frames.len());
        assert!(x.frame_id("never_emitted").is_none());
        for (fx, fu) in x.frames.iter().zip(&u.frames) {
            assert_eq!(fx.name, fu.name);
            assert_eq!(fx.anchor, fu.anchor);
            assert_se3_close(&fx.offset, &fu.offset, &fx.name);
        }
        // visuals: same count; the $(find demo_pkg) mesh resolved to the SAME
        // absolute file as the twin's package:// form
        assert_eq!(x.visuals.len(), u.visuals.len());
        let (xt, ut) = (visuals_on(&x, "tool"), visuals_on(&u, "tool"));
        match (&xt[0].shape, &ut[0].shape) {
            (
                VisualShape::Mesh { path: Some(p1), .. },
                VisualShape::Mesh { path: Some(p2), .. },
            ) => assert_eq!(p1, p2, "$(find ..) and package:// must agree"),
            other => panic!("expected two resolved meshes, got {other:?}"),
        }
    }

    #[test]
    fn xacro_detected_by_root_xmlns_in_a_urdf_file() {
        // no .xacro extension — the root xmlns:xacro alone must trigger expansion
        let m = compile_str(
            "xacroroot",
            r#"<robot name="x" xmlns:xacro="http://www.ros.org/wiki/xacro">
                 <xacro:property name="l" value="0.2"/>
                 <link name="a"/><link name="b"/>
                 <joint name="j" type="revolute">
                   <origin xyz="0 0 ${l}"/><parent link="a"/><child link="b"/><axis xyz="0 0 1"/>
                   <limit lower="-1" upper="1" effort="1" velocity="1"/>
                 </joint>
               </robot>"#,
        )
        .unwrap();
        assert_eq!(m.ndof, 1);
        assert!((m.parent_to_joint[0].translation()[2] - 0.2).abs() < 1e-15);
    }

    #[test]
    fn unsupported_xacro_construct_is_a_clear_compile_error() {
        let err = compile_str(
            "xacroarg",
            r#"<robot name="x" xmlns:xacro="http://www.ros.org/wiki/xacro">
                 <link name="a"/>
                 <xacro:arg name="v" default="1"/>
               </robot>"#,
        )
        .unwrap_err();
        assert!(matches!(err, CompileError::Xacro(_)), "got {err:?}");
        assert!(
            err.to_string().contains("xacro:arg"),
            "the error must NAME the construct: {err}"
        );
    }

    // ===== per-load mesh-hull cache =====

    #[test]
    fn repeated_mesh_hulls_hit_the_cache() {
        let urdf = r#"<robot name="r">
            <link name="a">
              <collision><geometry><mesh filename="unit_cube.stl"/></geometry></collision>
              <collision><geometry><mesh filename="unit_cube.stl"/></geometry></collision>
            </link>
            <link name="b">
              <collision><geometry><mesh filename="unit_cube.stl" scale="2 2 2"/></geometry></collision>
            </link>
          </robot>"#;
        let u = urdf_rs::read_from_string(urdf).unwrap();
        let dir = fixture("");
        let dir = Path::new(&dir);
        let mut cache = HullCache::default();
        let (ga, _) = parse_collisions(&u.links[0], Some(dir), &mut cache);
        assert_eq!(ga.len(), 2, "both colliders parsed");
        assert_eq!(ga[0].1, ga[1].1, "cached hull identical to the fresh one");
        assert_eq!(
            cache.misses, 1,
            "the second identical mesh must be a cache HIT (no re-parse/re-hull)"
        );
        let (gb, _) = parse_collisions(&u.links[1], Some(dir), &mut cache);
        assert_eq!(cache.misses, 2, "a different scale is a different entry");
        match &gb[0].1 {
            CollisionShape::ConvexHull { points } => {
                // scale 2 applied on the cache MISS path: corners at ±1.0
                assert!(
                    points
                        .iter()
                        .all(|p| p.coords.iter().all(|c| (c.abs() - 1.0).abs() < 1e-9))
                );
            }
            other => panic!("expected ConvexHull, got {other:?}"),
        }
    }

    /// The parallel hull prepass ([`prime_hull_cache`]) must be invisible: two
    /// loads of the same URDF agree bit-for-bit, and both agree with hulls
    /// computed one mesh at a time on a single thread.
    #[test]
    fn primed_hulls_are_deterministic_and_match_the_serial_path() {
        // Two DISTINCT meshes (the prepass no-ops below two), plus a repeat and a
        // scaled reuse, so every cache-key case goes through the threaded path.
        let cube = fixture("unit_cube.stl");
        let hand = fixture("visual_hand.stl");
        let urdf = format!(
            r#"<robot name="r">
                 <link name="base">
                   <collision><geometry><mesh filename="{cube}"/></geometry></collision>
                   <collision><geometry><mesh filename="{hand}"/></geometry></collision>
                 </link>
                 <link name="l1">
                   <collision><geometry><mesh filename="{cube}"/></geometry></collision>
                   <collision><geometry><mesh filename="{cube}" scale="3 2 1"/></geometry></collision>
                 </link>
                 <joint name="f1" type="fixed"><parent link="base"/><child link="l1"/></joint>
               </robot>"#
        );
        let a = compile_str("hull_par_a", &urdf).unwrap();
        let b = compile_str("hull_par_b", &urdf).unwrap();
        assert_eq!(a.collision.len(), 4, "every collider survives");
        let shapes = |m: &Model| -> Vec<CollisionShape> {
            m.collision.iter().map(|g| g.shape.clone()).collect()
        };
        assert_eq!(shapes(&a), shapes(&b), "two loads must be bit-identical");

        // Same meshes, hulled serially through the uncached path.
        let u = urdf_rs::read_from_string(&urdf).unwrap();
        let mut serial = HullCache::default();
        let expect: Vec<CollisionShape> = u
            .links
            .iter()
            .flat_map(|l| parse_collisions(l, None, &mut serial).0)
            .map(|(_, s)| s)
            .collect();
        assert_eq!(serial.misses, 3, "3 distinct (filename, scale) keys");
        assert_eq!(
            shapes(&a),
            expect,
            "parallel-primed hulls must equal the serial ones exactly"
        );
    }

    #[test]
    fn repeated_mesh_urdf_loads_every_collider() {
        // The same mesh on three links → three identical hulls out of one load:
        // the cache is an invisible memoization, never a behavior change.
        let cube = fixture("unit_cube.stl");
        let body: String = (1..=3)
            .map(|i| {
                format!(
                    r#"<link name="l{i}"><collision><geometry><mesh filename="{cube}"/></geometry></collision></link>
                       <joint name="f{i}" type="fixed"><parent link="base"/><child link="l{i}"/></joint>"#
                )
            })
            .collect();
        let m = compile_str(
            "repmesh",
            &format!(r#"<robot name="r"><link name="base"/>{body}</robot>"#),
        )
        .unwrap();
        assert_eq!(m.collision.len(), 3);
        let hulls: Vec<_> = m
            .collision
            .iter()
            .map(|g| match &g.shape {
                CollisionShape::ConvexHull { points } => points.clone(),
                other => panic!("expected ConvexHull, got {other:?}"),
            })
            .collect();
        assert_eq!(hulls[0].len(), 8, "unit cube hull = 8 corners");
        assert_eq!(hulls[0], hulls[1]);
        assert_eq!(hulls[1], hulls[2]);
    }
}
