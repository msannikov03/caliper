# Pose forms

Every Cartesian pose in Caliper is a 4×4 homogeneous transform, but the
**memory layout differs between outputs and inputs** — this page is the one
table to check before wiring poses between calls. It exists because the
mismatch used to fail *silently* (see [the transpose trap](#the-transpose-trap)
below); the Python face now rejects it with a hint.

## The one rule

> **FK outputs are row-major. Pose inputs are column-major.**

| Surface | Direction | Form |
|---|---|---|
| `Robot.fk`, `exp6` (Python) | output | 4×4 **ROW-major** nested list — `m[row][col]`, `np.array(m)` is the matrix |
| `log6` (Python) | input | 4×4 **ROW-major** nested list (same layout `fk` returns) |
| `Robot.ik` / `analytic_ik` / `move_l` / `move_c`, `Planner.plan_to_pose`, `ReachChecker.status` / `reachable`, `calibrate_joint_offsets` (Python) | input | 4×4 **COLUMN-major** nested (`pose[col][row]`) **or** flat 16-element column-major |
| `Planner.plan_to_pose` (Python, legacy only) | input | also grandfathers the flat **12-element row-major** form (9 rotation entries, then `tx, ty, tz`) — new code should use the 4×4 form |
| `ik` / `move` / `plan` / `reach` `--target` (CLI) | input | **12 numbers: 9 row-major rotation entries, then `tx, ty, tz`** |
| `calibrate --observations` JSON (CLI) | input | per observation: flat-16 **column-major**, or a 4×4 nested (row-major) matrix |
| Studio backend DTOs (`frames`) | output | flat-16 **column-major** `Mat4` (the three.js/WebGL layout) |

Why the split: `fk` returning a list of rows is what NumPy/`np.array` users
expect, while the pose-input side is the column-major convention `ik()` (and
the Studio/three.js path) always used — both are frozen under the [stability
contract](stability.md), so neither can quietly flip. The flat-16
column-major form is the standard graphics-stack layout (three.js, WebGL,
`np.flatten(order="F")`).

## The transpose trap

The most common new-user mistake:

<!-- snippet-setup
import caliper
robot = caliper.Robot.from_urdf("robot.urdf")
q = [0.2] * robot.ndof
seed = [0.1] * robot.ndof
-->
<!-- snippet: skip (shows the error on purpose) -->
```python
q2 = robot.ik(robot.fk(q), seed)["q"]      # WRONG — ValueError (row-major input)
```

`fk` returns a nested list of ROWS; `ik` reads a nested list as COLUMNS
(`pose[col][row]`). The same bytes therefore parse as the **transpose**: the
target rotation becomes `Rᵀ` (the inverse rotation) and the target
translation becomes the homogeneous `[0, 0, 0]` bottom row. Up to 0.2.1 IK
then silently "solved" toward a wrong orientation at the origin. Since the
Unreleased fix, every Python pose input checks that its homogeneous row reads
`[0, 0, 0, 1]` in the column-major layout and raises `ValueError` naming the
transpose otherwise. (A pose whose translation is exactly zero still looks
valid either way, so transpose at the boundary regardless.)

Transpose at the boundary and the round-trip works:

```python
import numpy as np

T = np.array(robot.fk(q))                       # 4x4, row-major → real matrix
res = robot.ik(T.T.tolist(), seed)              # transpose = column-major nested
# equivalently, the flat-16 column-major form:
res = robot.ik(T.flatten(order="F").tolist(), seed)
# without numpy:
res = robot.ik([list(col) for col in zip(*robot.fk(q))], seed)
```

The same applies to every pose-accepting call in the table above —
`move_l`, `plan_to_pose`, `ReachChecker.status`, `calibrate_joint_offsets` —
they all share `ik`'s input convention, so one `T.T` habit covers the whole
surface.

## Rotation handling

Pose inputs project the rotation block onto SO(3) in closed form
(`caliper_spatial::rotation_from_matrix`: SVD projection `U·Vᵀ`, then the
standard quaternion extraction), so a slightly non-orthonormal basis is
tolerated and cleaned up, and exact half-turns (a tool-down `diag(-1, 1, -1)`)
stay exact. Up to 0.2.1 the projection was nalgebra's iterative
`UnitQuaternion::from_matrix`, which can stall at the identity on exact
half-turns; see the CHANGELOG.

The projection refuses, with an error on every face (Python `ValueError`,
CLI non-zero exit, Studio/graph error string), a rotation block that is
non-finite, rank-deficient, or a **reflection** (negative determinant).
A transposed rotation is still a valid rotation, so the rotation check alone
cannot catch the transpose trap; the homogeneous-row check above does.
