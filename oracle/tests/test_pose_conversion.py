"""Regression gate for pose-input conversion (audit 2026-12-04, items 3 / 3c / 3d).

1. Exact half-turn target rotations (e.g. ``diag(-1, 1, -1)``, a tool-down grasp)
   were converted with nalgebra's iterative ``UnitQuaternion::from_matrix``, which
   can stall at the identity. Numeric ``ik`` then returned ``success=True`` with
   the WRONG orientation, and ``analytic_ik`` dropped valid branches.
2. ``fk()`` returns ROW-major, every pose input takes COLUMN-major; passing one
   into the other used to be accepted silently (translation became 0,0,0).
"""

import math
import os
import pathlib

import numpy as np
import pytest

import caliper

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHOWCASE6 = str(ROOT / "oracle" / "fixtures" / "robots" / "showcase6.urdf")


def _col_major(t):
    return np.asarray(t, dtype=float).T.tolist()


def _half_turn(axis):
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    return 2.0 * np.outer(a, a) - np.eye(3)


def _rot_angle(a, b):
    e = a.T @ b
    s = np.linalg.norm([e[2, 1] - e[1, 2], e[0, 2] - e[2, 0], e[1, 0] - e[0, 1]]) / 2
    return math.atan2(s, (np.trace(e) - 1) / 2)


@pytest.fixture(scope="module")
def robot():
    return caliper.Robot.from_urdf(SHOWCASE6)


def test_half_turn_targets_never_succeed_with_the_wrong_orientation(robot):
    """success=True must mean the orientation was reached — for half-turns too."""
    rng = np.random.default_rng(0)
    axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]]
    axes += [rng.normal(size=3) for _ in range(300)]
    silent_wrong = []
    for ax in axes:
        r = _half_turn(ax)
        t = np.eye(4)
        t[:3, :3] = r
        t[:3, 3] = [0.3, 0.1, 0.3]
        res = robot.ik(_col_major(t), [0.1] * 6)
        if res["success"]:
            got = np.asarray(robot.fk(res["q"]))[:3, :3]
            if _rot_angle(got, r) > 1e-3:
                silent_wrong.append(np.round(ax, 3).tolist())
    assert not silent_wrong, f"ik reported success with the wrong orientation for {silent_wrong}"


def test_tool_down_ik_reaches_tool_down(robot):
    """A reachable tool-down target (an exact half-turn, built by FK from the
    q4 = 0, q2+q3+q5 = pi family) is reached with the right orientation."""
    q = [0.3, math.radians(30), math.radians(100.2), 0.0, math.radians(49.8), 0.0]
    t = np.asarray(robot.fk(q))
    assert abs(np.trace(t[:3, :3]) + 1.0) < 1e-9  # trace -1  <=>  a half-turn
    seed = [v + 0.1 for v in q]
    res = robot.ik(_col_major(t), seed)
    assert res["success"]
    got = np.asarray(robot.fk(res["q"]))
    assert _rot_angle(got[:3, :3], t[:3, :3]) < 1e-6
    assert np.abs(got[:3, 3] - t[:3, 3]).max() < 1e-6


@pytest.mark.parametrize("q1", [0.0, 0.3])
def test_analytic_ik_keeps_the_generating_branch_on_exact_tool_down(robot, q1):
    """README 'known engine bug' repro (examples/ita6): q4 = 0, q2+q3+q5 = pi."""
    q = [q1, math.radians(30), math.radians(100.2), 0.0, math.radians(49.8), 0.0]
    target = _col_major(robot.fk(q))
    branches = robot.analytic_ik(target, seed=q)
    assert branches, "analytic_ik returned no branch for a reachable, in-limit pose"
    assert np.allclose(branches[0], q, atol=1e-9)


def test_exact_tool_down_family_solves(robot):
    rng = np.random.default_rng(1)
    misses = 0
    n = 0
    while n < 200:
        a, b = rng.uniform(-0.3, 1.0), rng.uniform(0.6, 2.2)
        c = math.pi - a - b
        if abs(c) > 1.9:
            continue
        n += 1
        q = [rng.uniform(-2.5, 2.5), a, b, 0.0, c, rng.uniform(-3, 3)]
        br = robot.analytic_ik(_col_major(robot.fk(q)), seed=q)
        misses += br is not None and len(br) == 0
    assert misses == 0, f"{misses}/200 exact tool-down configs lost every branch"


def test_row_major_pose_is_rejected_with_a_transpose_hint(robot):
    q = [0.2, 0.4, 1.0, 0.1, 0.6, 0.3]
    with pytest.raises(ValueError, match="(?i)row-major"):
        robot.ik(robot.fk(q), q)  # fk() is row-major; ik() takes column-major


def test_transposed_fk_round_trips(robot):
    q = [0.2, 0.4, 1.0, 0.1, 0.6, 0.3]
    res = robot.ik(_col_major(robot.fk(q)), q)
    assert res["success"]
    assert np.abs(np.asarray(robot.fk(res["q"])) - np.asarray(robot.fk(q))).max() < 1e-6


def test_reflection_target_is_rejected(robot):
    t = np.eye(4)
    t[:3, :3] = np.diag([1.0, 1.0, -1.0])  # a mirror, not a rotation
    t[:3, 3] = [0.3, 0.1, 0.3]
    with pytest.raises(ValueError, match="(?i)reflection"):
        robot.ik(_col_major(t), [0.1] * 6)


def test_slightly_non_orthonormal_target_is_still_projected(robot):
    q = [0.2, 0.4, 1.0, 0.1, 0.6, 0.3]
    t = np.asarray(robot.fk(q))
    t[:3, :3] *= 1.0 + 1e-5  # hand-typed / rounded bases keep working
    res = robot.ik(_col_major(t), q)
    assert res["success"]


# --- analytic IK singular cases (audit 2026-12-04, items 3b-1 / 3b-2) ---

ITA6 = str(ROOT / "examples" / "ita6" / "ita6_arm6.urdf")


def test_wrist_gimbal_branch_is_kept_without_a_seed(robot):
    """q5 = 0 (straight wrist): only q4+q6 is determined. The default split
    q4 = 0 needs q6 = pi - 0 + 1 ... past the +-3.1 stop; a feasible split exists
    and must be returned instead of dropping the whole shoulder/elbow branch."""
    q = [0.0, 0.3, 0.5, 1.0, 0.0, math.pi - 1.0]
    target = _col_major(robot.fk(q))
    branches = robot.analytic_ik(target)
    assert any(np.allclose(b[:3], q[:3], atol=1e-9) for b in branches), branches


def test_wrist_centre_on_base_axis_is_not_unreachable():
    """Zero shoulder offset + wrist centre on the base axis: q1 is free. Must
    return verified branches (seeded q1 first), not [] ("unreachable")."""
    r = caliper.Robot.from_urdf(ITA6)
    q = [0.7, 0.0, 0.0, 0.3, 0.5, 0.2]
    target = _col_major(r.fk(q))
    branches = r.analytic_ik(target, seed=q)
    if branches is None:
        pytest.skip("ita6 not recognised as a canonical 6R by this build")
    assert branches, "reachable pose with the wrist centre on the base axis returned []"
    want = np.asarray(r.fk(q))
    for b in branches:
        assert np.abs(np.asarray(r.fk(b)) - want).max() < 1e-7
    assert abs(branches[0][0] - q[0]) < 1e-9  # the seed's q1 is honoured


# --- CLI face: `caliper ik --target` (12 numbers, row-major R then t) ---

CLI = pathlib.Path(os.environ.get("CALIPER_CLI", ROOT / "target" / "debug" / "caliper"))


def _cli_ik(target12, seed):
    import subprocess

    return subprocess.run(
        [str(CLI), "ik", SHOWCASE6,
         "--target", ",".join(repr(float(v)) for v in target12),
         "--seed", ",".join(repr(float(v)) for v in seed)],
        capture_output=True, text=True,
    )


@pytest.mark.skipif(not CLI.exists(), reason="CLI binary not built")
def test_cli_ik_reaches_an_exact_tool_down_target(robot):
    q = [0.3, math.radians(30), math.radians(100.2), 0.0, math.radians(49.8), 0.0]
    t = np.asarray(robot.fk(q))
    out = _cli_ik(list(t[:3, :3].reshape(-1)) + list(t[:3, 3]), [v + 0.1 for v in q])
    assert out.returncode == 0, out.stderr
    assert "success : true" in out.stdout
    line = next(ln for ln in out.stdout.splitlines() if ln.strip().startswith("q "))
    q_cli = [float(v) for v in line.split("[", 1)[1].rstrip("]").split(",")]
    got = np.asarray(robot.fk(q_cli))
    assert _rot_angle(got[:3, :3], t[:3, :3]) < 1e-5  # CLI prints q to 6 decimals


@pytest.mark.skipif(not CLI.exists(), reason="CLI binary not built")
def test_cli_ik_rejects_a_reflection_target():
    out = _cli_ik([1, 0, 0, 0, 1, 0, 0, 0, -1, 0.3, 0.1, 0.3], [0.1] * 6)
    assert out.returncode != 0
    assert "reflection" in out.stderr.lower()
