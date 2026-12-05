"""Phase-6 oracle: exercise the planner + reachability through the Python face.

Core guarantees proven here with NO hardware: determinism (same seed ⇒ identical
path), the collision-free guarantee (the path's own `verify` re-checks every edge
at finer resolution, AND an independent standalone-CollisionModel re-check so a
bug shared by plan()/verify() can't pass), connectivity (endpoints), retiming
endpoints, and the three
reachability verdicts — with the "reachable"/"blocked" target pose derived from
PINOCCHIO forward kinematics (an independent cross-check of the target itself)."""

import math
import pathlib

import pytest

import caliper

np = pytest.importorskip("numpy")

ROOT = pathlib.Path(__file__).resolve().parents[2]
ROBOTS = ROOT / "oracle" / "fixtures" / "robots"


def urdf(n):
    return str(ROBOTS / f"{n}.urdf")


pytestmark = pytest.mark.skipif(
    not all(hasattr(caliper, c) for c in ("Planner", "ReachChecker")),
    reason="caliper lacks Phase-6 planning bindings — rebuild (maturin develop)",
)


def _arm():
    return caliper.Robot.from_urdf(urdf("collide_arm"))


def _scene_box():
    return [((0.6, 0.0, 0.3), (0.15, 0.15, 0.15))]


def _recheck_collision_free(path, ground, boxes, substeps=16):
    """INDEPENDENT collision re-check of a planned path.

    `Planner.verify` re-checks the path with the planner's OWN checker, so a
    bug shared between plan() and verify() would pass both (self-consistent, not
    external). Here we densely interpolate every edge and query a *separately
    constructed* `CollisionModel` over the same scene — a check that does not go
    through the planner at all. Returns True iff every sampled config is free."""
    cm = caliper.CollisionModel(_arm(), ground=ground, boxes=boxes)
    for a, b in zip(path[:-1], path[1:]):
        for k in range(substeps + 1):
            t = k / substeps
            q = [ai + (bi - ai) * t for ai, bi in zip(a, b)]
            if cm.query(q)["collision"]:
                return False
    return True


# ---------- planning ----------

def test_plan_deterministic_and_collision_free():
    start, goal = [0.0, 0.0, 0.0], [0.4, -0.4, 0.4]
    p1 = caliper.Planner(_arm(), ground=-0.1, boxes=_scene_box(), seed=0xCA11)
    p2 = caliper.Planner(_arm(), ground=-0.1, boxes=_scene_box(), seed=0xCA11)
    path1 = p1.plan(start, goal)
    path2 = p2.plan(start, goal)
    assert path1 == path2, "same seed ⇒ identical path"
    assert p1.verify(path1), "every edge must be collision-free (re-verified)"
    # Independent witness: re-check via a standalone CollisionModel, NOT the
    # planner's own verify (see _recheck_collision_free).
    assert _recheck_collision_free(path1, ground=-0.1, boxes=_scene_box()), (
        "path must be collision-free under an independent CollisionModel re-check"
    )
    assert path1[0] == start and path1[-1] == goal


def test_plan_to_pose_via_pinocchio_target():
    pin = pytest.importorskip("pinocchio", reason="pinocchio not installed")
    q = [0.3, -0.3, 0.3]
    target = _pin_fk_target(pin, "collide_arm", q, "l3")
    # UNIFIED form: 4x4 column-major nested pose + frame NAME (same convention
    # as Robot.ik / move_l).
    p = caliper.Planner(_arm(), seed=0xCA11)
    path = p.plan_to_pose([0.0, 0.0, 0.0], _col_major(target), frame="l3")
    assert len(path) >= 2
    assert p.verify(path), "planned path to the pose must be collision-free"
    # BACK-COMPAT regression: the legacy flat-12 row-major form (9 R then t)
    # must still be accepted and, same seed, plan the identical path.
    p_legacy = caliper.Planner(_arm(), seed=0xCA11)
    legacy = p_legacy.plan_to_pose([0.0, 0.0, 0.0], target)
    assert legacy == path, "legacy flat-12 form must plan the identical path"


def test_plan_trajectory_endpoints():
    start, goal = [0.0, 0.0, 0.0], [0.4, -0.4, 0.4]
    p = caliper.Planner(_arm(), seed=0xCA11)
    ts, qs, qds = p.plan_trajectory(start, goal, dt=0.02)
    assert len(ts) == len(qs) == len(qds) >= 2
    assert all(abs(a - b) < 1e-6 for a, b in zip(qs[0], start))
    assert all(abs(a - b) < 1e-3 for a, b in zip(qs[-1], goal))
    # velocities within the model limit (collide_arm vel=5 rad/s; generous margin)
    assert all(abs(v) <= 5.0 * 1.05 for row in qds for v in row)


# ---------- reachability ----------

def test_reach_unreachable_far():
    rc = caliper.ReachChecker(_arm())
    pose = _col_major([1, 0, 0, 0, 1, 0, 0, 0, 1, 10.0, 0.0, 0.0])
    v = rc.status(pose)
    assert v["status"] == "unreachable"
    # flat-16 column-major is the same unified convention
    flat16 = [x for col in pose for x in col]
    assert rc.reachable(flat16) is False


def test_reach_reachable_then_blocked():
    pin = pytest.importorskip("pinocchio", reason="pinocchio not installed")
    q = [0.3, -0.3, 0.3]
    target = _pin_fk_target(pin, "collide_arm", q, "l3")
    pose = _col_major(target)
    # free space → reachable (frame passed by NAME — the unified convention)
    assert caliper.ReachChecker(_arm(), frame="l3").status(pose)["status"] == "reachable"
    # a big box enveloping that pose → every IK solution collides → blocked
    c = target[9:12]
    boxes = [((c[0], c[1], c[2]), (1.0, 1.0, 1.0))]
    v = caliper.ReachChecker(_arm(), boxes=boxes).status(pose)
    assert v["status"] == "blocked", v


def _col_major(t12):
    """Flat-12 (9 row-major R, then tx,ty,tz) → the UNIFIED pose form: a 4x4
    COLUMN-MAJOR nested matrix (`pose[col][row]`, as Robot.ik always took)."""
    r, t = t12[:9], t12[9:]
    return [
        [r[0], r[3], r[6], 0.0],
        [r[1], r[4], r[7], 0.0],
        [r[2], r[5], r[8], 0.0],
        [t[0], t[1], t[2], 1.0],
    ]


def _pin_fk_target(pin, name, q, frame):
    """Cartesian pose (9 row-major R, then tx,ty,tz) of `frame` at config `q`,
    computed by Pinocchio — an independent witness that the pose is the FK image."""
    model = pin.buildModelFromUrdf(urdf(name))
    data = model.createData()
    pin.forwardKinematics(model, data, np.array(q, dtype=float))
    pin.updateFramePlacements(model, data)
    fid = model.getFrameId(frame)
    m = data.oMf[fid]
    r = m.rotation
    t = m.translation
    return [
        r[0, 0], r[0, 1], r[0, 2],
        r[1, 0], r[1, 1], r[1, 2],
        r[2, 0], r[2, 1], r[2, 2],
        float(t[0]), float(t[1]), float(t[2]),
    ]


def test_verify_releases_the_gil():
    # A long native verify used to hold the GIL: no other Python thread ran
    # until it returned. Count what a second thread gets done meanwhile.
    import threading
    import time

    p = caliper.Planner(_arm(), ground=-0.1, boxes=_scene_box(), seed=0xCA11)
    path = p.plan([0.0, 0.0, 0.0], [0.4, -0.4, 0.4])
    # same segments over and over (still a valid path), grown until one
    # verify takes long enough to measure, in a debug or a release build
    reps = 50
    while True:
        t0 = time.perf_counter()
        p.verify(path * reps)
        if time.perf_counter() - t0 >= 0.3 or reps > 10**6:
            break
        reps *= 4
    long_path = path * reps
    ticks = 0
    done = threading.Event()

    def spin():
        nonlocal ticks
        while not done.is_set():
            ticks += 1

    t = threading.Thread(target=spin)
    t.start()
    try:
        time.sleep(0.01)
        b0 = ticks
        time.sleep(0.05)  # sleeping releases the GIL: the spinner's full rate
        rate = (ticks - b0) / 0.05
        before = ticks
        t0 = time.perf_counter()
        p.verify(long_path)
        took = time.perf_counter() - t0
        share = (ticks - before) / (rate * took)
    finally:
        done.set()
        t.join()
    if took < 0.2:
        pytest.skip(f"verify took only {took * 1000:.0f} ms: too short to tell")
    # Held, the spinner only gets the 5 ms switch intervals around a >= 0.3 s
    # call (2% measured); released, it runs alongside (30% on a 3-core CI
    # runner whose cores the native check also uses, ~100% on a big machine).
    assert share > 0.12, f"the other thread ran {share:.0%} of the call: the GIL was held"
