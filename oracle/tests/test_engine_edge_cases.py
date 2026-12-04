"""Regression gates for engine edge cases (audit 2026-12-04, items 6-3..6-7, 3b-3, 3b-4).

Each test drives the public Python face with the input that failed on 0.2.1.
"""

import pathlib

import numpy as np
import pytest

import caliper

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHOWCASE6 = ROOT / "oracle" / "fixtures" / "robots" / "showcase6.urdf"

Q = [0.2, -0.4, 0.9, 0.3, -0.6, 0.1]

# A ROS-Industrial style tool frame: fixed joint, no <inertial>, no geometry.
TOOL0 = """
  <link name="tool0"/>
  <joint name="flange-tool0" type="fixed">
    <parent link="flange"/><child link="tool0"/>
    <origin xyz="0 0 0.05" rpy="0 0 0"/>
  </joint>
</robot>"""


def _with_tool0(tmp_path):
    text = SHOWCASE6.read_text()
    assert text.rstrip().endswith("</robot>")
    p = tmp_path / "showcase6_tool0.urdf"
    p.write_text(text.rstrip()[: -len("</robot>")] + TOOL0)
    return str(p)


# --- 6-7: massless fixed frames must not disable dynamics ---


def test_massless_fixed_tool_frame_keeps_dynamics(tmp_path):
    base = caliper.Robot.from_urdf(str(SHOWCASE6))
    r = caliper.Robot.from_urdf(_with_tool0(tmp_path))
    assert r.has_inertia
    assert "tool0" in r.frame_names()
    np.testing.assert_allclose(r.gravity_torque(Q), base.gravity_torque(Q), atol=1e-12)
    np.testing.assert_allclose(
        r.rnea(Q, [0.1] * 6, [0.2] * 6), base.rnea(Q, [0.1] * 6, [0.2] * 6), atol=1e-12
    )


def test_massless_moving_link_still_disables_dynamics(tmp_path):
    """A moving link without mass makes the mass matrix singular / MJCF invalid:
    that stays a clear error."""
    text = SHOWCASE6.read_text()
    start = text.index('<link name="flange"')
    end = text.index("</link>", start) + len("</link>")
    p = tmp_path / "massless_flange.urdf"
    p.write_text(text[:start] + '<link name="flange"/>' + text[end:])
    r = caliper.Robot.from_urdf(str(p))
    assert not r.has_inertia
    with pytest.raises(ValueError, match="(?i)inertial"):
        r.gravity_torque(Q)


# --- 6-4: ordinary rollout sampling / substep counts must not "diverge" ---


def _sim(**kw):
    sim = caliper.Simulator(caliper.Robot.from_urdf(str(SHOWCASE6)), **kw)
    sim.reset(Q, [0.0] * 6)
    return sim


def test_rollout_at_50hz_sampling_runs():
    ts, qs, qds = _sim(dt=1e-3).rollout(1.0, sample_dt=0.02)
    assert len(ts) == 51
    np.testing.assert_allclose(np.diff(ts), 0.02, atol=1e-9)
    assert np.isfinite(qs).all() and np.isfinite(qds).all()


def test_coarse_sampling_matches_fine_sampling():
    """Sampling every 20 ms must integrate exactly like sampling every 1 ms."""
    _, q_coarse, _ = _sim(dt=1e-3).rollout(0.2, sample_dt=0.02)
    _, q_fine, _ = _sim(dt=1e-3).rollout(0.2, sample_dt=1e-3)
    np.testing.assert_allclose(q_coarse, q_fine[::20], atol=1e-9)


@pytest.mark.parametrize("substeps", [65, 114, 125, 191, 2000])
def test_any_substep_count_runs(substeps):
    """65 hit the old fixed budget of 64; 114/125/191 hit a float ceil that
    asked for substeps + 1 (dt / (dt / n) rounding a few ulps above n)."""
    sim = _sim(dt=1e-3, substeps=substeps)
    sim.step()
    assert np.isfinite(sim.q).all()


# --- 6-3: wrong-length limits must be a ValueError, not a Rust panic ---


def test_lint_path_with_wrong_length_limits_is_a_value_error():
    r = caliper.Robot.from_urdf(str(SHOWCASE6))
    lim = caliper.MotionLimits([1.0] * 3, [1.0] * 3, [1.0] * 3)
    rows = [[0.0] * 6, [0.01] * 6]
    with pytest.raises(ValueError, match="ndof=6"):
        caliper.lint_path(r, [0.0, 0.01], rows, rows, rows, limits=lim)


# --- 6-5: the regularizer is passable by name (the stub says `lambda_`) ---


def _calib_obs(r):
    qs = [[0.1 * k, -0.2, 0.3 + 0.05 * k, 0.1, -0.4, 0.2 * k] for k in range(6)]
    return [(q, np.asarray(r.fk(q)).T.tolist()) for q in qs]


def test_calibrate_accepts_lambda_underscore_keyword():
    r = caliper.Robot.from_urdf(str(SHOWCASE6))
    obs = _calib_obs(r)
    a = caliper.calibrate_joint_offsets(r, obs, lambda_=1e-6)
    b = caliper.calibrate_joint_offsets(r, obs, None, 50, 1e-6)  # positional slot unchanged
    c = caliper.calibrate_joint_offsets(r, obs, **{"lambda": 1e-6})  # old spelling still works
    assert a["converged"] and a["offsets"] == b["offsets"] == c["offsets"]


def test_calibrate_rejects_unknown_keywords():
    r = caliper.Robot.from_urdf(str(SHOWCASE6))
    with pytest.raises(TypeError):
        caliper.calibrate_joint_offsets(r, _calib_obs(r), lamda=1e-6)


# --- 3b-3: coarse retiming dt must not cut corners, stretch time or zero qd ---

L_PATH = ([0.0] * 6, [1.0, 0, 0, 0, 0, 0], [1.0, 1.0, 0, 0, 0, 0])


def _dist_to_l_path(q):
    a, c, b = (np.asarray(w) for w in L_PATH)

    def seg(p, u, v):
        d = v - u
        t = np.clip(np.dot(p - u, d) / np.dot(d, d), 0.0, 1.0)
        return np.linalg.norm(p - (u + t * d))

    q = np.asarray(q)
    return min(seg(q, a, c), seg(q, c, b))


@pytest.mark.parametrize("dt", [1e-3, 0.2, 0.4, 0.7, 1.5, 3.0])
def test_time_optimal_retime_is_faithful_at_any_dt(dt):
    r = caliper.Robot.from_urdf(str(SHOWCASE6))
    tr = r.retime_time_optimal(list(L_PATH), vmax=[1.0] * 6, amax=[2.0] * 6, dt=dt)
    assert abs(tr.duration - 3.0) < 1e-9  # 2 x 1.5 s bang-bang segments, not 3.2 / 3.5
    _, qs, qds, _ = tr.sample_uniform(1e-3)
    assert max(_dist_to_l_path(q) for q in qs) < 1e-3  # was 0.5 rad at dt=3
    assert np.abs(qds).max() > 0.9  # peak |qd| ~ vmax, not 0 (dt=1.5 read all-zero)
    assert np.abs(qds).max() <= 1.0 + 1e-6
