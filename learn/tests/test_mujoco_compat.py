"""caliper_learn runs against old and current MuJoCo Python bindings.

Current releases (3.17, 4.x) dropped `MjData.qM` and take `mj_fullM(m, d, dst)`;
older ones take `mj_fullM(m, dst, d.qM)`. A fake module records which form was
used, so this runs without MuJoCo installed.
"""

import types

import numpy as np

from caliper_learn.vec_env import _dense_inertia


def _fake_mujoco(calls):
    return types.SimpleNamespace(mj_fullM=lambda *args: calls.append(args))


def test_old_bindings_get_the_sparse_qm():
    calls = []
    d = types.SimpleNamespace(qM=np.array([1.0]))
    out = np.zeros((1, 1))
    _dense_inertia(_fake_mujoco(calls), "m", d, out)
    assert calls == [("m", out, d.qM)]


def test_current_bindings_get_the_data_itself():
    calls = []
    d = types.SimpleNamespace(M=np.array([1.0]))  # no qM
    out = np.zeros((1, 1))
    _dense_inertia(_fake_mujoco(calls), "m", d, out)
    assert calls == [("m", d, out)]
