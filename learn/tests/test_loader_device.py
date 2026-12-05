"""Regression gates from the 2026-12-04 audit.

6-1  `load_episodes` must read the v3.0 datasets every current writer produces
     (`RecorderV3`, `collect_sim`, `caliper record`, Studio teleop), not only
     the legacy v2.1 `RecorderV21` layout.
6-2  A policy trained on MPS/CUDA must still `predict` (it used to build CPU
     tensors against device weights: "Expected all tensors to be on the same
     device").
6-6  Checkpoints load with `torch.load(weights_only=True)` (no arbitrary
     unpickling), including checkpoints written before the fix.
"""

import json
import pathlib

import numpy as np
import pytest
import torch

caliper = pytest.importorskip("caliper")

from caliper_learn.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from caliper_learn.data import DataConfig, load_episodes, make_datasets  # noqa: E402
from caliper_learn.policy import build_policy  # noqa: E402
from caliper_learn.train import TrainConfig, fit  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
SHOWCASE6 = str(ROOT / "oracle" / "fixtures" / "robots" / "showcase6.urdf")

ACCEL = (
    "mps"
    if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else None)
)


def _record(out_dir, recorder_cls, n_eps=3, n_frames=20, fps=50):
    robot = caliper.Robot.from_urdf(SHOWCASE6)
    rec = recorder_cls(robot, str(out_dir), fps=fps)
    rng = np.random.default_rng(0)
    for ep in range(n_eps):
        rec.start_episode(f"reach {ep}")
        q = rng.uniform(-0.5, 0.5, robot.ndof)
        for k in range(n_frames):
            nq = q + 0.01 * (ep + 1)
            rec.append(q.tolist(), nq.tolist(), k / fps)
            q = nq
        rec.finalize_episode()
    return rec.close()


@pytest.mark.parametrize("recorder", ["RecorderV21", "RecorderV3"])
def test_load_episodes_reads_v21_and_v30(tmp_path, recorder):
    root = _record(tmp_path / recorder, getattr(caliper, recorder))
    eps, meta = load_episodes(root)
    assert len(eps) == 3
    assert meta["ndof"] == 6 and meta["fps"] == 50
    assert eps[1].states.shape == (20, 6) and eps[1].actions.shape == (20, 6)
    np.testing.assert_allclose(eps[1].actions[0], eps[1].states[1], atol=1e-6)
    train, val, stats, meta = make_datasets(DataConfig(root=root))
    assert len(train) > 0 and meta["action_dim"] == 6


def test_v21_and_v30_recordings_load_identically(tmp_path):
    a, _ = load_episodes(_record(tmp_path / "v21", caliper.RecorderV21))
    b, _ = load_episodes(_record(tmp_path / "v30", caliper.RecorderV3))
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x.states, y.states)
        np.testing.assert_array_equal(x.actions, y.actions)
        np.testing.assert_allclose(x.timestamps, y.timestamps, atol=1e-6)


def test_unknown_dataset_version_is_a_clear_error(tmp_path):
    root = _record(tmp_path / "v30", caliper.RecorderV3)
    info = pathlib.Path(root) / "meta" / "info.json"
    d = json.loads(info.read_text())
    d["codebase_version"] = "v9.9"
    info.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="v9.9"):
        load_episodes(root)


POLICIES = [
    ("bc_mlp", {"obs_dim": 12, "action_dim": 6, "hidden": 32}),
    ("act_lite", {"obs_dim": 12, "action_dim": 6, "d_model": 32, "ff": 64, "history": 4, "chunk": 4}),
    ("diffusion", {"obs_dim": 12, "action_dim": 6, "hidden": 32, "steps": 8}),
]


@pytest.mark.skipif(ACCEL is None, reason="no MPS/CUDA device")
@pytest.mark.parametrize("name,cfg", POLICIES, ids=[p[0] for p in POLICIES])
def test_predict_works_on_the_policys_device(name, cfg):
    p = build_policy(name, cfg, seed=0).eval()
    obs = np.linspace(-1, 1, cfg["obs_dim"]).astype(np.float32)
    p.reset()
    cpu = p.predict(obs)
    p.to(ACCEL)
    p.reset()
    acc = p.predict(obs)
    assert isinstance(acc, np.ndarray) and acc.shape == cpu.shape
    np.testing.assert_allclose(acc, cpu, atol=1e-3)


@pytest.mark.skipif(ACCEL is None, reason="no MPS/CUDA device")
def test_policy_trained_on_accelerator_predicts_and_checkpoints(tmp_path):
    root = _record(tmp_path / "ds", caliper.RecorderV3)
    train_ds, val_ds, stats, meta = make_datasets(DataConfig(root=root))
    p = build_policy("bc_mlp", {"obs_dim": meta["obs_dim"], "action_dim": 6, "hidden": 32}, stats, seed=0)
    fit(p, train_ds, val_ds, TrainConfig(steps=5, batch_size=8, device=ACCEL))
    obs = np.zeros(meta["obs_dim"], dtype=np.float32)
    a = p.predict(obs)  # used to raise: tensors on different devices
    ck = tmp_path / "p.pt"
    save_checkpoint(p, str(ck))
    q = load_checkpoint(str(ck))  # CPU by default
    np.testing.assert_allclose(q.predict(obs), a, atol=1e-4)


def test_checkpoint_loads_with_weights_only(tmp_path, monkeypatch):
    p = build_policy("bc_mlp", {"obs_dim": 12, "action_dim": 6, "hidden": 32}, seed=0)
    ck = tmp_path / "p.pt"
    save_checkpoint(p, str(ck))
    seen = {}
    real_load = torch.load

    def spy(*a, **k):
        seen["weights_only"] = k.get("weights_only")
        return real_load(*a, **k)

    monkeypatch.setattr(torch, "load", spy)
    q = load_checkpoint(str(ck))
    assert seen["weights_only"] is True
    obs = np.ones(12, dtype=np.float32)
    np.testing.assert_allclose(q.predict(obs), p.predict(obs), atol=1e-6)


def test_pre_fix_checkpoint_still_loads(tmp_path):
    """Checkpoints written before the fix stored `torch.__version__` as a
    TorchVersion object, not a str; they must still load under weights_only."""
    p = build_policy("bc_mlp", {"obs_dim": 12, "action_dim": 6, "hidden": 32}, seed=0)
    ck = tmp_path / "old.pt"
    torch.save(
        {
            "format": "caliper.learn/1",
            "policy": p.name,
            "config": p.config_dict(),
            "state_dict": p.state_dict(),
            "torch_version": torch.__version__,
        },
        str(ck),
    )
    q = load_checkpoint(str(ck))
    obs = np.ones(12, dtype=np.float32)
    np.testing.assert_allclose(q.predict(obs), p.predict(obs), atol=1e-6)
