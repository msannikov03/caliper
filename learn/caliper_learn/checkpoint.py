"""Checkpoint save/load — a plain dict (config + state_dict incl. norm buffers),
never a pickled module. `load_checkpoint` rebuilds the policy from the registry and
loads weights, so deploy needs no knowledge of which policy it is.
"""

from __future__ import annotations

import torch

from .policy import build_policy

FORMAT = "caliper.learn/1"


def save_checkpoint(policy, path: str) -> None:
    torch.save(
        {
            "format": FORMAT,
            "policy": policy.name,
            "config": policy.config_dict(),
            "state_dict": policy.state_dict(),
            "torch_version": str(torch.__version__),
        },
        str(path),
    )


def load_checkpoint(path: str, map_location: str = "cpu"):
    # weights_only: a checkpoint is plain data (str/dict/tensors), so never
    # unpickle arbitrary objects from it. TorchVersion is allow-listed for
    # checkpoints written before torch_version was stored as a plain str.
    from torch.torch_version import TorchVersion

    safe_globals = getattr(torch.serialization, "safe_globals", None)  # torch >= 2.5
    if safe_globals is not None:
        with safe_globals([TorchVersion]):
            d = torch.load(str(path), map_location=map_location, weights_only=True)
    else:
        d = torch.load(str(path), map_location=map_location, weights_only=True)
    if d.get("format") != FORMAT:
        raise ValueError(f"unrecognized checkpoint format {d.get('format')!r}")
    policy = build_policy(d["policy"], d["config"])
    policy.load_state_dict(d["state_dict"])
    policy.eval()
    return policy
