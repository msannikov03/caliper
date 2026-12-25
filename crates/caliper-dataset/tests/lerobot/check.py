"""LeRobot's side of `lerobot_opens.rs`: write, go on with and read datasets.

Every frame carries a code in `observation.state[0]` (100 * episode + frame, as
first recorded), and its picture is a flat grey whose brightness follows from
that code. So a frame that comes with another frame's picture, from the wrong
file or the wrong moment, shows, whatever was done to the dataset since.

    check.py make   <root> <frames per episode, e.g. 6,4>
    check.py resume <root> <frames per episode> <first episode number>
    check.py check  <expected.json>     {"<root>": [{"task": .., "codes": [..]}]}
    check.py cuts   <dir>               every dataset the crash tests kept there
"""

import json
import sys
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

FPS = 30
CAM = "observation.images.cam"
STILL = "observation.images.still"
H, W = 48, 64
FEATURES = {
    "observation.state": {"dtype": "float32", "shape": (2,), "names": ["a", "b"]},
    "gripper": {"dtype": "float32", "shape": (1,), "names": None},
    CAM: {"dtype": "video", "shape": (H, W, 3), "names": ["height", "width", "channels"]},
    STILL: {"dtype": "image", "shape": (H, W, 3), "names": ["height", "width", "channels"]},
}


def level(code):
    return 20 + 8 * (int(code) * 7 % 25)


def add(ds, lengths, first):
    for ep, n in enumerate(lengths, first):
        for i in range(n):
            code = 100 * ep + i
            picture = np.full((H, W, 3), level(code), np.uint8)
            ds.add_frame(
                {
                    "observation.state": np.array([code, -1], np.float32),
                    "gripper": np.array([code / 10], np.float32),
                    CAM: picture,
                    STILL: picture,
                    "task": f"task {ep % 2}",
                }
            )
        ds.save_episode()
    ds.finalize()


def h264():
    """The keyword that makes this LeRobot version write h264."""
    try:
        from lerobot.configs.video import RGBEncoderConfig
    except ImportError:
        return {"vcodec": "h264"}
    return {"rgb_encoder": RGBEncoderConfig(vcodec="h264")}


def make(root, lengths):
    ds = LeRobotDataset.create(
        "local/set", FPS, FEATURES, root=root, robot_type="bot", video_backend="pyav", **h264()
    )
    add(ds, lengths, 0)


def resume(root, lengths, first):
    if hasattr(LeRobotDataset, "resume"):
        ds = LeRobotDataset.resume("local/set", root=root, video_backend="pyav", **h264())
    else:
        ds = LeRobotDataset("local/set", root=root, video_backend="pyav", **h264())
    add(ds, lengths, first)


def check(root, episodes, stats_too=True):
    ds = LeRobotDataset("local/set", root=root, video_backend="pyav")
    codes = [c for e in episodes for c in e["codes"]]
    assert ds.num_episodes == len(episodes), f"{ds.num_episodes} episodes, not {len(episodes)}"
    assert len(ds) == len(codes), f"{len(ds)} frames, not {len(codes)}"
    assert len(ds.hf_dataset) >= len(ds)
    at = 0
    for number, e in enumerate(episodes):
        row = ds.meta.episodes[number]
        assert row["episode_index"] == number, row["episode_index"]
        assert row["length"] == len(e["codes"])
        if e["task"] is None:
            e["task"] = row["tasks"][0]
        assert (row["dataset_from_index"], row["dataset_to_index"]) == (at, at + row["length"])
        for frame, code in enumerate(e["codes"]):
            item = ds[at]
            where = f"episode {number} frame {frame}"
            got = item["observation.state"][0].item()
            assert got == code, f"{where}: state {got}, not {code}"
            assert item["index"].item() == at, where
            assert item["episode_index"].item() == number, where
            assert item["frame_index"].item() == frame, where
            assert abs(item["timestamp"].item() - frame / FPS) < 1e-5, where
            assert item["task"] == e["task"], f"{where}: {item['task']}"
            if "gripper" in item:
                grip = item["gripper"].reshape(-1)
                assert grip.shape == (1,) and abs(grip[0].item() - code / 10) < 1e-4, where
            for cam in (CAM, STILL):
                if cam in ds.meta.features:
                    seen = item[cam]
                    assert tuple(seen.shape) == (3, H, W), f"{where}: {seen.shape}"
                    grey = seen.mean().item() * 255
                    assert abs(grey - level(code)) < 3, f"{where}: {cam} is {grey}, not {level(code)}"
            at += 1
    if not stats_too:
        return
    stats = ds.meta.stats
    state = np.array([c for c in codes], np.float64)
    if stats["observation.state"]["count"][0] == len(codes):
        np.testing.assert_allclose(stats["observation.state"]["mean"][0], state.mean(), rtol=1e-6)
        np.testing.assert_allclose(stats["observation.state"]["std"][0], state.std(), rtol=1e-5)
        np.testing.assert_allclose(stats["observation.state"]["max"][0], state.max())
    else:
        raise AssertionError(f"stats cover {stats['observation.state']['count']} frames")
    for cam in (CAM, STILL):
        if cam in ds.meta.features:
            assert np.asarray(stats[cam]["mean"]).shape == (3, 1, 1), cam


def check_all(sets):
    """`sets`: (root, episodes, whether stats.json must be up to date)."""
    failed = 0
    for root, episodes, stats_too in sets:
        try:
            check(root, episodes, stats_too)
            print("ok    ", root)
        except Exception as e:  # noqa: BLE001 - every set is to be tried
            failed += 1
            print("FAILED", root, f"{type(e).__name__}: {str(e)[:300]}")
    print(f"{len(sets) - failed} of {len(sets)} datasets read right")
    sys.exit(failed > 0)


def crash_sets(base):
    """The crash tests record episodes of 6 frames, codes 100 * episode + frame.
    LeRobot goes by the count in info.json. A folder cut off inside a commit
    may have a stats.json one episode away from that; one that was recorded
    into afterwards may not."""
    for info in sorted(Path(base).glob("**/meta/info.json")):
        root = info.parent.parent
        n = json.loads(info.read_text())["total_episodes"]
        if n > 0:
            episodes = [{"task": None, "codes": [100 * e + i for i in range(6)]} for e in range(n)]
            yield str(root), episodes, root.parent.name.startswith("checked")


if __name__ == "__main__":
    mode, target, *rest = sys.argv[1:]
    if mode == "make":
        make(target, [int(n) for n in rest[0].split(",")])
    elif mode == "resume":
        resume(target, [int(n) for n in rest[0].split(",")], int(rest[1]))
    elif mode == "cuts":
        check_all(list(crash_sets(target)))
    else:
        with open(target) as f:
            check_all([(root, episodes, True) for root, episodes in json.load(f).items()])
