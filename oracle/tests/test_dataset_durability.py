"""Crash safety + frame validation of both dataset recorders (audit item 3f).

A crash is a child process that records, then dies with ``os._exit`` — no
``close()``, no destructor — exactly what a kill, an OOM or a segfault leaves.
"""

import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

import caliper

ROOT = pathlib.Path(__file__).resolve().parents[2]
URDF = str(ROOT / "oracle" / "fixtures" / "robots" / "showcase6.urdf")
LENGTHS = [5, 7]  # finalized episodes; a third take is open at the crash

CHILD = textwrap.dedent(
    """
    import os, sys
    import caliper
    kind, root, urdf = sys.argv[1:4]
    r = caliper.Robot.from_urdf(urdf)
    rec = (caliper.RecorderV3 if kind == "v3" else caliper.RecorderV21)(r, root, fps=30)
    for ep, n in enumerate([5, 7, 3]):
        rec.start_episode(f"task {ep}")
        for k in range(n):
            rec.append([ep + 0.01 * k] * 6, [0.0] * 6, k / 30)
        if ep < 2:
            rec.finalize_episode()
    os._exit(3)  # die with the third take open: no close(), no destructor
    """
)


def _crash(kind: str, root: pathlib.Path) -> None:
    out = subprocess.run(
        [sys.executable, "-c", CHILD, kind, str(root), URDF],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 3, out.stderr


def _check_episodes(reader) -> None:
    assert reader.total_episodes == len(LENGTHS)
    for ep, n in enumerate(LENGTHS):
        states, _, ts = reader.read_episode(ep)
        assert len(states) == n
        assert states[0][0] == pytest.approx(ep)
        assert ts[-1] == pytest.approx((n - 1) / 30, abs=1e-6)


def test_v3_recorder_crash_keeps_every_finalized_episode(tmp_path):
    root = tmp_path / "crashed_v3"
    _crash("v3", root)
    _check_episodes(caliper.DatasetReaderV3.open(str(root)))
    assert not list(root.rglob("*.partial"))


def test_v3_recorder_refuses_a_crashed_folder(tmp_path):
    root = tmp_path / "crashed_v3"
    _crash("v3", root)
    r = caliper.Robot.from_urdf(URDF)
    with pytest.raises(ValueError):
        caliper.RecorderV3(r, str(root), fps=30)


def test_v21_recorder_crash_keeps_every_finalized_episode(tmp_path):
    root = tmp_path / "crashed_v21"
    _crash("v21", root)
    _check_episodes(caliper.DatasetReader.open(str(root)))
    # per-episode rows are appended, never duplicated
    for f in ("episodes.jsonl", "episodes_stats.jsonl"):
        assert len((root / "meta" / f).read_text().splitlines()) == len(LENGTHS), f


def test_v21_meta_rows_match_episodes_after_close(tmp_path):
    r = caliper.Robot.from_urdf(URDF)
    root = tmp_path / "v21"
    rec = caliper.RecorderV21(r, str(root), fps=30)
    for ep in range(4):
        rec.start_episode(f"task {ep % 2}")
        for k in range(3):
            rec.append([0.0] * 6, [0.0] * 6, k / 30)
        rec.finalize_episode()
    rec.close()
    for f, n in (("episodes.jsonl", 4), ("episodes_stats.jsonl", 4), ("tasks.jsonl", 2)):
        assert len((root / "meta" / f).read_text().splitlines()) == n, f
    assert caliper.DatasetReader.open(str(root)).total_episodes == 4


def test_v3_bulk_opt_out_keeps_the_packed_layout(tmp_path):
    r = caliper.Robot.from_urdf(URDF)
    root = tmp_path / "bulk"
    rec = caliper.RecorderV3(r, str(root), fps=30, commit_every_episode=False)
    for ep in range(5):
        rec.start_episode("t")
        for k in range(3):
            rec.append([0.0] * 6, [0.0] * 6, k / 30)
        rec.finalize_episode()
    assert not (root / "meta" / "info.json").exists()  # nothing committed yet
    rec.close()
    assert [p.name for p in (root / "data").rglob("*.parquet")] == ["file-000.parquet"]
    assert caliper.DatasetReaderV3.open(str(root)).total_episodes == 5


@pytest.mark.parametrize("kind", ["v3", "v21"])
@pytest.mark.parametrize("bad", [0.1, 0.05], ids=["repeated", "backwards"])
def test_timestamps_must_increase_within_an_episode(tmp_path, kind, bad):
    r = caliper.Robot.from_urdf(URDF)
    cls = caliper.RecorderV3 if kind == "v3" else caliper.Recorder
    rec = cls(r, str(tmp_path / kind), fps=30)
    z = [0.0] * 6
    rec.start_episode("t")
    rec.append(z, z, 0.0)
    rec.append(z, z, 0.1)
    with pytest.raises(ValueError, match="increase"):
        rec.append(z, z, bad)
    rec.append(z, z, 0.2)
    rec.finalize_episode()
    rec.start_episode("t")
    rec.append(z, z, 0.0)  # every episode starts its own clock
    rec.finalize_episode()
    rec.close()


@pytest.mark.parametrize("t", [float("nan"), float("inf")])
def test_v21_recorder_rejects_non_finite_timestamps(tmp_path, t):
    r = caliper.Robot.from_urdf(URDF)
    rec = caliper.RecorderV21(r, str(tmp_path / "v21"), fps=30)
    rec.start_episode("t")
    with pytest.raises(ValueError, match="finite"):
        rec.append([0.0] * 6, [0.0] * 6, t)


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs a directory the process cannot write (POSIX, non-root)",
)
def test_v21_failed_write_keeps_the_episode_for_a_retry(tmp_path):
    r = caliper.Robot.from_urdf(URDF)
    root = tmp_path / "v21"
    rec = caliper.RecorderV21(r, str(root), fps=30)
    rec.start_episode("t")
    for k in range(4):
        rec.append([0.1 * k] * 6, [0.0] * 6, k / 30)
    os.chmod(root / "data", 0o500)  # the chunk dir cannot be created
    try:
        with pytest.raises(ValueError):
            rec.finalize_episode()
    finally:
        os.chmod(root / "data", 0o700)
    rec.finalize_episode()  # the same episode, nothing lost
    rec.close()
    states, _, _ = caliper.DatasetReader.open(str(root)).read_episode(0)
    assert len(states) == 4
