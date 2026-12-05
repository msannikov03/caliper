"""D4: the legacy v2.1 writer warns; the v3.0 writer (`Recorder` since 0.3.0)
does not."""

import warnings
from pathlib import Path

import pytest

caliper = pytest.importorskip("caliper")

URDF = Path(__file__).resolve().parents[1] / "fixtures" / "robots" / "dyn_pendulum2.urdf"


def test_v21_recorder_warns_deprecation(tmp_path):
    robot = caliper.Robot.from_urdf(str(URDF))
    with pytest.warns(DeprecationWarning, match="caliper.Recorder"):
        caliper.RecorderV21(robot, str(tmp_path / "v21"), 30)


def test_v3_recorder_does_not_warn(tmp_path):
    robot = caliper.Robot.from_urdf(str(URDF))
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        caliper.RecorderV3(robot, str(tmp_path / "v3"), 30)
        caliper.Recorder(robot, str(tmp_path / "v3b"), 30)


def test_recorder_is_the_v3_writer():
    assert caliper.Recorder is caliper.RecorderV3
    assert "RecorderV21" in caliper.__all__
