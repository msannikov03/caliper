"""D4: the legacy v2.1 Recorder warns; the v3.0 writer does not."""

import warnings
from pathlib import Path

import pytest

caliper = pytest.importorskip("caliper")

URDF = Path(__file__).resolve().parents[1] / "fixtures" / "robots" / "dyn_pendulum2.urdf"


def test_v21_recorder_warns_deprecation(tmp_path):
    robot = caliper.Robot.from_urdf(str(URDF))
    with pytest.warns(DeprecationWarning, match="RecorderV3"):
        caliper.Recorder(robot, str(tmp_path / "v21"), 30)


def test_v3_recorder_does_not_warn(tmp_path):
    robot = caliper.Robot.from_urdf(str(URDF))
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        caliper.RecorderV3(robot, str(tmp_path / "v3"), 30)
