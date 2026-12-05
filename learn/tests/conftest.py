import pytest

caliper = pytest.importorskip("caliper")
from caliper_learn.collect import collect_demos  # noqa: E402


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory):
    """A small deterministic planner dataset (collide_arm) shared across tests."""
    d = tmp_path_factory.mktemp("ds")
    return collect_demos(str(d), n_episodes=4, seed0=0, fps=50)


@pytest.fixture(scope="session")
def offscreen_gl():
    """Skip a rendering test where no offscreen OpenGL context can be made
    (headless CI VMs fail with CGL "invalid pixel format"); all the non-render
    MuJoCo tests still run there. With `-rs` the reason shows in the log."""
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
    try:
        r = mujoco.Renderer(m, 8, 8)
    except Exception as e:  # CGLError / GLError / FatalError, per platform
        pytest.skip(f"no offscreen OpenGL on this machine: {type(e).__name__}: {e}")
    getattr(r, "close", lambda: None)()
