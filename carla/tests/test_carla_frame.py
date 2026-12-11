"""Road-frame <-> CARLA transform tests (pure math; plus a live read-back check when a CARLA
server is reachable and no recording is using it: set CARLA_LIVE_TESTS=1)."""

import math
import os

import numpy as np
import pytest

from carla_safety.carla_road import RoadFrame


def make_frame(yaw_deg, origin=(100.0, -50.0, 3.0)):
    return RoadFrame("test", np.array(origin), yaw_deg, 3.5, {})


@pytest.mark.parametrize("yaw", [0.0, 40.5, -139.4, 90.0, 180.0])
def test_roundtrip(yaw):
    f = make_frame(yaw)
    x, y = np.array([0.0, 12.5, -7.0]), np.array([-1.75, 1.75, 4.0])
    X, Y = f.to_world_xy(x, y)
    rx, ry = f.to_road_xy(X, Y)
    assert np.allclose(rx, x) and np.allclose(ry, y)


def test_left_handedness():
    f = make_frame(0.0, origin=(0.0, 0.0, 0.0))
    X, Y = f.to_world_xy(0.0, 1.0)  # +y (left of the road) must be -Y in CARLA (Y is right)
    assert math.isclose(float(X), 0.0, abs_tol=1e-9) and math.isclose(float(Y), -1.0)
    f = make_frame(90.0, origin=(0.0, 0.0, 0.0))  # road +x points along CARLA +Y; left is +X
    X, Y = f.to_world_xy(0.0, 1.0)
    assert math.isclose(float(X), 1.0, abs_tol=1e-9) and math.isclose(float(Y), 0.0, abs_tol=1e-9)


def test_yaw_conversion():
    f = make_frame(30.0)
    assert math.isclose(float(f.to_world_yaw_deg(0.0)), 30.0)
    assert math.isclose(float(f.to_world_yaw_deg(math.pi / 2)), -60.0)  # turn left = CARLA yaw down
    assert math.isclose(float(f.to_road_yaw(f.to_world_yaw_deg(0.3))), 0.3)
    assert math.isclose(float(f.to_road_yaw(30.0 + 180.0)), -math.pi) or math.isclose(
        float(f.to_road_yaw(30.0 + 180.0)), math.pi)


@pytest.mark.skipif(not os.environ.get("CARLA_LIVE_TESTS"), reason="needs an idle CARLA server")
def test_live_readback():
    import carla

    from carla_safety.carla_env import CarlaScene
    from carla_safety.config import Config
    from carla_safety.scenario import sample_episode

    cfg = Config()
    ep = sample_episode(1000, cfg)
    client = carla.Client("localhost", 2000)
    client.set_timeout(120.0)
    with CarlaScene(client, cfg, ep, camera=False) as sc:
        f = sc.begin()
        assert np.abs(f.positions - sc.script_pos[0]).max() < 0.05
        for k in range(1, 40):
            f = sc.step(ego_x=ep.ego_speed * k * cfg.sim_dt)
            assert np.abs(f.positions - sc.script_pos[k]).max() < 0.1
        assert abs(f.ego[0] - ep.ego_speed * 39 * cfg.sim_dt) < 0.01
        assert abs(f.ego[1] - cfg.lane_y) < 0.01
