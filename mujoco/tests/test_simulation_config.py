from dataclasses import replace

import mujoco
import numpy as np
import pytest

from pred_safety_autdrive.config import Config
from pred_safety_autdrive.gatekeeper import rollout
from pred_safety_autdrive.simulation import Simulation, run
from pred_safety_autdrive.world import Episode


@pytest.mark.parametrize("brake,max_accel", [(8.0, 3.0), (3.5, 1.0)])
def test_configured_actuator_limits_match_full_rollout(brake, max_accel):
    config = Config(brake=brake, max_accel=max_accel, desired_speed=12.0)
    sim = Simulation(Episode.sample(7), config)
    plan = rollout(sim.ego, 0.0, 0.2, config)
    np.testing.assert_allclose(sim.model.actuator_ctrlrange[0], [-brake, max_accel])
    assert plan.accelerations[0] == max_accel
    for k, acceleration in enumerate(plan.accelerations):
        sim.step(acceleration)
        assert sim.ego.x == pytest.approx(plan.xs[k + 1], abs=1e-8)
        assert sim.ego.speed == pytest.approx(plan.speeds[k + 1], abs=1e-8)


@pytest.mark.parametrize(
    "field,value",
    [
        ("lane_y", -2.0),
        ("crosswalk_x", 44.0),
        ("crosswalk_half_width", 2.0),
        ("ego_half_length", 2.4),
        ("ego_half_width", 1.0),
    ],
)
def test_geometry_must_match_fixed_scene(field, value):
    config = replace(Config(), **{field: value})
    with pytest.raises(ValueError, match=field):
        Simulation(Episode.sample(7), config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("brake", 0.0),
        ("brake", -1.0),
        ("brake", np.nan),
        ("brake", np.inf),
        ("max_accel", -1.0),
        ("max_accel", np.nan),
        ("max_accel", np.inf),
    ],
)
def test_invalid_actuator_limits_are_rejected(field, value):
    config = replace(Config(), **{field: value})
    with pytest.raises(ValueError, match=field):
        Simulation(Episode.sample(7), config)


def test_exported_scene_retains_configured_actuator_limits(tmp_path):
    config = Config(brake=8.0, max_accel=3.0)
    run(Episode.sample(7), config, controller="nominal", output=tmp_path)
    model = mujoco.MjModel.from_xml_path(str(tmp_path / "scene.xml"))
    np.testing.assert_allclose(model.actuator_ctrlrange[0], [-8.0, 3.0])
