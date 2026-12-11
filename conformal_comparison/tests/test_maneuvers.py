import numpy as np
import pytest

from pred_safety_autdrive.conformal import conformal_quantile
from pred_safety_autdrive.maneuvers.control import action, integrate, terminal
from pred_safety_autdrive.maneuvers.prediction import parse_events
from pred_safety_autdrive.maneuvers.world import KINDS, Config, Simulation, World


@pytest.mark.parametrize("kind", KINDS)
def test_planar_rollout_matches_mujoco(kind):
    sim = Simulation(World(kind, 900, Config()))
    expected = sim.state
    # Exercise lateral acceleration, braking, heading and countersteering.
    for i in range(180):
        command = action(expected, 2.25 if i < 90 else -2.25, 4.0, 0.02, nominal=True)
        expected = integrate(expected, command, 0.02)
        sim.step(command)
        np.testing.assert_allclose(sim.state, expected, atol=1e-10)


def test_families_have_different_routes():
    intersection, merge, passing = [World(k, 900, Config()) for k in KINDS]
    assert np.all(intersection.directions[:, 1] == 1)
    assert merge.speeds[0] == 0 and merge.directions[1, 0] == 1
    assert passing.speeds[0] > 0 and passing.directions[1, 0] == -1


def test_stopping_ahead_after_passing_is_not_invariant():
    lower = np.array([[15.0, -3.11], [40.0, 1.39]])
    upper = np.array([[19.3, -1.39], [44.3, 3.11]])
    stopped = np.array([30.0, -2.25, 0.0, 0.0, 0.0, 0.0])
    cruising = stopped.copy()
    cruising[3] = 4.0
    assert not terminal(stopped, lower, upper, "overtaking", "stop_right", 0.45)
    assert terminal(cruising, lower, upper, "overtaking", "cruise_right", 0.45)
    stopped[1] = 2.25
    assert not terminal(stopped, lower, upper, "overtaking", "stop_left", 0.45)


def test_target_lane_stop_requires_passing_car_ahead():
    lower = np.array([[33.0, -3.11], [-20.0, 1.39]])
    upper = lower + [4.3, 1.72]
    state = np.array([15.0, 2.25, 0.0, 0.0, 0.0, 0.0])
    assert not terminal(state, lower, upper, "lane_change", "stop_left", 0.45)
    lower[1, 0], upper[1, 0] = 30.0, 34.3
    assert terminal(state, lower, upper, "lane_change", "stop_left", 0.45)


def test_conformal_small_sample_and_invalid_vlm():
    assert np.isinf(conformal_quantile(np.ones(18), 0.05))
    assert conformal_quantile(np.arange(19.0), 0.05) == 18
    with pytest.raises(ValueError):
        parse_events(
            '{"actors": [{"action":"continue", "target_speed":100, "delay":0}, {"action":"continue", "target_speed":8, "delay":0}]}',
            [3.5, 10],
        )


def test_swept_verifier_rejects_conflicting_traffic():
    from pred_safety_autdrive.maneuvers.control import Plan, verify
    from pred_safety_autdrive.types import Tube

    c = Config()
    world = World("lane_change", 900, c)
    states = np.tile([10.0, -2.25, 0.0, 0.0, 0.0, 0.0], (401, 1))
    plan = Plan(0.0, states, np.zeros((400, 3)), c.dt, 0.0, "stop_right")
    centers = np.tile([[35.0, -2.25], [70.0, 2.25]], (41, 1, 1))
    half = np.tile(world.half_sizes, (41, 1, 1))
    tube = Tube(0.0, c.offsets, centers, half, "test")
    assert verify(plan, tube, world, c)
    # The other actor enters our footprint at a forecast knot, then leaves.
    tube.centers[10, 1] = [10.0, -2.25]
    assert not verify(plan, tube, world, c)


def test_invalid_forecast_cannot_create_certificate():
    from pred_safety_autdrive.maneuvers.control import Gatekeeper

    class InvalidPredictor:
        def predict(self, obs):
            raise ValueError("Malformed model answer")

    world = World("intersection", 900, Config())
    gate = Gatekeeper(world, InvalidPredictor(), None)
    plan, _, status, certified = gate.decide(Simulation(world).state, world.observe(0.0))
    assert status == "EMERGENCY_UNCERTIFIED" and not certified
    assert gate.saved is None
    assert plan.actions[0, 0] < 0


def test_semantic_brake_cannot_accelerate_actor():
    from pred_safety_autdrive.maneuvers.prediction import forecast

    world = World("intersection", 900, Config())
    obs = world.observe(0.0)
    events = [{"action": "brake", "target_speed": 9.0, "delay": 0.0} for _ in range(2)]
    prediction = forecast(obs, world.config, world.kind, events)
    speeds = np.sum(obs.velocities * world.directions, axis=-1)
    displacement = prediction.hypotheses[-1, -1, :, 1] - obs.positions[:, 1]
    assert np.all(displacement <= speeds * world.config.horizon + 1e-8)


def test_overtaking_goal_requires_a_pass_and_return():
    from pred_safety_autdrive.maneuvers.experiment import completed

    world = World("overtaking", 900, Config())
    state = np.array([100.0, -2.25, 0.0, 8.0, 0.0, 0.0])
    assert not completed(world, state, 10.0, False)
    assert completed(world, state, 10.0, True)
    state[1] = 2.25
    assert not completed(world, state, 10.0, True)
    state[1] = -2.25
    assert not completed(world, state, 40.0, True)
