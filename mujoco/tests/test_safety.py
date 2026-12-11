from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pred_safety_autdrive.code_as_world import parse_events
from pred_safety_autdrive.config import HALF_SIZES, Config
from pred_safety_autdrive.conformal import Calibration, conformal_quantile, fit
from pred_safety_autdrive.gatekeeper import Gatekeeper, rollout, verify
from pred_safety_autdrive.prediction import ConstantVelocityPredictor, SemanticPredictor
from pred_safety_autdrive.simulation import Simulation, run
from pred_safety_autdrive.types import EgoState, Tube
from pred_safety_autdrive.world import Episode, TrafficWorld


def clear_tube(config, lead_x=100, issued=0):
    centers = np.tile([[lead_x, -1.8], [43, 8], [94, 1.8]], (len(config.offsets), 1, 1))
    return Tube(
        issued, config.offsets, centers, np.broadcast_to(HALF_SIZES, centers.shape).copy(), "test"
    )


def test_finite_sample_quantile_and_infinite_atom():
    assert conformal_quantile(np.arange(19), 0.05) == 18
    assert np.isinf(conformal_quantile(np.arange(18), 0.05))
    assert np.isinf(conformal_quantile([1] * 18 + [np.inf], 0.05))
    with pytest.raises(ValueError):
        conformal_quantile([np.nan], 0.05)


def test_disjoint_episodes_required():
    c = Config()
    with pytest.raises(ValueError, match="disjoint"):
        fit(c, SemanticPredictor(c), [100], [100])


def test_semantics_predict_causal_lead_braking():
    c = Config()
    obs = TrafficWorld(Episode.sample(7, "cross"), c).observe(0)
    semantic = SemanticPredictor(c).predict(obs)
    cv = ConstantVelocityPredictor(c).predict(obs)
    assert semantic.mean[30, 0, 0] < cv.mean[30, 0, 0] - 4
    assert np.any(semantic.spread[:, 1, 1] > 0)
    assert not hasattr(obs, "episode")
    assert not hasattr(obs, "seed")


def test_complete_braking_suffix_not_just_prefix():
    c, ego = Config(), EgoState(0, 8)
    tube = clear_tube(c, lead_x=17)
    assert verify(rollout(ego, 0, 0, c), tube, 0, ego, c)[0]
    # Ego initially has 12+ meters of free space, but cannot commit 1.8 s then brake.
    assert not verify(rollout(ego, 0, 1.8, c), tube, 0, ego, c)[0]


def test_terminal_stop_must_not_occupy_crosswalk():
    c, ego = Config(), EgoState(43, 0)
    valid, reason = verify(rollout(ego, 0, 0, c), clear_tube(c), 0, ego, c)
    assert not valid and "crosswalk" in reason


def test_stale_forecast_and_tracking_error_rejected():
    c, ego = Config(), EgoState(0, 8)
    plan = rollout(ego, 0, 0, c)
    tube = clear_tube(c)
    assert not verify(
        plan,
        replace(
            tube,
            offsets=tube.offsets[:-1],
            centers=tube.centers[:-1],
            half_sizes=tube.half_sizes[:-1],
        ),
        0,
        ego,
        c,
    )[0]
    assert not verify(plan, tube, 0, replace(ego, x=2), c)[0]


def test_nonfinite_occupancy_is_not_certified():
    c, ego = Config(), EgoState(0, 8)
    tube = clear_tube(c)
    bad = replace(tube, half_sizes=np.full_like(tube.half_sizes, np.inf))
    assert not verify(rollout(ego, 0, 0, c), bad, 0, ego, c)[0]


def test_mujoco_force_dynamics_match_backup_rollout():
    c = Config()
    sim = Simulation(Episode.sample(7), c)
    plan = rollout(sim.ego, 0, 0.6, c)
    for i in range(125):
        sim.step(plan.accelerations[i])
        assert sim.ego.x == pytest.approx(plan.xs[i + 1], abs=1e-8)
        assert sim.ego.speed == pytest.approx(plan.speeds[i + 1], abs=1e-8)


def test_old_commitment_is_retained_on_new_wider_forecast():
    c = Config()
    world = TrafficWorld(Episode.sample(7), c)
    obs = world.observe(0)

    class Predictor:
        def predict(self, observation):
            return observation.time

    class Calibrator:
        def tube(self, when, config):
            tube = clear_tube(config, issued=when)
            if when:
                return replace(tube, half_sizes=np.full_like(tube.half_sizes, 1000))
            return tube

    gate = Gatekeeper(c, Predictor(), Calibrator())
    first = gate.decide(EgoState(0, 8), obs)
    assert first.status == "COMMIT"
    old = first.plan
    state = EgoState(
        float(np.interp(0.2, old.times, old.xs)), float(np.interp(0.2, old.times, old.speeds))
    )
    # New observations are still consistent with the original certificate.
    obs = replace(world.observe(0.2), positions=np.array([[100, -1.8], [43, 8], [94, 1.8]]))
    second = gate.decide(state, obs)
    assert second.status == "RETAIN_BACKUP"
    assert second.plan is old


def test_strict_model_event_output():
    event = parse_events(
        '{"behavior":"cross","entry_delay":1,"walking_speed":1.4,"lead_reaction":0.3,"lead_deceleration":4,"pause_seconds":0}'
    )
    assert event.behavior == "cross"
    for invalid in ["print(1)", "{}", '{"behavior":"teleport"}']:
        with pytest.raises((ValueError, TypeError)):
            parse_events(invalid)
    import json

    from pred_safety_autdrive.prediction import event_schema

    for invalid in ["1.4", None, [1.4], True]:
        payload = event_schema()
        payload["walking_speed"] = invalid
        with pytest.raises(ValueError, match="Invalid semantic parameter"):
            parse_events(json.dumps(payload))


@pytest.mark.parametrize("mode", ["cross", "sidewalk", "pause"])
def test_end_to_end_driving(mode):
    c = Config()
    predictor = SemanticPredictor(c)
    path = Path(__file__).parents[1] / "data/semantic.npz"
    calibration = Calibration.load(path, c, predictor)
    result = run(Episode.sample(7, mode), c, predictor, calibration)
    assert not result["collision"]
    assert result["goal_reached"]
    assert not result["certificate_lost"]


def test_pipeline_mismatch_is_rejected():
    c = Config()
    path = Path(__file__).parents[1] / "data/semantic.npz"
    with pytest.raises(ValueError, match="does not match"):
        Calibration.load(path, c, ConstantVelocityPredictor(c))


def test_invalid_prediction_retains_still_valid_commitment():
    c = Config()

    class Predictor:
        def predict(self, observation):
            if observation.time > 0:
                raise ValueError("invalid model output")
            return observation.time

    class Calibrator:
        def tube(self, when, config):
            return clear_tube(config, issued=when)

    world = TrafficWorld(Episode.sample(7), c)
    gate = Gatekeeper(c, Predictor(), Calibrator())
    first = gate.decide(EgoState(0, 8), world.observe(0))
    state = EgoState(
        float(np.interp(0.2, first.plan.times, first.plan.xs)),
        float(np.interp(0.2, first.plan.times, first.plan.speeds)),
    )
    obs = replace(world.observe(0.2), positions=np.array([[100, -1.8], [43, 8], [94, 1.8]]))
    assert gate.decide(state, obs).status == "RETAIN_BACKUP"


def test_no_reverse_support_does_not_place_lead_behind_current_position():
    c = Config()
    p = SemanticPredictor(c)
    record = Calibration.load(Path(__file__).parents[1] / "data/semantic.npz", c, p)
    obs = TrafficWorld(Episode.sample(7, "cross"), c).observe(0)
    tube = record.tube(p.predict(obs), c)
    lower = tube.centers[:, 0, 0] - tube.half_sizes[:, 0, 0]
    assert np.all(lower >= lower[0] - 1e-8)


def test_infinite_quantile_produces_unbounded_occupancy():
    c = Config()
    p = SemanticPredictor(c)
    record = Calibration.load(Path(__file__).parents[1] / "data/semantic.npz", c, p)
    record.q = np.inf
    obs = TrafficWorld(Episode.sample(7), c).observe(0)
    tube = record.tube(p.predict(obs), c)
    assert np.isinf(tube.half_sizes).all()
    assert np.isfinite(tube.centers).all()


def test_pss_style_episode_score_is_joint_euclidean_maximum():
    from pred_safety_autdrive.conformal import episode_score

    errors = np.zeros((2, 3, 2, 2))
    errors[0, 1, 0] = [3, 4]
    errors[1, 0, 1] = [0, 2]
    assert episode_score(errors, np.ones_like(errors)) == 5


def test_verified_terminal_hold_survives_forecast_expiry():
    c = Config()

    class Predictor:
        def predict(self, obs):
            raise ValueError("model unavailable")

    class Calibrator:
        def tube(self, forecast, config):
            return forecast

    gate = Gatekeeper(c, Predictor(), Calibrator())
    plan = rollout(EgoState(0, 8), 0, 0, c)
    tube = clear_tube(c)
    assert verify(plan, tube, 0, EgoState(0, 8), c)[0]
    gate.committed, gate.committed_tube = plan, tube
    obs = replace(
        TrafficWorld(Episode.sample(7), c).observe(6),
        positions=np.array([[100, -1.8], [43, 8], [94, 1.8]]),
    )
    decision = gate.decide(EgoState(plan.xs[-1], 0), obs)
    assert decision.status == "HOLD_TERMINAL"
    assert decision.certified and decision.action == 0
    assert decision.tube is None  # no expired forecast is shifted or extrapolated


def test_scenario_trajectories_obey_between_sample_speed_contract():
    from pred_safety_autdrive.config import AGENT_SPEED_BOUNDS

    c = Config()
    for mode in ["cross", "sidewalk", "pause"]:
        world = TrafficWorld(Episode.sample(17, mode), c)
        positions = world.positions(np.arange(0, 27.001, 0.01))
        velocities = np.abs(np.diff(positions, axis=0) / 0.01)
        assert np.all(velocities <= AGENT_SPEED_BOUNDS + 1e-8)


def test_map_support_prevents_impossible_cross_lane_occupancy():
    c, ego = Config(), EgoState(0, 8)
    tube = clear_tube(c)
    tube.half_sizes[:, 1:] = 200
    # Even a huge CP box cannot move opposing traffic into this lane or put a
    # road-crossing pedestrian upstream of the known crosswalk corridor.
    assert verify(rollout(ego, 0, 0, c), tube, 0, ego, c)[0]
    # The same broad pedestrian uncertainty still blocks the actual crossing.
    crossing_ego = EgoState(39, 0)
    assert not verify(rollout(crossing_ego, 0, 0, c), tube, 0, crossing_ego, c)[0]


def test_pedestrian_no_return_support_keeps_a_cleared_lane_clear():
    c, ego = Config(), EgoState(32, 8)
    tube = clear_tube(c)
    tube.half_sizes[1:, 1, 1] = 200
    assert verify(rollout(ego, 0, 3, c), tube, 0, ego, c)[0]
