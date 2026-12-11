import numpy as np
import pytest
from conftest import make_obs

from carla_safety import conformal
from carla_safety.gatekeeper import Gatekeeper, rollout, verify
from carla_safety.motion import (
    AgentBehavior,
    BehaviorPredictor,
    BehaviorSet,
)
from carla_safety.types import EgoState


def small_calibration(config, q=1.0):
    n = len(conformal.issue_indices(config))
    scales = np.full((n, len(config.offsets), 3, 2), 0.1)
    return conformal.Calibration(scales, q, {"pipeline_digest": "test"})


def predictor(config, behaviors):
    return BehaviorPredictor(config, lambda obs: behaviors)


def behaviors(ped="stand"):
    return BehaviorSet(
        (AgentBehavior(0, "proceed"), AgentBehavior(1, "proceed"), AgentBehavior(2, ped))
    )


def test_rollout_stops_and_is_monotone(config):
    plan = rollout(EgoState(0.0, 8.0, config.lane_y), 0.0, 1.0, config)
    assert plan.speeds[-1] == 0.0 and np.all(np.diff(plan.xs) >= 0)
    full = rollout(EgoState(0.0, 8.0, config.lane_y), 0.0, 0.0, config)
    assert full.xs[-1] == pytest.approx(8.0**2 / (2 * config.brake), abs=0.3)


def test_clear_road_commits_longest_prefix(config):
    obs = make_obs(config, [(70.0, -1.75), (120.0, 1.75), (20.0, 6.0)], [(7, 0), (-7, 0), (0, 0)])
    gk = Gatekeeper(config, predictor(config, behaviors()), small_calibration(config))
    d = gk.decide(EgoState(0.0, 8.0, config.lane_y), obs)
    assert d.status == "COMMIT" and d.prefix == 3.0 and d.certified


def test_blocked_crosswalk_only_short_prefix_then_brake(config):
    # a stationary pedestrian standing in the ego lane inside the crosswalk
    def obs_at(x, speed):
        return make_obs(
            config,
            [(120.0, -1.75), (125.0, 1.75), (config.crosswalk_x, -1.75)],
            [(7, 0), (-7, 0), (0, 0)],
            ego=(x, speed),
        )

    gk = Gatekeeper(config, predictor(config, behaviors()), small_calibration(config))
    d = gk.decide(EgoState(20.0, 8.0, config.lane_y), obs_at(20.0, 8.0))
    assert d.status == "COMMIT" and d.prefix < 3.0  # longest prefix does not pass
    # too close to stop before the pedestrian: nothing certifies, we brake hard
    gk = Gatekeeper(config, predictor(config, behaviors()), small_calibration(config))
    d = gk.decide(EgoState(36.0, 8.0, config.lane_y), obs_at(36.0, 8.0))
    assert d.status == "EMERGENCY_UNCERTIFIED" and not d.certified
    assert d.plan.acceleration_at(0.0) == pytest.approx(-config.brake)


def test_terminal_stop_not_in_crosswalk_or_ahead_of_lead(config):
    obs = make_obs(config, [(70.0, -1.75), (120.0, 1.75), (20.0, 6.0)], [(0, 0), (-7, 0), (0, 0)])
    pred = predictor(config, behaviors())
    tube = small_calibration(config).tube(pred.predict(obs), obs.agents, config)
    ego = EgoState(0.0, 8.0, config.lane_y)
    ok, _ = verify(rollout(ego, 0.0, 1.0, config), tube, 0.0, ego, obs.agents, config)
    assert ok
    ego2 = EgoState(43.0, 0.0, config.lane_y)  # stopped on the crosswalk
    ok, why = verify(rollout(ego2, 0.0, 0.0, config), tube, 0.0, ego2, obs.agents, config)
    assert not ok and "crosswalk" in why
    lead_close = make_obs(
        config, [(11.0, -1.75), (120.0, 1.75), (20.0, 6.0)], [(0, 0), (-7, 0), (0, 0)]
    )
    stopped_lead = BehaviorSet(
        (AgentBehavior(0, "yield", resume_after_s=20.0), AgentBehavior(1, "proceed"),
         AgentBehavior(2, "stand"))
    )
    pred = predictor(config, stopped_lead)
    tube = small_calibration(config).tube(pred.predict(lead_close), lead_close.agents, config)
    ego3 = EgoState(0.0, 8.0, config.lane_y)
    ok, why = verify(rollout(ego3, 0.0, 0.0, config), tube, 0.0, ego3, lead_close.agents, config)
    assert not ok


def test_retain_and_hold(config):
    obs0 = make_obs(config, [(70.0, -1.75), (120.0, 1.75), (20.0, 6.0)], [(7, 0), (-7, 0), (0, 0)])
    gk = Gatekeeper(config, predictor(config, behaviors()), small_calibration(config))
    d0 = gk.decide(EgoState(0.0, 8.0, config.lane_y), obs0)
    assert d0.status == "COMMIT"
    # a forecast failure at the next step keeps the committed backup
    gk.predictor = BehaviorPredictor(config, lambda obs: None)
    plan = d0.plan
    ego = EgoState(plan.x_at(0.2), plan.speed_at(0.2), config.lane_y)
    obs1 = make_obs(
        config, [(71.4, -1.75), (118.6, 1.75), (20.0, 6.0)], [(7, 0), (-7, 0), (0, 0)], time=0.2
    )
    d1 = gk.decide(ego, obs1)
    assert d1.status == "RETAIN_BACKUP" and d1.certified
    # far past the committed horizon the vehicle is stopped at the terminal state: hold
    tx = plan.xs[-1]
    obs2 = make_obs(
        config, [(106.0, -1.75), (100.0, 1.75), (20.0, 6.0)], [(7, 0), (-7, 0), (0, 0)], time=6.0
    )
    d2 = gk.decide(EgoState(tx, 0.0, config.lane_y), obs2)
    assert d2.status == "HOLD_TERMINAL" and d2.certified
    # no commitment at all and no forecast -> uncertified emergency brake
    fresh = Gatekeeper(config, BehaviorPredictor(config, lambda obs: None), small_calibration(config))
    d3 = fresh.decide(EgoState(0.0, 8.0, config.lane_y), obs0)
    assert d3.status == "EMERGENCY_UNCERTIFIED" and not d3.certified
