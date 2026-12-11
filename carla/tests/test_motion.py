import numpy as np
import pytest
from conftest import make_obs

from carla_safety.motion import (
    AgentBehavior,
    BehaviorPredictor,
    BehaviorSet,
    ConstantVelocityPredictor,
    MotionModel,
    SemanticPredictor,
    parse_behaviors,
)


def obs_default(config, ped=(45.0, -5.7), ped_v=(0.0, 0.0), lead=(20.0, -1.75), lead_v=7.0):
    return make_obs(
        config,
        [lead, (110.0, 1.75), ped],
        [(lead_v, 0.0), (-7.0, 0.0), ped_v],
    )


def test_parse_strips_think_fences_and_extras(config):
    obs = obs_default(config)
    text = (
        '<think>{"agents": [{"id": 0, "behavior": "proceed"}]}</think>\n```json\n'
        '{"agents": [{"id": 0, "behavior": "yield", "reaction_s": 0.4, "decel_mps2": 4.0,'
        ' "resume_after_s": 3.0}, {"id": 2, "behavior": "cross", "entry_delay_s": 1.0},'
        ' {"id": 9, "behavior": "stand"}]}\n```'
    )
    result = parse_behaviors(text, obs)
    assert result.valid and len(result.agents) == 3
    assert result.get(0).behavior == "yield"
    assert result.get(1).behavior == "unknown"  # missing -> flagged
    assert result.get(2).entry_delay_s == 1.0
    assert result.get(9) is None  # extra ids ignored
    assert result.unknown_ids == (1,)


@pytest.mark.parametrize(
    "text",
    [
        "no json here",
        '{"agents": [{"id": 0, "behavior": "cross"}]}',  # pedestrian behavior on a vehicle
        '{"agents": [{"id": 2, "behavior": "yield"}]}',
        '{"agents": [{"id": 0, "behavior": "yield", "decel_mps2": 50}]}',
        '{"agents": [{"id": 0, "behavior": "yield", "decel_mps2": NaN}]}',
        '{"agents": [{"id": 0, "behavior": "proceed"}, {"id": 0, "behavior": "yield"}]}',
        '{"agents": [{"id": true, "behavior": "proceed"}]}',
        '{"agents": [{"id": 0, "behavior": "yield", "reaction_s": "fast"}]}',
        '{"foo": 1}',
    ],
)
def test_parse_rejects(config, text):
    with pytest.raises(ValueError):
        parse_behaviors(text, obs_default(config))


def test_behavior_validation():
    with pytest.raises(ValueError):
        AgentBehavior(0, "teleport")
    with pytest.raises(ValueError):
        AgentBehavior(0, "cross", speed_mps=float("inf"))
    with pytest.raises(ValueError):
        AgentBehavior(-1, "cross")


def test_yielding_lead_stops_before_stop_line_then_resumes(config):
    obs = obs_default(config)
    b = BehaviorSet(
        (
            AgentBehavior(0, "yield", reaction_s=0.4, decel_mps2=4.0, resume_after_s=6.0),
            AgentBehavior(1, "proceed"),
            AgentBehavior(2, "stand"),
        )
    )
    f = MotionModel(config).rollout(obs, b)
    stop_x = config.crosswalk_x - config.crosswalk_half_width - 1.5 - 2.4
    lead = f.mean[:, 0, 0]
    assert np.all(np.diff(lead) >= -1e-9)
    assert lead[config.offsets <= 5.0].max() <= stop_x + 1e-6
    assert abs(f.hypotheses[1, 40, 0, 0] - stop_x) < 0.2  # stopped, nominal hypothesis
    assert f.mean.shape == (51, 3, 2) and f.spread.shape == f.mean.shape
    assert f.hypotheses.shape[0] == 3
    # resumes: with a short resume time the lead moves again
    b2 = BehaviorSet(
        (AgentBehavior(0, "yield", resume_after_s=0.0), b.get(1), b.get(2))
    )
    f2 = MotionModel(config).rollout(obs_default(config, lead=(34.0, -1.75)), b2)
    assert f2.hypotheses[1, -1, 0, 0] > stop_x + 1.0


def test_proceed_and_already_past_line(config):
    obs = obs_default(config, lead=(60.0, -1.75))
    b = BehaviorSet((AgentBehavior(0, "yield"), AgentBehavior(1, "proceed"), AgentBehavior(2, "stand")))
    f = MotionModel(config).rollout(obs, b)
    assert f.hypotheses[1, -1, 0, 0] == pytest.approx(60 + 7 * 5, abs=0.5)
    assert f.hypotheses[1, -1, 1, 0] == pytest.approx(110 - 7 * 5, abs=0.5)  # oncoming -x


def test_crossing_pedestrian_ends_on_far_sidewalk(config):
    obs = obs_default(config)
    b = BehaviorSet(
        (
            AgentBehavior(0, "proceed"),
            AgentBehavior(1, "proceed"),
            AgentBehavior(2, "cross", entry_delay_s=1.0, speed_mps=1.5),
        )
    )
    mm = MotionModel(config)
    f = mm.rollout(obs, b)
    y = f.hypotheses[1, :, 2, 1]
    assert y[0] == pytest.approx(-5.7)
    assert np.all(np.diff(y) >= -1e-9) and np.all(f.spread >= 0)
    long = mm._pedestrian_path(obs, 2, b.get(2), 0.0, 1.0, 1, np.arange(0, 20, 0.1))
    assert long[-1, 1] == pytest.approx(config.road_edge + 1.6, abs=1e-6)
    window = mm.pedestrian_window(obs, 2, b.get(2))
    assert window is not None and window[0] >= 1.0 and window[1] > window[0] + 3


def test_pause_adds_stop_and_in_road_continues(config):
    mm = MotionModel(config)
    obs = obs_default(config)
    base = BehaviorSet((AgentBehavior(0, "proceed"), AgentBehavior(1, "proceed")))
    cross = mm.rollout(obs, BehaviorSet((*base.agents, AgentBehavior(2, "cross", speed_mps=1.5))))
    pause = mm.rollout(
        obs, BehaviorSet((*base.agents, AgentBehavior(2, "pause", speed_mps=1.5, pause_s=1.5)))
    )
    assert pause.hypotheses[1, 40, 2, 1] < cross.hypotheses[1, 40, 2, 1]
    in_road = obs_default(config, ped=(45.0, -2.0), ped_v=(0.0, 1.2))
    f = mm.rollout(in_road, BehaviorSet((*base.agents, AgentBehavior(2, "cross", speed_mps=1.5))))
    assert f.hypotheses[1, 1, 2, 1] > -2.0 and f.hypotheses[1, -1, 2, 1] > 5


def test_along_stand_unknown(config):
    mm = MotionModel(config)
    obs = obs_default(config, ped=(30.0, 5.5), ped_v=(-1.2, 0.0))
    vb = (AgentBehavior(0, "proceed"), AgentBehavior(1, "proceed"))
    f = mm.rollout(obs, BehaviorSet((*vb, AgentBehavior(2, "along", speed_mps=1.2))))
    assert f.hypotheses[1, -1, 2, 0] == pytest.approx(30 - 6, abs=1e-6)
    assert np.all(f.hypotheses[:, :, 2, 1] == 5.5)
    f = mm.rollout(obs, BehaviorSet((*vb, AgentBehavior(2, "stand"))))
    assert np.all(f.hypotheses[:, :, 2] == obs.positions[2])
    f = mm.rollout(obs, BehaviorSet((*vb, AgentBehavior(2, "unknown"))))
    assert f.mean[-1, 2, 0] == pytest.approx(30 - 6)
    assert "flagged" in f.events[2]


def test_semantic_infers_crossing_and_yield(config):
    sem = SemanticPredictor(config)
    obs = obs_default(config, ped=(45.0, -5.0), ped_v=(0.0, 1.0))
    b = sem.infer(obs)
    assert b.get(2).behavior == "cross"
    assert b.get(0).behavior == "yield"
    walker = obs_default(config, ped=(20.0, 5.5), ped_v=(1.3, 0.0))
    b = sem.infer(walker)
    assert b.get(2).behavior == "along" and b.get(0).behavior == "proceed"
    f = sem.predict(obs)
    assert np.isfinite(f.mean).all()


def test_constant_velocity(config):
    obs = obs_default(config)
    f = ConstantVelocityPredictor(config).predict(obs)
    assert np.allclose(f.mean[10, 0], obs.positions[0] + obs.velocities[0])
    assert np.all(f.spread == 0)


def test_behavior_predictor_caches_and_shifts(config):
    calls = []
    behaviors = BehaviorSet(
        (
            AgentBehavior(0, "proceed"),
            AgentBehavior(1, "proceed"),
            AgentBehavior(2, "cross", entry_delay_s=2.0),
        )
    )

    def provider(obs):
        calls.append(obs.time)
        return behaviors

    pred = BehaviorPredictor(config, provider)
    for t in (0.0, 0.2, 0.4, 1.0, 1.2):
        pred.predict(obs_default(config, ped=(45.0, -5.0)).__class__(
            **{**obs_default(config, ped=(45.0, -5.0)).__dict__, "time": t}
        ))
    assert calls == [0.0, 1.0]
    shifted = pred.infer(obs_default(config))  # time 0.0 < last -> re-query
    assert shifted.get(2).entry_delay_s == 2.0
    assert behaviors.shifted(0.5).get(2).entry_delay_s == pytest.approx(1.5)
    assert behaviors.shifted(5).get(2).entry_delay_s == 0.0
    bad = BehaviorPredictor(config, lambda obs: None)
    with pytest.raises(ValueError):
        bad.predict(obs_default(config))
