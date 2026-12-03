"""The demonstration modes must cause physically different traffic situations."""

from dataclasses import asdict

import numpy as np

from pred_safety_autdrive.config import Config
from pred_safety_autdrive.world import Episode, TrafficWorld


def test_three_modes_share_initial_conditions_but_different_motion():
    config = Config()
    episodes = {mode: Episode.sample(12000, mode) for mode in ("cross", "pause", "sidewalk")}
    initial = [
        {k: v for k, v in asdict(e).items() if k not in ("mode", "pause_duration")}
        for e in episodes.values()
    ]
    assert initial[0] == initial[1] == initial[2]
    worlds = {mode: TrafficWorld(e, config) for mode, e in episodes.items()}
    times = np.arange(0, config.duration + config.dt, config.dt)
    crossing, paused, sidewalk = [worlds[mode].positions(times) for mode in episodes]
    # Crossers reach the opposite sidewalk. The benign pedestrian stays off-road.
    assert crossing[-1, 1, 1] > 3.6 and paused[-1, 1, 1] > 3.6
    assert np.all(sidewalk[:, 1, 1] < -3.6)
    np.testing.assert_allclose(
        np.diff(sidewalk[:, 0, 0]) / config.dt, episodes["sidewalk"].lead_speed
    )
    # The pause occurs at y=-1.5, within the ego lane, and delays the crossing.
    in_lane = np.isclose(paused[:, 1, 1], -1.5)
    assert config.dt * in_lane.sum() >= episodes["pause"].pause_duration - config.dt
    assert np.any(crossing[:, 1, 1] > paused[:, 1, 1] + 0.5)
    for world in worlds.values():
        observation = world.observe(0)
        assert not hasattr(observation, "mode")
        assert not hasattr(observation, "episode")
