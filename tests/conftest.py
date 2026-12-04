import numpy as np
import pytest

from carla_safety.config import HALF_SIZES, AgentSpec, Config
from carla_safety.types import Observation


@pytest.fixture(scope="session")
def config():
    return Config()


def make_specs(n_ped=1):
    specs = [
        AgentSpec(0, "vehicle", "lead", tuple(HALF_SIZES["vehicle"])),
        AgentSpec(1, "vehicle", "oncoming", tuple(HALF_SIZES["vehicle"])),
    ]
    for j in range(n_ped):
        specs.append(AgentSpec(2 + j, "pedestrian", "pedestrian", tuple(HALF_SIZES["pedestrian"])))
    return tuple(specs)


def make_obs(config, positions, velocities, time=0.0, ego=(0.0, 8.0)):
    """Observation with constant-velocity history."""
    positions = np.asarray(positions, dtype=float)
    velocities = np.asarray(velocities, dtype=float)
    offsets = config.history_offsets
    hist = positions[None] + offsets[:, None, None] * velocities[None]
    return Observation(
        time=time,
        agents=make_specs(len(positions) - 2),
        positions=positions,
        velocities=velocities,
        history_times=time + offsets,
        history_positions=hist,
        ego_position=np.array([ego[0], config.lane_y]),
        ego_speed=ego[1],
    )
