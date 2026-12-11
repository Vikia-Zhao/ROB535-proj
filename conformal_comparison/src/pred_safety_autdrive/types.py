from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Observation:
    """Public tracking interface: no future samples, scenario seed, or hidden intent."""

    time: float
    positions: np.ndarray  # agent, xy
    velocities: np.ndarray
    history_times: np.ndarray
    history_positions: np.ndarray


@dataclass(frozen=True)
class Forecast:
    issued_at: float
    offsets: np.ndarray
    mean: np.ndarray  # horizon, agent, xy
    spread: np.ndarray
    event: str
    hypotheses: np.ndarray  # mode, horizon, agent, xy


@dataclass(frozen=True)
class Tube:
    issued_at: float
    offsets: np.ndarray
    centers: np.ndarray
    half_sizes: np.ndarray
    event: str

    @property
    def times(self):
        return self.issued_at + self.offsets


@dataclass(frozen=True)
class EgoState:
    x: float
    speed: float
    y: float = -1.8
    yaw: float = 0.0


@dataclass(frozen=True)
class Plan:
    issued_at: float
    times: np.ndarray
    xs: np.ndarray
    speeds: np.ndarray
    accelerations: np.ndarray
    prefix: float

    def acceleration_at(self, time):
        index = np.searchsorted(self.times, time + 1e-7, side="right") - 1
        if index >= len(self.accelerations):
            return 0.0
        return float(self.accelerations[max(0, index)])


@dataclass(frozen=True)
class Decision:
    action: float
    status: str
    plan: Plan
    tube: Tube | None
    prefix: float
    reason: str
    certified: bool
