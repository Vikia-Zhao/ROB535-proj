"""Data passed between pipeline stages. Predictors only ever see `Observation`."""

from dataclasses import dataclass

import numpy as np

from .config import AgentSpec


@dataclass(frozen=True)
class Observation:
    """Public tracking interface (road frame): no future samples or hidden intent."""

    time: float
    agents: tuple[AgentSpec, ...]
    positions: np.ndarray  # (N, 2)
    velocities: np.ndarray  # (N, 2)
    history_times: np.ndarray  # (H,) absolute times, oldest first, last == time
    history_positions: np.ndarray  # (H, N, 2)
    ego_position: np.ndarray  # (2,)
    ego_speed: float


@dataclass(frozen=True)
class Forecast:
    issued_at: float
    offsets: np.ndarray  # (K,)
    mean: np.ndarray  # (K, N, 2)
    spread: np.ndarray  # (K, N, 2) coordinatewise hypothesis spread
    hypotheses: np.ndarray  # (M, K, N, 2)
    events: tuple[str, ...]  # one human-readable event per agent


@dataclass(frozen=True)
class Tube:
    """Calibrated axis-aligned occupancy boxes (road frame)."""

    issued_at: float
    offsets: np.ndarray
    centers: np.ndarray  # (K, N, 2)
    half_sizes: np.ndarray  # (K, N, 2) includes physical footprint
    events: tuple[str, ...]

    @property
    def times(self):
        return self.issued_at + self.offsets


@dataclass(frozen=True)
class EgoState:
    x: float
    speed: float
    y: float
    yaw: float = 0.0  # radians relative to the road x axis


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

    def speed_at(self, time):
        return float(np.interp(time, self.times, self.speeds))

    def x_at(self, time):
        return float(np.interp(time, self.times, self.xs))


@dataclass(frozen=True)
class Decision:
    action: float
    status: str  # COMMIT | RETAIN_BACKUP | HOLD_TERMINAL | CERTIFIED_BRAKE | EMERGENCY_UNCERTIFIED | NOMINAL
    plan: Plan
    tube: Tube | None
    prefix: float
    reason: str
    certified: bool
