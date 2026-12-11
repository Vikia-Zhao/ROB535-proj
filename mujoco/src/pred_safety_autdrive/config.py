from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    dt: float = 0.02
    decision_dt: float = 0.2
    forecast_dt: float = 0.1
    horizon: float = 5.0
    duration: float = 22.0
    lane_y: float = -1.8
    crosswalk_x: float = 43.0
    crosswalk_half_width: float = 1.7
    goal_x: float = 82.0
    desired_speed: float = 8.5
    max_accel: float = 2.0
    brake: float = 5.5
    clearance: float = 0.35
    tracking_margin: float = 0.12
    ego_half_length: float = 2.15
    ego_half_width: float = 0.86
    observation_noise: float = 0.025

    @property
    def offsets(self):
        return np.arange(round(self.horizon / self.forecast_dt) + 1) * self.forecast_dt

    def descriptor(self):
        return asdict(self)


AGENTS = ("lead", "pedestrian", "oncoming")
HALF_SIZES = np.array([[2.15, 0.86], [0.30, 0.30], [2.15, 0.86]])
# Known componentwise speed bounds of the scenario family, not fitted quantiles.
AGENT_SPEED_BOUNDS = np.array([[7.5, 0.0], [1.7, 1.7], [7.5, 0.0]])
