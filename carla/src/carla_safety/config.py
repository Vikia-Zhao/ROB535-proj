"""Shared configuration. All geometry is in the ROAD FRAME:

x: metres along the ego lane direction (ego starts at x=0, drives towards +x)
y: metres to the LEFT of the road centre line (right-hand traffic: ego lane is y<0,
   oncoming lane is y>0). Curbs are at y = +-road_edge, sidewalks beyond.

The CARLA adapter converts between this frame and CARLA world coordinates.
"""

from dataclasses import asdict, dataclass, field

import numpy as np


@dataclass(frozen=True)
class Config:
    # --- timing -----------------------------------------------------------
    sim_dt: float = 0.05  # CARLA fixed_delta_seconds (20 Hz)
    decision_dt: float = 0.2  # Gatekeeper / forecast update period
    forecast_dt: float = 0.1  # horizon sample spacing
    horizon: float = 5.0  # forecast + backup horizon
    vlm_dt: float = 1.0  # Code-as-World query period (issue grid for clips)
    duration: float = 40.0  # episode length in seconds
    history_s: float = 1.6  # track history length given to predictors
    history_dt: float = 0.2  # track history sample spacing
    clip_frames: int = 16  # frames per VLM video clip
    clip_fps: float = 10.0  # VLM clip frame rate (16 frames = 1.5 s span)
    # --- road geometry (road frame) ----------------------------------------
    lane_width: float = 3.5
    crosswalk_x: float = 45.0
    crosswalk_half_width: float = 1.7
    goal_x: float = 95.0
    # --- ego -----------------------------------------------------------------
    desired_speed: float = 8.0
    max_accel: float = 2.0
    brake: float = 5.0  # backup deceleration used by Gatekeeper rollouts
    ego_half_length: float = 2.4
    ego_half_width: float = 1.0
    clearance: float = 0.35
    tracking_margin: float = 0.30  # CARLA vehicle physics tracking allowance (m)
    speed_tracking_margin: float = 0.6  # m/s
    # --- sensing ------------------------------------------------------------
    observation_noise: float = 0.025
    # --- camera (chase camera behind ego) -------------------------------------
    cam_back: float = 7.0
    cam_height: float = 3.2
    cam_pitch: float = -12.0
    image_width: int = 640
    image_height: int = 360
    fov: float = 90.0

    @property
    def lane_y(self):
        return -0.5 * self.lane_width

    @property
    def oncoming_y(self):
        return 0.5 * self.lane_width

    @property
    def road_edge(self):
        return self.lane_width

    @property
    def offsets(self):
        return np.arange(round(self.horizon / self.forecast_dt) + 1) * self.forecast_dt

    @property
    def issue_times(self):
        return np.arange(round(self.duration / self.decision_dt) + 1) * self.decision_dt

    @property
    def vlm_times(self):
        return np.arange(round(self.duration / self.vlm_dt) + 1) * self.vlm_dt

    @property
    def history_offsets(self):
        n = round(self.history_s / self.history_dt)
        return -self.history_dt * np.arange(n, -1, -1)  # e.g. [-1.6, ..., -0.2, 0.0]

    def descriptor(self):
        return asdict(self)


KINDS = ("vehicle", "pedestrian")
# Physical half sizes (x, y) in the road frame for each kind.
HALF_SIZES = {"vehicle": np.array([2.4, 1.0]), "pedestrian": np.array([0.35, 0.35])}
# Known componentwise speed bounds of the scenario family (contract, not fitted).
SPEED_BOUNDS = {"vehicle": np.array([9.0, 0.0]), "pedestrian": np.array([2.0, 2.0])}


@dataclass(frozen=True)
class AgentSpec:
    """Public, observable description of one tracked agent (no hidden intent)."""

    index: int
    kind: str  # "vehicle" | "pedestrian"
    role: str  # "lead" | "oncoming" | "pedestrian"  (observable map context only)
    half_size: tuple = field(default=(0.35, 0.35))
