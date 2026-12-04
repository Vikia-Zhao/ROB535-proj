"""Pure-python vehicle controllers (no carla import).

Road-frame conventions: x forward, y LEFT, yaw counter-clockwise (positive = turning left).
`LateralController.step` returns steer in [-1, 1] with POSITIVE = steer towards +y (left) in
the road frame; the CARLA adapter must map this to CARLA's steer sign convention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


def _clip(value, low, high):
    return max(low, min(high, value))


@dataclass
class PedalMap:
    """Acceleration request (m/s^2) -> pedals. Tune per vehicle blueprint."""

    throttle_gain: float = 3.5  # m/s^2 per unit throttle (full throttle accel)
    brake_gain: float = 8.0  # m/s^2 of deceleration at full brake
    coast_decel: float = 0.25  # engine/rolling deceleration with both pedals released
    drag_per_mps: float = 0.02  # additional coast deceleration per m/s
    brake_deadband: float = 0.1  # decel requests below this (beyond coasting) use no brake

    def coast(self, speed):
        return self.coast_decel + self.drag_per_mps * max(0.0, speed)

    def __call__(self, accel, speed):
        """-> (throttle, brake) in [0, 1]."""
        net = accel + self.coast(speed)  # acceleration the pedals must add (>0) or remove
        if net >= 0.0:
            return _clip(net / self.throttle_gain, 0.0, 1.0), 0.0
        decel = -net
        if decel < self.brake_deadband:
            return 0.0, 0.0
        return 0.0, _clip(decel / self.brake_gain, 0.0, 1.0)


def accel_to_pedal(accel, speed, pedal_map=None):
    return (pedal_map or PedalMap())(accel, speed)


class LongitudinalController:
    """PI on speed error with acceleration feed-forward from the committed plan."""

    def __init__(
        self,
        kp=1.0,
        ki=0.3,
        ff=1.0,
        integral_limit=1.5,
        pedal_map: PedalMap | None = None,
        hold_brake=0.4,
        stop_speed=0.15,
    ):
        self.kp, self.ki, self.ff = kp, ki, ff
        self.integral_limit = integral_limit
        self.pedal_map = pedal_map or PedalMap()
        self.hold_brake = hold_brake
        self.stop_speed = stop_speed
        self.integral = 0.0

    def reset(self):
        self.integral = 0.0

    def step(self, target_speed, target_accel, speed, dt):
        """-> (throttle, brake). `target_*` come from the plan at the current time."""
        if target_speed <= 0.02 and speed < self.stop_speed:
            self.integral = 0.0
            return 0.0, self.hold_brake
        error = target_speed - speed
        accel = self.ff * target_accel + self.kp * error + self.ki * self.integral
        throttle, brake = self.pedal_map(accel, speed)
        saturated = (throttle >= 1.0 and error > 0) or (brake >= 1.0 and error < 0)
        if not saturated:
            self.integral = _clip(
                self.integral + error * dt, -self.integral_limit, self.integral_limit
            )
        return throttle, brake


class LateralController:
    """Pure pursuit towards the lane line y = lane_y in the road frame."""

    def __init__(
        self,
        lane_y,
        wheelbase=2.9,
        max_steer_deg=70.0,
        lookahead_min=3.0,
        lookahead_gain=0.4,
        lookahead_max=12.0,
    ):
        self.lane_y = lane_y
        self.wheelbase = wheelbase
        self.max_steer = math.radians(max_steer_deg)
        self.lookahead_min, self.lookahead_gain, self.lookahead_max = (
            lookahead_min,
            lookahead_gain,
            lookahead_max,
        )

    def step(self, x, y, yaw, speed):
        """-> steer in [-1, 1], positive towards +y (left in the road frame)."""
        ld = _clip(self.lookahead_min + self.lookahead_gain * speed, self.lookahead_min, self.lookahead_max)
        alpha = math.atan2(self.lane_y - y, ld) - yaw
        delta = math.atan2(2.0 * self.wheelbase * math.sin(alpha), ld)
        return _clip(delta / self.max_steer, -1.0, 1.0)
