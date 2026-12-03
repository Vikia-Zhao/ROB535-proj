"""Observation-only semantic event inference and executable trajectory hypotheses.

This CPU backend is hand-written, not Code-as-World-VL inference. A separate
served-model adapter supplies the same event schema without executing model code.
"""

from dataclasses import asdict, dataclass

import numpy as np

from .config import Config
from .types import Forecast, Observation


@dataclass(frozen=True)
class Events:
    behavior: str
    entry_delay: float
    walking_speed: float
    lead_reaction: float = 0.3
    lead_deceleration: float = 4.2
    pause_seconds: float = 0.6

    def validate(self):
        if self.behavior not in ("cross", "sidewalk", "clear"):
            raise ValueError("Unknown predicted behavior")
        limits = {
            "entry_delay": (0, 8),
            "walking_speed": (0.5, 2.5),
            "lead_reaction": (0, 2),
            "lead_deceleration": (1, 8),
            "pause_seconds": (0, 4),
        }
        for key, (low, high) in limits.items():
            value = getattr(self, key)
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or not low <= value <= high
            ):
                raise ValueError(f"Invalid semantic parameter {key}")
        return self


class SemanticPredictor:
    name = "semantic"

    def __init__(self, config: Config):
        self.config = config

    def descriptor(self):
        return {"backend": self.name, "version": 1, "observation": "noisy-tracks-only"}

    def infer(self, obs: Observation):
        ped, velocity = obs.positions[1], obs.velocities[1]
        if ped[1] > 3.7:
            return Events("clear", 0, 1.4)
        if abs(velocity[0]) > 0.4 and ped[1] < -3.5:
            return Events("sidewalk", 0, max(0.5, abs(float(velocity[0]))))
        delay = max(0.0, (-3.8 - ped[1]) / max(0.65, velocity[1]))
        walk_speed = float(np.clip(velocity[1], 1.15, 1.65)) if ped[1] > -3.6 else 1.4
        return Events("cross", delay, walk_speed)

    def predict(self, obs: Observation):
        return self.rollout(obs, self.infer(obs))

    def rollout(self, obs: Observation, events: Events):
        events.validate()
        c, offsets = self.config, self.config.offsets
        if not np.isfinite(obs.positions).all() or not np.isfinite(obs.velocities).all():
            raise ValueError("Invalid tracking observation")
        modes = []
        # Retain event timing and pause alternatives instead of checking only a mean path.
        for delay_shift, speed_scale, pause in [
            (0, 1.10, 0),
            (0.35, 1, 0),
            (0.7, 0.90, events.pause_seconds),
        ]:
            positions = (
                obs.positions[None, :, :] + offsets[:, None, None] * obs.velocities[None, :, :]
            )
            positions[:, 0, 1] = obs.positions[0, 1]
            positions[:, 2, 1] = obs.positions[2, 1]
            if events.behavior == "cross":
                ped = obs.positions[1]
                entry = events.entry_delay + delay_shift if ped[1] < -3.6 else 0.0
                speed = events.walking_speed * speed_scale
                approach = np.minimum(offsets, entry) * max(0.0, obs.velocities[1, 1])
                approach = np.minimum(approach, max(0, -3.8 - ped[1]))
                walking = np.maximum(offsets - entry, 0)
                pause_start = max(0, -1.5 - max(ped[1], -3.8)) / speed
                walking -= np.clip(walking - pause_start, 0, pause)
                positions[:, 1, 0] = ped[0]
                positions[:, 1, 1] = np.minimum(5.4, ped[1] + approach + speed * walking)
                clear_at = entry + max(0, 3.6 - max(ped[1], -3.8)) / speed + pause
                # Anticipate yielding before the pedestrian enters the driving lane.
                brake_at = max(0, entry - 0.7) + events.lead_reaction
                x, v = float(obs.positions[0, 0]), max(0, float(obs.velocities[0, 0]))
                for k, future in enumerate(offsets[1:], 1):
                    if future >= clear_at + 0.4:
                        accel = min(1.6, (7.0 - v) / c.forecast_dt)
                    elif future >= brake_at or v < 0.3:
                        accel = -events.lead_deceleration * (1.05 if delay_shift == 0 else 0.95)
                    else:
                        accel = 0.0
                    next_v = max(0, v + accel * c.forecast_dt)
                    x += 0.5 * (v + next_v) * c.forecast_dt
                    v = next_v
                    positions[k, 0, 0] = x
            else:
                # Once the crossing clears, predict a stopped lead car resuming.
                if obs.velocities[0, 0] < 6.5:
                    v = max(0, float(obs.velocities[0, 0]))
                    ramp = np.minimum(offsets, (7.0 - v) / 1.6)
                    positions[:, 0, 0] = (
                        obs.positions[0, 0] + v * ramp + 0.8 * ramp**2 + 7.0 * (offsets - ramp)
                    )
                if events.behavior == "clear":
                    positions[:, 1, 1] = np.minimum(5.4, positions[:, 1, 1])
            modes.append(positions)
        hypotheses = np.array(modes)
        mean = hypotheses.mean(axis=0)
        spread = np.max(np.abs(hypotheses - mean), axis=0)
        event = {
            "cross": "Pedestrian may cross -> lead vehicle yields",
            "sidewalk": "Pedestrian turns along sidewalk -> traffic continues",
            "clear": "Crosswalk clear -> lead vehicle resumes",
        }[events.behavior]
        return Forecast(obs.time, offsets, mean, spread, event, hypotheses)


class ConstantVelocityPredictor(SemanticPredictor):
    name = "constant-velocity"

    def predict(self, obs):
        offsets = self.config.offsets
        paths = obs.positions[None] + offsets[:, None, None] * obs.velocities[None]
        return Forecast(
            obs.time,
            offsets,
            paths,
            np.zeros_like(paths),
            "Constant-velocity forecast",
            paths[None],
        )


def event_schema():
    return asdict(Events("cross", 1.0, 1.4))
