"""Ground truth only. Predictors must never import this module.

Actors are exogenous in this experiment. Their hidden intents, delays and braking
strengths are sampled once per episode. Only observed tracks cross the interface.
"""

from dataclasses import dataclass

import numpy as np

from .config import Config
from .types import Observation


@dataclass(frozen=True)
class Episode:
    seed: int
    mode: str
    approach_speed: float
    walking_speed: float
    curb_wait: float
    reaction_delay: float
    lead_brake: float
    lead_speed: float
    lead_x: float
    ego_speed: float
    pause_duration: float

    @classmethod
    def sample(cls, seed: int, mode: str = "random"):
        rng = np.random.default_rng(seed)
        selected = str(rng.choice(["cross", "sidewalk", "pause"], p=[0.60, 0.25, 0.15]))
        if mode != "random":
            if mode not in ("cross", "sidewalk", "pause"):
                raise ValueError(f"Unknown scenario mode: {mode}")
            selected = mode
        return cls(
            seed,
            selected,
            rng.uniform(0.75, 1.0),
            rng.uniform(1.15, 1.65),
            rng.uniform(0.1, 0.7),
            rng.uniform(0.15, 0.55),
            rng.uniform(3.7, 4.8),
            rng.uniform(6.5, 7.3),
            rng.uniform(17.0, 19.0),
            rng.uniform(7.6, 8.4),
            rng.uniform(0.7, 1.4) if selected == "pause" else 0.0,
        )


class TrafficWorld:
    def __init__(self, episode: Episode, config: Config):
        self.episode, self.config = episode, config

    def positions(self, times):
        t = np.asarray(times, dtype=float)
        e, c = self.episode, self.config
        curb_time = 1.6 / e.approach_speed
        entry_time = curb_time + e.curb_wait
        walking_time = np.maximum(t - entry_time, 0)
        pause_at = 2.3 / e.walking_speed
        walking_time -= np.clip(walking_time - pause_at, 0, e.pause_duration)
        ped_y = np.where(
            t < curb_time,
            -5.4 + e.approach_speed * t,
            -3.8 + np.minimum(walking_time * e.walking_speed, 9.2),
        )
        ped_x = np.full_like(t, c.crosswalk_x)
        if e.mode == "sidewalk":
            # Observable turn away, not a hidden "not crossing" label.
            turn_time = 0.9 / e.approach_speed
            ped_y = -5.4 + e.approach_speed * np.minimum(t, turn_time)
            ped_x += np.maximum(t - turn_time, 0) * e.walking_speed
        clear_time = entry_time + 7.4 / e.walking_speed + e.pause_duration
        braking_at = 1.0 + e.reaction_delay
        elapsed = np.clip(t - braking_at, 0, e.lead_speed / e.lead_brake)
        lead_x = e.lead_x + e.lead_speed * np.minimum(t, braking_at)
        lead_x += e.lead_speed * elapsed - 0.5 * e.lead_brake * elapsed**2
        resume = np.maximum(t - clear_time - 0.45, 0)
        accelerating = np.minimum(resume, e.lead_speed / 1.6)
        lead_x += 0.8 * accelerating**2 + e.lead_speed * (resume - accelerating)
        if e.mode == "sidewalk":
            lead_x = e.lead_x + e.lead_speed * t
        # Opposing traffic yields upstream of the pedestrian path as well.
        opposing_speed = 7.5
        oncoming_x = 94.0 - opposing_speed * t
        if e.mode != "sidewalk":
            brake_time = 4.0
            braking = np.clip(t - brake_time, 0, opposing_speed / 3.5)
            oncoming_x = 94 - opposing_speed * np.minimum(t, brake_time)
            oncoming_x -= opposing_speed * braking - 1.75 * braking**2
            resume = np.maximum(t - max(clear_time + 0.3, brake_time + opposing_speed / 3.5), 0)
            ramp = np.minimum(resume, opposing_speed / 1.8)
            oncoming_x -= 0.9 * ramp**2 + opposing_speed * (resume - ramp)
        result = np.empty(t.shape + (3, 2))
        result[..., 0, 0], result[..., 0, 1] = lead_x, c.lane_y
        result[..., 1, 0], result[..., 1, 1] = ped_x, ped_y
        result[..., 2, 0], result[..., 2, 1] = oncoming_x, -c.lane_y
        return result

    def observe(self, time: float):
        # Stateless seeded sensor noise makes paired controller trials identical.
        index = round(time / self.config.decision_dt)
        rng = np.random.default_rng(np.random.SeedSequence([self.episode.seed, index, 817]))
        times = np.maximum(0, time - np.array([0.4, 0.2, 0.0]))
        history = self.positions(times)
        history += rng.normal(0, self.config.observation_noise, history.shape)
        velocity = (self.positions(time) - self.positions(max(0, time - 0.08))) / max(
            min(time, 0.08), 0.001
        )
        if time == 0:
            # Initial velocity measurement is available, but never a future frame.
            velocity = np.array(
                [[self.episode.lead_speed, 0], [0, self.episode.approach_speed], [-7.5, 0]]
            )
        velocity += rng.normal(0, self.config.observation_noise * 0.5, velocity.shape)
        return Observation(time, history[-1].copy(), velocity, times, history)
