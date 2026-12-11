"""Planar nominal/backup rollouts and retained Gatekeeper commitments.

The ego is a force-controlled rigid body, not an Ackermann/tire model. Verification
uses swept conservative rectangles and explicit invariant terminal contracts.
"""

from dataclasses import dataclass

import numpy as np

from ..conformal_variants import tube_members
from .world import BODY, LANE


def scalar_control(position, velocity, target, dt, acceleration, maximum):
    error = target - position
    if abs(error) < 0.015 and abs(velocity) <= acceleration * dt:
        return -velocity / dt
    desired = np.sign(error) * min(
        maximum, max(0.0, np.sqrt(2 * acceleration * abs(error)) - acceleration * dt)
    )
    return float(np.clip((desired - velocity) / dt, -acceleration, acceleration))


def action(state, target_lane, target_speed, dt, *, nominal=False):
    x, y, yaw, vx, vy, omega = state
    ax = np.clip((target_speed - vx) / dt, -5.5, 2.0)
    ay = scalar_control(y, vy, target_lane, dt, 1.8, 1.4)
    heading = np.arctan2(vy, max(vx, 2.0)) if nominal else 0.0
    yaw_accel = scalar_control(yaw, omega, heading, dt, 2.0, 0.5)
    return np.array([ax, ay, yaw_accel])


def nominal_lane(kind, state, actors):
    if kind == "intersection":
        return -LANE
    if kind == "lane_change":
        return LANE if state[0] > actors[0, 0] - 26 else -LANE
    # Hysteresis in position relative to the lead avoids switching back mid-pass.
    if state[0] > actors[0, 0] + 10:
        return -LANE
    return LANE if state[0] > actors[0, 0] - 26 else -LANE


def nominal_speed(kind, state, actors):
    # If stopped close to the blockage, shift sideways before accelerating.
    # Otherwise every nominal candidate would drive into the car before clearing it.
    if kind == "lane_change" and state[1] < 1.2 and 0 < actors[0, 0] - state[0] < 12:
        return 0.0
    return 8.0


def integrate(state, control, dt):
    result = state.copy()
    result[3:] += control * dt
    result[:3] += result[3:] * dt
    return result


@dataclass
class Plan:
    issued_at: float
    states: np.ndarray
    actions: np.ndarray
    dt: float
    prefix: float
    backup: str

    @property
    def times(self):
        return self.issued_at + np.arange(len(self.states)) * self.dt

    def action_at(self, now):
        index = int(round((now - self.issued_at) / self.dt))
        return self.actions[min(max(0, index), len(self.actions) - 1)]


def rollout(state, now, config, kind, prediction, prefix, backup):
    states = [state.copy()]
    actions = []
    lane = LANE if backup == "stop_left" else -LANE
    speed = 4.0 if backup == "cruise_right" else 0.0
    offsets = np.arange(round(config.horizon / config.dt)) * config.dt
    actors = np.stack(
        [
            np.interp(offsets, prediction.offsets, prediction.mean[:, j, k])
            for j in range(2)
            for k in range(2)
        ],
        axis=-1,
    ).reshape(-1, 2, 2)
    for offset, traffic in zip(offsets, actors, strict=True):
        driving = offset < prefix - 1e-8
        command = action(
            states[-1],
            nominal_lane(kind, states[-1], traffic) if driving else lane,
            nominal_speed(kind, states[-1], traffic) if driving else speed,
            config.dt,
            nominal=driving,
        )
        actions.append(command)
        states.append(integrate(states[-1], command, config.dt))
    return Plan(now, np.array(states), np.array(actions), config.dt, prefix, backup)


def extents(yaw):
    return np.stack(
        [
            np.abs(np.cos(yaw)) * BODY[0] + np.abs(np.sin(yaw)) * BODY[1],
            np.abs(np.sin(yaw)) * BODY[0] + np.abs(np.cos(yaw)) * BODY[1],
        ],
        axis=-1,
    )


def terminal(state, lower, upper, kind, backup, margin):
    x, y, yaw, vx, vy, omega = state
    lane = LANE if backup == "stop_left" else -LANE
    desired = 4.0 if backup == "cruise_right" else 0.0
    if (
        abs(y - lane) > 0.025
        or abs(yaw) > 0.025
        or np.max(np.abs([vx - desired, vy, omega])) > 1e-7
    ):
        return False
    half = extents(yaw) + margin
    if kind == "intersection":
        return backup == "stop_right" and (x + half[0] < 30.5 or x - half[0] > 39.5)
    if kind == "lane_change":
        if backup == "stop_right":
            return x + half[0] < lower[0, 0] or x - half[0] > upper[0, 0]
        return backup == "stop_left" and x + half[0] < lower[1, 0]
    if backup == "stop_right":
        return x + half[0] < lower[0, 0]
    # v=4 exceeds the known lead speed bound 3.5. The lead cannot catch us.
    return backup == "cruise_right" and x - half[0] > upper[0, 0]


def verify(plan, tube, world, config):
    return all(_verify_member(plan, member, world, config) for member in tube_members(tube))


def _verify_member(plan, tube, world, config):
    if (
        not np.isfinite(tube.half_sizes).all()
        or plan.times[0] < tube.times[0] - 1e-7
        or plan.times[-1] > tube.times[-1] + 1e-7
    ):
        return False
    states = plan.states
    half = extents(states[:, 2]) + config.margin
    # A bound on the footprint sweep within a physics step (rotation included).
    rotation_pad = np.linalg.norm(BODY) * np.max(np.abs(states[:, 5])) * config.dt
    elo = np.minimum(states[:-1, :2] - half[:-1], states[1:, :2] - half[1:]) - rotation_pad
    ehi = np.maximum(states[:-1, :2] + half[:-1], states[1:, :2] + half[1:]) + rotation_pad
    if np.any(elo[:, 1] < -4.5) or np.any(ehi[:, 1] > 4.5):
        return False
    lo = tube.centers - tube.half_sizes
    hi = tube.centers + tube.half_sizes
    # Use endpoint union for the entire forecast segment, plus bounded movement
    # between forecast knots. Never linearly shrink a large uncertainty rectangle.
    indices = np.clip(
        np.floor((plan.times[:-1] - tube.issued_at) / config.forecast_dt + 1e-8).astype(int),
        0,
        len(tube.offsets) - 2,
    )
    padding = 0.5 * config.forecast_dt * world.bounds[:, None] * np.abs(world.directions)
    alo = np.minimum(lo[indices], lo[indices + 1]) - padding
    ahi = np.maximum(hi[indices], hi[indices + 1]) + padding
    separated = (ehi[:, None] < alo).any(axis=-1) | (elo[:, None] > ahi).any(axis=-1)
    if not separated.all():
        return False
    return terminal(states[-1], lo[-1], hi[-1], world.kind, plan.backup, config.margin)


class Gatekeeper:
    def __init__(self, world, predictor, calibration):
        self.world, self.predictor, self.calibration = world, predictor, calibration
        self.config = world.config
        self.saved = None
        self.saved_tube = None

    def retain(self, state, obs):
        if self.saved is None:
            return None
        plan, tube = self.saved, self.saved_tube
        index = round((obs.time - plan.issued_at) / self.config.dt)
        if index < len(plan.actions):
            if np.max(np.abs(state - plan.states[index])) > 0.05:
                return None
            if not any(
                _matches_observation(member, obs, self.world) for member in tube_members(tube)
            ):
                return None
            return plan, "RETAIN", True
        # After a verified terminal state, the physical route/speed contract gives
        # an indefinite stop or cruise. Recheck measured separation conservatively.
        lower = obs.positions - self.world.half_sizes - self.config.noise
        upper = obs.positions + self.world.half_sizes + self.config.noise
        if terminal(state, lower, upper, self.world.kind, plan.backup, self.config.margin):
            from .prediction import forecast

            continuation = rollout(
                state,
                obs.time,
                self.config,
                self.world.kind,
                forecast(obs, self.config, self.world.kind),
                0.0,
                plan.backup,
            )
            return continuation, "TERMINAL", True
        return None

    def decide(self, state, obs):
        from .prediction import forecast

        tube = None
        try:
            prediction = self.predictor.predict(obs)
            tube = self.calibration.tube(prediction, self.config, self.world)
        except (ValueError, RuntimeError):
            prediction = forecast(obs, self.config, self.world.kind)
        backups = {
            "intersection": ["stop_right"],
            "lane_change": ["stop_right", "stop_left"],
            "overtaking": ["stop_right", "cruise_right"],
        }[self.world.kind]
        if tube is not None:
            for prefix in (4.4, 3.6, 3.0, 2.4, 1.6, 1.0, 0.6, 0.2):
                for backup in backups:
                    plan = rollout(
                        state, obs.time, self.config, self.world.kind, prediction, prefix, backup
                    )
                    if verify(plan, tube, self.world, self.config):
                        self.saved, self.saved_tube = plan, tube
                        return plan, tube, "COMMIT", True
        retained = self.retain(state, obs)
        if retained:
            plan, status, certified = retained
            return plan, self.saved_tube, status, certified
        if tube is not None:
            for backup in backups:
                plan = rollout(
                    state, obs.time, self.config, self.world.kind, prediction, 0.0, backup
                )
                if verify(plan, tube, self.world, self.config):
                    self.saved, self.saved_tube = plan, tube
                    return plan, tube, "BACKUP", True
        self.saved = self.saved_tube = None
        return (
            rollout(state, obs.time, self.config, self.world.kind, prediction, 0.0, "stop_right"),
            tube,
            "EMERGENCY_UNCERTIFIED",
            False,
        )


def _matches_observation(tube, obs, world):
    def interpolate(values):
        return np.array(
            [
                [np.interp(obs.time, tube.times, values[:, actor, axis]) for axis in range(2)]
                for actor in range(len(world.half_sizes))
            ]
        )

    centers = interpolate(tube.centers)
    half = interpolate(tube.half_sizes) - world.half_sizes
    return not np.any(np.abs(obs.positions - centers) > half + world.config.noise)
