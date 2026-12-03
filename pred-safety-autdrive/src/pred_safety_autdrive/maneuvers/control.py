"""Bicycle nominal/backup rollouts and retained Gatekeeper commitments."""

from dataclasses import dataclass

import numpy as np

from .bicycle import REAR_LENGTH, WHEELBASE, integrate, steering_limit
from .world import BODY, LANE


def action(state, target_lane, target_speed, dt, *, nominal=False):
    """Pure pursuit steering and bounded longitudinal acceleration.

    A stopping backup first reaches its lane at 4 m/s, then brakes. It cannot
    shift sideways after stopping. Near the lane centre, straighten exactly
    using the bicycle yaw equation, then hold that straight line.
    """
    _, y, yaw, speed = state
    error = target_lane - y
    aligned = (abs(error) < 0.10 and abs(yaw) < 0.10) or (abs(error) < 0.19 and abs(yaw) < 1e-10)
    if not nominal and target_speed == 0 and not aligned and speed > 1e-9:
        target_speed = 4.0
    acceleration = float(np.clip((target_speed - speed) / dt, -5.5, 2.0))
    next_speed = max(0.0, speed + acceleration * dt)
    lookahead = 6.0 if nominal else 4.0
    rear_y = y - REAR_LENGTH * np.sin(yaw)
    alpha = np.arctan2(target_lane - rear_y, lookahead) - yaw
    steering = np.arctan(2 * WHEELBASE * np.sin(alpha) / lookahead)
    if aligned:
        desired_rate = -yaw / dt
        denominator = next_speed**2 - (REAR_LENGTH * desired_rate) ** 2
        if denominator > 0:
            steering = np.arctan(WHEELBASE * desired_rate / np.sqrt(denominator))
        elif abs(yaw) < 1e-12:
            steering = 0.0
    limit = steering_limit(next_speed)
    return np.array([acceleration, np.clip(steering, -limit, limit)])


def nominal_lane(kind, state, actors):
    if kind == "intersection":
        return -LANE
    if kind == "lane_change":
        return LANE if state[0] > actors[0, 0] - 35 else -LANE
    # Hysteresis in position relative to the lead avoids switching back mid-pass.
    if state[0] > actors[0, 0] + 10:
        return -LANE
    return LANE if state[0] > actors[0, 0] - 35 else -LANE


def nominal_speed(kind, state, actors):
    return 8.0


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
    speed = 6.0 if backup == "cruise_right" else 0.0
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
    x, y, yaw, speed = state
    desired = 6.0 if backup == "cruise_right" else 0.0
    half = extents(yaw) + margin
    # Entire stationary footprint stays inside its lane. A cruise terminal state
    # has exactly zero heading and the controller holds that straight line.
    if abs(speed - desired) > 1e-7:
        return False
    if backup == "cruise_right" and (abs(y + LANE) >= 0.19 or abs(yaw) > 1e-10):
        return False
    low_y, high_y = (0.0, 4.5) if backup == "stop_left" else (-4.5, 0.0)
    if y - half[1] < low_y or y + half[1] > high_y:
        return False
    if kind == "intersection":
        return backup == "stop_right" and (x + half[0] < 30.5 or x - half[0] > 39.5)
    if kind == "lane_change":
        if backup == "stop_right":
            return x + half[0] < lower[0, 0] or x - half[0] > upper[0, 0]
        return backup == "stop_left" and x + half[0] < lower[1, 0]
    if backup == "stop_right":
        return x + half[0] < lower[0, 0]
    # v=6 exceeds the known lead speed bound 3.5. The lead cannot catch us.
    return backup == "cruise_right" and x - half[0] > upper[0, 0]


def occupancy_at(tube, times, world, config):
    """Occupied rectangles used by verification, including between-knot motion.

    Times are absolute simulation times, including for a retained commitment.
    Requests outside the original forecast interval are rejected, not clamped.
    """
    times = np.asarray(times)
    if np.any(times < tube.times[0] - 1e-7) or np.any(times > tube.times[-1] + 1e-7):
        raise ValueError("Requested occupancy outside the saved forecast interval")
    lo, hi = tube.centers - tube.half_sizes, tube.centers + tube.half_sizes
    indices = np.clip(
        np.floor((times - tube.issued_at) / config.forecast_dt + 1e-8).astype(int),
        0,
        len(tube.offsets) - 2,
    )
    padding = 0.5 * config.forecast_dt * world.bounds[:, None] * np.abs(world.directions)
    return np.minimum(lo[indices], lo[indices + 1]) - padding, np.maximum(
        hi[indices], hi[indices + 1]
    ) + padding


def verify(plan, tube, world, config):
    if (
        not np.isfinite(tube.half_sizes).all()
        or plan.times[0] < tube.times[0] - 1e-7
        or plan.times[-1] > tube.times[-1] + 1e-7
    ):
        return False
    states = plan.states
    half = extents(states[:, 2]) + config.margin
    # A bound on the footprint sweep within a physics step (rotation included).
    rotation_pad = np.linalg.norm(BODY) * np.max(np.abs(np.diff(states[:, 2])))
    elo = np.minimum(states[:-1, :2] - half[:-1], states[1:, :2] - half[1:]) - rotation_pad
    ehi = np.maximum(states[:-1, :2] + half[:-1], states[1:, :2] + half[1:]) + rotation_pad
    if np.any(elo[:, 1] < -4.5) or np.any(ehi[:, 1] > 4.5):
        return False
    lo = tube.centers - tube.half_sizes
    hi = tube.centers + tube.half_sizes
    # Use endpoint union for the entire forecast segment, plus bounded movement
    # between forecast knots. Never linearly shrink a large uncertainty rectangle.
    alo, ahi = occupancy_at(tube, plan.times[:-1], world, config)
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
        self.saved_prediction = None

    def retain(self, state, obs):
        if self.saved is None:
            return None
        plan, tube = self.saved, self.saved_tube
        index = round((obs.time - plan.issued_at) / self.config.dt)
        if index < len(plan.actions):
            if np.max(np.abs(state - plan.states[index])) > 0.05:
                return None
            centers = np.array(
                [
                    [np.interp(obs.time, tube.times, tube.centers[:, j, k]) for k in range(2)]
                    for j in range(2)
                ]
            )
            half = (
                np.array(
                    [
                        [
                            np.interp(obs.time, tube.times, tube.half_sizes[:, j, k])
                            for k in range(2)
                        ]
                        for j in range(2)
                    ]
                )
                - self.world.half_sizes
            )
            if np.any(np.abs(obs.positions - centers) > half + self.config.noise):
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
                        self.saved_prediction = prediction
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
                    self.saved_prediction = prediction
                    return plan, tube, "BACKUP", True
        self.saved = self.saved_tube = self.saved_prediction = None
        states, commands = [state.copy()], []
        for _ in range(round(self.config.horizon / self.config.dt)):
            # Without a certificate, brake immediately rather than accelerating
            # to complete a lane-return backup. This is not claimed to be safe.
            command = action(states[-1], states[-1][1], 0.0, self.config.dt, nominal=True)
            commands.append(command)
            states.append(integrate(states[-1], command, self.config.dt))
        return (
            Plan(
                obs.time,
                np.array(states),
                np.array(commands),
                self.config.dt,
                0.0,
                "emergency_brake",
            ),
            tube,
            "EMERGENCY_UNCERTIFIED",
            False,
        )
