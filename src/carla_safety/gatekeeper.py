"""Nominal prefix + braking backup verification with persistent commitments (N agents).

Ego: point mass in its lane (y = config.lane_y). Plans are rolled out at config.sim_dt.
"""

from __future__ import annotations

import numpy as np

from .config import SPEED_BOUNDS, Config
from .types import Decision, EgoState, Plan, Tube

PREFIXES = (3.0, 2.6, 2.2, 1.8, 1.4, 1.0, 0.8, 0.6, 0.4, 0.2)
MAX_YAW = 0.15  # rad, tracking support for the lane-preserving ego


def nominal_acceleration(speed, config):
    return float(np.clip(1.6 * (config.desired_speed - speed), -config.brake, config.max_accel))


def step_ego(x, speed, action, config):
    """One sim_dt of the exact point-mass dynamics used by rollouts and kinsim."""
    dt = config.sim_dt
    action = float(np.clip(max(action, -speed / dt), -config.brake, config.max_accel))
    new_speed = max(0.0, speed + action * dt)
    return x + new_speed * dt, new_speed


def rollout(ego: EgoState, time: float, prefix: float, config: Config):
    dt = config.sim_dt
    steps = round(config.horizon / dt)
    xs, vs = np.zeros(steps + 1), np.zeros(steps + 1)
    actions = np.zeros(steps)
    xs[0], vs[0] = ego.x, max(0.0, ego.speed)
    for k in range(steps):
        action = nominal_acceleration(vs[k], config) if k * dt < prefix - 1e-8 else -config.brake
        actions[k] = max(action, -vs[k] / dt)
        vs[k + 1] = max(0.0, vs[k] + actions[k] * dt)
        xs[k + 1] = xs[k] + vs[k + 1] * dt
    times = time + np.arange(steps + 1) * dt
    return Plan(time, times, xs, vs, actions, prefix)


def _ego_half(config):
    half = np.array([config.ego_half_length, config.ego_half_width])
    return half + config.clearance + config.tracking_margin


def _agent_boxes(tube: Tube, agents, times, config: Config):
    """Per agent (centers, half) at `times` after map contracts and inter-sample padding."""
    pad_dt = 0.5 * np.max(np.diff(tube.times))
    out = []
    for j, agent in enumerate(agents):
        centers = np.stack(
            [np.interp(times, tube.times, tube.centers[:, j, a]) for a in range(2)], axis=-1
        )
        half = np.stack(
            [np.interp(times, tube.times, tube.half_sizes[:, j, a]) for a in range(2)], axis=-1
        )
        if agent.kind == "vehicle":
            # Vehicles keep their lane: replace the y extent by the lane centre +- footprint.
            centers[:, 1] = config.lane_y if agent.role == "lead" else config.oncoming_y
            half[:, 1] = agent.half_size[1]
        half = half + pad_dt * SPEED_BOUNDS[agent.kind]
        out.append((centers, half))
    return out


def verify(plan: Plan, tube: Tube, now: float, ego: EgoState, agents, config: Config):
    if not np.isfinite(tube.centers).all() or not np.isfinite(tube.half_sizes).all():
        return False, "invalid or unbounded occupancy"
    if tube.times[0] > now + 1e-6 or tube.times[-1] < plan.times[-1] - 1e-6:
        return False, "forecast does not cover complete backup"
    if (
        plan.times[-1] <= now
        or abs(ego.y - config.lane_y) > config.tracking_margin
        or abs(ego.yaw) > MAX_YAW
    ):
        return False, "tracking or time support violated"
    expected_x = np.interp(now, plan.times, plan.xs)
    expected_speed = np.interp(now, plan.times, plan.speeds)
    if (
        abs(expected_x - ego.x) > config.tracking_margin
        or abs(expected_speed - ego.speed) > config.speed_tracking_margin
    ):
        return False, "commitment tracking error"
    times = np.unique(
        np.r_[
            now,
            plan.times[(plan.times > now) & (plan.times <= tube.times[-1])],
            tube.times[(tube.times > now) & (tube.times <= plan.times[-1])],
        ]
    )
    xs = np.interp(times, plan.times, plan.xs)
    ego_centers = np.stack([xs, np.full_like(xs, config.lane_y)], axis=-1)
    ego_half = _ego_half(config)
    ego_lower = np.minimum(ego_centers[:-1], ego_centers[1:]) - ego_half
    ego_upper = np.maximum(ego_centers[:-1], ego_centers[1:]) + ego_half
    boxes = _agent_boxes(tube, agents, times, config)
    sweeps = []
    for j, (centers, half) in enumerate(boxes):
        lower = np.minimum(centers[:-1] - half[:-1], centers[1:] - half[1:])
        upper = np.maximum(centers[:-1] + half[:-1], centers[1:] + half[1:])
        sweeps.append((lower, upper))
        separated = np.any((ego_upper < lower) | (ego_lower > upper), axis=1)
        if not separated.all():
            return False, f"backup occupancy conflict with agent {agents[j].index}"
    if plan.speeds[-1] > 1e-6:
        return False, "backup has not stopped within forecast horizon"
    tx = plan.xs[-1]
    t_lo, t_hi = tx - ego_half[0], tx + ego_half[0]
    # Terminal stop must be outside the crosswalk corridor ...
    if (
        t_hi > config.crosswalk_x - config.crosswalk_half_width
        and t_lo < config.crosswalk_x + config.crosswalk_half_width
    ):
        return False, "terminal stop occupies the crosswalk"
    # ... outside the x-range swept by any pedestrian box that touches the ego lane band ...
    band_lo, band_hi = config.lane_y - ego_half[1], config.lane_y + ego_half[1]
    for j, agent in enumerate(agents):
        if agent.kind != "pedestrian":
            continue
        lower, upper = sweeps[j]
        hits = (upper[:, 1] >= band_lo) & (lower[:, 1] <= band_hi)
        if hits.any() and t_hi >= lower[hits, 0].min() and t_lo <= upper[hits, 0].max():
            return False, f"terminal stop inside pedestrian {agent.index} swept range"
    # ... and behind the (non-reversing) lead vehicle at the terminal time.
    for j, agent in enumerate(agents):
        if agent.kind == "vehicle" and agent.role == "lead":
            lead_lower = np.interp(
                plan.times[-1], tube.times, tube.centers[:, j, 0] - tube.half_sizes[:, j, 0]
            )
            if t_hi >= lead_lower:
                return False, "terminal stop lacks separation from non-reversing lead"
    return True, "prefix and complete backup verified"


class Gatekeeper:
    def __init__(self, config, predictor, calibration):
        self.config, self.predictor, self.calibration = config, predictor, calibration
        self.committed = None
        self.committed_tube = None

    def reset(self):
        self.committed = None
        self.committed_tube = None
        if hasattr(self.predictor, "reset"):
            self.predictor.reset()

    def decide(self, ego: EgoState, obs):
        c, now, agents = self.config, obs.time, obs.agents
        try:
            tube = self.calibration.tube(self.predictor.predict(obs), agents, c)
        except (ValueError, RuntimeError) as error:
            retained = self.retain(ego, obs)
            if retained is not None:
                return retained
            plan = rollout(ego, now, 0, c)
            self.committed, self.committed_tube = plan, None
            return Decision(
                plan.acceleration_at(now),
                "EMERGENCY_UNCERTIFIED",
                plan,
                None,
                0,
                f"prediction unavailable: {error}",
                False,
            )
        reason = "no feasible nominal prefix"
        for prefix in PREFIXES:
            candidate = rollout(ego, now, prefix, c)
            valid, reason = verify(candidate, tube, now, ego, agents, c)
            if valid:
                self.committed, self.committed_tube = candidate, tube
                return Decision(
                    candidate.acceleration_at(now), "COMMIT", candidate, tube, prefix, reason, True
                )
        retained = self.retain(ego, obs)
        if retained is not None:
            return retained
        backup = rollout(ego, now, 0, c)
        valid, backup_reason = verify(backup, tube, now, ego, agents, c)
        self.committed = backup
        self.committed_tube = tube if valid else None
        return Decision(
            backup.acceleration_at(now),
            "CERTIFIED_BRAKE" if valid else "EMERGENCY_UNCERTIFIED",
            backup,
            tube,
            0,
            reason if valid else backup_reason,
            valid,
        )

    def retain(self, ego: EgoState, obs):
        c, now, agents = self.config, obs.time, obs.agents
        if self.committed is None:
            return None
        tube = self.committed_tube
        if tube is not None and now >= self.committed.times[-1] - 1e-8:
            # Invariant terminal set: stopped, in lane, behind the non-reversing lead.
            tx = self.committed.xs[-1]
            hold = (
                abs(ego.speed) < 0.05
                and abs(ego.x - tx) <= c.tracking_margin
                and abs(ego.y - c.lane_y) <= c.tracking_margin
                and abs(ego.yaw) <= MAX_YAW
            )
            for j, agent in enumerate(agents):
                if agent.kind == "vehicle" and agent.role == "lead":
                    floor = tube.centers[-1, j, 0] - tube.half_sizes[-1, j, 0]
                    hold &= obs.positions[j, 0] - agent.half_size[0] >= floor - c.tracking_margin
            if hold:
                return Decision(
                    0.0,
                    "HOLD_TERMINAL",
                    self.committed,
                    None,
                    0,
                    "stopped in the certified invariant waiting set",
                    True,
                )
            return None
        if tube is None:
            return None
        valid, reason = verify(self.committed, tube, now, ego, agents, c)
        if valid:
            centers = np.array(
                [[np.interp(now, tube.times, tube.centers[:, j, a]) for a in range(2)]
                 for j in range(len(agents))]
            )
            half = np.array(
                [[np.interp(now, tube.times, tube.half_sizes[:, j, a]) for a in range(2)]
                 for j in range(len(agents))]
            )
            foot = np.array([a.half_size for a in agents], dtype=float)
            valid = bool(np.all(np.abs(obs.positions - centers) <= half - foot + c.tracking_margin))
        if not valid:
            return None
        plan = self.committed
        return Decision(
            plan.acceleration_at(now),
            "RETAIN_BACKUP",
            plan,
            tube,
            max(0.0, plan.issued_at + plan.prefix - now),
            reason,
            True,
        )
