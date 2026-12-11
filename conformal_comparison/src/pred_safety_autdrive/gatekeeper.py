"""Nominal prefix + braking suffix verification with persistent commitments."""

import numpy as np

from .config import AGENT_SPEED_BOUNDS, HALF_SIZES, Config
from .conformal_variants import tube_members
from .types import Decision, EgoState, Plan, Tube


def nominal_acceleration(speed, config):
    return float(np.clip(1.6 * (config.desired_speed - speed), -config.brake, config.max_accel))


def rollout(ego: EgoState, time: float, prefix: float, config: Config):
    steps = round(config.horizon / config.dt)
    xs, vs = np.zeros(steps + 1), np.zeros(steps + 1)
    actions = np.zeros(steps)
    xs[0], vs[0] = ego.x, max(0, ego.speed)
    for k in range(steps):
        action = (
            nominal_acceleration(vs[k], config) if k * config.dt < prefix - 1e-8 else -config.brake
        )
        actions[k] = max(action, -vs[k] / config.dt)
        vs[k + 1] = max(0, vs[k] + actions[k] * config.dt)
        # Match MuJoCo's semi-implicit integration for this frictionless planar car.
        xs[k + 1] = xs[k] + vs[k + 1] * config.dt
    times = time + np.arange(steps + 1) * config.dt
    return Plan(time, times, xs, vs, actions, prefix)


def verify(plan: Plan, tube: Tube, now: float, ego: EgoState, config: Config):
    for member in tube_members(tube):
        valid, reason = _verify_tube(plan, member, now, ego, config)
        if not valid:
            return False, reason
    return True, "prefix and complete backup verified"


def _verify_tube(plan: Plan, tube: Tube, now: float, ego: EgoState, config: Config):
    if not np.isfinite(tube.centers).all() or not np.isfinite(tube.half_sizes).all():
        return False, "invalid or unbounded occupancy"
    if tube.times[0] > now + 1e-6 or tube.times[-1] < plan.times[-1] - 1e-6:
        return False, "forecast does not cover complete backup"
    if (
        plan.times[-1] <= now
        or abs(ego.y - config.lane_y) > config.tracking_margin
        or abs(ego.yaw) > 0.03
    ):
        return False, "tracking or time support violated"
    expected_x = np.interp(now, plan.times, plan.xs)
    expected_speed = np.interp(now, plan.times, plan.speeds)
    if abs(expected_x - ego.x) > config.tracking_margin or abs(expected_speed - ego.speed) > 0.1:
        return False, "commitment tracking error"
    # Include both rollout and forecast knots; sweep AABBs between adjacent knots.
    times = np.unique(
        np.r_[
            now,
            plan.times[(plan.times > now) & (plan.times <= tube.times[-1])],
            tube.times[(tube.times > now) & (tube.times <= plan.times[-1])],
        ]
    )
    xs = np.interp(times, plan.times, plan.xs)
    ego_centers = np.stack([xs, np.full_like(xs, config.lane_y)], axis=-1)
    ego_half = np.array([config.ego_half_length, config.ego_half_width])
    ego_half += config.clearance + config.tracking_margin
    for agent in range(3):
        centers = np.stack(
            [np.interp(times, tube.times, tube.centers[:, agent, axis]) for axis in range(2)],
            axis=-1,
        )
        half = np.stack(
            [np.interp(times, tube.times, tube.half_sizes[:, agent, axis]) for axis in range(2)],
            axis=-1,
        )
        # Map support is an explicit scenario contract, not inferred intent.
        # Vehicles have fixed lane y. A pedestrian can intersect this lane only
        # inside the crosswalk corridor: all sidewalk motion is laterally disjoint
        # from the lane-preserving ego (including its tracking/clearance margin).
        # Replace only those collision-relevant dimensions by their known bounds.
        # This avoids interpreting a large CP box as permission to leave the map.
        if agent in (0, 2):
            centers[:, 1] = config.lane_y if agent == 0 else -config.lane_y
            half[:, 1] = HALF_SIZES[agent, 1]
        else:
            centers[:, 0] = config.crosswalk_x
            half[:, 0] = config.crosswalk_half_width
            # Every scenario mode has nondecreasing pedestrian y (including
            # waiting and sidewalk motion). On the joint coverage event the
            # pedestrian can never return below its covered current footprint.
            floor = tube.centers[0, agent, 1] - tube.half_sizes[0, agent, 1]
            lower_y = np.maximum(centers[:, 1] - half[:, 1], floor)
            upper_y = centers[:, 1] + half[:, 1]
            if np.any(lower_y > upper_y):
                return False, "prediction contradicts pedestrian no-return contract"
            centers[:, 1] = (lower_y + upper_y) / 2
            half[:, 1] = (upper_y - lower_y) / 2
        # If |p'_axis| <= L, the deviation from interpolation between two
        # covered endpoints h apart is <= L*h/2. This deterministic addition
        # bridges the CP sample grid; it is not an extra probability claim.
        half += 0.5 * np.max(np.diff(tube.times)) * AGENT_SPEED_BOUNDS[agent]
        lower = np.minimum(centers[:-1] - half[:-1], centers[1:] - half[1:])
        upper = np.maximum(centers[:-1] + half[:-1], centers[1:] + half[1:])
        ego_lower = np.minimum(ego_centers[:-1], ego_centers[1:]) - ego_half
        ego_upper = np.maximum(ego_centers[:-1], ego_centers[1:]) + ego_half
        separated = np.any((ego_upper < lower) | (ego_lower > upper), axis=1)
        if not separated.all():
            return False, f"backup occupancy conflict with agent {agent}"
    if plan.speeds[-1] > 1e-6:
        return False, "backup has not stopped within forecast horizon"
    terminal_x = plan.xs[-1]
    crossing_gap = abs(terminal_x - config.crosswalk_x)
    if (
        crossing_gap
        <= config.crosswalk_half_width
        + config.ego_half_length
        + config.clearance
        + config.tracking_margin
    ):
        return False, "terminal stop occupies the crosswalk"
    # Safe continuation is conditional on covered lead position at terminal time,
    # no reversing traffic, fixed opposing lane, and the fixed pedestrian corridor.
    lead_lower = np.interp(
        plan.times[-1], tube.times, tube.centers[:, 0, 0] - tube.half_sizes[:, 0, 0]
    )
    if terminal_x + ego_half[0] >= lead_lower:
        return False, "terminal stop lacks separation from non-reversing lead"
    return True, "prefix and complete backup verified"


class Gatekeeper:
    def __init__(self, config, predictor, calibration):
        self.config, self.predictor, self.calibration = config, predictor, calibration
        self.committed = None
        self.committed_tube = None

    def decide(self, ego, obs):
        c, now = self.config, obs.time
        try:
            tube = self.calibration.tube(self.predictor.predict(obs), c)
        except (ValueError, RuntimeError) as error:
            retained = self.retain(ego, obs)
            if retained is not None:
                return retained
            # Never substitute an uncalibrated predictor into a learned certificate.
            plan = rollout(ego, now, 0, c)
            self.committed = plan
            self.committed_tube = None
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
        for prefix in (3.0, 2.6, 2.2, 1.8, 1.4, 1.0, 0.8, 0.6, 0.4, 0.2):
            candidate = rollout(ego, now, prefix, c)
            valid, reason = verify(candidate, tube, now, ego, c)
            if valid:
                self.committed = candidate
                self.committed_tube = tube
                return Decision(
                    candidate.acceleration_at(now), "COMMIT", candidate, tube, prefix, reason, True
                )
        retained = self.retain(ego, obs)
        if retained is not None:
            return retained
        backup = rollout(ego, now, 0, c)
        valid, backup_reason = verify(backup, tube, now, ego, c)
        self.committed = backup
        self.committed_tube = tube if valid else None
        return Decision(
            backup.acceleration_at(now),
            "CERTIFIED_BRAKE" if valid else "EMERGENCY_UNCERTIFIED",
            backup,
            tube,
            0,
            backup_reason if not valid else reason,
            valid,
        )

    def retain(self, ego, obs):
        c, now = self.config, obs.time
        if self.committed is not None:
            retained_tube = self.committed_tube
            if retained_tube is not None and now >= self.committed.times[-1] - 1e-8:
                # Gatekeeper Defs. 6-8: the trajectory continues under the backup
                # in its invariant terminal set, rather than expiring at T.
                # No expired forecast is extrapolated: the certificate here is
                # the stationary state + the non-reversing/lane/corridor contract.
                terminal_x = self.committed.xs[-1]
                lead_floor = retained_tube.centers[-1, 0, 0] - retained_tube.half_sizes[-1, 0, 0]
                hold_valid = (
                    abs(ego.speed) < 1e-6
                    and abs(ego.x - terminal_x) <= c.tracking_margin
                    and abs(ego.y - c.lane_y) < 1e-6
                    and abs(ego.yaw) < 1e-6
                    and obs.positions[0, 0] - HALF_SIZES[0, 0] >= lead_floor - c.tracking_margin
                )
                if hold_valid:
                    return Decision(
                        0,
                        "HOLD_TERMINAL",
                        self.committed,
                        None,
                        0,
                        "stopped in the certified invariant waiting set",
                        True,
                    )
                return None
            valid, retained_reason = (
                verify(self.committed, retained_tube, now, ego, c)
                if retained_tube is not None
                else (False, "no certificate")
            )
            if valid:
                valid = any(
                    _observation_consistent(member, now, obs.positions, c.tracking_margin)
                    for member in tube_members(retained_tube)
                )
            if valid:
                plan = self.committed
                return Decision(
                    plan.acceleration_at(now),
                    "RETAIN_BACKUP",
                    plan,
                    retained_tube,
                    max(0, plan.issued_at + plan.prefix - now),
                    retained_reason,
                    True,
                )
        return None


def _observation_consistent(tube, now, positions, tracking_margin):
    centers_now = np.array(
        [[np.interp(now, tube.times, tube.centers[:, j, a]) for a in range(2)] for j in range(3)]
    )
    half_now = np.array(
        [[np.interp(now, tube.times, tube.half_sizes[:, j, a]) for a in range(2)] for j in range(3)]
    )
    return bool(np.all(np.abs(positions - centers_now) <= half_now - HALF_SIZES + tracking_margin))
