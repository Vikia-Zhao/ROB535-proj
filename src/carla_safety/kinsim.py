"""CPU closed loop with a point-mass ego against the analytic TrafficWorld (no CARLA)."""

from __future__ import annotations

import numpy as np

from .config import Config
from .gatekeeper import Gatekeeper, nominal_acceleration, rollout, step_ego
from .scenario import TrafficWorld, make_observation, sample_episode
from .types import Decision, EgoState


def make_run(seed, config: Config):
    """(truth_fn, observe_fn, agents) for conformal.fit / evaluate_coverage."""
    episode = sample_episode(seed, config)
    world = TrafficWorld(episode, config)
    specs = episode.agent_specs()
    ego_pos = np.array([0.0, config.lane_y])

    def observe(t):
        return make_observation(t, specs, world.positions, seed, config, ego_pos, episode.ego_speed)

    return world.positions, observe, specs


def run(seed, config: Config, predictor=None, calibration=None, controller="gatekeeper"):
    episode = sample_episode(seed, config)
    world = TrafficWorld(episode, config)
    specs = episode.agent_specs()
    half = np.array([s.half_size for s in specs])
    ego_half = np.array([config.ego_half_length, config.ego_half_width])
    gate = None
    if controller == "gatekeeper":
        gate = Gatekeeper(config, predictor, calibration)
        gate.reset()
    elif controller == "vlm_only":
        from .ablation import VLMOnlyPlanner

        gate = VLMOnlyPlanner(config, predictor)
        gate.reset()
    elif controller != "nominal":
        raise ValueError(controller)
    x, speed = 0.0, episode.ego_speed
    ego_y = config.lane_y
    ratio = round(config.decision_dt / config.sim_dt)
    statuses, decisions = {}, []
    minimum, collided, lost = np.inf, False, False
    time_to_goal, decision = None, None
    for step in range(round(config.duration / config.sim_dt)):
        now = step * config.sim_dt
        if step % ratio == 0:
            obs = make_observation(
                now, specs, world.positions, seed, config, (x, ego_y), speed
            )
            if gate is not None:
                decision = gate.decide(EgoState(x, speed, ego_y, 0.0), obs)
            else:
                plan = rollout(EgoState(x, speed, ego_y), now, config.horizon, config)
                decision = Decision(
                    nominal_acceleration(speed, config), "NOMINAL", plan, None,
                    config.horizon, "unfiltered cruise baseline", False,
                )
            statuses[decision.status] = statuses.get(decision.status, 0) + 1
            lost |= decision.status == "EMERGENCY_UNCERTIFIED"
            decisions.append(
                {"time": now, "status": decision.status, "prefix": decision.prefix,
                 "reason": decision.reason, "certified": decision.certified,
                 "x": x, "speed": speed}
            )
        action = (
            decision.plan.acceleration_at(now) if gate is not None
            else nominal_acceleration(speed, config)
        )
        x, speed = step_ego(x, speed, action, config)
        pos = world.positions(now + config.sim_dt)
        sep = np.abs(pos - [x, ego_y]) - half - ego_half
        overlaps = np.all(sep <= 0, axis=1)
        dist = np.linalg.norm(np.maximum(sep, 0), axis=1)
        dist[overlaps] = np.max(sep[overlaps], axis=1)
        minimum = min(minimum, float(dist.min()))
        collided |= bool(overlaps.any())
        if collided:
            break
        if x >= config.goal_x:
            time_to_goal = now + config.sim_dt
            break
    return {
        "seed": seed,
        "controller": controller,
        "predictor": predictor.name if predictor is not None else None,
        "collision": bool(collided),
        "goal_reached": bool(time_to_goal is not None and not collided),
        "certificate_lost": bool(lost),
        "min_clearance_m": float(minimum),
        "time_to_goal": time_to_goal if not collided else None,
        "final_x_m": float(x),
        "statuses": statuses,
        "decisions": decisions,
        "labels": episode.labels(),
    }
