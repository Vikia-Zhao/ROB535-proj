import csv
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from .config import AGENTS, HALF_SIZES, Config
from .gatekeeper import Gatekeeper, nominal_acceleration, rollout
from .scene import scene_xml
from .types import Decision, EgoState
from .world import Episode, TrafficWorld


class Simulation:
    def __init__(self, episode, config):
        # The procedural MJCF and VLM road description use this fixed geometry.
        # Reject a different safety model instead of silently simulating another scene.
        scene_geometry = {
            "lane_y": -1.8,
            "crosswalk_x": 43.0,
            "crosswalk_half_width": 1.7,
            "ego_half_length": 2.15,
            "ego_half_width": 0.86,
        }
        for name, expected in scene_geometry.items():
            if getattr(config, name) != expected:
                raise ValueError(f"Fixed MJCF scene requires {name}={expected}")
        if not np.isfinite(config.brake) or config.brake <= 0:
            raise ValueError("brake must be finite and positive")
        if not np.isfinite(config.max_accel) or config.max_accel < 0:
            raise ValueError("max_accel must be finite and nonnegative")
        self.config, self.episode = config, episode
        self.world = TrafficWorld(episode, config)
        self.model = mujoco.MjModel.from_xml_string(scene_xml(config.dt))
        drive = self.model.actuator("drive").id
        self.model.actuator_ctrlrange[drive] = [-config.brake, config.max_accel]
        self.data = mujoco.MjData(self.model)
        self.data.qpos[1] = config.lane_y
        self.data.qvel[0] = episode.ego_speed
        self.set_actors(self.world.positions(0))
        mujoco.mj_forward(self.model, self.data)
        self.ego_body = self.model.body("ego").id
        self.actor_bodies = {self.model.body(name).id for name in AGENTS}

    @property
    def ego(self):
        return EgoState(
            float(self.data.qpos[0]),
            float(self.data.qvel[0]),
            float(self.data.qpos[1]),
            float(self.data.qpos[2]),
        )

    def set_actors(self, positions):
        for j, name in enumerate(AGENTS):
            index = self.model.body(name).mocapid[0]
            self.data.mocap_pos[index] = [*positions[j], 0]
            self.data.mocap_quat[index] = [0, 0, 0, 1] if name == "oncoming" else [1, 0, 0, 0]

    def step(self, action):
        c = self.config
        self.data.ctrl[0] = np.clip(
            max(action, -max(0, self.ego.speed) / c.dt), -c.brake, c.max_accel
        )
        self.set_actors(self.world.positions(self.data.time + c.dt))
        mujoco.mj_step(self.model, self.data)

    def collision(self):
        for contact in self.data.contact:
            pair = {
                int(self.model.geom_bodyid[contact.geom1]),
                int(self.model.geom_bodyid[contact.geom2]),
            }
            if self.ego_body in pair and pair & self.actor_bodies and contact.dist <= 0:
                return True
        return False

    def clearance(self):
        positions = self.world.positions(self.data.time)
        separation = (
            np.abs(positions - [self.ego.x, self.ego.y])
            - HALF_SIZES
            - [self.config.ego_half_length, self.config.ego_half_width]
        )
        distances = np.linalg.norm(np.maximum(separation, 0), axis=1)
        overlaps = np.all(separation <= 0, axis=1)
        distances[overlaps] = np.max(separation[overlaps], axis=1)
        return float(distances.min())


def run(
    episode: Episode,
    config: Config,
    predictor=None,
    calibration=None,
    *,
    controller="gatekeeper",
    output=None,
    render=False,
    viewer=False,
    realtime=False,
    fps=20,
):
    sim = Simulation(episode, config)
    if predictor is not None and hasattr(predictor, "reset"):
        predictor.reset()
    gate = Gatekeeper(config, predictor, calibration) if controller == "gatekeeper" else None
    destination = Path(output) if output else None
    if destination:
        destination.mkdir(parents=True, exist_ok=True)
        mujoco.mj_saveLastXML(str(destination / "scene.xml"), sim.model)
    recorder = None
    if render:
        from .visualization import Recorder

        recorder = Recorder(sim, destination, fps)
    handle = None
    if viewer:
        from mujoco import viewer as mujoco_viewer

        handle = mujoco_viewer.launch_passive(sim.model, sim.data)
        handle.cam.lookat[:] = [38, 0, 0]
        handle.cam.distance, handle.cam.azimuth, handle.cam.elevation = 65, 90, -55
    trace, decisions, statuses = [], [], Counter()
    minimum, collided, lost = float("inf"), False, False
    compute_times = []
    decision = None
    start_wall = time.perf_counter()
    try:
        for step in range(round(config.duration / config.dt)):
            now = step * config.dt
            if step % round(config.decision_dt / config.dt) == 0:
                obs = sim.world.observe(now)
                start = time.perf_counter()
                if gate:
                    decision = gate.decide(sim.ego, obs)
                else:
                    plan = rollout(sim.ego, now, config.horizon, config)
                    decision = Decision(
                        nominal_acceleration(sim.ego.speed, config),
                        "NOMINAL",
                        plan,
                        None,
                        config.horizon,
                        "unfiltered cruise baseline",
                        False,
                    )
                compute_times.append(time.perf_counter() - start)
                statuses[decision.status] += 1
                lost |= decision.status == "EMERGENCY_UNCERTIFIED"
                decisions.append(
                    {
                        "time": now,
                        "status": decision.status,
                        "prefix": decision.prefix,
                        "reason": decision.reason,
                        "certified": decision.certified,
                        "event": decision.tube.event if decision.tube else None,
                    }
                )
            action = (
                decision.plan.acceleration_at(now)
                if gate
                else nominal_acceleration(sim.ego.speed, config)
            )
            sim.step(action)
            clearance = sim.clearance()
            minimum = min(minimum, clearance)
            collided |= sim.collision() or clearance < 0
            trace.append(
                {
                    "time": float(sim.data.time),
                    "x": sim.ego.x,
                    "speed": sim.ego.speed,
                    "acceleration": action,
                    "clearance": clearance,
                    "status": decision.status,
                }
            )
            if recorder and step >= recorder.next_step:
                recorder.add(decision, trace, collided)
                recorder.next_step += 1 / (fps * config.dt)
            if handle:
                if not handle.is_running():
                    break
                handle.sync()
            if realtime:
                time.sleep(max(0, start_wall + sim.data.time - time.perf_counter()))
            if collided or sim.ego.x >= config.goal_x:
                break
    finally:
        if recorder:
            recorder.close()
        if handle:
            handle.close()
    metrics = {
        "seed": episode.seed,
        "mode": episode.mode,
        "controller": controller,
        "predictor": predictor.name if predictor else None,
        "collision": collided,
        "goal_reached": sim.ego.x >= config.goal_x and not collided,
        "certificate_lost": lost,
        "min_clearance_m": minimum,
        "final_x_m": sim.ego.x,
        "simulation_time_s": float(sim.data.time),
        "stopped_time_s": config.dt * sum(abs(row["speed"]) < 0.1 for row in trace),
        "statuses": dict(statuses),
        "decision_latency_mean_ms": 1000 * float(np.mean(compute_times)),
        "decision_latency_max_ms": 1000 * max(compute_times),
        "wall_time_s": time.perf_counter() - start_wall,
        "episode": asdict(episode),
        "config": asdict(config),
    }
    if calibration is not None:
        metrics["pipeline_digest"] = calibration.metadata["pipeline_digest"]
        metrics["calibration_q"] = calibration.q if np.isfinite(calibration.q) else None
    if destination:
        (destination / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
        (destination / "decisions.json").write_text(json.dumps(decisions, indent=2))
        with (destination / "trajectory.csv").open("w") as file:
            writer = csv.DictWriter(file, fieldnames=trace[0].keys())
            writer.writeheader()
            writer.writerows(trace)
    return metrics
