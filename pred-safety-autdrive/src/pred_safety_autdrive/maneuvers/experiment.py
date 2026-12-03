"""Run native MuJoCo control, record trajectories, and retain per-module wall times."""

import csv
import json
import time
from collections import Counter
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from ..visualization import font
from .control import Gatekeeper, action, extents, nominal_lane, nominal_speed
from .world import BODY, KINDS, LANE, TITLES, Simulation


class Recorder:
    def __init__(self, sim, output):
        self.sim = sim
        self.renderer = mujoco.Renderer(sim.model, height=576, width=1280)
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 60, 90, -65
        self.writer = imageio.get_writer(
            str(output / "simulation.mp4"),
            fps=20,
            codec="libx264",
            quality=8,
            macro_block_size=16,
            ffmpeg_log_level="error",
        )
        self.poster = output / "poster.jpg"
        self.poster_written = False

    def frame(self, plan, status):
        state = self.sim.state
        self.cam.lookat[:] = [np.clip(state[0] + 12, 20, 63), 0, 0]
        self.sim.model.vis.headlight.ambient[:] = [0.5, 0.5, 0.5]
        self.renderer.update_scene(self.sim.data, camera=self.cam)
        if plan:
            scene = self.renderer.scene
            for k in range(0, len(plan.states), 8):
                if plan.times[k] < self.sim.data.time or scene.ngeom >= scene.maxgeom:
                    continue
                color = (
                    [0.15, 0.95, 0.65, 1.0] if k * plan.dt < plan.prefix else [1.0, 0.35, 0.3, 1.0]
                )
                mujoco.mjv_initGeom(
                    scene.geoms[scene.ngeom],
                    mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.array([0.10, 0, 0]),
                    np.r_[plan.states[k, :2], 0.18],
                    np.eye(3).ravel(),
                    np.array(color, dtype=np.float32),
                )
                scene.ngeom += 1
        image = Image.new("RGB", (1280, 720), "#101b29")
        image.paste(Image.fromarray(self.renderer.render()), (0, 0))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 1280, 58), fill="#101b29")
        draw.text((24, 14), TITLES[KINDS.index(self.sim.world.kind)], font=font(26), fill="#f3f6fa")
        draw.text(
            (24, 592),
            f"{self.sim.data.time:5.2f} s  |  {state[3]:4.1f} m/s  |  {status.replace('_', ' ')}",
            font=font(22),
            fill="#e9f4fb",
        )
        draw.text(
            (24, 633),
            "Cyan: controlled car   Amber/purple: traffic   Green: nominal path   Coral: backup",
            font=font(18),
            fill="#a4bdcb",
        )
        draw.text(
            (24, 672),
            f"MuJoCo physics  |  Backup: {plan.backup.replace('_', ' ') if plan else 'none'}  |  Inference pauses omitted from playback",
            font=font(16),
            fill="#a4bdcb",
        )
        self.writer.append_data(np.array(image))
        if not self.poster_written and self.sim.data.time >= 4:
            image.save(self.poster)
            self.poster_written = True

    def close(self):
        self.writer.close()
        self.renderer.close()


def completed(world, state, now, entered_other_lane):
    if state[0] < world.config.goal:
        return False
    if world.kind == "lane_change":
        return abs(state[1] - LANE) < 0.2
    if world.kind == "overtaking":
        passed = state[0] > world.positions(now)[0, 0] + 2 * BODY[0] + 0.5
        return bool(entered_other_lane and passed and abs(state[1] + LANE) < 0.2)
    return abs(state[1] + LANE) < 0.2


def run(world, predictor=None, calibration=None, *, output, render=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = world.config
    sim = Simulation(world)
    gate = Gatekeeper(world, predictor, calibration) if predictor else None
    if predictor:
        predictor.reset()
    recorder = Recorder(sim, output) if render else None
    plan, tube, status = None, None, "NOMINAL"
    trace, decisions, timing = [], [], {name: [] for name in ("decision", "physics", "render")}
    minimum, collision, lost = float("inf"), False, False
    wall = time.perf_counter()
    next_frame = 0.0
    entered_other_lane = False
    try:
        for step in range(round(config.duration / config.dt)):
            now = step * config.dt
            if step % round(config.decision_dt / config.dt) == 0:
                obs = world.observe(now)
                if gate:
                    start = time.perf_counter()
                    plan, tube, status, certified = gate.decide(sim.state, obs)
                    timing["decision"].append(time.perf_counter() - start)
                    lost |= not certified
                    decisions.append(
                        {
                            "time": now,
                            "status": status,
                            "prefix": plan.prefix,
                            "backup": plan.backup,
                            "certified": certified,
                            "events": tube.event if tube else None,
                        }
                    )
            if gate:
                command = plan.action_at(now)
            else:
                command = action(
                    sim.state,
                    nominal_lane(world.kind, sim.state, obs.positions),
                    nominal_speed(world.kind, sim.state, obs.positions),
                    config.dt,
                    nominal=True,
                )
            start = time.perf_counter()
            sim.step(command)
            timing["physics"].append(time.perf_counter() - start)
            state = sim.state
            entered_other_lane |= state[1] >= LANE - 0.45
            separation = (
                np.abs(world.positions(sim.data.time) - state[:2])
                - world.half_sizes
                - extents(state[2])
            )
            clearance = float(np.min(np.linalg.norm(np.maximum(separation, 0), axis=-1)))
            minimum = min(minimum, clearance)
            collision |= sim.collision()
            trace.append(
                dict(
                    zip(
                        (
                            "time",
                            "x",
                            "y",
                            "yaw",
                            "vx",
                            "vy",
                            "omega",
                            "ax",
                            "ay",
                            "yaw_accel",
                            "clearance",
                        ),
                        [sim.data.time, *state, *command, clearance],
                        strict=True,
                    )
                )
            )
            if recorder and now >= next_frame - 1e-8:
                start = time.perf_counter()
                recorder.frame(plan, status)
                timing["render"].append(time.perf_counter() - start)
                next_frame += 0.05
            if collision or completed(world, state, sim.data.time, entered_other_lane):
                break
    finally:
        if recorder:
            recorder.close()
    elapsed = time.perf_counter() - wall
    goal = bool(not collision and completed(world, state, sim.data.time, entered_other_lane))
    metrics = {
        "kind": world.kind,
        "seed": world.seed,
        "controller": predictor.name if predictor else "nominal",
        "goal": goal,
        "collision": bool(collision),
        "certificate_lost": bool(lost),
        "simulated_seconds": float(sim.data.time),
        "wall_seconds": elapsed,
        "minimum_aabb_clearance_m": minimum,
        "final_x": float(state[0]),
        "final_y": float(state[1]),
        "maximum_y": max(row["y"] for row in trace),
        "time_stopped": sum(row["vx"] < 0.1 for row in trace) * config.dt,
        "statuses": dict(Counter(row["status"] for row in decisions)),
        "module_times": {
            name: {
                "calls": len(values),
                "mean_ms": float(np.mean(values) * 1000) if values else None,
                "total_s": sum(values),
            }
            for name, values in timing.items()
        },
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (output / "decisions.json").write_text(json.dumps(decisions, indent=2))
    with (output / "trajectory.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=trace[0].keys())
        writer.writeheader()
        writer.writerows(trace)
    mujoco.mj_saveLastXML(str(output / "scene.xml"), sim.model)
    return metrics
