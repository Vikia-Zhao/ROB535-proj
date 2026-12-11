"""Run native MuJoCo control, record trajectories, and retain per-module wall times."""

import csv
import gzip
import json
import time
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

from .bicycle import Simulation
from .control import Gatekeeper, action, extents, nominal_lane, nominal_speed
from .recording import Recorder
from .world import BODY, LANE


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
    forecasts = []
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
                    saved = gate.saved_prediction
                    forecasts.append(
                        {
                            "time": now,
                            "status": status,
                            "issued_at": tube.issued_at if tube else None,
                            "offsets": tube.offsets.tolist() if tube else None,
                            "centers": tube.centers.tolist() if tube else None,
                            "half_sizes": tube.half_sizes.tolist() if tube else None,
                            "prediction_issued_at": saved.issued_at if saved else None,
                            "hypotheses": saved.hypotheses.tolist() if saved else None,
                        }
                    )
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
                            "speed",
                            "acceleration",
                            "steering",
                            "clearance",
                        ),
                        [sim.data.time, *state, *command, clearance],
                        strict=True,
                    )
                )
            )
            if recorder and now >= next_frame - 1e-8:
                start = time.perf_counter()
                recorder.frame(plan, tube, gate.saved_prediction if gate else None, status)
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
        "ego_model": "CoM kinematic bicycle; ideal steering; MuJoCo force constraint",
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
        "time_stopped": sum(row["speed"] < 0.1 for row in trace) * config.dt,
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
    with gzip.open(output / "forecasts.json.gz", "wt") as handle:
        json.dump(forecasts, handle)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (output / "decisions.json").write_text(json.dumps(decisions, indent=2))
    with (output / "trajectory.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=trace[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(trace)
    mujoco.mj_saveLastXML(str(output / "scene.xml"), sim.model)
    return metrics
