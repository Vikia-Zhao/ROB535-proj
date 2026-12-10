"""Stage 4: closed loop in CARLA (physics ego) against the replayed exogenous traffic.

    run_closed_loop(seed, predictor, calibration, controller="gatekeeper", out_dir=..., ...)

The ego is a real CARLA vehicle (Chaos physics) driven by controller.py's PI speed controller
(tracking the committed Gatekeeper plan) and pure-pursuit lane keeping. Traffic is replayed
kinematically from the episode (identical to the recording pass); the Gatekeeper sees noisy
tracks built by ``scenario.make_observation`` from the CARLA READ-BACK of every actor.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .annotate import draw_boxes, frame_boxes, _font, write_video
from .carla_env import CarlaScene, CarlaSession, project_info
from .carla_road import PROJECT_ROOT
from .config import Config
from .controller import LateralController, LongitudinalController, PedalMap
from .gatekeeper import Gatekeeper, nominal_acceleration, rollout
from .scenario import make_observation, sample_episode
from .types import Decision, EgoState

try:
    import carla
except ImportError:  # pragma: no cover
    carla = None

OUT_ROOT = PROJECT_ROOT / "data" / "closed_loop"

STATUS_COLORS = {
    "COMMIT": (60, 200, 60), "RETAIN_BACKUP": (230, 200, 40), "HOLD_TERMINAL": (80, 160, 255),
    "CERTIFIED_BRAKE": (255, 140, 0), "EMERGENCY_UNCERTIFIED": (230, 50, 50), "NOMINAL": (200, 200, 200),
}


@dataclass
class CarlaPedalMap(PedalMap):
    """Measured pedal -> acceleration map of vehicle.tesla.model3 in CARLA 1.0 (Chaos).

    throttle: accel ~= 5.4 * throttle**1.5 (0.3 -> 0.9, 0.5 -> 2.0, 0.7 -> 3.7, 1.0 -> 5.4 m/s^2)
    brake:    decel ~= 11.5 * brake up to ~0.85 (0.3 -> 3.4, 0.5 -> 5.8, 0.7 -> 8.1, 1.0 -> 9.8)
    coasting: ~0.04 m/s^2 (negligible)
    """

    throttle_gain: float = 5.4
    brake_gain: float = 11.5
    coast_decel: float = 0.04
    drag_per_mps: float = 0.0
    throttle_exp: float = 1.5

    def __call__(self, accel, speed):
        net = accel + self.coast(speed)
        if net >= 0.0:
            return float(min(1.0, (net / self.throttle_gain) ** (1.0 / self.throttle_exp))), 0.0
        decel = -net
        if decel < self.brake_deadband:
            return 0.0, 0.0
        return 0.0, float(min(1.0, decel / self.brake_gain))


class ReadbackTracks:
    """Buffer of CARLA-read-back agent positions; ``position_fn`` interpolates it in time."""

    def __init__(self, n):
        self.t, self.p = [], []
        self.n = n

    def add(self, t, positions):
        self.t.append(float(t))
        self.p.append(np.asarray(positions, float))

    def position_fn(self, times):
        times = np.atleast_1d(np.asarray(times, float))
        T, P = np.asarray(self.t), np.asarray(self.p)  # (K,), (K,N,2)
        out = np.zeros((len(times), self.n, 2))
        for j in range(self.n):
            for a in range(2):
                out[:, j, a] = np.interp(times, T, P[:, j, a])
        return out


def carla_steer(road_steer):
    """controller.py: + = towards +y (road-frame left); CARLA: steer > 0 turns RIGHT."""
    return -float(road_steer)


def _hud(rgb, lines, color):
    img = Image.fromarray(rgb)
    d = ImageDraw.Draw(img)
    font = _font(14)
    h = 4 + 17 * len(lines)
    d.rectangle([0, 0, 250, h], fill=(0, 0, 0))
    d.rectangle([0, 0, 6, h], fill=color)
    for i, line in enumerate(lines):
        d.text((12, 3 + 17 * i), line, fill=(255, 255, 255), font=font)
    return np.asarray(img)


def run_closed_loop(seed, predictor=None, calibration=None, controller="gatekeeper", out_dir=None,
                    ego_mode="physics", config: Config | None = None, client=None,
                    session: CarlaSession | None = None, save_video=True, boxes=True, log=print):
    """Run one closed-loop episode; returns the metrics dict (also written to out_dir).

    controller: "gatekeeper" (needs predictor + calibration), "nominal" (unfiltered cruise
    towards desired_speed, the baseline), "vlm_only" (ablation: predictor-driven braking with no
    conformal prediction and no Gatekeeper, see ablation.py) or "stub" (constant-speed plan).
    """
    config = config or Config()
    if controller not in ("gatekeeper", "nominal", "stub", "vlm_only"):
        raise ValueError(controller)
    if controller == "gatekeeper" and (predictor is None or calibration is None):
        raise ValueError("gatekeeper needs a predictor and a calibration")
    out_dir = Path(out_dir) if out_dir else OUT_ROOT / controller / f"seed_{seed:05d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    episode = sample_episode(seed, config)
    specs = episode.agent_specs()
    n = len(specs)
    dt, ratio = config.sim_dt, round(config.decision_dt / config.sim_dt)
    gate = None
    if controller == "gatekeeper":
        gate = Gatekeeper(config, predictor, calibration)
        gate.reset()
    elif controller == "vlm_only":
        from .ablation import VLMOnlyPlanner

        gate = VLMOnlyPlanner(config, predictor)
        gate.reset()
    long_ctrl = LongitudinalController(pedal_map=CarlaPedalMap())
    lat_ctrl = LateralController(config.lane_y)
    tracks = ReadbackTracks(n)
    intr = project_info(config)
    t_wall = time.time()
    statuses, decisions, traj = {}, [], []
    frames_out = []
    minimum, collided_sensor, overlap, lost = np.inf, False, False, False
    sensor_events = []
    time_to_goal, decision, plan = None, None, None
    steps = round(config.duration / dt)
    scene = CarlaScene(client, config, episode, ego_mode=ego_mode, session=session, log=log)
    with scene:
        f = scene.begin()
        tracks.add(0.0, f.positions)
        for step in range(steps):
            now = step * dt
            x, y, speed, yaw = (float(v) for v in f.ego)
            ego_state = EgoState(x, speed, y, yaw)
            if step % ratio == 0:
                obs = make_observation(now, specs, tracks.position_fn, seed, config, (x, y), speed)
                if gate is not None:
                    decision = gate.decide(ego_state, obs)
                else:
                    horizon = config.horizon
                    p = rollout(ego_state, now, horizon if controller == "nominal" else horizon, config)
                    if controller == "stub":  # constant-speed plan
                        v = config.desired_speed
                        p = type(p)(now, p.times, x + v * (p.times - now), np.full_like(p.times, v),
                                    np.zeros(len(p.times) - 1), horizon)
                    decision = Decision(nominal_acceleration(speed, config), "NOMINAL", p, None,
                                        horizon, "unfiltered baseline", False)
                plan = decision.plan
                statuses[decision.status] = statuses.get(decision.status, 0) + 1
                lost |= decision.status == "EMERGENCY_UNCERTIFIED"
                decisions.append({"time": now, "status": decision.status, "prefix": decision.prefix,
                                  "reason": decision.reason, "certified": decision.certified,
                                  "x": x, "y": y, "speed": speed, "yaw": yaw})
            target_speed = plan.speed_at(now)
            target_accel = plan.acceleration_at(now)
            if controller == "nominal":
                target_accel = nominal_acceleration(speed, config)
                target_speed = speed + target_accel * dt
            throttle, brake = long_ctrl.step(target_speed, target_accel, speed, dt)
            steer = carla_steer(lat_ctrl.step(x, y, yaw, speed))
            traj.append({"t": now, "x": x, "y": y, "yaw": yaw, "speed": speed, "throttle": throttle,
                         "brake": brake, "steer": steer, "plan_x": plan.x_at(now),
                         "plan_speed": target_speed, "plan_accel": target_accel,
                         "status": decision.status, "clearance": f.clearance})
            if save_video and f.rgb is not None:
                img = f.rgb
                if boxes:
                    img = draw_boxes(img, frame_boxes(specs, f.corners, f.ego_corners, f.cam, intr), specs)
                lines = [f"{controller}  t={now:5.2f}s  x={x:6.1f}m",
                         f"v={speed:4.1f} m/s  clear={f.clearance:5.2f} m",
                         f"{decision.status}", f"prefix={decision.prefix:.1f}s  thr={throttle:.2f} brk={brake:.2f}"]
                frames_out.append(_hud(img, lines, STATUS_COLORS.get(decision.status, (255, 255, 255))))
            f = scene.step(control=carla.VehicleControl(
                throttle=float(throttle), steer=float(np.clip(steer, -1, 1)), brake=float(brake)))
            tracks.add((step + 1) * dt, f.positions)
            minimum = min(minimum, f.clearance)
            overlap |= f.overlap
            if f.collided:
                real = [o for o in f.collision_with if o.startswith(("vehicle", "walker"))]
                if real:
                    collided_sensor = True
                sensor_events.append({"time": (step + 1) * dt, "with": list(f.collision_with)})
            if collided_sensor or overlap:
                break
            if f.ego[0] >= config.goal_x:
                time_to_goal = (step + 1) * dt
                break
        final_x = float(f.ego[0])
    collision = bool(collided_sensor or overlap)
    result = {
        "seed": seed, "controller": controller,
        "predictor": getattr(predictor, "name", None) if predictor is not None else None,
        "collision": collision, "collision_sensor": bool(collided_sensor),
        "collision_box_overlap": bool(overlap), "sensor_events": sensor_events,
        "goal_reached": bool(time_to_goal is not None and not collision),
        "certificate_lost": bool(lost),
        "min_clearance_m": float(minimum),
        "time_to_goal": time_to_goal if not collision else None,
        "final_x_m": final_x, "statuses": statuses, "labels": episode.labels(),
        "wall_time_s": time.time() - t_wall, "ego_mode": ego_mode,
    }
    (out_dir / "decisions.json").write_text(json.dumps(decisions, indent=1))
    (out_dir / "result.json").write_text(json.dumps(result, indent=1))
    if traj:
        with open(out_dir / "trajectory.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(traj[0].keys()))
            w.writeheader()
            w.writerows(traj)
    if save_video and frames_out:
        write_video(frames_out, out_dir / "video.mp4", fps=int(round(1.0 / dt)))
    result["decisions"] = decisions
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--controller", default="nominal",
                    choices=["gatekeeper", "nominal", "stub", "vlm_only"])
    ap.add_argument("--no-conformal", action="store_true",
                    help="ablation: Gatekeeper with the conformal margin removed (q = 0)")
    ap.add_argument("--predictor", default=None,
                    help="cv | semantic | oracle | vlm:<variant> (gatekeeper only)")
    ap.add_argument("--calibration", default=None,
                    help="default: data/calibration/<predictor with ':' -> '_'>.npz")
    ap.add_argument("--out", default=str(OUT_ROOT))
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args(argv)
    config = Config()
    predictor = calibration = switch = None
    label = args.controller
    if args.controller in ("gatekeeper", "vlm_only"):
        from .conformal import Calibration
        from .dataset import load_split
        from .evaluate import make_predictor

        recordings = [r for s in ("train", "cal", "test") for r in load_split(s, config=config)]
        predictor, switch = make_predictor(args.predictor, config, recordings)
        path = args.calibration or f"data/calibration/{args.predictor.replace(':', '_')}.npz"
        calibration = Calibration.load(path, config, predictor)
        label = f"gk_{args.predictor.replace(':', '_')}"
        if args.no_conformal:
            from .ablation import no_conformal

            calibration = no_conformal(calibration)
            label = f"gk_nocp_{args.predictor.replace(':', '_')}"
        if args.controller == "vlm_only":
            calibration = None
            label = f"only_{args.predictor.replace(':', '_')}"
    client = carla.Client("localhost", 2000)
    client.set_timeout(120.0)
    summary_path = Path(args.out) / label / "results.jsonl"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with CarlaSession(client, config) as session:
        for seed in args.seeds:
            if switch is not None:
                switch.activate(seed)
            out = Path(args.out) / label / f"seed_{seed:05d}"
            r = run_closed_loop(seed, predictor, calibration, args.controller, out, "physics", config,
                                client, session, save_video=not args.no_video)
            row = {k: v for k, v in r.items() if k not in ("decisions",)}
            if switch is not None and hasattr(switch.current, "stats"):
                row["provider_stats"] = dict(switch.current.stats)
            with summary_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print({k: v for k, v in row.items() if k not in ("labels", "sensor_events")}, flush=True)


if __name__ == "__main__":
    main()
