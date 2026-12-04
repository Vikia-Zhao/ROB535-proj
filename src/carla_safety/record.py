"""Stage 1: record every seed's exogenous traffic with an ORACLE-driven kinematic ego.

    uv run python -m carla_safety.record --split train|cal|test|all [--seeds 1000 1001] [--overwrite]

Output per seed: data/recordings/seed_XXXXX/{meta.json, states.npz, video.mp4,
clips/t_XX.X.{mp4,json}, clips_annot/t_XX.X.mp4}. Failures go to data/recordings/failures.json.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .annotate import annotate_clip, clip_indices, draw_boxes, frame_boxes, write_video
from .carla_env import CarlaScene, CarlaSession, project_info
from .carla_road import PROJECT_ROOT
from .config import HALF_SIZES, Config
from .scenario import Episode, TrafficWorld, sample_episode

SPLITS = {
    "train": list(range(1000, 1040)),
    "cal": list(range(4000, 4100)),
    "test": list(range(10000, 10030)),
}
OUT_ROOT = PROJECT_ROOT / "data" / "recordings"


def split_of(seed):
    for name, seeds in SPLITS.items():
        if seed in seeds:
            return name
    return "other"


# ---------------------------------------------------------------------------------------
# Oracle longitudinal driver (knows the full exogenous ground truth; never collides)
# ---------------------------------------------------------------------------------------

IDM_S0 = 2.0  # standstill gap (m)
IDM_T = 1.2  # time headway (s)
IDM_B = 3.0  # comfortable braking (m/s^2)
IDM_MAX_BRAKE = 7.0
PED_LOOKAHEAD = 4.0  # s: pedestrians that enter the ego corridor within this horizon block
CORRIDOR_MARGIN = 0.9  # lateral margin around the ego footprint (m)
GOAL_STOP_AFTER = 14.0  # stop this far beyond goal_x (recording continues to duration)


def _idm_accel(v, v0, a_max, gap=None, dv=0.0):
    a = a_max * (1.0 - (max(v, 0.0) / v0) ** 4)
    if gap is not None:
        s_star = IDM_S0 + max(0.0, v * IDM_T + v * dv / (2.0 * math.sqrt(a_max * IDM_B)))
        a -= a_max * (s_star / max(gap, 0.05)) ** 2
    return a


def oracle_ego_trajectory(episode: Episode, config: Config, stop_after: float = GOAL_STOP_AFTER):
    """x(t_k) at every sim tick k = 0..K (K = duration/dt) for the kinematic ego.

    Intelligent-driver car following behind the lead + virtual stationary obstacles for any
    pedestrian that is in, or within PED_LOOKAHEAD seconds of entering, the ego lane corridor
    ahead; free cruise at config.desired_speed; stops past the goal.
    """
    c, dt = config, config.sim_dt
    K = int(round(c.duration / dt))
    n_look = int(PED_LOOKAHEAD / dt) + 1
    times = np.arange(K + n_look + 2) * dt
    pos = TrafficWorld(episode, c).positions(times)  # (K', N, 2)
    nv = len(episode.vehicles)
    ped_idx = list(range(nv, episode.n_agents))
    half_len = c.ego_half_length
    ped_half = HALF_SIZES["pedestrian"]
    lead_half = HALF_SIZES["vehicle"][0]
    corridor = c.ego_half_width + CORRIDOR_MARGIN  # |y - lane_y| bound
    x, v = 0.0, float(episode.ego_speed)
    xs, vs = [x], [v]
    for k in range(K):
        a_cmd = _idm_accel(v, c.desired_speed, c.max_accel)
        # lead vehicle (agent 0, same lane, +x)
        lead_x, lead_v = pos[k, 0, 0], (pos[k + 1, 0, 0] - pos[k, 0, 0]) / dt
        gap = lead_x - lead_half - (x + half_len)
        if gap > -5.0 and lead_x > x:
            a_cmd = min(a_cmd, _idm_accel(v, c.desired_speed, c.max_accel, gap, v - lead_v))
        # pedestrians that are or will be in the ego corridor ahead
        for j in ped_idx:
            fut = pos[k : k + n_look : 2, j]  # sampled every 0.1 s
            in_corr = np.abs(fut[:, 1] - c.lane_y) < corridor + ped_half[1]
            ahead = fut[:, 0] - ped_half[0] > x + half_len - 0.2
            if np.any(in_corr & ahead):
                px = float(fut[in_corr & ahead][:, 0].min())  # nearest point of its corridor path
                gap_p = px - ped_half[0] - (x + half_len)
                a_cmd = min(a_cmd, _idm_accel(v, c.desired_speed, c.max_accel, gap_p, v))
        # goal: stop beyond goal_x
        if x > c.goal_x:
            gap_g = (c.goal_x + stop_after) - (x + half_len)
            a_cmd = min(a_cmd, _idm_accel(v, c.desired_speed, c.max_accel, gap_g, v))
        a_cmd = float(np.clip(a_cmd, -IDM_MAX_BRAKE, c.max_accel))
        v_new = max(0.0, v + a_cmd * dt)
        x += 0.5 * (v + v_new) * dt
        v = v_new
        xs.append(x)
        vs.append(v)
    return np.array(xs), np.array(vs)


def oracle_plan(episode: Episode, config: Config, min_gap=0.5):
    """Oracle trajectory; retries other stop points beyond the goal if a pedestrian would
    walk into the parked ego. Returns (xs, vs, stop_after, min_gap)."""
    best = None
    for stop_after in (GOAL_STOP_AFTER, 8.0, 22.0, 4.0, 30.0, 12.0, 18.0):
        xs, vs = oracle_ego_trajectory(episode, config, stop_after)
        g, _ = oracle_check(episode, config, xs)
        if best is None or g > best[3]:
            best = (xs, vs, stop_after, g)
        if g >= min_gap:
            break
    return best


def oracle_check(episode: Episode, config: Config, xs):
    """Min box gap between the oracle ego and every agent (script space)."""
    K = len(xs)
    pos = TrafficWorld(episode, config).positions(np.arange(K) * config.sim_dt)
    ego = np.stack([xs, np.full(K, config.lane_y)], axis=1)
    ego_half = np.array([config.ego_half_length, config.ego_half_width])
    halves = np.array([HALF_SIZES[s.kind] for s in episode.agent_specs()])
    sep = np.abs(pos - ego[:, None]) - ego_half - halves[None]
    gaps = sep.max(axis=-1)  # (K, N)
    return float(gaps.min()), gaps.min(axis=0)


# ---------------------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------------------


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _ego_vehicle_stats(v):
    return {"max_speed": float(np.max(v)), "end_speed": float(v[-1])}


def record_episode(seed, split=None, out_root=OUT_ROOT, client=None, session=None,
                   config: Config | None = None, overwrite=False, log=print):
    """Record one seed. Returns the output directory. Raises on failure (CLI logs it)."""
    import carla

    config = config or Config()
    split = split or split_of(seed)
    out_root = Path(out_root)
    final = out_root / f"seed_{seed:05d}"
    if final.exists() and (final / "meta.json").exists() and not overwrite:
        log(f"[record] seed {seed}: exists, skipping")
        return final
    tmp = out_root / f".tmp_seed_{seed:05d}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    t_start = time.time()
    try:
        episode = sample_episode(seed, config)
        xs, vs, stop_after, min_gap_script = oracle_plan(episode, config)
        if min_gap_script <= 0.2:
            raise RuntimeError(f"oracle would come within {min_gap_script:.2f} m of an agent")
        K = len(xs) - 1
        dt = config.sim_dt
        specs = episode.agent_specs()
        N = len(specs)
        frames_rgb = []
        positions = np.zeros((K + 1, N, 2))
        yaws = np.zeros((K + 1, N))
        ego = np.zeros((K + 1, 4))
        cam = np.zeros((K + 1, 6))
        corners = np.zeros((K + 1, N, 8, 3), np.float32)
        ego_corners = np.zeros((K + 1, 8, 3), np.float32)
        clearance = np.zeros(K + 1)
        collided = np.zeros(K + 1, bool)
        collisions = []
        own_session = session is None
        scene = CarlaScene(client, config, episode, ego_mode="kinematic", session=session, log=log)
        with scene:
            frame = scene.frame
            f = scene.begin()
            for k in range(K + 1):
                if k > 0:
                    f = scene.step(ego_x=float(xs[k]))
                frames_rgb.append(f.rgb)
                positions[k], yaws[k], ego[k], cam[k] = f.positions, f.yaws, f.ego, f.cam
                corners[k], ego_corners[k] = f.corners, f.ego_corners
                clearance[k], collided[k] = f.clearance, f.collided
                if f.collided:
                    collisions.append((k, list(f.collision_with)))
            blueprints = list(scene.blueprints)
            ego_extent = [scene.ego_extent.x, scene.ego_extent.y, scene.ego_extent.z]
            agent_extents = [[a.bounding_box.extent.x, a.bounding_box.extent.y, a.bounding_box.extent.z]
                             for a in scene.actors]
            road = frame.describe()
            frame_origin = frame.origin.tolist()
            frame_yaw, frame_lw, map_name = frame.yaw_deg, frame.lane_width, frame.map_name
        times = np.arange(K + 1) * dt
        script = scene.script_pos[: K + 1]
        err = np.linalg.norm(positions - script, axis=-1)  # (K+1, N)
        veh = [i for i, s in enumerate(specs) if s.kind == "vehicle"]
        ped = [i for i, s in enumerate(specs) if s.kind == "pedestrian"]
        replay_error = {
            "vehicle_max": float(err[:, veh].max()), "vehicle_mean": float(err[:, veh].mean()),
            "pedestrian_max": float(err[:, ped].max()), "pedestrian_mean": float(err[:, ped].mean()),
            "ego_x_max": float(np.abs(ego[:, 0] - xs).max()),
            "ego_y_max": float(np.abs(ego[:, 1] - config.lane_y).max()),
        }
        if clearance.min() <= 0.0 or collided.any():
            raise RuntimeError(
                f"oracle ego overlapped an agent (min clearance {clearance.min():.2f} m, "
                f"collision events {collisions[:3]})")

        # ---- files ------------------------------------------------------------------
        np.savez_compressed(
            tmp / "states.npz", times=times, positions=positions, yaws=yaws, ego=ego, cam=cam,
            corners=corners, ego_corners=ego_corners, clearance=clearance,
        )
        write_video(frames_rgb, tmp / "video.mp4", fps=int(round(1.0 / dt)))
        intr = project_info(config)
        stride = max(1, int(round(1.0 / (config.clip_fps * dt))))
        clips = []
        for t in config.vlm_times:
            idx = int(round(t / dt))
            ids = clip_indices(idx, config, stride)
            name = f"t_{t:04.1f}"
            raw, ann, fr_json = [], [], []
            for i in ids:
                boxes = frame_boxes(specs, corners[i], ego_corners[i], cam[i], intr)
                raw.append(frames_rgb[i])
                ann.append(draw_boxes(frames_rgb[i], boxes, specs))
                fr_json.append({"tick": int(i), "time": float(i * dt), "boxes": boxes})
            write_video(raw, tmp / "clips" / f"{name}.mp4", fps=config.clip_fps)
            write_video(ann, tmp / "clips_annot" / f"{name}.mp4", fps=config.clip_fps)
            (tmp / "clips" / f"{name}.json").write_text(
                json.dumps({"t": float(t), "issue_tick": idx, "ticks": ids, "frames": fr_json},
                           default=_json_default))
            clips.append({"t": float(t), "name": name, "issue_tick": idx, "ticks": ids})
        meta = {
            "seed": seed, "split": split, "map": map_name,
            "road_frame": {"origin": frame_origin, "yaw_deg": frame_yaw, "lane_width": frame_lw,
                           "road": road},
            "config": config.descriptor(),
            "agents": [dict(asdict(s), blueprint=bp, bbox_extent=ext)
                       for s, bp, ext in zip(specs, blueprints, agent_extents)],
            "episode": episode.to_dict(),
            "camera": intr,
            "clips": clips,
            "ego": {"blueprint": "vehicle.tesla.model3", "bbox_extent": ego_extent, "mode": "kinematic",
                    "driver": "oracle_idm", "goal_stop_after": stop_after, **_ego_vehicle_stats(ego[:, 2]),
                    "min_clearance": float(clearance.min()), "final_x": float(ego[-1, 0])},
            "replay_error": replay_error,
            "labels": {"agent_label_format": "V<i> vehicles, P<i> pedestrians (i = agent index)"},
            "wall_time_s": time.time() - t_start,
        }
        (tmp / "meta.json").write_text(json.dumps(meta, default=_json_default, indent=1))
        if final.exists():
            shutil.rmtree(final)
        tmp.rename(final)
        log(f"[record] seed {seed} ({split}) ok in {time.time() - t_start:.1f}s "
            f"replay err veh {replay_error['vehicle_max']:.3f} ped {replay_error['pedestrian_max']:.3f} "
            f"min clearance {clearance.min():.2f} m, x_end {ego[-1, 0]:.1f}")
        return final
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


# ---------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------


def _log_failure(out_root, seed, split, exc, tb):
    path = Path(out_root) / "failures.json"
    data = json.loads(path.read_text()) if path.exists() else []
    data = [d for d in data if d.get("seed") != seed]
    data.append({"seed": seed, "split": split, "error": f"{type(exc).__name__}: {exc}",
                 "traceback": tb, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    path.write_text(json.dumps(data, indent=1))


def _clear_failure(out_root, seed):
    path = Path(out_root) / "failures.json"
    if path.exists():
        data = [d for d in json.loads(path.read_text()) if d.get("seed") != seed]
        path.write_text(json.dumps(data, indent=1))


def restart_server(log=print):
    script = PROJECT_ROOT / "scripts" / "carla_server.sh"
    log("[record] restarting CARLA server")
    subprocess.run(["bash", str(script), "stop"], check=False, capture_output=True)
    time.sleep(3)
    subprocess.run(["bash", str(script), "start"], check=False, capture_output=True)
    time.sleep(10)


def _connect(host, port):
    import carla

    for attempt in range(30):
        try:
            client = carla.Client(host, port)
            client.set_timeout(120.0)
            client.get_world()
            return client
        except Exception:
            time.sleep(5)
    raise RuntimeError("cannot connect to CARLA")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "cal", "test", "all"], default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--out", default=str(OUT_ROOT))
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    args = ap.parse_args(argv)
    if args.seeds:
        seeds = list(args.seeds)
    elif args.split in (None, "all"):
        seeds = [s for name in ("train", "test", "cal") for s in SPLITS[name]]
    else:
        seeds = SPLITS[args.split]
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    config = Config()
    client = _connect(args.host, args.port)
    session = CarlaSession(client, config)
    session.open()
    ok, failed, t0 = 0, 0, time.time()
    try:
        for seed in seeds:
            split = split_of(seed)
            for attempt in (0, 1):
                try:
                    record_episode(seed, split, out_root, client, session, config, args.overwrite)
                    _clear_failure(out_root, seed)
                    ok += 1
                    break
                except BaseException as exc:  # noqa: BLE001 - log everything, never skip silently
                    if isinstance(exc, KeyboardInterrupt):
                        raise
                    tb = traceback.format_exc()
                    print(f"[record] seed {seed} FAILED (attempt {attempt + 1}): {exc}")
                    crashed = any(k in tb for k in ("time-out", "timeout", "Connection", "RuntimeError: rpc"))
                    if attempt == 0 and crashed:
                        try:
                            session.close()
                        except Exception:
                            pass
                        restart_server()
                        client = _connect(args.host, args.port)
                        session = CarlaSession(client, config)
                        session.open()
                        continue
                    _log_failure(out_root, seed, split, exc, tb)
                    failed += 1
                    break
    finally:
        session.close()
    print(f"[record] done: {ok} ok, {failed} failed, {time.time() - t0:.0f}s total")


if __name__ == "__main__":
    main()
