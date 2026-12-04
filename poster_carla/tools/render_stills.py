"""Replay finished closed-loop runs kinematically in CARLA and capture 1920x1080 poster stills.

    uv run python poster_carla/tools/render_stills.py [--only seed:controller] [--test]

Cameras: chase, chase_boxes (annotate.py boxes), overview (oblique drone), topdown.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import queue
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import carla  # noqa: E402

from carla_safety.annotate import draw_boxes, frame_boxes  # noqa: E402
from carla_safety.carla_env import CarlaScene, CarlaSession  # noqa: E402
from carla_safety.config import Config  # noqa: E402
from carla_safety.scenario import sample_episode  # noqa: E402

OUT = ROOT / "poster_carla" / "carla_stills"
W, H = 1920, 1080
WARMUP = 30  # ticks replayed before each still (walker animation, TAA / Lumen convergence)

PLAN = {
    (10019, "nominal"): [2.0, 4.0, 4.2, 4.35],
    (10019, "gk_vlm_json_annot"): [2.0, 4.0, 4.35, 6.0, 22.0, 28.0],
    (10006, "nominal"): [2.0, 4.0, 5.3, 5.65],
    (10006, "gk_vlm_json_annot"): [2.0, 4.0, 5.65, 8.5, 22.0, 27.5],
}
CAMS = ("chase", "chase_boxes", "overview", "topdown")


def load_traj(seed, ctl):
    d = ROOT / "data" / "closed_loop" / ctl / f"seed_{seed:05d}"
    rows = list(csv.DictReader(open(d / "trajectory.csv")))
    t = np.array([float(r["t"]) for r in rows])
    pose = np.array([[float(r["x"]), float(r["y"]), float(r["yaw"])] for r in rows])
    res = json.loads((d / "result.json").read_text())
    if res["collision"]:  # the collision tick is not logged as a row: append the final pose
        t = np.append(t, t[-1] + 0.05)
        pose = np.vstack([pose, [res["final_x_m"], pose[-1, 1], pose[-1, 2]]])
    return t, pose


def look_at(src, dst):
    d = np.asarray(dst) - np.asarray(src)
    yaw = math.degrees(math.atan2(d[1], d[0]))
    pitch = math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])))
    return carla.Rotation(pitch=pitch, yaw=yaw, roll=0.0)


class Rig:
    def __init__(self, scene, cfg):
        self.scene, self.cfg = scene, cfg
        w, bl = scene.world, scene.world.get_blueprint_library()
        self.q = {k: queue.Queue() for k in ("chase", "overview", "topdown")}
        self.fov = {"chase": 90.0, "overview": 75.0, "topdown": 90.0}
        self.cams = {}
        for k in self.q:
            bp = bl.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(W))
            bp.set_attribute("image_size_y", str(H))
            bp.set_attribute("fov", str(self.fov[k]))
            bp.set_attribute("sensor_tick", "0.0")
            if k == "chase":
                tf = carla.Transform(carla.Location(x=-cfg.cam_back, z=cfg.cam_height),
                                     carla.Rotation(pitch=cfg.cam_pitch))
                cam = w.spawn_actor(bp, tf, attach_to=scene.ego, attachment_type=carla.AttachmentType.Rigid)
            else:
                cam = w.spawn_actor(bp, carla.Transform(carla.Location(0, 0, 200)))
            cam.listen(self.q[k].put)
            scene._to_destroy.append(cam)
            self.cams[k] = cam

    def place_free(self, ego_x):
        fr, cfg = self.scene.frame, self.cfg
        # overview: oncoming-side (left) verge, behind the crosswalk, high oblique
        tx = ego_x + 4.0 if ego_x > 43.0 else float(min(max(0.5 * (ego_x + cfg.crosswalk_x + 3.0), ego_x + 12.0), 46.0))
        cx, cy = tx - 19.0, 10.0
        cz = float(fr.ground_z(cx, cy)) + 12.0
        X, Y = fr.to_world_xy(cx, cy)
        TX, TY = fr.to_world_xy(tx + 1.0, 0.0)
        tz = float(fr.ground_z(tx, 0.0))
        src = (float(X), float(Y), cz)
        self.cams["overview"].set_transform(carla.Transform(carla.Location(*src),
                                            look_at(src, (float(TX), float(TY), tz))))
        # topdown: straight down over x = 40, road axis horizontal (+x to the right)
        X, Y = fr.to_world_xy(40.0, 0.0)
        z = float(fr.ground_z(40.0, 0.0)) + 36.0
        self.cams["topdown"].set_transform(carla.Transform(
            carla.Location(float(X), float(Y), z),
            carla.Rotation(pitch=-90.0, yaw=float(fr.yaw_deg - 90.0), roll=0.0)))

    def grab(self, fid):
        out = {}
        for k, q in self.q.items():
            while True:
                img = q.get(timeout=30.0)
                if img.frame >= fid:
                    break
            a = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))
            out[k] = a[:, :, 2::-1].copy()
        return out


def draw_crosswalk(scene, cfg, life=3.0):
    w, fr = scene.world, scene.frame
    x0, x1 = cfg.crosswalk_x - cfg.crosswalk_half_width, cfg.crosswalk_x + cfg.crosswalk_half_width
    g = int(__import__("os").environ.get("CWG", "40")); white = carla.Color(g, g, g, 255)

    def line(xa, ya, xb, yb, th):
        pa, pb = fr.to_world_xy(xa, ya), fr.to_world_xy(xb, yb)
        za, zb = float(fr.ground_z(xa, ya)) + 0.06, float(fr.ground_z(xb, yb)) + 0.06
        w.debug.draw_line(carla.Location(float(pa[0]), float(pa[1]), za),
                          carla.Location(float(pb[0]), float(pb[1]), zb),
                          thickness=th, color=white, life_time=life, persistent_lines=False)

    e = cfg.road_edge
    line(x0, -e, x0, e, 0.12)
    line(x1, -e, x1, e, 0.12)
    for y in np.arange(-e + 0.35, e, 0.7):  # zebra bars along the traffic direction
        line(x0, y, x1, y, 0.35)


def render_episode(session, cfg, seed, ctl, times, args):
    ep = sample_episode(seed, cfg)
    t_log, pose = load_traj(seed, ctl)
    errs = []
    scene = CarlaScene(session.client, cfg, ep, ego_mode="kinematic", session=session, camera=False)
    with scene:
        rig = Rig(scene, cfg)
        fx = W / (2.0 * math.tan(math.radians(90.0) / 2.0))
        intr = {"width": W, "height": H, "fov": 90.0, "fx": fx, "fy": fx, "cx": W / 2, "cy": H / 2}
        fr = scene.frame
        for tt in times:
            k_end = int(round(tt / cfg.sim_dt))
            for k in range(max(0, k_end - WARMUP), k_end + 1):
                scene.index = k
                scene._command_agents(k)
                kk = min(k, len(t_log) - 1)
                x, y, yaw = pose[kk]
                scene.ego.set_transform(fr.carla_transform(carla, float(x), float(y), float(yaw), z_off=0.0))
                rig.place_free(float(x))
                if not args.no_crosswalk:
                    draw_crosswalk(scene, cfg)
                fid = scene.world.tick()
            imgs = rig.grab(fid)
            snap = scene.world.get_snapshot()
            et = snap.find(scene.ego.id).get_transform()
            ex, ey = fr.to_road_xy(et.location.x, et.location.y)
            errs.append(float(np.hypot(ex - x, ey - y)))
            ct = snap.find(rig.cams["chase"].id).get_transform()
            cam = np.array([ct.location.x, ct.location.y, ct.location.z, ct.rotation.pitch,
                            ct.rotation.yaw, ct.rotation.roll])
            corners = np.array([[[p.x, p.y, p.z] for p in a.bounding_box.get_world_vertices(
                snap.find(a.id).get_transform())] for a in scene.actors])
            ecorn = np.array([[p.x, p.y, p.z] for p in scene.ego.bounding_box.get_world_vertices(et)])
            boxes = frame_boxes(scene.specs, corners, ecorn, cam, intr)
            imgs["chase_boxes"] = draw_boxes(imgs["chase"], boxes, scene.specs, font_size=34, width=4)
            # clearance (box gap) for the report
            from carla_safety.carla_env import box_gap
            pos = np.array([fr.to_road_xy(snap.find(a.id).get_transform().location.x,
                                          snap.find(a.id).get_transform().location.y) for a in scene.actors]).reshape(-1, 2)
            gap = float(box_gap(np.array([ex, ey]), pos, scene.ego_half, scene.agent_halves).min())
            for name in CAMS:
                p = OUT / f"seed{seed}_{ctl}_t{tt + 1e-6:04.1f}_{name}.png"
                Image.fromarray(imgs[name]).save(p)
            print(f"[{seed} {ctl}] t={tt:5.2f} ego x={x:6.2f} pos_err={errs[-1]:.4f} m  min box gap={gap:+.2f} m", flush=True)
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="seed:controller")
    ap.add_argument("--times", type=float, nargs="*", default=None)
    ap.add_argument("--crosswalk", dest="no_crosswalk", action="store_false",
                    help="draw debug crosswalk (blooms to a white blob in this build: off by default)")
    ap.set_defaults(no_crosswalk=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    client = carla.Client("localhost", 2000)
    client.set_timeout(120.0)
    allerr = []
    with CarlaSession(client, cfg) as session:
        for (seed, ctl), times in PLAN.items():
            if args.only and args.only != f"{seed}:{ctl}":
                continue
            allerr += render_episode(session, cfg, seed, ctl, args.times or times, args)
    print(f"max ego position error over all stills: {max(allerr):.4f} m")


if __name__ == "__main__":
    main()
