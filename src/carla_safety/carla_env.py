"""CARLA adapter: one road, replayed exogenous traffic, an ego (kinematic or physics), chase camera.

Time convention (synchronous mode, dt = config.sim_dt):
  * ``begin()`` places everything at t = 0 and ticks once -> frame i = 0 (time 0).
  * ``step(...)`` commands the exogenous actors for time t_{i+1} = (i+1) dt, advances ONE tick
    and returns frame i+1: every actor pose in the frame is the CARLA READ-BACK after that tick
    (road frame), the camera image is the one rendered for the same tick.
  * kinematic ego: ``step(ego_x=x_{i+1})`` teleports the ego to road-frame x (lane centre y).
  * physics ego: ``step(control=carla.VehicleControl(...))``; the ego pose is read back.
The tracked state (positions / yaws of all agents) is therefore what the real simulator did,
not the script, and is what the pipeline uses.
"""

from __future__ import annotations

import math
import queue
import time
from dataclasses import dataclass, field

import numpy as np

from .carla_road import (
    MAP_SEARCH_ORDER,
    PROJECT_ROOT,
    ROAD_JSON,
    RoadFrame,
    build_ground_grid,
    load_road,
    road_from_dict,
    select_road,
)
from .config import HALF_SIZES, Config
from .scenario import Episode, TrafficWorld

try:  # the carla client is only installed in the project venv
    import carla
except ImportError:  # pragma: no cover
    carla = None

EGO_BLUEPRINT = "vehicle.tesla.model3"
EGO_COLOR = "200,30,30"
# Ordinary sedans for the lead / oncoming vehicle (picked deterministically per seed).
SEDANS = (
    "vehicle.lincoln.mkz",
    "vehicle.ue4.mercedes.ccc",
    "vehicle.dodge.charger",
    "vehicle.kia.niro",
    "vehicle.ue4.ford.mustang",
    "vehicle.mini.cooper",
    "vehicle.ue4.audi.tt",
)
WALKER_Z = 0.95  # actor origin above ground for a standing walker (measured 0.94-0.97)
HIDE_LABELS = ("Car", "Truck", "Bus", "Motorcycle", "Bicycle", "Vehicles")
HIDE_LAT = 25.0  # hide parked vehicles / vegetation within this lateral distance (m)
HIDE_X = (-70.0, 250.0)


@dataclass
class Frame:
    index: int
    time: float
    positions: np.ndarray  # (N, 2) road frame, read back
    yaws: np.ndarray  # (N,) road frame (rad)
    ego: np.ndarray  # (4,) x, y, speed, yaw (road frame)
    cam: np.ndarray  # (6,) world x, y, z, pitch, yaw, roll of the camera
    corners: np.ndarray  # (N, 8, 3) world 3-D box corners of each agent
    ego_corners: np.ndarray  # (8, 3)
    rgb: np.ndarray | None = None  # (H, W, 3) uint8
    collided: bool = False  # collision-sensor event this tick
    collision_with: tuple = ()
    clearance: float = math.inf  # min axis-aligned box gap to any agent (negative = overlap)
    overlap: bool = False


def box_gap(ego_xy, agent_xy, ego_half, agent_halves):
    """Axis-aligned box gap per agent (>0 separated, <=0 overlapping), as in scenario._min_gap."""
    sep = np.abs(agent_xy - np.asarray(ego_xy)[None]) - ego_half[None] - agent_halves
    return sep.max(axis=-1)


def project_info(config: Config):
    f = config.image_width / (2.0 * math.tan(math.radians(config.fov) / 2.0))
    return {"width": config.image_width, "height": config.image_height, "fov": config.fov,
            "fx": f, "fy": f, "cx": config.image_width / 2.0, "cy": config.image_height / 2.0,
            "cam_back": config.cam_back, "cam_height": config.cam_height,
            "cam_pitch": config.cam_pitch}


# ---------------------------------------------------------------------------------------
# Session: map, settings, weather, hidden objects (shared by many episodes)
# ---------------------------------------------------------------------------------------


class CarlaSession:
    def __init__(self, client, config: Config, map_name: str | None = None, log=print,
                 road_path=ROAD_JSON):
        self.client, self.config, self.log = client, config, log
        self.map_name = map_name
        self.road_path = road_path
        self.frame: RoadFrame | None = None
        self.world = None
        self._orig_settings = None
        self.hidden: set = set()

    def __enter__(self):
        try:
            self.open()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, *exc):
        self.close()

    def open(self):
        client, cfg = self.client, self.config
        client.set_timeout(120.0)
        frame = load_road(self.road_path)
        if self.map_name is not None and frame is not None and frame.map_name != self.map_name:
            frame = None  # cached road belongs to another map
        if frame is None:
            maps = (self.map_name,) if self.map_name else MAP_SEARCH_ORDER
            frame = select_road(carla, client, cfg, maps, path=self.road_path, log=self.log)
        self.frame = frame
        world = client.get_world()
        if world.get_map().name.split("/")[-1] != frame.map_name:
            self.log(f"[env] loading {frame.map_name}")
            world = client.load_world(frame.map_name)
        # fresh world: clears stray actors, leftover debug drawings and hidden-object state
        world = client.reload_world()
        self.world = world
        self._orig_settings = world.get_settings()
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = cfg.sim_dt
        world.apply_settings(s)
        world.set_weather(carla.WeatherParameters.ClearNoon)
        self.hidden = self._hide_objects()
        world.tick()

    def close(self):
        world = self.world
        if world is None:
            return
        try:
            if self.hidden:
                world.enable_environment_objects(self.hidden, True)
                self.hidden = set()
        except Exception:
            pass
        try:
            if self._orig_settings is not None:
                world.apply_settings(self._orig_settings)
        except Exception:
            pass
        self.world = None

    def _hide_objects(self):
        world, frame = self.world, self.frame
        ids = set()
        labels = [getattr(carla.CityObjectLabel, n, None) for n in HIDE_LABELS]
        labels.append(carla.CityObjectLabel.Vegetation)
        for label in labels:
            if label is None:
                continue
            try:
                objs = world.get_environment_objects(label)
            except Exception:
                continue
            for o in objs:
                bb = o.bounding_box
                if label == carla.CityObjectLabel.Vegetation and max(
                        bb.extent.x, bb.extent.y, bb.extent.z) > 30.0:
                    continue
                x, y = frame.to_road_xy(bb.location.x, bb.location.y)
                if HIDE_X[0] < x < HIDE_X[1] and abs(y) < HIDE_LAT:
                    ids.add(o.id)
        if ids:
            world.enable_environment_objects(ids, False)
        self.log(f"[env] hid {len(ids)} parked-vehicle / vegetation objects near the road")
        return ids


# ---------------------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------------------


class CarlaScene:
    """Spawn + replay one episode. Use as a context manager; cleanup always runs."""

    def __init__(self, client, config: Config, episode: Episode, map_name: str | None = None,
                 ego_mode: str = "kinematic", session: CarlaSession | None = None,
                 camera: bool = True, log=print):
        assert ego_mode in ("kinematic", "physics")
        self.client, self.config, self.episode = client, config, episode
        self.map_name, self.ego_mode, self.use_camera, self.log = map_name, ego_mode, camera, log
        self.session = session
        self._own_session = session is None
        self.specs = episode.agent_specs()
        self.n = len(self.specs)
        self.actors: list = []  # agent actors, index == AgentSpec.index
        self.ego = None
        self.cam = None
        self.col = None
        self._to_destroy: list = []
        self._img_q: queue.Queue = queue.Queue()
        self._col_q: queue.Queue = queue.Queue()
        self.index = -1
        self.blueprints: list[str] = []
        self.ego_half = np.array([config.ego_half_length, config.ego_half_width])
        self.agent_halves = np.array([HALF_SIZES[s.kind] for s in self.specs])
        self._ego_prev_x = 0.0
        self._ego_prev_speed = episode.ego_speed

    # -- context manager ----------------------------------------------------------------
    def __enter__(self):
        try:
            self._setup()
        except BaseException:
            self.cleanup()
            raise
        return self

    def __exit__(self, *exc):
        self.cleanup()

    @property
    def frame(self) -> RoadFrame:
        return self.session.frame

    @property
    def world(self):
        return self.session.world

    # -- setup --------------------------------------------------------------------------
    def _setup(self):
        cfg, ep = self.config, self.episode
        if self._own_session:
            self.session = CarlaSession(self.client, cfg, self.map_name, log=self.log)
            self.session.open()
        world, frame = self.world, self.frame
        stray = [a for a in world.get_actors()
                 if a.type_id.startswith(("walker.", "vehicle.", "controller.", "sensor."))]
        for a in stray:
            try:
                if a.type_id.startswith("sensor."):
                    a.stop()
                a.destroy()
            except Exception:
                pass
        if stray:
            self.log(f"[env] destroyed {len(stray)} stray actors left in the world")
            world.tick()
        self.dt = cfg.sim_dt
        # exogenous script, sampled at every tick (+ margin for forward differences)
        n_ticks = int(math.ceil((cfg.duration + 2.0) / self.dt)) + 2
        times = np.arange(n_ticks) * self.dt
        tw = TrafficWorld(ep, cfg)
        self.script_times = times
        self.script_pos = tw.positions(times)  # (K, N, 2)
        self.script_yaw = tw.headings(times)  # (K, N)
        self.script_vel = np.zeros_like(self.script_pos)
        self.script_vel[:-1] = (self.script_pos[1:] - self.script_pos[:-1]) / self.dt
        self.script_vel[-1] = self.script_vel[-2]

        bl = world.get_blueprint_library()
        rng = np.random.default_rng(np.random.SeedSequence([ep.seed, 4242]))
        walker_ids = sorted(b.id for b in bl.filter("walker.pedestrian.*"))
        walker_pick = rng.permutation(len(walker_ids))
        sedan_pick = rng.permutation(len(SEDANS))
        nv = len(ep.vehicles)
        for i, spec in enumerate(self.specs):
            if spec.kind == "vehicle":
                bp = bl.find(SEDANS[int(sedan_pick[i % len(SEDANS)])])
                if bp.has_attribute("color"):
                    vals = bp.get_attribute("color").recommended_values
                    if vals:
                        bp.set_attribute("color", vals[int(rng.integers(len(vals)))])
                z_off, tries = 0.3, (0.3, 0.6)
            else:
                bp = bl.find(walker_ids[int(walker_pick[(i - nv) % len(walker_ids)])])
                if bp.has_attribute("is_invincible"):
                    bp.set_attribute("is_invincible", "false")
                z_off, tries = WALKER_Z + 0.4, (WALKER_Z + 0.4, WALKER_Z + 1.0, WALKER_Z + 2.0)
            self.blueprints.append(bp.id)
            actor = None
            for z in tries:
                tf = frame.carla_transform(carla, *self.script_pos[0, i], self.script_yaw[0, i],
                                           z_off=z, pitch=spec.kind == "vehicle")
                actor = world.try_spawn_actor(bp, tf)
                if actor is not None:
                    break
            if actor is None:  # blocked by props: spawn high in the air, physics is disabled below
                for z in (15.0, 40.0):
                    tf = frame.carla_transform(carla, *self.script_pos[0, i], self.script_yaw[0, i],
                                               z_off=z, pitch=False)
                    actor = world.try_spawn_actor(bp, tf)
                    if actor is not None:
                        break
            if actor is None:
                raise RuntimeError(f"could not spawn agent {i} ({bp.id})")
            self._to_destroy.append(actor)
            self.actors.append(actor)
            actor.set_simulate_physics(False)

        # ego
        ego_bp = bl.find(EGO_BLUEPRINT)
        if ego_bp.has_attribute("color"):
            ego_bp.set_attribute("color", EGO_COLOR)
        if ego_bp.has_attribute("role_name"):
            ego_bp.set_attribute("role_name", "hero")
        v0 = ep.ego_speed
        x0 = -v0 * self.dt if self.ego_mode == "physics" else 0.0
        tf = frame.carla_transform(carla, x0, cfg.lane_y, 0.0, z_off=0.1)
        self.ego = world.try_spawn_actor(ego_bp, tf)
        if self.ego is None:
            raise RuntimeError("could not spawn ego")
        self._to_destroy.append(self.ego)
        self.ego_extent = self.ego.bounding_box.extent
        if self.ego_mode == "kinematic":
            self.ego.set_simulate_physics(False)
        else:
            self._set_ego_velocity(v0)

        # sensors
        if self.use_camera:
            cam_bp = bl.find("sensor.camera.rgb")
            cam_bp.set_attribute("image_size_x", str(cfg.image_width))
            cam_bp.set_attribute("image_size_y", str(cfg.image_height))
            cam_bp.set_attribute("fov", str(cfg.fov))
            cam_bp.set_attribute("sensor_tick", "0.0")
            ctf = carla.Transform(carla.Location(x=-cfg.cam_back, z=cfg.cam_height),
                                  carla.Rotation(pitch=cfg.cam_pitch))
            self.cam = world.spawn_actor(cam_bp, ctf, attach_to=self.ego,
                                         attachment_type=carla.AttachmentType.Rigid)
            self._to_destroy.append(self.cam)
            self.cam.listen(self._img_q.put)
        col_bp = bl.find("sensor.other.collision")
        self.col = world.spawn_actor(col_bp, carla.Transform(), attach_to=self.ego)
        self._to_destroy.append(self.col)
        self.col.listen(self._col_q.put)

    def _set_ego_velocity(self, v):
        c, s = self.frame._cs
        self.ego.set_target_velocity(carla.Vector3D(v * c, v * s, 0.0))
        self.ego.set_target_angular_velocity(carla.Vector3D(0, 0, 0))

    # -- time stepping ------------------------------------------------------------------
    def _command_agents(self, k):
        """Teleport all exogenous actors to their scripted pose at tick index k."""
        frame, dt = self.frame, self.dt
        k = min(k, len(self.script_times) - 1)
        for i, spec in enumerate(self.specs):
            x, y = self.script_pos[k, i]
            th = self.script_yaw[k, i]
            actor = self.actors[i]
            if spec.kind == "vehicle":
                actor.set_transform(frame.carla_transform(carla, x, y, th, z_off=0.0))
                continue
            vel = self.script_vel[k, i]
            sp = float(np.hypot(*vel))
            # physics is disabled for walkers (no pushing between overlapping walkers / props):
            # the pose is teleported exactly; WalkerControl(speed) only drives the walk animation.
            actor.set_transform(frame.carla_transform(carla, x, y, th, z_off=WALKER_Z, pitch=False))
            if sp > 0.05:
                d = frame.to_world_xy(vel[0] / sp, vel[1] / sp)
                o = frame.to_world_xy(0.0, 0.0)
                actor.apply_control(carla.WalkerControl(
                    direction=carla.Vector3D(float(d[0] - o[0]), float(d[1] - o[1]), 0.0), speed=sp))
            else:
                actor.apply_control(carla.WalkerControl(speed=0.0))

    def _next_image(self, frame_id):
        while True:
            img = self._img_q.get(timeout=20.0)
            if img.frame >= frame_id:
                return img

    def _read(self, frame_id) -> Frame:
        cfg, frame = self.config, self.frame
        snap = self.world.get_snapshot()
        pos = np.zeros((self.n, 2))
        yaw = np.zeros(self.n)
        corners = np.zeros((self.n, 8, 3))
        for i, actor in enumerate(self.actors):
            t = snap.find(actor.id).get_transform()
            pos[i] = frame.to_road_xy(t.location.x, t.location.y)
            yaw[i] = frame.to_road_yaw(t.rotation.yaw)
            corners[i] = [[p.x, p.y, p.z] for p in actor.bounding_box.get_world_vertices(t)]
        es = snap.find(self.ego.id)
        et = es.get_transform()
        ex, ey = frame.to_road_xy(et.location.x, et.location.y)
        eyaw = float(frame.to_road_yaw(et.rotation.yaw))
        if self.ego_mode == "physics":
            vel = es.get_velocity()
            c, s = frame._cs
            speed = float(vel.x * c + vel.y * s)  # signed forward speed along the road
        else:
            speed = (float(ex) - self._ego_prev_x) / self.dt if self.index > 0 else self.episode.ego_speed
        self._ego_prev_x = float(ex)
        ego_corners = np.array([[p.x, p.y, p.z] for p in self.ego.bounding_box.get_world_vertices(et)])
        ct = snap.find(self.cam.id).get_transform() if self.cam is not None else et
        cam = np.array([ct.location.x, ct.location.y, ct.location.z,
                        ct.rotation.pitch, ct.rotation.yaw, ct.rotation.roll])
        rgb = None
        if self.cam is not None:
            img = self._next_image(frame_id)
            arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape((img.height, img.width, 4))
            rgb = arr[:, :, 2::-1].copy()
        events = []
        while True:
            try:
                events.append(self._col_q.get_nowait())
            except queue.Empty:
                break
        ego_xy = np.array([ex, ey])
        gaps = box_gap(ego_xy, pos, self.ego_half, self.agent_halves) if self.n else np.array([np.inf])
        clearance = float(gaps.min())
        return Frame(
            index=self.index, time=self.index * self.dt, positions=pos, yaws=yaw,
            ego=np.array([ex, ey, speed, eyaw]), cam=cam, corners=corners, ego_corners=ego_corners,
            rgb=rgb, collided=bool(events),
            collision_with=tuple(e.other_actor.type_id for e in events),
            clearance=clearance, overlap=clearance <= 0.0,
        )

    def begin(self) -> Frame:
        """Place everything at t = 0, tick once, return frame 0."""
        self.index = 0
        self._command_agents(0)
        if self.ego_mode == "kinematic":
            self.ego.set_transform(self.frame.carla_transform(carla, 0.0, self.config.lane_y, 0.0, z_off=0.0))
        fid = self.world.tick()
        f = self._read(fid)
        return f

    def step(self, ego_x: float | None = None, control=None, ego_yaw: float = 0.0) -> Frame:
        """Advance one tick (see module docstring)."""
        self.index += 1
        self._command_agents(self.index)
        if self.ego_mode == "kinematic":
            if ego_x is None:
                raise ValueError("kinematic ego needs ego_x")
            tf = self.frame.carla_transform(carla, float(ego_x), self.config.lane_y, ego_yaw, z_off=0.0)
            self.ego.set_transform(tf)
        elif control is not None:
            self.ego.apply_control(control)
        fid = self.world.tick()
        return self._read(fid)

    # -- cleanup ------------------------------------------------------------------------
    def cleanup(self):
        for a in (self.cam, self.col):
            if a is not None:
                try:
                    a.stop()
                except Exception:
                    pass
        for a in reversed(self._to_destroy):
            try:
                if a.is_alive:
                    a.destroy()
            except Exception:
                pass
        self._to_destroy = []
        self.actors, self.ego, self.cam, self.col = [], None, None, None
        if self.session is not None and self.session.world is not None:
            try:
                self.session.world.tick()
            except Exception:
                pass
            if self._own_session:
                self.session.close()
