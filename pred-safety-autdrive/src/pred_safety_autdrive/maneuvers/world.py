"""Three exogenous traffic families. Seeds/hidden parameters never enter observations."""

from dataclasses import asdict, dataclass

import mujoco
import numpy as np

from ..scene import car_body
from ..types import Observation

KINDS = ("intersection", "lane_change", "overtaking")
TITLES = (
    "Crossing an intersection",
    "Changing lanes around a stopped car",
    "Overtaking with oncoming traffic",
)
LANE = 2.25
BODY = np.array([2.15, 0.86])


@dataclass(frozen=True)
class Config:
    dt: float = 0.02
    decision_dt: float = 0.2
    forecast_dt: float = 0.2
    horizon: float = 8.0
    duration: float = 24.0
    goal: float = 78.0
    margin: float = 0.45
    noise: float = 0.02

    @property
    def offsets(self):
        return np.arange(round(self.horizon / self.forecast_dt) + 1) * self.forecast_dt

    @property
    def issues(self):
        return np.arange(round(self.duration / self.decision_dt) + 1) * self.decision_dt

    def descriptor(self):
        return asdict(self)


def routes(kind):
    if kind == "intersection":
        return (
            ["crossing_car", "following_car"],
            np.array([[0.0, 1.0], [0.0, 1.0]]),
            np.array([9.0, 9.0]),
        )
    if kind == "lane_change":
        return (
            ["stopped_car", "approaching_car"],
            np.array([[1.0, 0.0], [1.0, 0.0]]),
            np.array([0.0, 12.0]),
        )
    if kind == "overtaking":
        return (
            ["slow_car", "oncoming_car"],
            np.array([[1.0, 0.0], [-1.0, 0.0]]),
            np.array([3.5, 10.0]),
        )
    raise ValueError(f"Unknown maneuver: {kind}")


class World:
    def __init__(self, kind, seed, config):
        self.kind, self.seed, self.config = kind, int(seed), config
        self.names, self.directions, self.bounds = routes(kind)
        rng = np.random.default_rng(seed)
        self.ego_speed = float(rng.uniform(6.8, 7.2))
        if kind == "intersection":
            speed = rng.uniform(6.7, 7.8)
            self.start = np.array([[37.25, rng.uniform(-39, -34)], [37.25, rng.uniform(-58, -53)]])
            self.speeds = np.array([speed, speed])
        elif kind == "lane_change":
            self.start = np.array([[rng.uniform(33, 36), -LANE], [rng.uniform(-20, -16), LANE]])
            self.speeds = np.array([0.0, rng.uniform(10.0, 11.5)])
        else:
            self.start = np.array([[rng.uniform(17, 19), -LANE], [rng.uniform(57, 63), LANE]])
            self.speeds = np.array([rng.uniform(2.6, 3.3), rng.uniform(8.0, 9.5)])
        self.half_sizes = np.tile(BODY[::-1] if kind == "intersection" else BODY, (2, 1))

    def positions(self, times):
        t = np.asarray(times)
        return self.start + t[..., None, None] * (self.speeds[:, None] * self.directions)

    def observe(self, time):
        history_times = np.maximum(0.0, time - np.array([0.4, 0.2, 0.0]))
        # Measurement noise is deterministic by time, independent of controller/termination.
        history = []
        for t in history_times:
            rng = np.random.default_rng([self.seed, round(t * 1000), 615])
            history.append(
                self.positions(t) + rng.uniform(-self.config.noise, self.config.noise, (2, 2))
            )
        history = np.array(history)
        elapsed = history_times[-1] - history_times[0]
        if elapsed > 0:
            velocity = (history[-1] - history[0]) / elapsed
        else:
            # A simulated velocity sensor is available at initialization.
            rng = np.random.default_rng([self.seed, 711])
            velocity = self.speeds[:, None] * self.directions + rng.uniform(-0.05, 0.05, (2, 2))
        return Observation(time, history[-1], velocity, history_times, history)


def scene_xml(kind, dt=0.02):
    routes(kind)
    geoms = []

    def box(x, y, z, sx, sy, sz, color):
        geoms.append(
            f'<geom type="box" pos="{x} {y} {z}" size="{sx} {sy} {sz}" rgba="{color}" contype="0" conaffinity="0"/>'
        )

    road = "0.14 0.18 0.22 1"
    white = "0.94 0.94 0.90 1"
    box(40, 0, -0.04, 90, 4.5, 0.04, road)
    if kind == "intersection":
        box(35, 0, -0.035, 4.5, 80, 0.035, road)
        for y in range(-70, 75, 6):
            if abs(y) > 6:
                box(35, y, 0.01, 0.04, 1.5, 0.01, "1 .78 .25 1")
        for x in (30, 40):
            box(x, -LANE if x < 35 else LANE, 0.02, 0.12, 1.9, 0.01, white)
    for x in range(-45, 130, 6):
        if kind != "intersection" or abs(x - 35) > 7:
            box(x, 0, 0.01, 1.5, 0.045, 0.01, white if kind == "lane_change" else "1 .78 .25 1")
    for y in (-4.4, 4.4):
        for x in range(-45, 130, 5):
            if kind != "intersection" or abs(x - 35) > 7:
                box(x, y, 0.01, 2.5, 0.045, 0.01, white)
    for x in (-8, 8, 57, 78, 100):
        for y in (-12, 12):
            box(x, y, 2.0, 4, 2.0, 2.0, "0.48 0.56 0.61 1")
    return f'''<mujoco model="{kind}"><compiler angle="degree"/>
      <option timestep="{dt}" gravity="0 0 0" integrator="Euler"/>
      <visual><global offwidth="1280" offheight="720"/><quality shadowsize="2048"/></visual>
      <default><joint damping="0" armature="0"/></default>
      <worldbody><light pos="30 -20 50" dir="0 0 -1" diffuse=".8 .8 .8"/>
      <geom type="plane" size="200 150 .1" rgba=".27 .39 .30 1" contype="0" conaffinity="0"/>
      {"".join(geoms)}{car_body("ego", ".1 .7 .9 1", dynamic=True)}
      {car_body("actor0", ".96 .59 .16 1")}{car_body("actor1", ".7 .4 .78 1")}
      </worldbody><actuator>
      <motor joint="ego_x" gear="1200" ctrllimited="true" ctrlrange="-5.5 2"/>
      <motor joint="ego_y" gear="1200" ctrllimited="true" ctrlrange="-1.8 1.8"/>
      <motor joint="ego_yaw" gear="2500" ctrllimited="true" ctrlrange="-2 2"/>
      </actuator></mujoco>'''


def set_actors(model, data, kind, positions):
    directions = routes(kind)[1]
    for j in range(2):
        index = model.body(f"actor{j}").mocapid[0]
        angle = np.arctan2(directions[j, 1], directions[j, 0])
        data.mocap_pos[index] = [*positions[j], 0]
        data.mocap_quat[index] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]


class Simulation:
    def __init__(self, world):
        self.world = world
        self.model = mujoco.MjModel.from_xml_string(scene_xml(world.kind, world.config.dt))
        self.data = mujoco.MjData(self.model)
        self.data.qpos[1] = -LANE
        self.data.qvel[0] = world.ego_speed
        set_actors(self.model, self.data, world.kind, world.positions(0))
        mujoco.mj_forward(self.model, self.data)

    @property
    def state(self):
        return np.r_[self.data.qpos, self.data.qvel].copy()

    def step(self, action):
        self.data.ctrl[:] = action
        set_actors(
            self.model,
            self.data,
            self.world.kind,
            self.world.positions(self.data.time + self.world.config.dt),
        )
        mujoco.mj_step(self.model, self.data)

    def collision(self):
        ego = self.model.body("ego").id
        actors = {self.model.body(f"actor{j}").id for j in range(2)}
        return any(
            ego in (self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2])
            and bool(actors & {self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]})
            and c.dist <= 0
            for c in self.data.contact
        )
