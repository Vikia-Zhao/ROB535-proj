"""Centre-of-mass kinematic bicycle, executed by a constrained MuJoCo rigid body.

State: [x, y, heading, speed]. Input: [acceleration, front steering angle].
An ideal velocity constraint is imposed with generalized forces before mj_step;
MuJoCo integrates the pose and resolves contacts. This is not a tire-force model.
Steering is bounded but instantaneous. The planner uses the same discrete model.
"""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .world import LANE, scene_xml, set_actors

WHEELBASE = 2.7
REAR_LENGTH = WHEELBASE / 2
MAX_STEER = 0.45
MAX_ACCEL = 2.0
MAX_BRAKE = 5.5
MAX_LATERAL_ACCEL = 3.0


def steering_limit(speed):
    # Conservative v^2 tan(delta)/L bound (cos(beta) <= 1).
    return min(MAX_STEER, np.arctan(WHEELBASE * MAX_LATERAL_ACCEL / max(speed**2, 0.1)))


def rates(state, command, dt):
    acceleration, steering = command
    if not np.isfinite(command).all() or not -MAX_BRAKE <= acceleration <= MAX_ACCEL:
        raise ValueError("Invalid bicycle acceleration")
    speed = max(0.0, state[3] + acceleration * dt)
    if abs(steering) > steering_limit(speed) + 1e-10:
        raise ValueError("Bicycle steering exceeds angle/lateral-acceleration bound")
    beta = np.arctan(REAR_LENGTH / WHEELBASE * np.tan(steering))
    return speed, np.array(
        [
            speed * np.cos(state[2] + beta),
            speed * np.sin(state[2] + beta),
            speed * np.cos(beta) * np.tan(steering) / WHEELBASE,
        ]
    )


def integrate(state, command, dt):
    speed, velocity = rates(state, command, dt)
    return np.r_[state[:3] + dt * velocity, speed]


class Simulation:
    def __init__(self, world):
        self.world = world
        root = ET.fromstring(scene_xml(world.kind, world.config.dt))
        root.set("model", world.kind + "_kinematic_bicycle")
        root.remove(root.find("actuator"))
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.data.qpos[1] = -LANE
        self.data.qvel[0] = world.ego_speed
        self.mass = np.empty((self.model.nv, self.model.nv))
        ego = self.model.body("ego").id
        self.front_wheels = [
            i
            for i in range(self.model.ngeom)
            if self.model.geom_bodyid[i] == ego
            and self.model.geom_type[i] == mujoco.mjtGeom.mjGEOM_CYLINDER
            and self.model.geom_pos[i, 0] > 0
        ]
        set_actors(self.model, self.data, world.kind, world.positions(0))
        mujoco.mj_forward(self.model, self.data)

    @property
    def state(self):
        return np.r_[self.data.qpos, np.linalg.norm(self.data.qvel[:2])]

    def step(self, command):
        dt = self.world.config.dt
        _, velocity = rates(self.state, command, dt)
        # M(q) qdd + bias = applied forces; do not cancel contact forces.
        mujoco.mj_fullM(self.model, self.mass, self.data.qM)
        self.data.qfrc_applied[:] = (
            self.mass @ ((velocity - self.data.qvel) / dt) + self.data.qfrc_bias
        )
        steering_quat = np.array([np.cos(command[1] / 2), 0, 0, np.sin(command[1] / 2)])
        wheel_quat = np.array([np.sqrt(0.5), np.sqrt(0.5), 0, 0])
        for i in self.front_wheels:
            mujoco.mju_mulQuat(self.model.geom_quat[i], steering_quat, wheel_quat)
        set_actors(
            self.model, self.data, self.world.kind, self.world.positions(self.data.time + dt)
        )
        mujoco.mj_step(self.model, self.data)

    def collision(self):
        # Refresh contact geometry at the integrated pose, including the last step.
        mujoco.mj_forward(self.model, self.data)
        ego = self.model.body("ego").id
        actors = {self.model.body(f"actor{j}").id for j in range(2)}
        return any(
            ego in (self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2])
            and bool(actors & {self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]})
            and c.dist <= 0
            for c in self.data.contact
        )
