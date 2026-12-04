"""Ground-truth scenario family (road frame). PREDICTORS MUST NEVER IMPORT THIS MODULE
except through `make_observation`, which only exposes noisy past tracks.

Every non-ego actor is exogenous: its full trajectory is a deterministic function of the
episode seed. The CARLA adapter replays these trajectories kinematically, so a recording
pass and a later closed-loop pass with the same seed contain identical traffic.

Agent order in every episode:
    0: lead vehicle      (ego lane, +x)          labels: yield | proceed
    1: oncoming vehicle  (opposite lane, -x)     labels: yield | proceed
    2: crosswalk pedestrian near x = crosswalk_x labels: cross | pause | sidewalk
    3..: random pedestrians on either sidewalk   labels: along | stand | jaywalk
"""

from dataclasses import asdict, dataclass, field

import numpy as np

from .config import HALF_SIZES, AgentSpec, Config
from .types import Observation

STOP_GAP = 1.5  # distance a yielding vehicle keeps from the crosswalk edge (m)


def _brake_resume(t, x0, v, t_brake, decel, t_resume, accel=1.6):
    """1-D motion: cruise at v, brake at `decel` from t_brake to a stop, wait, re-accelerate
    from t_resume (if later than the stop) back to v. Returns displacement from x0 (>=0)."""
    t = np.asarray(t, dtype=float)
    if t_brake is None:
        return x0 + v * t
    t_stop = t_brake + v / decel
    t_go = max(t_stop, t_resume)
    t_cruise = t_go + v / accel
    x_brake = x0 + v * t_brake
    x_stop = x_brake + v * v / (2 * decel)
    x = np.where(t < t_brake, x0 + v * t, 0.0)
    tb = np.clip(t - t_brake, 0, v / decel)
    x = np.where((t >= t_brake) & (t < t_stop), x_brake + v * tb - 0.5 * decel * tb**2, x)
    x = np.where((t >= t_stop) & (t < t_go), x_stop, x)
    ta = np.clip(t - t_go, 0, v / accel)
    x = np.where((t >= t_go) & (t < t_cruise), x_stop + 0.5 * accel * ta**2, x)
    x = np.where(t >= t_cruise, x_stop + v * v / (2 * accel) + v * (t - t_cruise), x)
    return x


@dataclass(frozen=True)
class VehicleParams:
    x0: float
    speed: float
    direction: int  # +1 lead (ego direction), -1 oncoming
    reaction: float
    brake: float
    t_brake: float | None  # None -> never yields
    decel: float
    t_resume: float
    label: str


@dataclass(frozen=True)
class PedestrianParams:
    mode: str  # cross | pause | sidewalk | along | stand | jaywalk
    x0: float
    y0: float
    side: int  # -1: ego-side sidewalk (y<0), +1: far sidewalk
    t_start: float  # when it starts moving
    approach_speed: float  # towards the road (crosser) or along the sidewalk (walker)
    walking_speed: float  # crossing speed / along speed after turning
    approach_dist: float  # distance walked towards the curb before the event
    wait: float  # curb wait before entering the road
    pause_at: float  # metres into the road where a pause happens
    pause: float  # pause duration
    along_dir: int  # +-1 direction along x for sidewalk motion
    cross_dist: float  # total lateral distance walked when crossing


@dataclass(frozen=True)
class Episode:
    seed: int
    ego_speed: float
    vehicles: tuple[VehicleParams, ...]
    pedestrians: tuple[PedestrianParams, ...]
    config_lane_width: float
    meta: dict = field(default_factory=dict, hash=False, compare=False)

    @property
    def n_agents(self):
        return len(self.vehicles) + len(self.pedestrians)

    def agent_specs(self):
        specs = []
        for i, v in enumerate(self.vehicles):
            specs.append(
                AgentSpec(i, "vehicle", "lead" if v.direction > 0 else "oncoming",
                          tuple(HALF_SIZES["vehicle"].tolist()))
            )
        for j, _ in enumerate(self.pedestrians):
            specs.append(
                AgentSpec(len(self.vehicles) + j, "pedestrian", "pedestrian",
                          tuple(HALF_SIZES["pedestrian"].tolist()))
            )
        return tuple(specs)

    def labels(self):
        """Hidden ground-truth behavior labels, for evaluation only."""
        return [v.label for v in self.vehicles] + [p.mode for p in self.pedestrians]

    def to_dict(self):
        return {
            "seed": self.seed,
            "ego_speed": self.ego_speed,
            "vehicles": [asdict(v) for v in self.vehicles],
            "pedestrians": [asdict(p) for p in self.pedestrians],
            "labels": self.labels(),
        }


# ---------------------------------------------------------------------------------------
# Pedestrian kinematics
# ---------------------------------------------------------------------------------------


def _pedestrian_xy(p: PedestrianParams, t, config: Config):
    t = np.asarray(t, dtype=float)
    tau = np.maximum(t - p.t_start, 0.0)  # time since it started moving
    x = np.full_like(t, p.x0)
    y = np.full_like(t, p.y0)
    toward = -p.side  # direction of +y motion that moves towards (and across) the road
    if p.mode == "stand":
        return x, y
    if p.mode == "along":
        return p.x0 + p.along_dir * p.approach_speed * tau, y
    if p.mode == "sidewalk":
        t_turn = p.approach_dist / p.approach_speed
        y = p.y0 + toward * p.approach_speed * np.minimum(tau, t_turn)
        x = p.x0 + p.along_dir * p.walking_speed * np.maximum(tau - t_turn, 0)
        return x, y
    if p.mode in ("cross", "pause"):
        t_curb = p.approach_dist / p.approach_speed
        walked = np.maximum(tau - t_curb - p.wait, 0) * p.walking_speed
        if p.mode == "pause":
            pause_time = p.pause_at / p.walking_speed
            walk_t = np.maximum(tau - t_curb - p.wait, 0)
            walk_t = walk_t - np.clip(walk_t - pause_time, 0, p.pause)
            walked = walk_t * p.walking_speed
        approach = p.approach_speed * np.minimum(tau, t_curb)
        y = p.y0 + toward * (approach + np.minimum(walked, p.cross_dist))
        return x, y
    if p.mode == "jaywalk":
        # walks along the sidewalk, then turns and crosses the road at t_start + wait
        t_turn = p.wait
        x = p.x0 + p.along_dir * p.approach_speed * np.minimum(tau, t_turn)
        walked = np.maximum(tau - t_turn, 0) * p.walking_speed
        y = p.y0 + toward * np.minimum(walked, p.cross_dist)
        return x, y
    raise ValueError(f"unknown pedestrian mode {p.mode}")


def _crossing_window(p: PedestrianParams, config: Config):
    """(time entering the road, time leaving the road) for crossing pedestrians, else None."""
    edge = config.road_edge
    if p.mode in ("cross", "pause"):
        t_enter = p.t_start + p.approach_dist / p.approach_speed + p.wait
        road_dist = 2 * edge + abs(abs(p.y0) - p.approach_dist - edge)
        return t_enter, t_enter + road_dist / p.walking_speed + (p.pause if p.mode == "pause" else 0)
    if p.mode == "jaywalk":
        offset = abs(p.y0) - edge
        t_enter = p.t_start + p.wait + offset / p.walking_speed
        return t_enter, t_enter + 2 * edge / p.walking_speed
    return None


# ---------------------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------------------


def _vehicle(rng, config, direction, crosser, label_if_yield):
    if direction > 0:
        x0, speed = rng.uniform(12.0, 21.0), rng.uniform(6.5, 7.3)
        stop_x = config.crosswalk_x - config.crosswalk_half_width - STOP_GAP - HALF_SIZES["vehicle"][0]
    else:
        x0, speed = rng.uniform(100.0, 125.0), rng.uniform(6.8, 8.0)
        stop_x = config.crosswalk_x + config.crosswalk_half_width + STOP_GAP + HALF_SIZES["vehicle"][0]
    reaction, brake = rng.uniform(0.15, 0.55), rng.uniform(3.5, 5.0)
    window = _crossing_window(crosser, config)
    if window is None:
        return VehicleParams(x0, speed, direction, reaction, brake, None, brake, 0.0, "proceed")
    t_enter, t_clear = window
    # Driver notices the pedestrian heading for the curb ~1.2 s before road entry.
    t_notice = max(0.0, t_enter - 1.2 - crosser.wait) + reaction
    dist = direction * (stop_x - x0) - speed * t_notice  # distance left to the stop line
    if dist <= 0.5:
        return VehicleParams(x0, speed, direction, reaction, brake, None, brake, 0.0, "proceed")
    needed = speed**2 / (2 * dist)
    if needed > 6.5:
        return VehicleParams(x0, speed, direction, reaction, brake, None, brake, 0.0, "proceed")
    if needed >= brake:
        t_brake, decel = t_notice, needed
    else:  # comfortable: keep cruising, then brake at `brake` to stop exactly at the line
        decel = brake
        t_brake = t_notice + (dist - speed**2 / (2 * brake)) / speed
    # Do not stop unnecessarily if the pedestrian clears before the vehicle reaches the line.
    if t_brake + speed / decel > t_clear + 0.5:
        return VehicleParams(x0, speed, direction, reaction, brake, None, brake, 0.0, "proceed")
    t_resume = t_clear + (0.45 if direction > 0 else 0.3)
    return VehicleParams(x0, speed, direction, reaction, brake, t_brake, decel, t_resume, label_if_yield)


def _crosser(rng, config):
    edge = config.road_edge
    mode = str(rng.choice(["cross", "sidewalk", "pause"], p=[0.55, 0.25, 0.20]))
    side = int(rng.choice([-1, 1], p=[0.7, 0.3]))
    start_off = rng.uniform(1.6, 2.4)  # distance from curb at start
    return PedestrianParams(
        mode=mode,
        x0=config.crosswalk_x + rng.uniform(-0.8, 0.8),
        y0=side * (edge + start_off),
        side=side,
        t_start=rng.uniform(0.0, 4.0),
        approach_speed=rng.uniform(0.75, 1.1),
        walking_speed=rng.uniform(1.1, 1.65),
        approach_dist=(start_off - 0.2) if mode != "sidewalk" else rng.uniform(0.4, 1.0),
        wait=rng.uniform(0.1, 0.8),
        pause_at=rng.uniform(1.2, 2.6),
        pause=rng.uniform(0.8, 1.8) if mode == "pause" else 0.0,
        along_dir=int(rng.choice([-1, 1])),
        cross_dist=2 * edge + 1.8,
    )


def _walker(rng, config, mode=None):
    edge = config.road_edge
    if mode is None:
        mode = str(rng.choice(["along", "stand", "jaywalk"], p=[0.6, 0.2, 0.2]))
    side = int(rng.choice([-1, 1]))
    off = rng.uniform(1.2, 2.8)
    x0 = rng.uniform(25.0, 110.0)
    while abs(x0 - config.crosswalk_x) < 6.0:
        x0 = rng.uniform(25.0, 110.0)
    return PedestrianParams(
        mode=mode,
        x0=x0,
        y0=side * (edge + off),
        side=side,
        t_start=0.0,
        approach_speed=rng.uniform(0.8, 1.6),
        walking_speed=rng.uniform(1.0, 1.6),
        approach_dist=0.0,
        wait=rng.uniform(2.0, 14.0) if mode == "jaywalk" else 0.0,
        pause_at=0.0,
        pause=0.0,
        along_dir=int(rng.choice([-1, 1])),
        cross_dist=2 * edge + 2 * off,
    )


def _min_gap(episode, config):
    """Smallest box gap between any exogenous vehicle and pedestrian over the episode."""
    t = np.arange(0, config.duration + 1e-9, 0.05)
    pos = TrafficWorld(episode, config).positions(t)
    nv = len(episode.vehicles)
    hv, hp = HALF_SIZES["vehicle"], HALF_SIZES["pedestrian"]
    worst = np.inf
    for i in range(nv):
        for j in range(nv, episode.n_agents):
            sep = np.abs(pos[:, i] - pos[:, j]) - hv - hp
            worst = min(worst, float(np.max(sep, axis=-1).min()))
    return worst


def sample_episode(seed: int, config: Config, n_walkers: int | None = None) -> Episode:
    rng = np.random.default_rng(np.random.SeedSequence([seed, 535]))
    ego_speed = rng.uniform(7.4, 8.4)
    for _ in range(50):
        crosser = _crosser(rng, config)
        lead = _vehicle(rng, config, +1, crosser, "yield")
        oncoming = _vehicle(rng, config, -1, crosser, "yield")
        k = int(rng.integers(1, 4)) if n_walkers is None else n_walkers
        walkers = [_walker(rng, config) for _ in range(k)]
        episode = Episode(seed, ego_speed, (lead, oncoming), (crosser, *walkers), config.lane_width)
        # Exogenous traffic must not run through pedestrians: demote unsafe jaywalkers.
        for idx in range(len(walkers)):
            if _min_gap(episode, config) > 0.5:
                break
            if walkers[idx].mode == "jaywalk":
                walkers[idx] = _walker(rng, config, mode="along")
                episode = Episode(seed, ego_speed, (lead, oncoming), (crosser, *walkers), config.lane_width)
        if _min_gap(episode, config) > 0.5:
            return episode
    raise RuntimeError(f"could not sample a consistent episode for seed {seed}")


# ---------------------------------------------------------------------------------------
# Ground-truth world
# ---------------------------------------------------------------------------------------


class TrafficWorld:
    def __init__(self, episode: Episode, config: Config):
        self.episode, self.config = episode, config

    def positions(self, times):
        """(..., N, 2) road-frame positions at the given absolute times."""
        t = np.asarray(times, dtype=float)
        c = self.config
        out = np.empty(t.shape + (self.episode.n_agents, 2))
        for i, v in enumerate(self.episode.vehicles):
            if v.direction > 0:
                out[..., i, 0] = _brake_resume(t, v.x0, v.speed, v.t_brake, v.decel, v.t_resume)
                out[..., i, 1] = c.lane_y
            else:
                disp = _brake_resume(t, 0.0, v.speed, v.t_brake, v.decel, v.t_resume)
                out[..., i, 0] = v.x0 - disp
                out[..., i, 1] = c.oncoming_y
        nv = len(self.episode.vehicles)
        for j, p in enumerate(self.episode.pedestrians):
            x, y = _pedestrian_xy(p, t, c)
            out[..., nv + j, 0] = x
            out[..., nv + j, 1] = y
        return out

    def velocities(self, times, h=0.025):
        t = np.asarray(times, dtype=float)
        return (self.positions(t + h) - self.positions(np.maximum(t - h, 0))) / (
            t + h - np.maximum(t - h, 0)
        )[..., None, None]

    def headings(self, times):
        """(..., N) heading angle (radians, road frame) for rendering actors."""
        vel = self.velocities(times)
        speed = np.linalg.norm(vel, axis=-1)
        default = np.zeros(vel.shape[:-1])
        for i, v in enumerate(self.episode.vehicles):
            default[..., i] = 0.0 if v.direction > 0 else np.pi
        nv = len(self.episode.vehicles)
        for j, p in enumerate(self.episode.pedestrians):
            if p.mode in ("cross", "pause", "sidewalk"):
                default[..., nv + j] = np.pi / 2 * (-p.side)
            else:
                default[..., nv + j] = 0.0 if p.along_dir > 0 else np.pi
        moving = np.arctan2(vel[..., 1], vel[..., 0])
        return np.where(speed > 0.05, moving, default)


# ---------------------------------------------------------------------------------------
# Observation (the only predictor-facing product of ground truth / CARLA states)
# ---------------------------------------------------------------------------------------


def make_observation(time, specs, position_fn, seed, config: Config, ego_position, ego_speed):
    """Noisy past tracks at `config.history_offsets` (clipped at t=0).

    `position_fn(times) -> (len(times), N, 2)` returns TRACKED positions: in recording and
    closed loop this interpolates the actor states read back from CARLA.
    Noise is a stateless function of (seed, issue index), so paired runs see identical
    measurements.
    """
    index = round(time / config.decision_dt)
    rng = np.random.default_rng(np.random.SeedSequence([seed, index, 817]))
    times = np.maximum(0.0, time + config.history_offsets)
    history = np.asarray(position_fn(times), dtype=float).copy()
    history += rng.normal(0, config.observation_noise, history.shape)
    span = 0.2
    if time >= span:
        p_now, p_then = position_fn(np.array([time, time - span]))
        velocity = (p_now - p_then) / span
    else:
        p_now, p_then = position_fn(np.array([span, 0.0]))
        velocity = (p_now - p_then) / span
    velocity = velocity + rng.normal(0, config.observation_noise * 0.5, velocity.shape)
    return Observation(
        time=float(time),
        agents=tuple(specs),
        positions=history[-1].copy(),
        velocities=velocity,
        history_times=times,
        history_positions=history,
        ego_position=np.asarray(ego_position, dtype=float),
        ego_speed=float(ego_speed),
    )
