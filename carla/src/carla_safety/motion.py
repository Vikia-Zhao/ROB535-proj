"""Behavior schema, executable motion models and the CV / hand-written baselines.

Everything is in the road frame (see config.py). A `BehaviorSet` (from the Code-as-World VLM, a
hand-written heuristic or a test) is turned by `MotionModel.rollout` into three trajectory
hypotheses per agent (early / nominal / late, plus a pause alternative); the Forecast carries
their mean and coordinatewise spread.

Time-valued parameters (`reaction_s`, `entry_delay_s`, `resume_after_s`) are measured from the
observation time the behavior set refers to. `entry_delay_s` is the time until the pedestrian
steps off the curb into the road (it is lower-bounded by the walking time to the curb).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace

import numpy as np

from .config import Config
from .types import Forecast, Observation

VEHICLE_BEHAVIORS = ("yield", "proceed")
PEDESTRIAN_BEHAVIORS = ("cross", "pause", "sidewalk", "along", "stand")
ALLOWED = {"vehicle": VEHICLE_BEHAVIORS, "pedestrian": PEDESTRIAN_BEHAVIORS}

PARAM_RANGES = {
    "reaction_s": (0.0, 3.0),
    "decel_mps2": (1.0, 9.0),
    "resume_after_s": (0.0, 20.0),
    "entry_delay_s": (0.0, 20.0),
    "speed_mps": (0.0, 3.0),
    "pause_s": (0.0, 8.0),
}
PARAM_DEFAULTS = {
    "reaction_s": 0.4,
    "decel_mps2": 4.0,
    "resume_after_s": 3.0,
    "entry_delay_s": 0.0,
    "speed_mps": 1.4,
    "pause_s": 0.0,
}
TIME_PARAMS = ("reaction_s", "entry_delay_s", "resume_after_s")

RESUME_ACCEL = 1.6  # m/s^2 of a vehicle pulling away
DEFAULT_CRUISE = 7.0  # m/s a stopped vehicle accelerates to
MAX_YIELD_DECEL = 7.0  # beyond this a vehicle "cannot stop" and proceeds
STOP_GAP = 1.5  # gap between a yielding vehicle's front and the crosswalk edge
PAUSE_DEPTH = 2.0  # metres into the road where a pausing pedestrian stops
FAR_SIDEWALK = 1.6  # distance beyond the curb where a crossing pedestrian ends
# (time shift, speed scale) of the early / nominal / late hypotheses (as in the reference)
HYPOTHESES = ((0.0, 1.10), (0.35, 1.0), (0.7, 0.90))
LATE_PAUSE = 0.6  # extra stop of the late hypothesis (pause alternative)


def _is_number(value):
    return (
        isinstance(value, (int, float, np.integer, np.floating))
        and not isinstance(value, (bool, np.bool_))
        and math.isfinite(float(value))
    )


@dataclass(frozen=True)
class AgentBehavior:
    id: int
    behavior: str
    reaction_s: float = PARAM_DEFAULTS["reaction_s"]
    decel_mps2: float = PARAM_DEFAULTS["decel_mps2"]
    resume_after_s: float = PARAM_DEFAULTS["resume_after_s"]
    entry_delay_s: float = PARAM_DEFAULTS["entry_delay_s"]
    speed_mps: float = PARAM_DEFAULTS["speed_mps"]
    pause_s: float = PARAM_DEFAULTS["pause_s"]

    def __post_init__(self):
        if isinstance(self.id, (bool, np.bool_)) or not isinstance(self.id, (int, np.integer)):
            raise ValueError(f"agent id must be an integer, got {self.id!r}")
        if self.id < 0:
            raise ValueError("agent id must be non-negative")
        known = set(VEHICLE_BEHAVIORS) | set(PEDESTRIAN_BEHAVIORS) | {"unknown"}
        if self.behavior not in known:
            raise ValueError(f"unknown behavior {self.behavior!r}")
        for key, (low, high) in PARAM_RANGES.items():
            value = getattr(self, key)
            if not _is_number(value) or not low <= float(value) <= high:
                raise ValueError(f"parameter {key}={value!r} outside [{low}, {high}]")

    def to_dict(self):
        out = {"id": int(self.id), "behavior": self.behavior}
        if self.behavior == "yield":
            keys = ("reaction_s", "decel_mps2", "resume_after_s")
        elif self.behavior == "cross":
            keys = ("entry_delay_s", "speed_mps", "pause_s")
        elif self.behavior == "pause":
            keys = ("entry_delay_s", "speed_mps", "pause_s")
        elif self.behavior in ("along", "sidewalk"):
            keys = ("speed_mps",)
        else:
            keys = ()
        out.update({k: float(getattr(self, k)) for k in keys})
        return out


@dataclass(frozen=True)
class BehaviorSet:
    agents: tuple[AgentBehavior, ...]
    source: str = ""
    valid: bool = True

    def get(self, agent_id):
        for item in self.agents:
            if item.id == agent_id:
                return item
        return None

    @property
    def unknown_ids(self):
        return tuple(a.id for a in self.agents if a.behavior == "unknown")

    def to_dict(self):
        return {"agents": [a.to_dict() for a in self.agents if a.behavior != "unknown"]}

    def shifted(self, elapsed):
        """The same estimate `elapsed` seconds later: time-valued delays are reduced."""
        elapsed = max(0.0, float(elapsed))
        out = []
        for a in self.agents:
            out.append(replace(a, **{k: max(0.0, getattr(a, k) - elapsed) for k in TIME_PARAMS}))
        return BehaviorSet(tuple(out), self.source, self.valid)


def _extract_object(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = re.sub(r"```[A-Za-z0-9_-]*", " ", text)
    decoder = json.JSONDecoder()
    first, i = None, 0
    while True:
        i = text.find("{", i)
        if i < 0:
            break
        try:
            obj, end = decoder.raw_decode(text, i)
        except ValueError:
            i += 1
            continue
        if isinstance(obj, dict):
            if "agents" in obj:
                return obj
            if first is None:
                first = obj
        i = end
    if first is None:
        raise ValueError("no JSON object found in model output")
    return first


def parse_behaviors(text_or_dict, observation: Observation, source="vlm") -> BehaviorSet:
    """Validate raw model output into a BehaviorSet or raise ValueError.

    Missing agents become behavior "unknown" (constant velocity, flagged); extra ids are ignored.
    """
    data = text_or_dict if isinstance(text_or_dict, (dict, list)) else None
    if data is None:
        if not isinstance(text_or_dict, str):
            raise ValueError("behaviors must be text, a dict or a list")
        data = _extract_object(text_or_dict)
    entries = data.get("agents") if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise ValueError("missing 'agents' list")
    specs = {a.index: a for a in observation.agents}
    parsed = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("agent entry must be an object")
        agent_id = entry.get("id")
        if isinstance(agent_id, (bool, np.bool_)) or not isinstance(agent_id, (int, np.integer)):
            raise ValueError(f"agent id must be an integer, got {agent_id!r}")
        if agent_id not in specs:
            continue  # extra ids are ignored
        if agent_id in parsed:
            raise ValueError(f"duplicate agent id {agent_id}")
        behavior = entry.get("behavior")
        if not isinstance(behavior, str):
            raise ValueError(f"agent {agent_id}: behavior must be a string")
        behavior = behavior.strip().lower()
        kind = specs[agent_id].kind
        if behavior not in ALLOWED[kind]:
            raise ValueError(f"agent {agent_id}: behavior {behavior!r} not allowed for {kind}")
        params = {}
        for key in PARAM_RANGES:
            if entry.get(key) is not None:
                params[key] = float(entry[key]) if _is_number(entry[key]) else entry[key]
        parsed[agent_id] = AgentBehavior(int(agent_id), behavior, **params)
    out = tuple(
        parsed.get(i, AgentBehavior(i, "unknown")) for i in sorted(specs)
    )
    return BehaviorSet(out, source, True)


# ---------------------------------------------------------------------------------------
# Motion model
# ---------------------------------------------------------------------------------------


def _integrate(t, v0, segments):
    """Displacement at times `t` for piecewise-constant acceleration `segments` [(dur, a)]."""
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    t0, v, pos = 0.0, float(v0), 0.0
    for dur, accel in segments:
        dt = np.clip(t - t0, 0.0, dur)
        out = np.where(t >= t0, pos + v * dt + 0.5 * accel * dt**2, out)
        pos += v * dur + 0.5 * accel * dur**2
        v = max(0.0, v + accel * dur)
        t0 += dur
    return out


_FOREVER = 1e6


def _vehicle_direction(spec):
    return 1.0 if spec.role == "lead" else -1.0


class MotionModel:
    def __init__(self, config: Config):
        self.config = config

    # -- public ---------------------------------------------------------------------
    def rollout(self, obs: Observation, behaviors: BehaviorSet) -> Forecast:
        if not behaviors.valid:
            raise ValueError("invalid behavior set")
        if not np.isfinite(obs.positions).all() or not np.isfinite(obs.velocities).all():
            raise ValueError("invalid tracking observation")
        offsets = self.config.offsets
        n = len(obs.agents)
        hyps = np.zeros((len(HYPOTHESES), len(offsets), n, 2))
        events = []
        for i, spec in enumerate(obs.agents):
            b = behaviors.get(spec.index) or AgentBehavior(spec.index, "unknown")
            if b.behavior not in (*ALLOWED[spec.kind], "unknown"):
                raise ValueError(f"behavior {b.behavior!r} invalid for {spec.kind} {spec.index}")
            for m, (shift, scale) in enumerate(HYPOTHESES):
                if spec.kind == "vehicle":
                    hyps[m, :, i] = self._vehicle(obs, i, b, shift, scale)
                else:
                    hyps[m, :, i] = self._pedestrian(obs, i, b, shift, scale, m)
            tag = f"{spec.index}:{spec.role}:{b.behavior}"
            events.append(tag + ("(flagged)" if b.behavior == "unknown" else ""))
        mean = hyps.mean(axis=0)
        spread = np.max(np.abs(hyps - mean), axis=0)
        return Forecast(obs.time, offsets, mean, spread, hyps, tuple(events))

    def pedestrian_window(self, obs, index, behavior):
        """(t_enter, t_exit) in seconds from now during which the nominal pedestrian path is in
        the roadway (|y| < road_edge), or None."""
        if behavior.behavior not in ("cross", "pause"):
            return None
        grid = np.arange(0.0, 30.0 + 1e-9, 0.05)
        path = self._pedestrian_path(obs, index, behavior, 0.0, 1.0, 1, grid)
        inside = np.abs(path[:, 1]) < self.config.road_edge - 1e-6
        if not inside.any():
            return None
        idx = np.flatnonzero(inside)
        return float(grid[idx[0]]), float(grid[idx[-1]] + 0.05)

    # -- vehicles -------------------------------------------------------------------
    def _vehicle(self, obs, i, b, shift, scale):
        c, t = self.config, self.config.offsets
        spec = obs.agents[i]
        x0 = float(obs.positions[i, 0])
        vx = float(obs.velocities[i, 0])
        if b.behavior == "unknown":
            return obs.positions[i][None] + t[:, None] * obs.velocities[i][None]
        d = _vehicle_direction(spec)
        lane = c.lane_y if d > 0 else c.oncoming_y
        v = max(0.0, d * vx)
        v_res = (DEFAULT_CRUISE if v < 5.5 else v) * scale
        segs = None
        if b.behavior == "yield":
            segs = self._yield_segments(c, spec, d, x0, v, v_res, b, shift)
        if segs is None:  # proceed (or a yield that is not physically possible)
            if v < 0.3:
                segs, v_start = [(v_res / RESUME_ACCEL, RESUME_ACCEL), (_FOREVER, 0.0)], 0.0
            else:
                segs, v_start = [(_FOREVER, 0.0)], v * scale
        else:
            segs, v_start = segs, (0.0 if v < 0.3 else v)
        x = x0 + d * _integrate(t, v_start, segs)
        return np.stack([x, np.full_like(t, lane)], axis=-1)

    def _yield_segments(self, c, spec, d, x0, v, v_res, b, shift):
        resume = b.resume_after_s + shift
        if v < 0.3:  # already stopped: wait, then pull away
            return [(resume, 0.0), (v_res / RESUME_ACCEL, RESUME_ACCEL), (_FOREVER, 0.0)]
        margin = c.crosswalk_half_width + STOP_GAP + spec.half_size[0]
        dist = (d * c.crosswalk_x - margin) - d * x0  # distance of the centre to its stop point
        if dist < -0.6:
            return None  # already past the stop line
        reaction = b.reaction_s + shift
        if v < 1.0:
            t_b, decel = 0.0, max(b.decel_mps2, v * v / (2 * 0.3))
        else:
            rem = dist - v * reaction
            needed = v * v / (2 * rem) if rem > 0.0 else np.inf
            if needed > MAX_YIELD_DECEL:
                # A driver that decided to yield reacts as early as needed: brake now.
                reaction, rem = 0.0, dist
                needed = v * v / (2 * rem) if rem > 0.0 else np.inf
                if needed > MAX_YIELD_DECEL:
                    return None  # cannot stop in time: proceeds
            if needed >= b.decel_mps2:
                t_b, decel = reaction, needed
            else:  # comfortable: keep cruising, then brake at decel to stop at the line
                decel = b.decel_mps2
                t_b = reaction + (rem - v * v / (2 * decel)) / v
        t_stop = t_b + v / decel
        t_go = max(t_stop, resume)
        return [
            (t_b, 0.0),
            (v / decel, -decel),
            (t_go - t_stop, 0.0),
            (v_res / RESUME_ACCEL, RESUME_ACCEL),
            (_FOREVER, 0.0),
        ]

    # -- pedestrians ------------------------------------------------------------------
    def _pedestrian(self, obs, i, b, shift, scale, m):
        return self._pedestrian_path(obs, i, b, shift, scale, m, self.config.offsets)

    @staticmethod
    def _along_direction(obs, i):
        vx = float(obs.velocities[i, 0])
        if abs(vx) > 0.15:
            return math.copysign(1.0, vx)
        hist = obs.history_positions[:, i, 0]
        disp = float(hist[-1] - hist[0])
        return math.copysign(1.0, disp) if abs(disp) > 0.2 else 0.0

    @staticmethod
    def _cross_direction(obs, i, edge):
        py, vy = float(obs.positions[i, 1]), float(obs.velocities[i, 1])
        if abs(py) > edge:
            return -math.copysign(1.0, py)
        if abs(vy) > 0.3:
            return math.copysign(1.0, vy)
        disp = float(obs.history_positions[-1, i, 1] - obs.history_positions[0, i, 1])
        if abs(disp) > 0.3:
            return math.copysign(1.0, disp)
        return -math.copysign(1.0, py) if py != 0 else 1.0

    def _pedestrian_path(self, obs, i, b, shift, scale, m, t):
        c = self.config
        t = np.asarray(t, dtype=float)
        px, py = float(obs.positions[i, 0]), float(obs.positions[i, 1])
        x = np.full_like(t, px)
        y = np.full_like(t, py)
        beh = b.behavior
        if beh == "unknown":
            return obs.positions[i][None] + t[:, None] * obs.velocities[i][None]
        if beh == "stand":
            return np.stack([x, y], axis=-1)
        if beh in ("along", "sidewalk"):
            x = px + self._along_direction(obs, i) * b.speed_mps * scale * t
            return np.stack([x, y], axis=-1)
        # cross / pause: piecewise-linear progress w along the crossing direction u
        edge = c.road_edge
        u = self._cross_direction(obs, i, edge)
        w0 = u * py
        vy = u * float(obs.velocities[i, 1])
        toward = vy
        approach = float(np.clip(toward if toward > 0.3 else min(b.speed_mps, 1.0), 0.4, 2.0))
        approach *= scale
        walk = max(b.speed_mps, 0.2) * scale
        w_far = edge + FAR_SIDEWALK
        w_pause = -edge + PAUSE_DEPTH
        base = b.pause_s if beh == "pause" else 0.0
        pause = (0.6 * base, base, base + LATE_PAUSE)[m]
        kt, kw = [0.0], [w0]
        now_t, w = 0.0, w0
        if w0 < -edge + 0.1:  # on the sidewalk / at the curb: walk to the curb first
            t_curb = max(0.0, (-edge - w0) / approach)
            now_t, w = t_curb, -edge
            kt.append(now_t)
            kw.append(w)
            enter = max(b.entry_delay_s + shift, t_curb)
            kt.append(enter)
            kw.append(w)
            now_t = enter
        elif abs(toward) < 0.3 and w0 < w_far:  # stopped in the road: resumes after the delay
            wait = b.entry_delay_s + shift
            kt.append(wait)
            kw.append(w)
            now_t = wait
        if w < w_far:
            if pause > 0 and w < w_pause - 0.05:
                now_t += (w_pause - w) / walk
                w = w_pause
                kt.append(now_t)
                kw.append(w)
                now_t += pause
                kt.append(now_t)
                kw.append(w)
            now_t += (w_far - w) / walk
            kt.append(now_t)
            kw.append(w_far)
        y = u * np.interp(t, kt, kw)
        return np.stack([x, y], axis=-1)


# ---------------------------------------------------------------------------------------
# Predictors
# ---------------------------------------------------------------------------------------


class ConstantVelocityPredictor:
    name = "constant-velocity"

    def __init__(self, config: Config):
        self.config = config

    def descriptor(self):
        return {"backend": self.name, "version": 1}

    def reset(self):
        pass

    def predict(self, obs: Observation) -> Forecast:
        if not np.isfinite(obs.positions).all() or not np.isfinite(obs.velocities).all():
            raise ValueError("invalid tracking observation")
        offsets = self.config.offsets
        paths = obs.positions[None] + offsets[:, None, None] * obs.velocities[None]
        events = tuple(f"{a.index}:{a.role}:constant-velocity" for a in obs.agents)
        return Forecast(obs.time, offsets, paths, np.zeros_like(paths), paths[None], events)


class SemanticPredictor:
    """Hand-written heuristic baseline: infers behaviors from tracks only (no VLM)."""

    name = "semantic"
    version = 2
    NEAR_CROSSWALK = 2.5  # |x - crosswalk_x| for a pedestrian to be "at the crosswalk"
    START_WINDOW = 4.5  # crossers start moving within this time (scenario family knowledge)
    ALONG_HEDGE = 0.5  # walkers may stop and turn into the road: hedge the along speed

    def __init__(self, config: Config):
        self.config = config
        self.model = MotionModel(config)

    def descriptor(self):
        return {"backend": self.name, "version": self.version, "observation": "noisy-tracks-only"}

    def reset(self):
        pass

    def predict(self, obs: Observation) -> Forecast:
        return self.model.rollout(obs, self.infer(obs))

    def infer(self, obs: Observation) -> BehaviorSet:
        c = self.config
        behaviors = {}
        windows = []
        for i, spec in enumerate(obs.agents):
            if spec.kind != "pedestrian":
                continue
            b = self._pedestrian(obs, i, spec)
            behaviors[spec.index] = b
            if abs(obs.positions[i, 0] - c.crosswalk_x) <= self.NEAR_CROSSWALK:
                window = self.model.pedestrian_window(obs, i, b)
                if window is not None:
                    windows.append(window)
        for i, spec in enumerate(obs.agents):
            if spec.kind == "vehicle":
                behaviors[spec.index] = self._vehicle(obs, i, spec, windows)
        out = tuple(
            behaviors.get(s.index, AgentBehavior(s.index, "unknown")) for s in obs.agents
        )
        return BehaviorSet(out, "semantic", True)

    def _pedestrian(self, obs, i, spec):
        c = self.config
        edge = c.road_edge
        px, py = float(obs.positions[i, 0]), float(obs.positions[i, 1])
        vx, vy = float(obs.velocities[i, 0]), float(obs.velocities[i, 1])
        idx = spec.index
        side = -1.0 if py < 0 else 1.0
        toward = -side * vy
        if abs(py) < edge - 0.05:  # already in the roadway
            if abs(vy) > 0.3:
                return AgentBehavior(idx, "cross", entry_delay_s=0.0, speed_mps=_clip(abs(vy), 1.0, 1.8))
            return AgentBehavior(idx, "cross", entry_delay_s=0.8, speed_mps=1.4)
        near = abs(px - c.crosswalk_x) <= self.NEAR_CROSSWALK
        dist = abs(py) - edge
        if toward > 0.3:
            t_curb = dist / toward
            wait = 0.45 if near else 0.0
            return AgentBehavior(
                idx, "cross", entry_delay_s=_clip(t_curb + wait, 0.0, 20.0), speed_mps=1.4
            )
        if abs(vx) > 0.35:
            return AgentBehavior(
                idx, "along", speed_mps=_clip(self.ALONG_HEDGE * abs(vx), 0.1, 2.0)
            )
        if near and obs.time < self.START_WINDOW:
            return AgentBehavior(idx, "cross", entry_delay_s=_clip(dist / 0.9 + 0.2, 0.0, 20.0), speed_mps=1.4)
        return AgentBehavior(idx, "stand")

    @staticmethod
    def _along_acceleration(obs, i, d):
        """Acceleration along the driving direction from the track history (m/s^2)."""
        x = d * obs.history_positions[:, i, 0]
        if len(x) < 7 or obs.history_times[-1] - obs.history_times[-7] < 1.0:
            return 0.0
        h = (obs.history_times[-1] - obs.history_times[-7]) / 6
        v1 = (x[-1] - x[-4]) / (3 * h)
        v2 = (x[-4] - x[-7]) / (3 * h)
        return float((v1 - v2) / (3 * h))

    def _vehicle(self, obs, i, spec, windows):
        c = self.config
        d = _vehicle_direction(spec)
        x = float(obs.positions[i, 0])
        v = max(0.0, d * float(obs.velocities[i, 0]))
        margin = c.crosswalk_half_width + STOP_GAP + spec.half_size[0]
        dist = (d * c.crosswalk_x - margin) - d * x
        if not windows or dist < -0.6:
            return AgentBehavior(spec.index, "proceed")
        t_in, t_out = min(windows)
        decel = 4.2
        t_arr = 0.0 if v < 0.3 else max(dist, 0.0) / v
        if t_out + 0.5 <= t_arr + v / (2 * decel):
            return AgentBehavior(spec.index, "proceed")
        resume = min(t_out + (0.45 if d > 0 else 0.3), PARAM_RANGES["resume_after_s"][1])
        reaction = _clip(max(0.0, t_in - 0.45 - 1.2) + 0.35, 0.0, 3.0)
        accel = self._along_acceleration(obs, i, d)
        if accel < -1.0:  # already braking: no reaction delay left, use the observed decel
            reaction, decel = 0.0, _clip(-accel, 2.0, 7.0)
        return AgentBehavior(
            spec.index, "yield", reaction_s=reaction, decel_mps2=decel, resume_after_s=resume
        )


def _clip(value, low, high):
    return float(min(max(value, low), high))


@dataclass
class BehaviorPredictor:
    """Wraps `provider(obs) -> BehaviorSet | None` (e.g. cached VLM estimates).

    The provider is called once per `config.vlm_dt` grid cell; between queries the last
    BehaviorSet is reused with its time-valued delays reduced by the elapsed time. A missing
    or invalid answer raises ValueError (the Gatekeeper treats it as "unavailable").
    """

    config: Config
    provider: object
    name: str = "behavior"
    _last: BehaviorSet | None = field(default=None, init=False, repr=False)
    _last_time: float = field(default=-1e9, init=False, repr=False)
    _last_cell: int = field(default=-(10**9), init=False, repr=False)

    def __post_init__(self):
        self.model = MotionModel(self.config)

    def descriptor(self):
        out = {"backend": self.name, "version": 1, "vlm_dt": self.config.vlm_dt}
        extra = getattr(self.provider, "descriptor", None)
        if callable(extra):
            out["provider"] = extra()
        return out

    def reset(self):
        self._last, self._last_time, self._last_cell = None, -1e9, -(10**9)
        reset = getattr(self.provider, "reset", None)
        if callable(reset):
            reset()

    def infer(self, obs: Observation) -> BehaviorSet:
        cell = math.floor(obs.time / self.config.vlm_dt + 1e-6)
        if self._last_cell != cell or obs.time < self._last_time - 1e-9:
            self._last_cell, self._last_time, self._last = cell, obs.time, None
            result = self.provider(obs)
            if result is None or not isinstance(result, BehaviorSet) or not result.valid:
                raise ValueError("behavior estimate unavailable or invalid")
            self._last = result
        if self._last is None:
            raise ValueError("behavior estimate unavailable or invalid")
        return self._last.shifted(obs.time - self._last_time)

    def predict(self, obs: Observation) -> Forecast:
        return self.model.rollout(obs, self.infer(obs))


__all__ = [
    "AgentBehavior",
    "BehaviorPredictor",
    "BehaviorSet",
    "ConstantVelocityPredictor",
    "MotionModel",
    "SemanticPredictor",
    "parse_behaviors",
]
