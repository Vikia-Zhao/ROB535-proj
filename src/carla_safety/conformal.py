"""Episode-level split conformal calibration (one maximum score per complete episode).

Scales are indexed by (issue index, horizon index, class, xy) where class is the kind (vehicle /
pedestrian) with pedestrians near the crosswalk split off as a third class, computed from TRAINING episodes
only (max error per kind with a +-5 issue neighbourhood envelope, floor 0.10 m). Each
calibration episode contributes ONE score: the maximum over agents / issues / horizons of
||error / scale[kind]||_2. Occupancy = footprint + hypothesis spread + q * scale.

A run is a tuple `(truth_fn, observe_fn, agents)` where
    truth_fn(times) -> (len(times), N, 2)      true road-frame positions
    observe_fn(t)   -> Observation             what predictors see at issue time t
so the same code works with the analytic TrafficWorld and with recorded CARLA states.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import KINDS, SPEED_BOUNDS, Config
from .types import Tube

SOURCE_FILES = ("motion.py", "conformal.py", "config.py", "scenario.py")
SCORE_NAME = "episode-max-normalized-euclidean-error-v3"
FLOOR = 0.10
VEHICLE_MAX_DECEL = 8.0  # physical contract: no vehicle brakes harder than this (m/s^2)
STATE_SLACK = 0.5  # m, tracking noise slack of the physical-support clips
SPEED_SLACK = 0.5  # m/s
NEIGHBOURHOOD = 5


# Scale classes: the two kinds, with pedestrians split by observable map context so that the
# (hard to predict) crosswalk pedestrian does not inflate the scales of sidewalk walkers.
CLASSES = ("vehicle", "pedestrian", "crosswalk-pedestrian")
CROSSWALK_ZONE = 6.0  # |x - crosswalk_x| (m) at issue time


def kind_indices(agents):
    return np.array([KINDS.index(a.kind) for a in agents], dtype=int)


def class_indices(agents, x_positions, config):
    """(N,) scale class of each agent given its observed x at the issue time."""
    out = kind_indices(agents).copy()
    near = np.abs(np.asarray(x_positions, dtype=float) - config.crosswalk_x) <= CROSSWALK_ZONE
    out[(out == 1) & near] = 2
    return out


def issue_indices(config: Config):
    """Fixed issue index set: issue times whose full horizon fits in the episode."""
    return np.arange(round((config.duration - config.horizon) / config.decision_dt) + 1)


def pipeline_identity(config, predictor):
    here = Path(__file__).parent
    hashes = {name: hashlib.sha256((here / name).read_bytes()).hexdigest() for name in SOURCE_FILES}
    descriptor = {
        "config": config.descriptor(),
        "predictor": predictor.descriptor(),
        "source_hashes": hashes,
        "score": SCORE_NAME,
    }
    digest = hashlib.sha256(json.dumps(descriptor, sort_keys=True, default=str).encode()).hexdigest()
    return digest, descriptor


def conformal_quantile(scores, alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or len(values) == 0 or np.isnan(values).any() or (values < 0).any():
        raise ValueError("scores must be a nonempty nonnegative vector, without NaN")
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    return math.inf if rank > len(values) else float(np.sort(values)[rank - 1])


def _per_agent_scales(scales, classes):
    """scales (I, K, C, 2), classes (N,) or (I, N) -> (I, K, N, 2)."""
    scales, classes = np.asarray(scales), np.asarray(classes)
    if classes.ndim == 1:
        return scales[:, :, classes, :]
    index = np.arange(len(scales))[:, None]
    return np.transpose(scales[index, :, classes], (0, 2, 1, 3))


def episode_score(errors, scales, classes):
    """max over (issue, horizon, agent) of ||err / scale[class]||_2.

    errors (I, K, N, 2) absolute errors, scales (I, K, C, 2), classes (N,) or (I, N).
    """
    errors = np.asarray(errors)
    per_agent = _per_agent_scales(scales, classes)
    with np.errstate(invalid="ignore"):
        normalized = np.linalg.norm(errors / per_agent, axis=-1)
    return float(np.max(normalized))


def episode_errors(truth_fn, predictor, observe_fn, config: Config, return_classes=False):
    """(I, K, N, 2) absolute forecast errors (mean vs truth) on the fixed issue index set.
    A failed forecast gives inf errors. With `return_classes` also returns the (I, N) scale
    classes derived from the observations."""
    if hasattr(predictor, "reset"):
        predictor.reset()
    out, classes = [], []
    for index in issue_indices(config):
        time = float(config.issue_times[index])
        truth = np.asarray(truth_fn(time + config.offsets), dtype=float)
        try:
            obs = observe_fn(time)
            classes.append(class_indices(obs.agents, obs.positions[:, 0], config))
        except (ValueError, RuntimeError):
            obs = None
            classes.append(classes[-1] if classes else np.zeros(truth.shape[1], dtype=int))
        try:
            if obs is None:
                raise ValueError("no observation")
            forecast = predictor.predict(obs)
            error = np.abs(truth - forecast.mean)
            if error.shape != truth.shape or not np.isfinite(error).all():
                raise ValueError("invalid forecast")
        except (ValueError, RuntimeError):
            error = np.full(truth.shape, np.inf)
        out.append(error)
    if return_classes:
        return np.array(out), np.array(classes)
    return np.array(out)


def class_errors(errors, classes):
    """(I, K, N, 2), (I, N) -> (I, K, C, 2): per-class max over agents (0 if class absent)."""
    classes = np.asarray(classes)
    out = np.zeros(errors.shape[:2] + (len(CLASSES), 2))
    for k in range(len(CLASSES)):
        mask = (classes == k)[:, None, :, None]
        out[:, :, k] = np.where(mask, errors, 0.0).max(axis=2)
    return out


@dataclass
class Calibration:
    scales: np.ndarray  # (I, K, 2 kinds, 2)
    q: float
    metadata: dict

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            scales=self.scales,
            q=self.q,
            metadata=json.dumps(self.metadata, allow_nan=False, default=str),
        )

    @classmethod
    def load(cls, path, config, predictor):
        with np.load(path, allow_pickle=False) as record:
            result = cls(record["scales"], float(record["q"]), json.loads(str(record["metadata"])))
        digest, _ = pipeline_identity(config, predictor)
        if digest != result.metadata.get("pipeline_digest"):
            raise ValueError("calibration does not match this pipeline (config/predictor/source)")
        expected = (len(issue_indices(config)), len(config.offsets), len(CLASSES), 2)
        if (
            result.scales.shape != expected
            or not np.isfinite(result.scales).all()
            or (result.scales <= 0).any()
        ):
            raise ValueError("invalid calibration scales")
        if np.isnan(result.q) or result.q < 0:
            raise ValueError("invalid calibration quantile")
        return result

    def scale_index(self, issued_at, config):
        index = round(issued_at / config.decision_dt)
        if abs(issued_at - index * config.decision_dt) > 1e-6 or index < 0:
            raise ValueError("forecast issue time is off the calibrated grid")
        # Beyond the last full-horizon issue time the final scales are reused.
        return min(index, len(self.scales) - 1)

    def tube(self, forecast, agents, config) -> Tube:
        index = self.scale_index(forecast.issued_at, config)
        if not np.allclose(forecast.offsets, config.offsets):
            raise ValueError("forecast offsets do not match calibration")
        if forecast.mean.shape[1] != len(agents):
            raise ValueError("forecast / agent count mismatch")
        classes = class_indices(agents, forecast.mean[0, :, 0], config)
        radius = self.q * self.scales[index][:, classes, :]
        foot = np.array([a.half_size for a in agents], dtype=float)[None]
        half = foot + forecast.spread + radius
        if not np.isfinite(half).all():
            return Tube(
                forecast.issued_at,
                forecast.offsets,
                forecast.mean,
                np.full_like(forecast.mean, np.inf),
                forecast.events,
            )
        lower = forecast.mean - half
        upper = forecast.mean + half
        # Known no-reversing support: on the coverage event the lead never goes behind its
        # covered current position, the oncoming vehicle never goes beyond its own.
        t = forecast.offsets
        dt = t[1] - t[0]
        for j, agent in enumerate(agents):
            x0 = forecast.mean[0, j]
            if agent.kind == "pedestrian":
                # known speed bound: cannot be further than bound * t from the observed state
                reach = SPEED_BOUNDS["pedestrian"][None] * t[:, None] + STATE_SLACK
                lower[:, j] = np.maximum(lower[:, j], x0 - reach - foot[0, j])
                upper[:, j] = np.minimum(upper[:, j], x0 + reach + foot[0, j])
                continue
            d = 1.0 if agent.role == "lead" else -1.0
            speed = max(0.0, d * (forecast.mean[1, j, 0] - x0[0]) / dt) - SPEED_SLACK
            speed = max(0.0, speed)
            # no reversing + bounded deceleration: at best the vehicle brakes at the maximum
            t_eff = np.minimum(t, speed / VEHICLE_MAX_DECEL)
            floor = speed * t_eff - 0.5 * VEHICLE_MAX_DECEL * t_eff**2 - STATE_SLACK
            floor = np.maximum(floor, -STATE_SLACK)
            if d > 0:
                lower[:, j, 0] = np.maximum(lower[:, j, 0], x0[0] + floor - foot[0, j, 0])
                lower[:, j, 0] = np.maximum(lower[:, j, 0], lower[0, j, 0])
            else:
                upper[:, j, 0] = np.minimum(upper[:, j, 0], x0[0] - floor + foot[0, j, 0])
                upper[:, j, 0] = np.minimum(upper[:, j, 0], upper[0, j, 0])
        if np.any(lower > upper):
            raise ValueError("prediction contradicts the no-reversing traffic contract")
        return Tube(
            forecast.issued_at,
            forecast.offsets,
            (lower + upper) / 2,
            (upper - lower) / 2,
            forecast.events,
        )


def fit(train_runs, cal_runs, predictor, config: Config, alpha=0.1, skip_failed_train=False):
    """Fit scales on `train_runs`, the quantile on `cal_runs` (runs = (truth, observe, agents))."""
    train_runs, cal_runs = list(train_runs), list(cal_runs)
    if not train_runs or not cal_runs:
        raise ValueError("training and calibration must contain episodes")
    per_run = []
    for truth_fn, observe_fn, _agents in train_runs:
        errors, classes = episode_errors(truth_fn, predictor, observe_fn, config, True)
        err = class_errors(errors, classes)
        if not np.isfinite(err).all():
            if not skip_failed_train:
                raise ValueError("training forecasts failed; cannot fit finite scales")
            err = np.where(np.isfinite(err), err, 0.0)
        per_run.append(err)
    maxima = np.max(per_run, axis=0)
    n = len(maxima)
    padded = np.pad(
        maxima, ((NEIGHBOURHOOD, NEIGHBOURHOOD), (0, 0), (0, 0), (0, 0)), mode="edge"
    )
    envelope = np.maximum.reduce([padded[i : i + n] for i in range(2 * NEIGHBOURHOOD + 1)])
    scales = np.maximum(FLOOR, envelope)
    scores = []
    for truth_fn, observe_fn, _agents in cal_runs:
        errors, classes = episode_errors(truth_fn, predictor, observe_fn, config, True)
        scores.append(episode_score(errors, scales, classes))
    q = conformal_quantile(scores, alpha)
    digest, descriptor = pipeline_identity(config, predictor)
    metadata = {
        "pipeline_digest": digest,
        "pipeline": descriptor,
        "alpha": alpha,
        "n_train": len(train_runs),
        "n_cal": len(cal_runs),
        "scores": [s if np.isfinite(s) else None for s in scores],
        "score_equation": "max_(agent,issue,horizon) norm2((truth-mean)/training_scale[kind])",
        "scope": "marginal simultaneous sampled-grid coverage for exchangeable episodes",
    }
    return Calibration(scales, q, metadata)


def evaluate_coverage(runs, predictor, calibration: Calibration, config: Config):
    """Fraction of episodes whose score is <= q (episode-level coverage) plus the scores."""
    scores = []
    for truth_fn, observe_fn, _agents in runs:
        errors, classes = episode_errors(truth_fn, predictor, observe_fn, config, True)
        scores.append(episode_score(errors, calibration.scales, classes))
    scores = np.array(scores)
    covered = scores <= calibration.q
    return {
        "q": calibration.q,
        "coverage": float(covered.mean()),
        "n": len(scores),
        "scores": scores.tolist(),
    }
