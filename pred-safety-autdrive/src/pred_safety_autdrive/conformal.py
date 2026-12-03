"""Split conformal calibration with ONE maximum score per complete episode."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import HALF_SIZES, Config
from .types import Tube
from .world import Episode, TrafficWorld


def pipeline_identity(config, predictor):
    # Source hashing makes changes to the predictor, observation process, indexing,
    # or calibration invalidate old records, even if a version bump is forgotten.
    modules = ("config.py", "types.py", "prediction.py", "world.py", "conformal.py")
    if predictor.name == "code-as-world":
        modules += ("code_as_world.py", "scene.py", "visualization.py")
    hashes = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in modules
    }
    descriptor = {
        "config": config.descriptor(),
        "predictor": predictor.descriptor(),
        "source_hashes": hashes,
        "score": "episode-max-normalized-euclidean-error-v2",
        "shape_half_sizes": HALF_SIZES.tolist(),
    }
    digest = hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest()
    return digest, descriptor


def conformal_quantile(scores, alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or len(values) == 0 or np.isnan(values).any() or (values < 0).any():
        raise ValueError("Scores must be a nonempty nonnegative vector, without NaN")
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    return math.inf if rank > len(values) else float(np.sort(values)[rank - 1])


def episode_score(errors, scales):
    """PSS Eq. (7), with a training-only diagonal scale rather than a scalar.

    The resulting calibrated position region is an ellipse. Its axis-aligned
    outer box is used for collision checks; no pointwise independence is assumed.
    """
    return float(np.max(np.linalg.norm(np.asarray(errors) / scales, axis=-1)))


def episode_errors(seed, config, predictor):
    if hasattr(predictor, "reset"):
        predictor.reset()
    world = TrafficWorld(Episode.sample(seed), config)
    issue_times = np.arange(round(config.duration / config.decision_dt) + 1) * config.decision_dt
    errors = []
    for time in issue_times:
        obs = world.observe(float(time))
        try:
            forecast = predictor.predict(obs)
            truth = world.positions(time + config.offsets)
            error = np.abs(truth - forecast.mean)
            if error.shape != truth.shape or not np.isfinite(error).all():
                raise ValueError("Invalid required forecast")
        except (ValueError, RuntimeError):
            error = np.full((len(config.offsets), 3, 2), np.inf)
        errors.append(error)
    return np.array(errors)


@dataclass
class Calibration:
    scales: np.ndarray
    q: float
    metadata: dict

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, scales=self.scales, q=self.q, metadata=json.dumps(self.metadata, allow_nan=False)
        )

    @classmethod
    def load(cls, path, config, predictor):
        with np.load(path, allow_pickle=False) as record:
            result = cls(record["scales"], float(record["q"]), json.loads(str(record["metadata"])))
        digest, _ = pipeline_identity(config, predictor)
        if digest != result.metadata["pipeline_digest"]:
            raise ValueError(
                "Calibration does not match this frozen pipeline. Run autodrive calibrate again."
            )
        expected = (round(config.duration / config.decision_dt) + 1, len(config.offsets), 3, 2)
        if (
            result.scales.shape != expected
            or not np.isfinite(result.scales).all()
            or (result.scales <= 0).any()
        ):
            raise ValueError("Invalid calibration scales")
        if np.isnan(result.q) or result.q < 0:
            raise ValueError("Invalid calibration quantile")
        return result

    def tube(self, forecast, config):
        index = round(forecast.issued_at / config.decision_dt)
        if abs(forecast.issued_at - index * config.decision_dt) > 1e-6 or not 0 <= index < len(
            self.scales
        ):
            raise ValueError("Forecast issue time is outside the calibrated index set")
        if not np.allclose(forecast.offsets, config.offsets):
            raise ValueError("Forecast offsets do not match calibration")
        radius = self.q * self.scales[index]
        # Axis-aligned analogue of PSS: physical shape + hypothesis spread + CP error.
        half_sizes = HALF_SIZES[None] + forecast.spread + radius
        if not np.isfinite(half_sizes).all():
            return Tube(
                forecast.issued_at,
                forecast.offsets,
                forecast.mean,
                np.full_like(forecast.mean, np.inf),
                forecast.event,
            )
        lower = forecast.mean - half_sizes
        upper = forecast.mean + half_sizes
        # Intersect with known no-reversing support. On the simultaneous coverage
        # event, the lead can never be behind its covered current position.
        lower[:, 0, 0] = np.maximum(lower[:, 0, 0], lower[0, 0, 0])
        upper[:, 2, 0] = np.minimum(upper[:, 2, 0], upper[0, 2, 0])
        if np.any(lower > upper):
            raise ValueError("Prediction contradicts the no-reversing traffic contract")
        return Tube(
            forecast.issued_at,
            forecast.offsets,
            (lower + upper) / 2,
            (upper - lower) / 2,
            forecast.event,
        )


def fit(config: Config, predictor, train_seeds, calibration_seeds, alpha=0.05, progress=None):
    train_seeds, calibration_seeds = list(train_seeds), list(calibration_seeds)
    if not train_seeds or not calibration_seeds:
        raise ValueError("Training and calibration must contain episodes")
    if len(set(train_seeds + calibration_seeds)) != len(train_seeds + calibration_seeds):
        raise ValueError("Training and calibration episode IDs must be unique and disjoint")
    training = []
    for seed in train_seeds:
        training.append(episode_errors(seed, config, predictor))
        if progress:
            progress("train", seed)
    training = np.array(training)
    if not np.isfinite(training).all():
        raise ValueError("Training forecasts failed; cannot fit finite normalization scales")
    # A small time-neighborhood envelope prevents a rare timing shift from
    # dividing by a near-zero training error at one particular issue time.
    # This smoothing uses training data only; calibration still has one score/episode.
    maxima = training.max(axis=0)
    padded = np.pad(maxima, ((5, 5), (0, 0), (0, 0), (0, 0)), mode="edge")
    scales = np.maximum(0.10, np.maximum.reduce([padded[i : i + len(maxima)] for i in range(11)]))
    scores = []
    for seed in calibration_seeds:
        scores.append(episode_score(episode_errors(seed, config, predictor), scales))
        if progress:
            progress("calibrate", seed)
    q = conformal_quantile(scores, alpha)
    digest, descriptor = pipeline_identity(config, predictor)
    return Calibration(
        scales,
        q,
        {
            "pipeline_digest": digest,
            "pipeline": descriptor,
            "alpha": alpha,
            "training_seeds": train_seeds,
            "calibration_seeds": calibration_seeds,
            "scores": [s if np.isfinite(s) else None for s in scores],
            "index_set": "all agents, xy coordinates, fixed 0.2s issue grid, fixed 0.1s horizon grid",
            "score_equation": "max_(agent,issue,horizon) norm2((truth-mean)/training_scale_xy)",
            "scope": "Marginal simultaneous sampled-grid position coverage for exchangeable episodes; not an all-time safety guarantee.",
        },
    )
