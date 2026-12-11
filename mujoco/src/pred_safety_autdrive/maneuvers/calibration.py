"""One split-conformal score per episode, independently calibrated per road family."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..conformal import conformal_quantile, episode_score
from ..types import Tube
from .world import LANE, World, routes


def identity(config, predictor):
    sources = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("world.py", "prediction.py", "calibration.py")
    }
    # The shared score/type definitions are also part of this predictor contract.
    for name in ("conformal.py", "types.py", "scene.py"):
        sources["shared/" + name] = hashlib.sha256(
            (Path(__file__).parent.parent / name).read_bytes()
        ).hexdigest()
    descriptor = {
        "config": config.descriptor(),
        "predictor": predictor.descriptor(),
        "sources": sources,
        "score": "episode-max-l2; training-only issue-pooled coordinate scales; v1",
    }
    return hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode()).hexdigest(), descriptor


def errors(config, predictor, seed):
    world = World(predictor.kind, seed, config)
    predictor.reset()
    values = []
    for time in config.issues:
        try:
            prediction = predictor.predict(world.observe(float(time)))
            value = np.abs(world.positions(time + config.offsets) - prediction.mean)
            if value.shape != (len(config.offsets), 2, 2) or not np.isfinite(value).all():
                raise ValueError("Invalid required forecast")
        except (ValueError, RuntimeError):
            value = np.full((len(config.offsets), 2, 2), np.inf)
        values.append(value)
    return np.array(values)


@dataclass
class Calibration:
    scales: np.ndarray
    q: float
    metadata: dict

    def save(self, path):
        np.savez_compressed(path, scales=self.scales, q=self.q, metadata=json.dumps(self.metadata))

    @classmethod
    def load(cls, path, config, predictor):
        with np.load(path, allow_pickle=False) as archive:
            result = cls(
                archive["scales"], float(archive["q"]), json.loads(str(archive["metadata"]))
            )
        if result.metadata["digest"] != identity(config, predictor)[0]:
            raise ValueError("Maneuver calibration does not match the frozen prediction pipeline")
        if (
            result.scales.shape != (len(config.offsets), 2, 2)
            or not np.isfinite(result.scales).all()
            or (result.scales <= 0).any()
            or np.isnan(result.q)
            or result.q < 0
        ):
            raise ValueError("Invalid calibration artifact")
        return result

    def tube(self, prediction, config, world):
        if (
            not np.array_equal(prediction.offsets, config.offsets)
            or not np.isfinite(prediction.mean).all()
        ):
            raise ValueError("Invalid forecast")
        radius = prediction.spread + self.q * self.scales
        lower, upper = prediction.mean - radius, prediction.mean + radius
        if not np.isfinite(radius).all():
            raise ValueError("Infinite uncertainty: no new learned certificate")
        # Intersect center regions with known route and non-reversing speed support.
        # Initial center must be covered; these operations preserve that event.
        _, direction, bound = routes(world.kind)
        for j in range(2):
            longitudinal = int(np.argmax(np.abs(direction[j])))
            transverse = 1 - longitudinal
            coordinate = 37.25 if world.kind == "intersection" else (-LANE if j == 0 else LANE)
            lower[:, j, transverse] = np.maximum(lower[:, j, transverse], coordinate)
            upper[:, j, transverse] = np.minimum(upper[:, j, transverse], coordinate)
            lo0, hi0 = lower[0, j, longitudinal], upper[0, j, longitudinal]
            travel = config.offsets * bound[j] * direction[j, longitudinal]
            lower[:, j, longitudinal] = np.maximum(
                lower[:, j, longitudinal], lo0 + np.minimum(travel, 0)
            )
            upper[:, j, longitudinal] = np.minimum(
                upper[:, j, longitudinal], hi0 + np.maximum(travel, 0)
            )
        if (lower > upper + 1e-9).any():
            raise ValueError("Forecast contradicts route support")
        return Tube(
            prediction.issued_at,
            prediction.offsets,
            (lower + upper) / 2,
            (upper - lower) / 2 + world.half_sizes,
            prediction.event,
        )


def fit(config, predictor, training, calibration, progress=print):
    if len(set(training + calibration)) != len(training + calibration) or not training:
        raise ValueError("Training/calibration seeds must be disjoint and nonempty")
    maxima = []
    for seed in training:
        error = errors(config, predictor, seed)
        if not np.isfinite(error).all():
            raise ValueError(f"Training prediction failed: {predictor.kind}, seed {seed}")
        maxima.append(error.max(axis=0))
        progress(f"{predictor.kind} {predictor.name} train {seed}")
    scales = np.maximum(0.1, np.max(maxima, axis=0))
    scores = []
    for seed in calibration:
        scores.append(episode_score(errors(config, predictor, seed), scales))
        progress(f"{predictor.kind} {predictor.name} calibration {seed}: {scores[-1]:.3f}")
    digest, descriptor = identity(config, predictor)
    return Calibration(
        scales,
        conformal_quantile(scores, 0.05),
        {
            "digest": digest,
            "pipeline": descriptor,
            "training": training,
            "calibration": calibration,
            "scores": scores,
            "alpha": 0.05,
            "scope": "Marginal full sampled-episode position coverage within this scenario family; not collision probability.",
        },
    )
