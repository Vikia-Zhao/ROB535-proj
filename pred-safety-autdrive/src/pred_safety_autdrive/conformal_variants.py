"""Alternative episode-level conformal regions for the MuJoCo crosswalk."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .config import HALF_SIZES
from .conformal import conformal_quantile, episode_score
from .types import Tube

METHODS = ("box-aligned", "spread-adaptive", "multimodal", "quantile-regression")


@dataclass(frozen=True)
class UnionTube(Tube):
    # Inherited centers and half-sizes enclose the union for legacy displays.
    members: tuple[Tube, ...]


def tube_members(tube):
    return tube.members if isinstance(tube, UnionTube) else (tube,)


def _feature_groups(mean, config, anchor):
    axis, coordinate = anchor if anchor is not None else (0, config.crosswalk_x)
    near_anchor = np.abs(mean[..., 0, :, axis] - coordinate) <= 8
    moving = np.linalg.norm(mean[..., 1, :, :] - mean[..., 0, :, :], axis=-1)
    return 2 * near_anchor + (moving >= config.forecast_dt)


@dataclass
class EpisodeForecasts:
    forecasts: list
    truth: np.ndarray

    @property
    def means(self):
        return np.stack([forecast.mean for forecast in self.forecasts])

    @property
    def spreads(self):
        return np.stack([forecast.spread for forecast in self.forecasts])


def _fit_spread(training, scales):
    # Regress normalized absolute errors on normalized spread, pooling issue
    # times and horizons for each actor and coordinate.
    spread = np.stack([episode.spreads / scales for episode in training])
    errors = np.stack([np.abs(episode.truth - episode.means) / scales for episode in training])
    axes = (0, 1, 2)
    spread_mean, error_mean = spread.mean(axis=axes), errors.mean(axis=axes)
    centered = spread - spread_mean
    slope = (centered * (errors - error_mean)).mean(axis=axes)
    slope = np.maximum(slope / np.maximum((centered**2).mean(axis=axes), 1e-12), 0)
    return np.maximum(error_mean - slope * spread_mean, 0.10), slope


def _fit_quantiles(training, config, anchor):
    # Piecewise-constant quantile regression with four fixed feature groups.
    means = np.concatenate([episode.means for episode in training])
    errors = np.concatenate([episode.truth - episode.means for episode in training])
    groups = _feature_groups(means, config, anchor)
    bounds = np.empty((4, 2, *errors.shape[1:]))
    for actor in range(errors.shape[-2]):
        for group in range(len(bounds)):
            mask = groups[:, actor] == group
            samples = errors[mask, :, actor] if mask.any() else errors[:, :, actor]
            bounds[group, :, :, actor] = np.quantile(samples, [0.10, 0.90], axis=0)
    return bounds


@dataclass
class VariantCalibration:
    method: str
    scales: np.ndarray
    metadata: dict
    q: float = np.inf
    spread_parameters: tuple | None = None
    quantiles: np.ndarray | None = None
    feature_anchor: tuple[int, float] | None = None

    def _base_region(self, mean, spread, hypotheses, scales, config):
        """Return centers, lower/upper residual offsets and positive scales."""
        if self.method == "multimodal":
            return hypotheses, 0, 0, scales
        if self.method == "spread-adaptive":
            intercept, slope = self.spread_parameters
            scales = intercept * scales + slope * spread
        if self.method == "quantile-regression":
            groups = _feature_groups(mean, config, self.feature_anchor)
            # Index by actor after moving the actor axis next to the group axis.
            bounds = self.quantiles.transpose(0, 3, 1, 2, 4)
            selected = bounds[groups, np.arange(mean.shape[-2])]
            lower, upper = np.moveaxis(selected, -3, 0)
            return mean, lower.swapaxes(-2, -3), upper.swapaxes(-2, -3), scales
        return mean, 0, 0, scales

    def score(self, episode, config):
        if self.method == "multimodal":
            hypotheses = np.stack([forecast.hypotheses for forecast in episode.forecasts])
            errors = np.abs(episode.truth[:, None] - hypotheses) / self.scales[:, None]
            # One coherent mode covers all actors and horizons for an issue.
            return float(errors.max(axis=(2, 3, 4)).min(axis=1).max())
        center, lower, upper, scales = self._base_region(
            episode.means, episode.spreads, None, self.scales, config
        )
        residuals = episode.truth - center
        if self.method == "spread-adaptive":
            return episode_score(residuals, scales)
        return float(
            np.max(np.maximum(np.maximum(lower - residuals, residuals - upper), 0) / scales)
        )

    def tube(self, forecast, config):
        index = round(forecast.issued_at / config.decision_dt)
        if not 0 <= index < len(self.scales) or not np.isclose(
            forecast.issued_at, index * config.decision_dt, rtol=0, atol=1e-6
        ):
            raise ValueError("Forecast issue time is outside the calibrated index set")
        if not np.allclose(forecast.offsets, config.offsets):
            raise ValueError("Forecast offsets do not match calibration")
        if not all(
            np.isfinite(value).all()
            for value in (forecast.mean, forecast.spread, forecast.hypotheses)
        ):
            raise ValueError("Nonfinite conformal forecast")
        if not np.isfinite(self.q):
            return Tube(
                forecast.issued_at,
                forecast.offsets,
                forecast.mean,
                np.full_like(forecast.mean, np.inf),
                forecast.event,
            )

        lower, upper = self.bounds(forecast, config, index)
        if self.method != "multimodal":
            return _occupancy(forecast, lower - HALF_SIZES, upper + HALF_SIZES)
        members = tuple(
            _occupancy(forecast, low - HALF_SIZES, high + HALF_SIZES)
            for low, high in zip(lower, upper, strict=True)
        )
        return union_tube(forecast, members)

    def bounds(self, forecast, config, index):
        """Center bounds before physical padding or scenario support."""
        centers, lower, upper, scales = self._base_region(
            forecast.mean, forecast.spread, forecast.hypotheses, self.scales[index], config
        )
        padding = self.q * scales
        if self.method in ("box-aligned", "spread-adaptive"):
            padding = padding + forecast.spread
        return centers + (lower - padding), centers + (upper + padding)


def union_tube(forecast, members):
    low = np.min([member.centers - member.half_sizes for member in members], axis=0)
    high = np.max([member.centers + member.half_sizes for member in members], axis=0)
    return UnionTube(
        forecast.issued_at,
        forecast.offsets,
        (low + high) / 2,
        (high - low) / 2,
        forecast.event,
        members,
    )


def _occupancy(forecast, low, high):
    # Apply the same non-reversing vehicle support as the original calibrator.
    low[:, 0, 0] = np.maximum(low[:, 0, 0], low[0, 0, 0])
    high[:, 2, 0] = np.minimum(high[:, 2, 0], high[0, 2, 0])
    if np.any(low > high):
        raise ValueError("Prediction contradicts the no-reversing traffic contract")
    return Tube(
        forecast.issued_at, forecast.offsets, (low + high) / 2, (high - low) / 2, forecast.event
    )


def fit_variant(method, config, baseline, training, calibration, *, feature_anchor=None):
    if method not in METHODS:
        raise ValueError(f"Unknown conformal method: {method}")
    model = VariantCalibration(
        method,
        baseline.scales,
        {**baseline.metadata, "conformal_method": method},
        feature_anchor=feature_anchor,
    )
    if method == "spread-adaptive":
        model.spread_parameters = _fit_spread(training, model.scales)
    if method == "quantile-regression":
        model.quantiles = _fit_quantiles(training, config, feature_anchor)
    scores = [model.score(episode, config) for episode in calibration]
    model.q = conformal_quantile(scores, baseline.metadata["alpha"])
    model.metadata["scores"] = scores
    return model


def occupancy_area(tube):
    """Exact per-knot, per-actor area of the rectangle union before swept checks."""
    members = tube_members(tube)
    if len(members) == 1:
        return np.prod(2 * tube.half_sizes, axis=-1)
    lower = [member.centers - member.half_sizes for member in members]
    upper = [member.centers + member.half_sizes for member in members]
    area = np.zeros(tube.centers.shape[:-1])
    for count in range(1, len(members) + 1):
        for indices in combinations(range(len(members)), count):
            low = np.maximum.reduce([lower[index] for index in indices])
            high = np.minimum.reduce([upper[index] for index in indices])
            area += (-1) ** (count + 1) * np.prod(np.maximum(high - low, 0), axis=-1)
    return area
