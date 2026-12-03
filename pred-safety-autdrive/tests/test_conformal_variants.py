from dataclasses import replace

import numpy as np
import pytest

from pred_safety_autdrive.compare_conformal import forecast_episode
from pred_safety_autdrive.config import HALF_SIZES, Config
from pred_safety_autdrive.conformal import fit
from pred_safety_autdrive.conformal_variants import (
    METHODS,
    EpisodeForecasts,
    UnionTube,
    VariantCalibration,
    fit_variant,
    occupancy_area,
    tube_members,
)
from pred_safety_autdrive.gatekeeper import rollout, verify
from pred_safety_autdrive.prediction import SemanticPredictor
from pred_safety_autdrive.types import EgoState, Forecast, Tube
from pred_safety_autdrive.world import Episode


@pytest.mark.parametrize("method", METHODS)
def test_calibrated_score_implies_occupancy_of_all_knots(method):
    config = Config(duration=0.4)
    predictor = SemanticPredictor(config)
    baseline = fit(config, predictor, [1, 2], [3, 4], alpha=0.5)
    training, calibration = [
        [forecast_episode(Episode.sample(seed), config, predictor) for seed in seeds]
        for seeds in ((1, 2), (3, 4))
    ]
    record = fit_variant(method, config, baseline, training, calibration)
    covered = min(calibration, key=lambda sample: record.score(sample, config))
    assert record.score(covered, config) <= record.q
    for forecast, truth in zip(covered.forecasts, covered.truth, strict=True):
        tube = record.tube(forecast, config)
        assert any(
            np.all(np.abs(member.centers - truth) + HALF_SIZES <= member.half_sizes + 1e-9)
            for member in tube_members(tube)
        )


def test_multimodal_score_requires_one_complete_hypothesis():
    config = Config()
    shape = (len(config.offsets), len(HALF_SIZES), 2)
    hypotheses = np.stack([np.zeros(shape), np.ones(shape)])
    truth = np.zeros(shape)
    truth[-1] = 1
    forecast = Forecast(
        0, config.offsets, hypotheses.mean(axis=0), np.full(shape, 0.5), "test", hypotheses
    )
    record = VariantCalibration("multimodal", np.ones((1, *shape)), {})
    assert record.score(EpisodeForecasts([forecast], truth[None]), config) == 1


def test_gatekeeper_checks_all_union_members():
    config, ego = Config(), EgoState(0, 8)
    plan = rollout(ego, 0, 0, config)
    centers = np.broadcast_to([[100, -1.8], [43, 8], [94, 1.8]], (len(config.offsets), 3, 2))
    clear = Tube(0, config.offsets, centers, np.broadcast_to(HALF_SIZES, centers.shape), "test")
    hazardous = replace(clear, centers=centers.copy())
    hazardous.centers[:, 0, 0] = 5
    union = UnionTube(0, config.offsets, centers, clear.half_sizes, "test", (clear, hazardous))
    assert verify(plan, clear, 0, ego, config)[0]
    assert not verify(plan, union, 0, ego, config)[0]


def test_union_area_counts_overlapping_boxes_once():
    centers = np.zeros((1, 1, 2))
    unit = Tube(0, np.array([0]), centers, np.ones_like(centers), "test")
    shifted = replace(unit, centers=centers + [1, 0])
    union = UnionTube(0, unit.offsets, centers, unit.half_sizes, "test", (unit, shifted, unit))
    assert occupancy_area(union).item() == pytest.approx(6)


def test_maneuver_single_hypothesis_matches_box_and_route_support():
    from pred_safety_autdrive.maneuvers.calibration import Calibration
    from pred_safety_autdrive.maneuvers.compare_conformal import ManeuverCalibration
    from pred_safety_autdrive.maneuvers.prediction import ConstantVelocity
    from pred_safety_autdrive.maneuvers.world import Config as ManeuverConfig
    from pred_safety_autdrive.maneuvers.world import World

    config = ManeuverConfig()
    world = World("intersection", 23000, config)
    forecast = ConstantVelocity(config, world.kind).predict(world.observe(0))
    scales = np.ones_like(forecast.mean)
    baseline = Calibration(scales, 1, {})
    records = [
        ManeuverCalibration(baseline, VariantCalibration(method, scales[None], {}, q=1))
        for method in ("box-aligned", "multimodal")
    ]
    box, union = [record.tube(forecast, config, world) for record in records]
    assert len(tube_members(union)) == 1
    np.testing.assert_allclose(occupancy_area(box), occupancy_area(union))
    np.testing.assert_allclose(box.centers[..., 0], 37.25)
    np.testing.assert_allclose(box.half_sizes[0, :, 0], world.half_sizes[:, 0])
