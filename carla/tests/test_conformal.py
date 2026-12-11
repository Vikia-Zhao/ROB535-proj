import math

import numpy as np
import pytest

from carla_safety import conformal, kinsim
from carla_safety.motion import ConstantVelocityPredictor, SemanticPredictor


def test_quantile_edges():
    assert conformal.conformal_quantile([3.0, 1.0, 2.0], 0.5) == 2.0  # rank ceil(4*0.5)=2
    assert math.isinf(conformal.conformal_quantile([1.0, 2.0, 3.0], 0.2))  # rank 4 > n
    assert conformal.conformal_quantile(np.arange(1.0, 10.0), 0.1) == 9.0  # ceil(10*0.9)=9
    assert conformal.conformal_quantile([5.0], 0.99) == 5.0
    assert math.isinf(conformal.conformal_quantile([np.inf, np.inf, 2.0], 0.5))
    with pytest.raises(ValueError):
        conformal.conformal_quantile([], 0.1)
    with pytest.raises(ValueError):
        conformal.conformal_quantile([1.0, -1.0], 0.1)
    with pytest.raises(ValueError):
        conformal.conformal_quantile([1.0, np.nan], 0.1)
    with pytest.raises(ValueError):
        conformal.conformal_quantile([1.0], 1.0)


def test_episode_score_uses_class_scales():
    scales = np.ones((2, 3, 3, 2))
    scales[:, :, 1] = 2.0
    err = np.zeros((2, 3, 2, 2))
    err[1, 2, 0] = (3.0, 4.0)  # vehicle: norm 5
    err[0, 1, 1] = (6.0, 8.0)  # pedestrian: (3,4)/2 -> 5
    err[1, 1, 1] = (6.0, 8.0)
    assert conformal.episode_score(err, scales, np.array([0, 1])) == pytest.approx(5.0)
    err[1, 1, 1] = (60.0, 80.0)
    assert conformal.episode_score(err, scales, np.array([0, 1])) == pytest.approx(50.0)
    assert math.isinf(conformal.episode_score(np.full_like(err, np.inf), scales, np.array([0, 1])))
    classes = np.array([[0, 1], [1, 1]])
    assert conformal.episode_score(err, scales, classes) == pytest.approx(50.0)


@pytest.fixture(scope="module")
def tiny_calibration(config):
    pred = SemanticPredictor(config)
    train = [kinsim.make_run(s, config) for s in (1000, 1001, 1002)]
    cal = [kinsim.make_run(s, config) for s in (4000, 4001, 4002, 4003)]
    return pred, train, cal, conformal.fit(train, cal, pred, config, alpha=0.4)


def test_fit_save_load_roundtrip_and_mismatch(config, tiny_calibration, tmp_path):
    pred, _, _, calibration = tiny_calibration
    assert calibration.scales.shape == (len(conformal.issue_indices(config)), 51, 3, 2)
    assert (calibration.scales >= 0.1).all() and np.isfinite(calibration.q)
    path = tmp_path / "cal.npz"
    calibration.save(path)
    loaded = conformal.Calibration.load(path, config, pred)
    assert np.allclose(loaded.scales, calibration.scales) and loaded.q == calibration.q
    with pytest.raises(ValueError):
        conformal.Calibration.load(path, config, ConstantVelocityPredictor(config))
    from dataclasses import replace

    with pytest.raises(ValueError):
        conformal.Calibration.load(path, replace(config, brake=4.0), pred)


def test_coverage_helper_and_tube(config, tiny_calibration):
    pred, _, cal, calibration = tiny_calibration
    result = conformal.evaluate_coverage(cal, pred, calibration, config)
    assert result["coverage"] >= 0.5 and result["n"] == 4
    truth, observe, agents = cal[0]
    forecast = pred.predict(observe(3.0))
    tube = calibration.tube(forecast, agents, config)
    assert tube.centers.shape == forecast.mean.shape
    # tube contains physical footprint
    assert (tube.half_sizes[:, 2:] >= 0.35 - 1e-9).all()
    # lead never reverses: lower x bound is non-decreasing
    lower = tube.centers[:, 0, 0] - tube.half_sizes[:, 0, 0]
    assert np.all(np.diff(lower) >= -1e-9)
    upper = tube.centers[:, 1, 0] + tube.half_sizes[:, 1, 0]
    assert np.all(np.diff(upper) <= 1e-9)


def test_infinite_q_gives_unbounded_tube(config, tiny_calibration):
    pred, _, cal, calibration = tiny_calibration
    inf_cal = conformal.Calibration(calibration.scales, math.inf, calibration.metadata)
    forecast = pred.predict(cal[0][1](1.0))
    tube = inf_cal.tube(forecast, cal[0][2], config)
    assert np.isinf(tube.half_sizes).all()


def test_failed_forecast_gives_inf_errors(config):
    class Broken:
        name = "broken"

        def descriptor(self):
            return {}

        def predict(self, obs):
            raise ValueError("nope")

    truth, observe, _ = kinsim.make_run(1000, config)
    errors = conformal.episode_errors(truth, Broken(), observe, config)
    assert errors.shape[:2] == (len(conformal.issue_indices(config)), 51)
    assert np.isinf(errors).all()
