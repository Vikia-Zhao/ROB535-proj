"""Closed-loop regression on the CPU point-mass simulator (analytic ground truth)."""

import pytest

from carla_safety import conformal, kinsim
from carla_safety.motion import ConstantVelocityPredictor, SemanticPredictor

TRAIN = range(1000, 1040)
CAL = range(4000, 4040)
TEST = range(10000, 10030)


@pytest.fixture(scope="module")
def runs(config):
    return (
        [kinsim.make_run(s, config) for s in TRAIN],
        [kinsim.make_run(s, config) for s in CAL],
    )


def test_nominal_is_unsafe(config):
    results = [kinsim.run(s, config, controller="nominal") for s in TEST]
    assert sum(r["collision"] for r in results) >= 10


@pytest.mark.parametrize("cls", [ConstantVelocityPredictor, SemanticPredictor])
def test_gatekeeper_has_no_collisions(config, runs, cls):
    predictor = cls(config)
    calibration = conformal.fit(*runs, predictor, config, alpha=0.1)
    assert calibration.q > 0
    results = [kinsim.run(s, config, predictor, calibration) for s in TEST]
    assert sum(r["collision"] for r in results) == 0
    # sanity: it makes progress and never silently drops the certificate en masse
    assert sum(r["final_x_m"] > 30 for r in results) >= 20
    assert sum(r["certificate_lost"] for r in results) <= 8


def test_kinsim_metrics_schema(config):
    r = kinsim.run(10000, config, controller="nominal")
    for key in ("collision", "goal_reached", "certificate_lost", "min_clearance_m",
                "time_to_goal", "statuses", "decisions"):
        assert key in r
