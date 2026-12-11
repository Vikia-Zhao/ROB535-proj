"""Time offline calibration replay, clearly separating it from fresh VLM calls."""

import json
import time
from pathlib import Path

import numpy as np
from profile_pipeline import Timers

from pred_safety_autdrive import conformal
from pred_safety_autdrive.code_as_world import CodeAsWorldPredictor
from pred_safety_autdrive.config import Config

config = Config()
output = Path("outputs/profile")
output.mkdir(parents=True, exist_ok=True)
predictor = CodeAsWorldPredictor(config, "checkpoints/code-as-world-4b")
try:
    expected = conformal.Calibration.load("data/code-as-world.npz", config, predictor)
    before = set(predictor.cache_dir.glob("*.json"))
    timers = Timers()
    timers.patch(conformal, "episode_errors", "episode_prediction_errors")
    timers.patch(conformal, "episode_score", "episode_max_score")
    timers.patch(conformal, "conformal_quantile", "finite_sample_quantile")
    start = time.perf_counter()
    record = conformal.fit(config, predictor, range(1000, 1008), range(4000, 4019))
    elapsed = time.perf_counter() - start
    new_requests = len(set(predictor.cache_dir.glob("*.json")) - before)
    assert record.q == expected.q
    assert np.array_equal(record.scales, expected.scales)
    result = {
        "scope": "8 training + 19 calibration episodes; cached semantic responses; model already loaded",
        "elapsed_s": elapsed,
        "new_model_requests": new_requests,
        "would_require_fresh_semantic_requests": 27 * 6,
        "forecast_calls": 27 * 111,
        "q": record.q,
        "timings": timers.report(),
        "warning": "Cached replay time is not fresh-model calibration wall time.",
    }
    (output / "calibration-timings.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
finally:
    predictor.close()
