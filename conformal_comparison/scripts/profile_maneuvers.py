"""Time CPU safety modules using saved VLM responses. This does not run GPU inference."""

import argparse
import json
import time
from functools import wraps
from pathlib import Path

import numpy as np

from pred_safety_autdrive.maneuvers import control, prediction
from pred_safety_autdrive.maneuvers.calibration import Calibration
from pred_safety_autdrive.maneuvers.experiment import run
from pred_safety_autdrive.maneuvers.prediction import VLM
from pred_safety_autdrive.maneuvers.world import KINDS, Config, World


class NoGeneration:
    def render(self, observation):
        raise AssertionError("Missing recorded response: run the fresh experiment first")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/maneuvers-final"))
    parser.add_argument("--output", type=Path, default=Path("outputs/maneuver-profile"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = Config()
    # Bypass only model loading. Production predict/infer still perform the exact
    # source/observation cache lookup. NoGeneration makes any cache miss fatal.
    predictor = VLM.__new__(VLM)
    predictor.config = config
    predictor.cache_dir = args.input / "model-cache"
    predictor.update_seconds = 8.0
    predictor.calls = []
    predictor.camera = NoGeneration()
    times = {}

    def instrument(owner, name, label):
        original = getattr(owner, name)
        times[label] = []

        @wraps(original)
        def measured(*args, **kwargs):
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                times[label].append(time.perf_counter() - start)

        setattr(owner, name, measured)

    instrument(prediction, "forecast", "traffic_rollouts")
    instrument(Calibration, "tube", "conformal_regions")
    instrument(control, "rollout", "ego_candidate")
    instrument(control, "verify", "candidate_verification")
    instrument(control.Gatekeeper, "retain", "retained_plan_check")
    metrics = []
    for kind in KINDS:
        predictor.kind = kind
        cal = Calibration.load(args.input / kind / "code-as-world.npz", config, predictor)
        metrics.append(run(World(kind, 23000, config), predictor, cal, output=args.output / kind))
    assert all(call["cache_hit"] for call in predictor.calls)
    result = {
        "mode": "CPU control replay with recorded VLM outputs; no GPU generation; rendering disabled",
        "seed": 23000,
        "families": KINDS,
        "model_reads": len(predictor.calls),
        "timings": {
            name: {
                "calls": len(values),
                "mean_ms": float(np.mean(values) * 1000),
                "total_s": sum(values),
            }
            for name, values in times.items()
        },
        "runs": metrics,
    }
    (args.output / "profile.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["timings"], indent=2))


if __name__ == "__main__":
    main()
