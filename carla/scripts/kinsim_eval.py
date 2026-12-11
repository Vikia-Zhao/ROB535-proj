"""Calibrate CV / semantic predictors on kinsim seeds and run the closed-loop comparison.

    uv run python scripts/kinsim_eval.py [--durations 25 40] [--alpha 0.1]

Prints a table and writes outputs/kinsim/summary.json.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from carla_safety import conformal, kinsim
from carla_safety.config import Config
from carla_safety.motion import ConstantVelocityPredictor, SemanticPredictor

TRAIN = range(1000, 1040)
CAL = range(4000, 4100)
TEST = range(10000, 10030)


def summarize(results):
    ttg = [r["time_to_goal"] for r in results if r["goal_reached"]]
    return {
        "n": len(results),
        "collisions": sum(r["collision"] for r in results),
        "goal_rate": float(np.mean([r["goal_reached"] for r in results])),
        "mean_time_to_goal": float(np.mean(ttg)) if ttg else None,
        "certificate_losses": sum(r["certificate_lost"] for r in results),
        "mean_final_x": float(np.mean([r["final_x_m"] for r in results])),
        "min_clearance_m": float(min(r["min_clearance_m"] for r in results)),
    }


def evaluate(config, alpha):
    out = {"duration": config.duration, "alpha": alpha, "controllers": {}}
    nominal = [kinsim.run(s, config, controller="nominal") for s in TEST]
    out["controllers"]["nominal"] = summarize(nominal)
    train = [kinsim.make_run(s, config) for s in TRAIN]
    cal = [kinsim.make_run(s, config) for s in CAL]
    test = [kinsim.make_run(s, config) for s in TEST]
    for label, cls in (("GK+CV", ConstantVelocityPredictor), ("GK+semantic", SemanticPredictor)):
        predictor = cls(config)
        start = time.time()
        calibration = conformal.fit(train, cal, predictor, config, alpha)
        coverage = conformal.evaluate_coverage(test, predictor, calibration, config)
        results = [kinsim.run(s, config, predictor, calibration) for s in TEST]
        row = summarize(results)
        row.update(
            q=calibration.q,
            test_coverage=coverage["coverage"],
            statuses={
                k: sum(r["statuses"].get(k, 0) for r in results)
                for k in sorted({k for r in results for k in r["statuses"]})
            },
            seconds=time.time() - start,
        )
        out["controllers"][label] = row
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--durations", type=float, nargs="+", default=[25.0, 40.0])
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--output", default="outputs/kinsim/summary.json")
    args = parser.parse_args()
    summary = []
    for duration in args.durations:
        result = evaluate(Config(duration=duration), args.alpha)
        summary.append(result)
        print(f"\nduration {duration:.0f} s, alpha {args.alpha}, test seeds 10000-10029")
        print(f"{'controller':14s} {'q':>6s} {'cov':>5s} {'coll':>5s} {'goal':>6s} {'ttg':>6s} {'lost':>5s}")
        for name, row in result["controllers"].items():
            ttg = row["mean_time_to_goal"]
            print(
                f"{name:14s} {row.get('q', float('nan')):6.2f} "
                f"{row.get('test_coverage', float('nan')):5.2f} {row['collisions']:5d} "
                f"{row['goal_rate']:6.2f} {ttg if ttg is not None else float('nan'):6.1f} "
                f"{row['certificate_losses']:5d}"
            )
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
