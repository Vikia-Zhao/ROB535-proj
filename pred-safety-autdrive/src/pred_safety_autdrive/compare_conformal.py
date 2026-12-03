"""Compare the crosswalk conformal variants with Kaleb's frozen semantic baseline."""

import argparse
import json
from functools import partial
from pathlib import Path

import mujoco
import numpy as np

from .config import HALF_SIZES, Config
from .conformal import Calibration, episode_score
from .conformal_variants import (
    METHODS,
    EpisodeForecasts,
    fit_variant,
    occupancy_area,
    tube_members,
)
from .prediction import SemanticPredictor
from .simulation import run
from .world import Episode, TrafficWorld


def forecast_episode(episode, config, predictor):
    world = TrafficWorld(episode, config)
    times = np.arange(round(config.duration / config.decision_dt) + 1) * config.decision_dt
    return EpisodeForecasts(
        [predictor.predict(world.observe(float(time))) for time in times],
        world.positions(times[:, None] + config.offsets),
    )


def evaluate_occupancy(make_tube, samples, half_sizes=HALF_SIZES):
    covered = True
    areas = []
    for forecast, truth in zip(samples.forecasts, samples.truth, strict=True):
        try:
            tube = make_tube(forecast)
        except ValueError:
            covered = False
            continue
        if not np.isfinite(tube.half_sizes).all():
            covered = False
            continue
        covered &= any(
            np.all(np.abs(truth - member.centers) + half_sizes <= member.half_sizes + 1e-9)
            for member in tube_members(tube)
        )
        areas.append(occupancy_area(tube).mean())
    return {
        "occupancy_covers_episode": bool(covered),
        "finite_occupancy_issues": len(areas),
        "forecast_issues": len(samples.forecasts),
        "mean_finite_area_m2": float(np.mean(areas)) if areas else None,
    }


def summarize(rows):
    completed = [row["simulation_time_s"] for row in rows if row["goal_reached"]]
    areas = [row["mean_finite_area_m2"] for row in rows if row["mean_finite_area_m2"] is not None]
    return {
        "episodes": len(rows),
        "score_covered": sum(row["score_covers_episode"] for row in rows),
        "occupancy_covered": sum(row["occupancy_covers_episode"] for row in rows),
        "finite_occupancy_issues": sum(row["finite_occupancy_issues"] for row in rows),
        "forecast_issues": sum(row["forecast_issues"] for row in rows),
        "mean_finite_area_m2": float(np.mean(areas)) if areas else None,
        "goals": len(completed),
        "collisions": sum(row["collision"] for row in rows),
        "certificate_losses": sum(row["certificate_lost"] for row in rows),
        "mean_goal_time_s": float(np.mean(completed)) if completed else None,
        "mean_stopped_time_s": float(np.mean([row["stopped_time_s"] for row in rows])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=Path("data/semantic.npz"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--start-seed", type=int, default=10000)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()
    if args.episodes < 1 or args.start_seed < 0:
        parser.error("Use a positive episode count and a nonnegative start seed")

    config = Config()
    predictor = SemanticPredictor(config)
    baseline = Calibration.load(args.baseline, config, predictor)
    train_seeds = baseline.metadata["training_seeds"]
    calibration_seeds = baseline.metadata["calibration_seeds"]
    test_seeds = list(range(args.start_seed, args.start_seed + args.episodes))
    if set(test_seeds) & (set(train_seeds) | set(calibration_seeds)):
        parser.error("Test seeds overlap the frozen training or calibration split")
    if args.output.exists():
        parser.error("Choose a new output file")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def samples_for(seeds):
        return [forecast_episode(Episode.sample(seed), config, predictor) for seed in seeds]

    print("Collecting matched semantic forecasts", flush=True)
    training = samples_for(train_seeds)
    calibration = samples_for(calibration_seeds)
    records = {"kaleb": baseline}
    for method in dict.fromkeys(args.methods):
        records[method] = fit_variant(method, config, baseline, training, calibration)
    del training, calibration

    results = {
        "predictor": predictor.name,
        "mujoco_version": mujoco.__version__,
        "numpy_version": np.__version__,
        "alpha": baseline.metadata["alpha"],
        "training_seeds": train_seeds,
        "calibration_seeds": calibration_seeds,
        "test_seeds": test_seeds,
        "methods": {},
    }

    test = samples_for(test_seeds)
    for method, record in records.items():
        rows = []
        for seed, samples in zip(test_seeds, test, strict=True):
            episode = Episode.sample(seed)
            score = (
                episode_score(samples.truth - samples.means, record.scales)
                if method == "kaleb"
                else record.score(samples, config)
            )
            rows.append(
                {
                    **run(episode, config, predictor, record),
                    **evaluate_occupancy(partial(record.tube, config=config), samples),
                    "score": score,
                    "score_covers_episode": bool(score <= record.q),
                }
            )
        entry = {"summary": summarize(rows), "episodes": rows}
        results["methods"][method] = entry
        print(method, json.dumps(entry["summary"]), flush=True)

    with args.output.open("x") as file:
        json.dump(results, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
