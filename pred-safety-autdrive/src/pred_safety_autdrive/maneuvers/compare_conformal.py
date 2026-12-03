"""Compare CP methods in all three maneuver demos using the archived predictor inputs."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import mujoco
import numpy as np

from ..compare_conformal import evaluate_occupancy, summarize
from ..conformal import episode_score
from ..conformal_variants import METHODS, EpisodeForecasts, fit_variant, union_tube
from .calibration import Calibration
from .experiment import run
from .prediction import VLM, ConstantVelocity
from .world import KINDS, LANE, Config, World

TEST_SEEDS = (23000, 23001, 23002)
ANCHORS = {"intersection": (1, -LANE), "lane_change": (0, 34.5), "overtaking": (0, 18.0)}


class RecordedVLM(VLM):
    """Replay exact archived inputs through the existing response-cache lookup."""

    def __init__(self, config, kind, archive):
        self.config, self.kind = config, kind
        self.cache_dir = archive / "model-cache"
        with np.load(archive / kind / "code-as-world.npz", allow_pickle=False) as record:
            self.archived_descriptor = json.loads(str(record["metadata"]))["pipeline"]["predictor"]
        self.update_seconds = self.archived_descriptor["update_seconds"]
        self.calls = []
        self.camera = self
        self.reset()

    def descriptor(self):
        return self.archived_descriptor

    def render(self, observation):
        raise FileNotFoundError(f"No recorded {self.kind} VLM response at t={observation.time:g}")


class ManeuverCalibration:
    def __init__(self, baseline, variant):
        self.variant = variant
        self.support = replace(baseline, q=0.0)

    def tube(self, forecast, config, world):
        index = round(forecast.issued_at / config.decision_dt)
        if not 0 <= index < len(config.issues) or not np.isfinite(self.variant.q):
            raise ValueError("Forecast outside the finite calibrated maneuver grid")
        lower, upper = self.variant.bounds(forecast, config, index)

        def apply_support(low, high):
            # Feed the fitted rectangle through the frozen route, speed and body rules.
            if not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(low > high):
                raise ValueError("Invalid maneuver bounds")
            rectangle = replace(forecast, mean=(low + high) / 2, spread=(high - low) / 2)
            return self.support.tube(rectangle, config, world)

        if self.variant.method != "multimodal":
            return apply_support(lower, upper)
        return union_tube(
            forecast,
            tuple(apply_support(low, high) for low, high in zip(lower, upper, strict=True)),
        )


def collect(world, predictor):
    predictor.reset()
    times = world.config.issues
    return EpisodeForecasts(
        [predictor.predict(world.observe(float(time))) for time in times],
        world.positions(times[:, None] + world.config.offsets),
    )


def compare_archived(row, original):
    return all(
        row[key] == original[key] for key in ("goal", "collision", "certificate_lost")
    ) and all(
        abs(row[key] - original[key]) <= 1e-8
        for key in ("simulated_seconds", "final_x", "final_y", "time_stopped")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/maneuvers"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--kind", choices=KINDS, action="append")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = Config()
    archived = {
        (row["kind"], row["controller"], row["seed"]): row
        for row in json.loads((args.archive / "summary.json").read_text())["results"]
    }
    result = {
        "mujoco_version": mujoco.__version__,
        "test_seeds": TEST_SEEDS,
        "vlm_source": "archived GPU responses replayed on CPU",
        "maneuvers": {},
    }

    def evaluate(kind):
        family = {}
        for seed in TEST_SEEDS:
            row = run(World(kind, seed, config), output=args.output / kind / "nominal" / str(seed))
            row["matches_archive"] = compare_archived(row, archived[kind, "nominal", seed])
            family.setdefault("nominal", []).append(row)
        for predictor in (ConstantVelocity(config, kind), RecordedVLM(config, kind, args.archive)):
            name = predictor.name
            baseline = Calibration.load(args.archive / kind / f"{name}.npz", config, predictor)
            prepared = replace(
                baseline,
                scales=np.broadcast_to(
                    baseline.scales, (len(config.issues), *baseline.scales.shape)
                ),
            )
            training = [
                collect(World(kind, seed, config), predictor)
                for seed in baseline.metadata["training"]
            ]
            calibration = [
                collect(World(kind, seed, config), predictor)
                for seed in baseline.metadata["calibration"]
            ]
            records = {"kaleb": (baseline, None)}
            for method in METHODS:
                variant = fit_variant(
                    method, config, prepared, training, calibration, feature_anchor=ANCHORS[kind]
                )
                records[method] = (ManeuverCalibration(baseline, variant), variant)
            tests = [collect(World(kind, seed, config), predictor) for seed in TEST_SEEDS]
            family[name] = {}
            for method, (record, variant) in records.items():
                rows = []
                for seed, sample in zip(TEST_SEEDS, tests, strict=True):
                    world = World(kind, seed, config)
                    directory = args.output / kind / name / method / str(seed)
                    row = run(world, predictor, record, output=directory)
                    if variant is None:
                        score = episode_score(sample.truth - sample.means, baseline.scales)
                        q = baseline.q
                        original = archived[kind, name, seed]
                        row["matches_archive"] = (
                            compare_archived(row, original)
                            and abs(score - original["episode_score"]) <= 1e-8
                            and abs(q - original["q"]) <= 1e-8
                        )
                    else:
                        score, q = variant.score(sample, config), variant.q
                    row.update(
                        evaluate_occupancy(
                            partial(record.tube, config=config, world=world),
                            sample,
                            world.half_sizes,
                        )
                    )
                    row.update(
                        {
                            "score": score,
                            "q": q,
                            "score_covers_episode": bool(score <= q),
                            "goal_reached": row["goal"],
                            "simulation_time_s": row["simulated_seconds"],
                            "stopped_time_s": row["time_stopped"],
                        }
                    )
                    rows.append(row)
                summary = summarize(rows)
                family[name][method] = {"summary": summary, "episodes": rows}
                print(kind, name, method, json.dumps(summary), flush=True)
        return family

    for kind in args.kind or KINDS:
        result["maneuvers"][kind] = evaluate(kind)
        (args.output / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
