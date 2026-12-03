"""Run three controlled traffic situations with the frozen driving pipeline.

Run from the project directory. The same seed fixes initial conditions and sensor
noise across modes. These demonstrations are separate from the random test set.
"""

import argparse
import csv
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

SCENARIOS = (
    ("cross", "Pedestrian crosses", "The pedestrian crosses and the lead car yields."),
    (
        "pause",
        "Pedestrian pauses in the road",
        "The pedestrian stops in our lane before continuing.",
    ),
    (
        "sidewalk",
        "Pedestrian stays on the sidewalk",
        "The pedestrian turns along the sidewalk and the lead car keeps moving.",
    ),
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run_suite(args):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    import numpy as np

    from pred_safety_autdrive.config import Config
    from pred_safety_autdrive.conformal import Calibration
    from pred_safety_autdrive.prediction import ConstantVelocityPredictor, SemanticPredictor
    from pred_safety_autdrive.simulation import run
    from pred_safety_autdrive.world import Episode, TrafficWorld

    # Keep a rerun from mixing old recordings or model responses with new evidence.
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output directory must be empty. Choose a new --output for a rerun.")
    args.output.mkdir(parents=True, exist_ok=True)
    config = Config()
    summary = {
        "scope": "Three controlled demonstrations, not a random test sample or a per-mode coverage estimate.",
        "seed": args.seed,
        "config": asdict(config),
        "source_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                Path(__file__).relative_to(Path.cwd()),
                *sorted(Path("src/pred_safety_autdrive").glob("*.py")),
            ]
        },
        "scenarios": [],
    }
    for mode, title, description in SCENARIOS:
        episode = Episode.sample(args.seed, mode)
        destination = args.output / mode
        destination.mkdir()
        times = np.arange(round(config.duration / config.dt) + 1) * config.dt
        positions = TrafficWorld(episode, config).positions(times)
        with (destination / "traffic.csv").open("w") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "time",
                    "lead_x",
                    "lead_y",
                    "pedestrian_x",
                    "pedestrian_y",
                    "oncoming_x",
                    "oncoming_y",
                ]
            )
            writer.writerows(np.column_stack([times, positions.reshape(len(times), -1)]))
        summary["scenarios"].append(
            {
                "mode": mode,
                "title": title,
                "description": description,
                "episode": asdict(episode),
                "runs": {},
            }
        )

    # Run each predictor on the exact same three worlds. Load the VLM only once.
    for name in ["nominal", *args.predictors]:
        predictor = calibration = None
        if name == "code-as-world":
            from pred_safety_autdrive.code_as_world import CodeAsWorldPredictor

            predictor = CodeAsWorldPredictor(
                config,
                args.checkpoint,
                cache_dir=args.output / "cross" / name / "model-cache",
            )
            summary["gpu"] = {
                "name": predictor.torch.cuda.get_device_name(0),
                "parameter_devices": sorted({str(p.device) for p in predictor.model.parameters()}),
                "model_load_seconds": predictor.load_seconds,
                "fresh_response_cache": True,
            }
        elif name != "nominal":
            predictor = {
                "constant-velocity": ConstantVelocityPredictor,
                "semantic": SemanticPredictor,
            }[name](config)
        try:
            if predictor is not None:
                calibration = Calibration.load(Path("data") / f"{name}.npz", config, predictor)
                used = set(
                    calibration.metadata["training_seeds"]
                    + calibration.metadata["calibration_seeds"]
                )
                if args.seed in used:
                    raise ValueError("Demonstration seed overlaps training or calibration.")
            for scenario in summary["scenarios"]:
                mode = scenario["mode"]
                print(f"Running {mode}: {name}", flush=True)
                destination = args.output / mode / name
                if name == "code-as-world":
                    cache = destination / "model-cache"
                    cache.mkdir(parents=True, exist_ok=True)
                    predictor.cache_dir = cache
                metrics = run(
                    Episode(**scenario["episode"]),
                    config,
                    predictor,
                    calibration,
                    controller="nominal" if name == "nominal" else "gatekeeper",
                    output=destination,
                    render=args.render and name == "code-as-world",
                )
                with (destination / "trajectory.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                metrics["stopped_time_s"] = config.dt * sum(
                    float(row["speed"]) < 0.1 for row in rows
                )
                scenario["runs"][name] = metrics
                if name == "code-as-world":
                    responses = [
                        json.loads(path.read_text()) for path in sorted(cache.glob("*.json"))
                    ]
                    responses.sort(key=lambda record: record["observation"]["time"])
                    write_json(destination / "model-responses.json", responses)
                    scenario["runs"][name]["fresh_model_calls"] = len(responses)
                write_json(destination / "metrics.json", metrics)
                write_json(args.output / "summary.json", summary)
                print(
                    f"  collision={metrics['collision']} goal={metrics['goal_reached']} time={metrics['simulation_time_s']:.2f}s clearance={metrics['min_clearance_m']:.3f}m",
                    flush=True,
                )
        finally:
            if predictor is not None and hasattr(predictor, "close"):
                predictor.close()
    print(f"Saved {args.output / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=12000)
    parser.add_argument("--output", type=Path, default=Path("outputs/three-scenarios"))
    parser.add_argument("--checkpoint", default="checkpoints/code-as-world-4b")
    parser.add_argument(
        "--render", action="store_true", help="Record the three VLM-controlled MuJoCo runs"
    )
    parser.add_argument(
        "--predictors",
        nargs="+",
        choices=["constant-velocity", "semantic", "code-as-world"],
        default=["constant-velocity", "semantic", "code-as-world"],
    )
    run_suite(parser.parse_args())


if __name__ == "__main__":
    main()
