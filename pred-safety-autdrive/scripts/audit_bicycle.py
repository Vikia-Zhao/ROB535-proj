"""Replay all measured commands in MuJoCo and reconstruct each displayed forecast."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from pred_safety_autdrive.maneuvers.bicycle import Simulation
from pred_safety_autdrive.maneuvers.calibration import Calibration
from pred_safety_autdrive.maneuvers.prediction import VLM, ConstantVelocity
from pred_safety_autdrive.maneuvers.world import Config, World
from pred_safety_autdrive.types import Forecast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/bicycle-final"))
    args = parser.parse_args()
    summary = json.loads((args.input / "summary.json").read_text())
    config = Config(**summary["config"])
    rows, checked_forecasts = [], 0
    for result in summary["results"]:
        world = World(result["kind"], result["seed"], config)
        directory = args.input / world.kind / str(world.seed) / result["controller"]
        sim = Simulation(world)
        collision, maximum = False, 0.0
        with (directory / "trajectory.csv").open() as handle:
            for row in csv.DictReader(handle):
                command = np.array([float(row[k]) for k in ("acceleration", "steering")])
                sim.step(command)
                collision |= sim.collision()
                expected = np.array([float(row[k]) for k in ("x", "y", "yaw", "speed")])
                maximum = max(maximum, float(np.max(np.abs(sim.state - expected))))
                np.testing.assert_allclose(sim.state, expected, atol=1e-9, rtol=0)
                assert abs(sim.data.time - float(row["time"])) < 1e-9
        assert collision == result["collision"]
        if result["controller"] != "nominal":
            if result["controller"] == "code-as-world":
                predictor = VLM.__new__(VLM)  # Descriptor only; no model execution.
                predictor.config, predictor.kind = config, world.kind
                predictor.update_seconds = 8.0
            else:
                predictor = ConstantVelocity(config, world.kind)
            calibration = Calibration.load(
                args.input / world.kind / f"{predictor.name}.npz", config, predictor
            )
            with gzip.open(directory / "forecasts.json.gz", "rt") as handle:
                for record in json.load(handle):
                    if record["hypotheses"] is None:
                        continue
                    hypotheses = np.array(record["hypotheses"])
                    mean = hypotheses.mean(axis=0)
                    forecast = Forecast(
                        record["prediction_issued_at"],
                        np.array(record["offsets"]),
                        mean,
                        np.max(np.abs(hypotheses - mean), axis=0),
                        "audit",
                        hypotheses,
                    )
                    tube = calibration.tube(forecast, config, world)
                    assert tube.issued_at == record["issued_at"]
                    np.testing.assert_allclose(tube.centers, record["centers"], atol=1e-10)
                    np.testing.assert_allclose(tube.half_sizes, record["half_sizes"], atol=1e-10)
                    checked_forecasts += 1
        rows.append(
            {
                "kind": world.kind,
                "seed": world.seed,
                "controller": result["controller"],
                "max_state_error": maximum,
                "collision_matches": collision == result["collision"],
            }
        )
    sources = Path("src/pred_safety_autdrive/maneuvers")
    report = {
        "mode": "Replay recorded acceleration/steering in MuJoCo, including contacts; reconstruct saved occupancy from forecast hypotheses and frozen calibration",
        "runs": rows,
        "forecast_records_verified": checked_forecasts,
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources.glob("*.py")
        },
    }
    (args.input / "replay-audit.json").write_text(json.dumps(report, indent=2))
    print(f"Verified {len(rows)} command replays and {checked_forecasts} saved forecasts.")


if __name__ == "__main__":
    main()
