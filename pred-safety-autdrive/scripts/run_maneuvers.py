"""Reproduce three separate road families; source fingerprints prevent stale calibration."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

from pred_safety_autdrive.conformal import episode_score
from pred_safety_autdrive.maneuvers.calibration import Calibration, errors, fit
from pred_safety_autdrive.maneuvers.experiment import run
from pred_safety_autdrive.maneuvers.prediction import VLM, ConstantVelocity
from pred_safety_autdrive.maneuvers.world import KINDS, Config, World


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/maneuvers"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--kind", choices=KINDS, action="append")
    parser.add_argument("--render", action="store_true")
    parser.add_argument(
        "--development",
        action="store_true",
        help="Use development seeds; never report these as held-out tests",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = Config()
    vlm = None
    results = []
    kinds = args.kind or KINDS
    try:
        if args.checkpoint:
            vlm = VLM(config, kinds[0], args.checkpoint, args.output / "model-cache")
            print(
                f"GPU loaded: {vlm.torch.cuda.get_device_name(0)}; devices={sorted({str(p.device) for p in vlm.model.parameters()})}",
                flush=True,
            )
        for kind in kinds:
            directory = args.output / kind
            directory.mkdir(exist_ok=True)
            predictors = [ConstantVelocity(config, kind)]
            if vlm:
                vlm.set_kind(kind)
                predictors.append(vlm)
            training = list(range(21000, 21004))
            calibration = list(range(22000, 22019))
            testing = [110, 111] if args.development else [23000, 23001, 23002]
            calibrations = {}
            for predictor in predictors:
                path = directory / f"{predictor.name}.npz"
                if path.exists():
                    cal = Calibration.load(path, config, predictor)
                else:
                    cal = fit(
                        config,
                        predictor,
                        training,
                        calibration,
                        lambda message: print(message, flush=True),
                    )
                    cal.save(path)
                calibrations[predictor.name] = cal
                print(f"{kind} {predictor.name}: q={cal.q:.3f}", flush=True)
            for seed in testing:
                nominal = run(World(kind, seed, config), output=directory / str(seed) / "nominal")
                results.append(nominal)
                print(json.dumps(nominal), flush=True)
                for predictor in predictors:
                    cal = calibrations[predictor.name]
                    start = len(vlm.calls) if vlm else 0
                    result = run(
                        World(kind, seed, config),
                        predictor,
                        cal,
                        output=directory / str(seed) / predictor.name,
                        render=args.render and seed == testing[0],
                    )
                    # Finish the complete fixed forecast grid, including after arrival.
                    # Actor-only inputs are independent of ego policy and termination.
                    score = episode_score(errors(config, predictor, seed), cal.scales)
                    result.update(
                        {"episode_score": score, "q": cal.q, "covered": bool(score <= cal.q)}
                    )
                    destination = directory / str(seed) / predictor.name
                    if predictor is vlm:
                        (destination / "model-responses.json").write_text(
                            json.dumps(vlm.calls[start:], indent=2)
                        )
                    (destination / "metrics.json").write_text(json.dumps(result, indent=2))
                    results.append(result)
                    print(json.dumps(result), flush=True)
            (args.output / "summary.json").write_text(
                json.dumps(
                    {
                        "config": config.descriptor(),
                        "development": args.development,
                        "results": results,
                    },
                    indent=2,
                )
            )
    finally:
        if vlm:
            vlm.close()


if __name__ == "__main__":
    main()
