import argparse
import json
import os
from pathlib import Path


def parser():
    root = argparse.ArgumentParser(
        description="MuJoCo predictive semantic safety driving experiment"
    )
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("demo", "calibrate", "evaluate", "model-probe"):
        command = commands.add_parser(name)
        command.add_argument(
            "--predictor",
            choices=["semantic", "constant-velocity", "code-as-world"],
            default="semantic",
        )
        command.add_argument("--checkpoint", default="checkpoints/code-as-world-4b")
        command.add_argument("--calibration", type=Path)
        command.add_argument("--output", type=Path, default=Path(f"outputs/{name}"))
        command.add_argument("--gl", choices=["egl", "osmesa", "glfw"], default="egl")
        if name in ("demo", "model-probe"):
            command.add_argument("--seed", type=int, default=7)
            command.add_argument(
                "--mode", choices=["random", "cross", "sidewalk", "pause"], default="cross"
            )
        if name == "demo":
            command.add_argument("--render", action="store_true")
            command.add_argument("--viewer", action="store_true")
            command.add_argument("--realtime", action="store_true")
            command.add_argument(
                "--controller", choices=["gatekeeper", "nominal"], default="gatekeeper"
            )
        if name == "calibrate":
            command.add_argument("--train-episodes", type=int, default=24)
            command.add_argument("--calibration-episodes", type=int, default=64)
            command.add_argument("--alpha", type=float, default=0.05)
            command.add_argument("--train-start-seed", type=int, default=1000)
            command.add_argument("--calibration-start-seed", type=int, default=4000)
        if name == "evaluate":
            command.add_argument("--episodes", type=int, default=20)
            command.add_argument("--start-seed", type=int, default=6000)
    commands.add_parser("doctor")
    return root


def main():
    args = parser().parse_args()
    if args.command == "doctor":
        import importlib.metadata as metadata
        import subprocess

        print("mujoco", metadata.version("mujoco"))
        try:
            gpu_info = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            print("nvidia-smi not found; NVIDIA driver diagnostics are unavailable")
        else:
            if gpu_info.returncode == 0:
                print(gpu_info.stdout.strip())
            else:
                detail = gpu_info.stderr.strip() or gpu_info.stdout.strip()
                print(f"nvidia-smi failed (exit {gpu_info.returncode}): {detail}")
        try:
            import torch

            print("torch", torch.__version__, "CUDA", torch.cuda.is_available())
            if torch.cuda.is_available():
                x = torch.randn((256, 256), device="cuda")
                print("GPU compute passed:", bool((x @ x).isfinite().all()))
        except ImportError:
            print("GPU extras are not installed; use uv sync --extra gpu")
        return
    os.environ.setdefault("MUJOCO_GL", "glfw" if getattr(args, "viewer", False) else args.gl)
    if os.environ["MUJOCO_GL"] == "egl":
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    from .config import Config
    from .conformal import Calibration, episode_errors, episode_score, fit
    from .prediction import ConstantVelocityPredictor, SemanticPredictor
    from .simulation import run
    from .world import Episode, TrafficWorld

    config = Config()
    if args.command == "model-probe":
        args.predictor = "code-as-world"
    if args.predictor == "code-as-world":
        from .code_as_world import CodeAsWorldPredictor

        predictor = CodeAsWorldPredictor(config, args.checkpoint)
    else:
        predictor = {"semantic": SemanticPredictor, "constant-velocity": ConstantVelocityPredictor}[
            args.predictor
        ](config)
    args.output.mkdir(parents=True, exist_ok=True)
    calibration_path = args.calibration or Path(f"data/{args.predictor}.npz")
    try:
        if args.command == "model-probe":
            result = predictor.probe(
                TrafficWorld(Episode.sample(args.seed, args.mode), config).observe(0)
            )
            (args.output / "gpu-model-verification.json").write_text(json.dumps(result, indent=2))
            print(json.dumps(result, indent=2))
            return
        if args.command == "calibrate":

            def progress(stage, seed):
                print(f"{stage}: episode {seed}", flush=True)

            record = fit(
                config,
                predictor,
                range(args.train_start_seed, args.train_start_seed + args.train_episodes),
                range(
                    args.calibration_start_seed,
                    args.calibration_start_seed + args.calibration_episodes,
                ),
                args.alpha,
                progress,
            )
            record.save(calibration_path)
            print(f"Saved {calibration_path}; q={record.q:.5f}")
            return
        needs_calibration = args.command == "evaluate" or args.controller == "gatekeeper"
        calibration = None
        if needs_calibration:
            if not calibration_path.exists():
                raise SystemExit(
                    f"Missing calibration: run uv run autodrive calibrate --predictor {args.predictor}"
                )
            calibration = Calibration.load(calibration_path, config, predictor)
        if args.command == "demo":
            result = run(
                Episode.sample(args.seed, args.mode),
                config,
                predictor,
                calibration,
                controller=args.controller,
                output=args.output,
                render=args.render,
                viewer=args.viewer,
                realtime=args.realtime,
            )
            print(json.dumps(result, indent=2))
        elif args.command == "evaluate":
            import numpy as np

            seeds = set(range(args.start_seed, args.start_seed + args.episodes))
            used = set(
                calibration.metadata["training_seeds"] + calibration.metadata["calibration_seeds"]
            )
            if seeds & used:
                raise ValueError("Evaluation seeds overlap training or calibration")
            results = []
            for seed in sorted(seeds):
                result = run(
                    Episode.sample(seed),
                    config,
                    predictor,
                    calibration,
                    output=args.output / str(seed),
                )
                score = episode_score(episode_errors(seed, config, predictor), calibration.scales)
                result["episode_position_coverage"] = score <= calibration.q
                result["episode_score"] = score if np.isfinite(score) else None
                results.append(result)
                print(
                    f"seed {seed}: collision={result['collision']} goal={result['goal_reached']} covered={result['episode_position_coverage']}",
                    flush=True,
                )
            summary = {
                "episodes": len(results),
                "collisions": sum(x["collision"] for x in results),
                "goals_reached": sum(x["goal_reached"] for x in results),
                "certificates_lost": sum(x["certificate_lost"] for x in results),
                "covered_episodes": sum(x["episode_position_coverage"] for x in results),
                "results": results,
            }
            (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
            print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    finally:
        if hasattr(predictor, "close"):
            predictor.close()


if __name__ == "__main__":
    main()
