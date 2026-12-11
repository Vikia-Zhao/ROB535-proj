"""Render archived controls in MuJoCo with new labels; assert the original states."""

import argparse
import csv
import gzip
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from pred_safety_autdrive.maneuvers.bicycle import Simulation
from pred_safety_autdrive.maneuvers.control import rollout
from pred_safety_autdrive.maneuvers.prediction import forecast
from pred_safety_autdrive.maneuvers.recording import Recorder
from pred_safety_autdrive.maneuvers.world import KINDS, Config, World
from pred_safety_autdrive.types import Forecast, Tube


def replay(source, output, kind, controller, seed, config, preview_at=None):
    directory = source / kind / str(seed) / controller
    with (directory / "trajectory.csv").open() as handle:
        trace = list(csv.DictReader(handle))
    decisions = json.loads((directory / "decisions.json").read_text())
    with gzip.open(directory / "forecasts.json.gz", "rt") as handle:
        records = json.load(handle)
    world = World(kind, seed, config)
    sim = Simulation(world)
    output.mkdir(parents=True, exist_ok=True)
    recorder = Recorder(sim, output, video=preview_at is None)
    # Import after MuJoCo selects EGL, rather than initializing a GLX backend.
    from OpenGL import GL

    device = {
        name: GL.glGetString(enum).decode()
        for name, enum in (
            ("vendor", GL.GL_VENDOR),
            ("renderer", GL.GL_RENDERER),
            ("version", GL.GL_VERSION),
        )
    }
    (output / "render-device.json").write_text(json.dumps(device, indent=2) + "\n")
    plan, tube, prediction = None, None, None
    next_frame, max_error, frames = 0.0, 0.0, 0
    try:
        for step, row in enumerate(trace):
            now = step * config.dt
            if step % round(config.decision_dt / config.dt) == 0:
                index = round(now / config.decision_dt)
                record, decision = records[index], decisions[index]
                assert abs(record["time"] - now) < 1e-9
                assert decision["status"] == record["status"]
                status = decision["status"]
                assert record["hypotheses"] is not None, "Replay requires recorded forecasts"
                hypotheses = np.array(record["hypotheses"])
                mean = hypotheses.mean(axis=0)
                prediction = Forecast(
                    record["prediction_issued_at"],
                    np.array(record["offsets"]),
                    mean,
                    np.max(np.abs(hypotheses - mean), axis=0),
                    decision["events"],
                    hypotheses,
                )
                tube = Tube(
                    record["issued_at"],
                    np.array(record["offsets"]),
                    np.array(record["centers"]),
                    np.array(record["half_sizes"]),
                    decision["events"],
                )
                if status in ("COMMIT", "BACKUP"):
                    plan = rollout(
                        sim.state,
                        now,
                        config,
                        kind,
                        prediction,
                        decision["prefix"],
                        decision["backup"],
                    )
                elif status == "TERMINAL":
                    plan = rollout(
                        sim.state,
                        now,
                        config,
                        kind,
                        forecast(world.observe(now), config, kind),
                        0.0,
                        decision["backup"],
                    )
                else:
                    assert status == "RETAIN" and plan is not None
            command = np.array([float(row[k]) for k in ("acceleration", "steering")])
            np.testing.assert_allclose(plan.action_at(now), command, atol=1e-9, rtol=0)
            sim.step(command)
            expected = np.array([float(row[k]) for k in ("x", "y", "yaw", "speed")])
            error = float(np.max(np.abs(sim.state - expected)))
            max_error = max(max_error, error)
            np.testing.assert_allclose(sim.state, expected, atol=1e-9, rtol=0)
            assert abs(sim.data.time - float(row["time"])) < 1e-9
            if preview_at is not None:
                if sim.data.time >= preview_at - 1e-8:
                    recorder.frame(plan, tube, prediction, status).save(output / "preview.png")
                    frames += 1
                    break
            elif now >= next_frame - 1e-8:
                recorder.frame(plan, tube, prediction, status)
                next_frame += 0.05
                frames += 1
    finally:
        recorder.close()
    proof = dict(
        kind=kind,
        controller=controller,
        seed=seed,
        frames=frames,
        source=str(directory),
        max_state_error=max_error,
        final_replayed_time=sim.data.time,
        mode="Archived control replay in MuJoCo; no new VLM inference or outcome evaluation",
    )
    (output / "replay.json").write_text(json.dumps(proof, indent=2) + "\n")
    print(json.dumps(proof), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/maneuvers"))
    parser.add_argument("--output", type=Path, default=Path("outputs/clear-recordings"))
    parser.add_argument("--kind", choices=KINDS, action="append")
    parser.add_argument(
        "--controller", choices=("code-as-world", "constant-velocity"), default="code-as-world"
    )
    parser.add_argument("--seed", type=int, default=23000)
    parser.add_argument("--preview-at", type=float)
    args = parser.parse_args()
    config = Config(**json.loads((args.source / "summary.json").read_text())["config"])
    for kind in args.kind or KINDS:
        replay(
            args.source,
            args.output / kind / str(args.seed) / args.controller,
            kind,
            args.controller,
            args.seed,
            config,
            args.preview_at,
        )


if __name__ == "__main__":
    main()
