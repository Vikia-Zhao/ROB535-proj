"""Measure the unchanged calibrated pipeline with nested wall-clock timers.

Run from the repository root with GPU extras. Each invocation uses a fresh model
response cache, so semantic update timings include actual CUDA generation.
"""

import functools
import json
import os
import platform
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from pred_safety_autdrive import code_as_world, gatekeeper, simulation, visualization  # noqa: E402
from pred_safety_autdrive.config import Config  # noqa: E402
from pred_safety_autdrive.conformal import Calibration  # noqa: E402
from pred_safety_autdrive.prediction import SemanticPredictor  # noqa: E402
from pred_safety_autdrive.world import Episode, TrafficWorld  # noqa: E402


class Timers:
    def __init__(self):
        self.records = defaultdict(list)
        self.stack = []

    def patch(self, obj, attribute, label, synchronize=None):
        original = getattr(obj, attribute)

        @functools.wraps(original)
        def measured(*args, **kwargs):
            name = label(*args, **kwargs) if callable(label) else label
            frame = {"children": 0.0}
            self.stack.append(frame)
            start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                if synchronize:
                    synchronize()
                elapsed = time.perf_counter() - start
                self.stack.pop()
                self.records[name].append((elapsed, max(0, elapsed - frame["children"])))
                if self.stack:
                    self.stack[-1]["children"] += elapsed

        setattr(obj, attribute, measured)

    def report(self):
        result = {}
        for name, records in self.records.items():
            values = 1000 * np.array(records)
            result[name] = {"calls": len(records)}
            for column, scope in enumerate(("inclusive", "exclusive")):
                samples = values[:, column]
                result[name][scope + "_ms"] = {
                    "mean": float(samples.mean()),
                    "median": float(np.median(samples)),
                    "p95": float(np.quantile(samples, 0.95)),
                    "max": float(samples.max()),
                    "total": float(samples.sum()),
                }
        return result


def main():
    output = Path("outputs/profile")
    output.mkdir(parents=True, exist_ok=True)
    config = Config()
    start = time.perf_counter()
    predictor = code_as_world.CodeAsWorldPredictor(
        config,
        "checkpoints/code-as-world-4b",
        cache_dir=output / f"fresh-cache-{time.time_ns()}",
    )
    load_s = time.perf_counter() - start
    start = time.perf_counter()
    calibration = Calibration.load("data/code-as-world.npz", config, predictor)
    calibration_load_ms = 1000 * (time.perf_counter() - start)
    timers = Timers()
    timers.patch(TrafficWorld, "observe", "observe_tracks")
    timers.patch(SemanticPredictor, "rollout", "hypotheses_mean_spread")
    timers.patch(
        predictor,
        "infer",
        lambda obs: (
            "semantic_update"
            if predictor.last_event is None
            or obs.time - predictor.last_time >= predictor.update_seconds - 1e-6
            else "reuse_semantic_event"
        ),
    )
    timers.patch(predictor.camera, "render", "observation_image")
    timers.patch(predictor.processor, "apply_chat_template", "image_text_preprocessing")
    timers.patch(
        predictor.model, "generate", "cuda_generate", synchronize=predictor.torch.cuda.synchronize
    )
    timers.patch(predictor.processor, "batch_decode", "decode_tokens")
    timers.patch(code_as_world, "parse_events", "parse_validate_json")
    timers.patch(Calibration, "tube", "conformal_occupancy")
    timers.patch(gatekeeper, "rollout", "ego_candidate_rollout")
    timers.patch(gatekeeper, "verify", "swept_and_terminal_verification")
    timers.patch(gatekeeper.Gatekeeper, "retain", "retain_commitment")
    timers.patch(gatekeeper.Gatekeeper, "decide", "complete_gatekeeper_decision")
    timers.patch(simulation.Simulation, "__init__", "mujoco_world_setup")
    timers.patch(simulation.Simulation, "step", "physics_and_actor_step")
    timers.patch(mujoco, "mj_step", "native_mj_step")
    timers.patch(simulation.Simulation, "clearance", "footprint_clearance")
    timers.patch(simulation.Simulation, "collision", "mujoco_contact_check")
    timers.patch(visualization.Recorder, "__init__", "video_setup")
    timers.patch(mujoco.Renderer, "render", "opengl_render_readback")
    timers.patch(visualization.Recorder, "add", "video_frame_and_hud")
    timers.patch(visualization.Recorder, "close", "video_finalize")
    try:
        metrics = simulation.run(
            Episode.sample(7, "cross"),
            config,
            predictor,
            calibration,
            output=Path("outputs/code-as-world"),
            render=True,
        )
        result = {
            "method": "perf_counter nested inclusive/exclusive wall times; CUDA synchronized after generation",
            "scope": "one rendered seed-7 crossing episode; fresh response cache; small sample, not a throughput benchmark",
            "setup_seconds": load_s,
            "model_constructor_seconds": predictor.load_seconds,
            "calibration_load_ms": calibration_load_ms,
            "gpu": predictor.torch.cuda.get_device_name(0),
            "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "torch_cpu_threads": predictor.torch.get_num_threads(),
            "parameter_devices": sorted({str(p.device) for p in predictor.model.parameters()}),
            "peak_cuda_allocated_gb": predictor.torch.cuda.max_memory_allocated() / 1e9,
            "metrics": metrics,
            "timings": timers.report(),
            "notes": [
                "Inclusive rows overlap; do not add parent and child timings.",
                "Exclusive time excludes measured child stages only, and includes uninstrumented work.",
                "CUDA generation includes prompt prefill, image encoding and token decoding; those kernels are not independently timed.",
                "Simulation time pauses during model inference; video plays on simulation time.",
                "OpenGL render includes both observation images and recording frames.",
            ],
        }
        (output / "timings.json").write_text(json.dumps(result, indent=2))
        print(json.dumps({"metrics": metrics, "timings": result["timings"]}, indent=2))
    finally:
        predictor.close()


if __name__ == "__main__":
    main()
