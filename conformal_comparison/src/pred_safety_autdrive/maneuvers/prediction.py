"""Observed traffic -> constrained VLM events -> three numerical motion forecasts."""

import hashlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from ..code_as_world import CodeAsWorldPredictor
from ..config import Config as CrosswalkConfig
from ..types import Forecast
from .world import routes, scene_xml, set_actors

PROMPT = """Predict the two traffic actors from this current traffic-camera image and past measurements.
Coordinates and velocities below are in world meters and meters/second; x points east and y north.
The camera omits our controlled car. Do not infer hidden future measurements from it.
Actors stay on their specified routes and do not reverse. Forecast their next speed change.
Return ONLY a JSON array of exactly two objects: [{"action":"continue","target_speed":7.0,"delay":0.0},
{"action":"continue","target_speed":7.0,"delay":0.0}].
Keep the listed actor order. action is continue or brake; target_speed is a nonnegative speed
within each listed bound; delay is seconds before the change, from 0 to 4.
For continue, estimate their continued speed from the measurements. For brake, predict a slower
speed. A stopped actor stays stopped unless the observations indicate movement. No reasoning or code.
"""
DESCRIPTIONS = {
    "intersection": "A four-way junction. Our eastbound car must yield. Both observed cars travel north on the priority road, without a stop signal.",
    "lane_change": "Two eastbound lanes. Actor 0 is a stopped car in the right lane. Actor 1 approaches from behind in the left lane, with a clear lane ahead.",
    "overtaking": "A two-way road. Actor 0 is a slow eastbound car in the right lane. Actor 1 is westbound in the opposing lane. Both have clear routes ahead.",
}


def parse_events(raw, bounds):
    clean = raw.split("</think>")[-1].strip()
    if clean.startswith("```"):
        clean = clean.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    payload = json.loads(clean)
    # Accept either an array or the same array in an explicit actors wrapper.
    if isinstance(payload, dict) and set(payload) == {"actors"}:
        payload = payload["actors"]
    if not isinstance(payload, list) or len(payload) != 2:
        raise ValueError("Expected exactly two actor forecasts")
    for event, bound in zip(payload, bounds, strict=True):
        if not isinstance(event, dict) or set(event) != {"action", "target_speed", "delay"}:
            raise ValueError("Unexpected event fields")
        if event["action"] not in ("continue", "brake"):
            raise ValueError("Unknown traffic action")
        for name, upper in (("target_speed", bound), ("delay", 4.0)):
            value = event[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
                or not 0 <= value <= upper
            ):
                raise ValueError(f"Invalid {name}")
    return payload


def forecast(obs, config, kind, events=None, elapsed=0):
    _, directions, bounds = routes(kind)
    speeds = np.clip(np.sum(obs.velocities * directions, axis=-1), 0, bounds)
    predictions = []
    for delay_shift, speed_factor in (
        ((0.0, 0.95), (0.2, 1.0), (0.4, 1.05)) if events else ((0.0, 1.0),)
    ):
        positions = np.zeros((len(config.offsets), 2, 2))
        for j in range(2):
            speed = speeds[j]
            distance = 0.0
            target = (
                np.clip(events[j]["target_speed"] * speed_factor, 0, bounds[j]) if events else speed
            )
            if events and events[j]["action"] == "brake":
                target = min(target, speed)
            delay = max(0.0, events[j]["delay"] - elapsed) + delay_shift if events else 0.0
            positions[0, j] = obs.positions[j]
            for k, offset in enumerate(config.offsets[1:], 1):
                previous = speed
                if offset > delay:
                    speed += np.clip(
                        target - speed, -3.0 * config.forecast_dt, 2.0 * config.forecast_dt
                    )
                distance += 0.5 * (previous + speed) * config.forecast_dt
                positions[k, j] = obs.positions[j] + directions[j] * distance
        predictions.append(positions)
    hypotheses = np.array(predictions)
    mean = hypotheses.mean(axis=0)
    return Forecast(
        obs.time,
        config.offsets,
        mean,
        np.max(np.abs(hypotheses - mean), axis=0),
        json.dumps(events) if events else "constant measured velocity",
        hypotheses,
    )


class ConstantVelocity:
    name = "constant-velocity"

    def __init__(self, config, kind):
        self.config, self.kind = config, kind

    def reset(self):
        pass

    def descriptor(self):
        return {"backend": self.name, "kind": self.kind}

    def predict(self, obs):
        return forecast(obs, self.config, self.kind)


class ObservationCamera:
    def __init__(self, kind):
        self.kind = kind
        self.model = mujoco.MjModel.from_xml_string(scene_xml(kind))
        self.data = mujoco.MjData(self.model)
        self.data.qpos[0] = -1000
        self.renderer = mujoco.Renderer(self.model, height=384, width=640)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [30, 0, 0]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 80, 90, -75

    def render(self, obs):
        set_actors(self.model, self.data, self.kind, obs.positions)
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.cam)
        return Image.fromarray(self.renderer.render())

    def close(self):
        self.renderer.close()


class VLM(CodeAsWorldPredictor):
    """Reuse only the pinned GPU loader; all semantics/camera/cache identity are new."""

    name = "code-as-world"

    def __init__(self, config, kind, checkpoint, cache_dir):
        super().__init__(CrosswalkConfig(), checkpoint, cache_dir=cache_dir, update_seconds=8.0)
        self.camera.close()
        self.config = config
        self.set_kind(kind)
        self.calls = []

    def set_kind(self, kind):
        if isinstance(self.camera, ObservationCamera):
            self.camera.close()
        self.kind = kind
        self.camera = ObservationCamera(kind)
        self.reset()

    def descriptor(self):
        descriptor = super().descriptor()
        descriptor.update(
            {
                "kind": self.kind,
                "prompt_sha256": hashlib.sha256(
                    (PROMPT + DESCRIPTIONS[self.kind]).encode()
                ).hexdigest(),
                "max_new_tokens": 180,
            }
        )
        return descriptor

    def predict(self, obs):
        events = self.infer(obs)
        return forecast(obs, self.config, self.kind, events, obs.time - self.last_time)

    def infer(self, obs):
        if self.last_event is not None and obs.time - self.last_time < self.update_seconds - 1e-6:
            return self.last_event
        names, directions, bounds = routes(self.kind)
        observation = {
            "time": obs.time,
            "actors": names,
            "route_directions": directions.tolist(),
            "speed_bounds": bounds.tolist(),
            "positions_xy": obs.positions.round(4).tolist(),
            "velocities_xy": obs.velocities.round(4).tolist(),
            "history_times": obs.history_times.tolist(),
            "history_positions_xy": obs.history_positions.round(4).tolist(),
        }
        prompt = PROMPT + DESCRIPTIONS[self.kind] + "\nMeasurements:\n" + json.dumps(observation)
        source = Path(__file__).read_bytes() + Path(__file__).with_name("world.py").read_bytes()
        key = hashlib.sha256(
            source + json.dumps(self.descriptor(), sort_keys=True).encode() + prompt.encode()
        ).hexdigest()
        cached = self.cache_dir / f"{key}.json"
        cache_hit = cached.exists()
        if cache_hit:
            record = json.loads(cached.read_text())
        else:
            frame = self.camera.render(obs)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": frame},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            start = time.perf_counter()
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")
            with self.torch.inference_mode():
                result = self.model.generate(
                    **inputs, max_new_tokens=180, do_sample=False, use_cache=True
                )
            self.torch.cuda.synchronize()
            raw = self.processor.batch_decode(
                result[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )[0]
            record = {
                "raw": raw,
                "observation": observation,
                "descriptor": self.descriptor(),
                "latency_s": time.perf_counter() - start,
                "gpu": self.torch.cuda.get_device_name(0),
                "peak_allocated_gb": self.torch.cuda.max_memory_allocated() / 1e9,
            }
            cached.write_text(json.dumps(record, indent=2))
            frame.save(cached.with_suffix(".png"))
        self.calls.append({"key": key, "cache_hit": cache_hit, **record})
        self.last_raw = record
        self.last_event = parse_events(record["raw"], bounds)
        self.last_time = obs.time
        return self.last_event
