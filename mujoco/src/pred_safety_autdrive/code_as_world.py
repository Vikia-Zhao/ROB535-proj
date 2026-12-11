"""Local, quantized Code-as-World-VL inference with strict structured event output."""

import hashlib
import importlib.metadata
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from .prediction import Events, SemanticPredictor, event_schema

MODEL_ID = "MirroS-Lab/Code-as-World-VL-4B"
MODEL_REVISION = "e40376ec0273abfee74132b7593ed6e39e650f3a"
PROMPT = """You forecast traffic behavior from a current image and measured past tracks.
Road x increases to the right, lanes y=-1.8 (lead vehicle) and y=+1.8 (oncoming).
The crosswalk is at x=43, road edges y=+-3.6. Pedestrian approaches from negative y.
Infer pedestrian behavior and lead car yielding. Return ONLY one JSON object with
these keys: behavior (cross, sidewalk, or clear), entry_delay (seconds until road
entry, 0 if in road), walking_speed (0.5 to 2.5 m/s), lead_reaction (0 to 2 s),
lead_deceleration (positive 1 to 8 m/s^2), pause_seconds (0 to 4 s).
Use cross when approaching or in the crossing; sidewalk when walking along the
sidewalk away from the crossing; clear when already beyond y=3.7. These are forecasts,
not hidden intent labels. Do not produce reasoning or code. Example output: """


def parse_events(text):
    clean = text.strip()
    if "</think>" in clean:
        clean = clean.split("</think>")[-1].strip()
    if clean.startswith("```"):
        clean = clean.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    payload = json.loads(clean)
    if not isinstance(payload, dict) or set(payload) != set(event_schema()):
        raise ValueError("Code-as-World did not return the exact event schema")
    return Events(**payload).validate()


class CodeAsWorldPredictor(SemanticPredictor):
    name = "code-as-world"

    def __init__(self, config, checkpoint, *, cache_dir="outputs/model-cache", update_seconds=4.0):
        super().__init__(config)
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

        from .visualization import ObservationCamera

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. This backend requires host GPU access.")
        self.torch = torch
        self.checkpoint = Path(checkpoint)
        provenance = json.loads((self.checkpoint / "provenance.json").read_text())
        if provenance != {"model_id": MODEL_ID, "revision": MODEL_REVISION}:
            raise ValueError("Checkpoint provenance differs from the pinned official model")
        self.update_seconds = update_seconds
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        self.processor = AutoProcessor.from_pretrained(
            self.checkpoint, local_files_only=True, trust_remote_code=False
        )
        self.processor.image_processor.size = {"shortest_edge": 65536, "longest_edge": 131072}
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            self.checkpoint,
            local_files_only=True,
            trust_remote_code=False,
            quantization_config=quantization,
            device_map={"": 0},
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).eval()
        self.model.config.use_cache = True
        self.model.config.text_config.use_cache = True
        self.camera = ObservationCamera()
        self.load_seconds = time.perf_counter() - start
        self.last_raw = None
        self.reset()

    def descriptor(self):
        return {
            "backend": self.name,
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "quantization": "bitsandbytes-nf4-double-bfloat16",
            "update_seconds": self.update_seconds,
            "max_new_tokens": 160,
            "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
            "input": "current traffic-camera image and past noisy tracks; ego removed",
            "versions": {
                name: importlib.metadata.version(name)
                for name in ("torch", "transformers", "bitsandbytes", "mujoco")
            },
            "implementation_sha256": hashlib.sha256(
                b"".join(
                    Path(__file__).with_name(name).read_bytes()
                    for name in ("code_as_world.py", "scene.py", "visualization.py")
                )
            ).hexdigest(),
        }

    def reset(self):
        self.last_event = None
        self.last_time = -float("inf")

    def infer(self, obs):
        if self.last_event is not None and obs.time - self.last_time < self.update_seconds - 1e-6:
            return replace(
                self.last_event,
                entry_delay=max(0, self.last_event.entry_delay - (obs.time - self.last_time)),
            )
        observation = {
            "time": obs.time,
            "agent_order": ["lead", "pedestrian", "oncoming"],
            "positions_xy": obs.positions.round(4).tolist(),
            "velocities_xy": obs.velocities.round(4).tolist(),
            "history_times": obs.history_times.tolist(),
            "history_positions_xy": obs.history_positions.round(4).tolist(),
        }
        text = (
            PROMPT
            + json.dumps(event_schema())
            + "\nMeasured observations:\n"
            + json.dumps(observation)
        )
        key = hashlib.sha256(
            (json.dumps(self.descriptor(), sort_keys=True) + text).encode()
        ).hexdigest()
        cached = self.cache_dir / f"{key}.json"
        if cached.exists():
            record = json.loads(cached.read_text())
            raw = record["raw"]
        else:
            frame = self.camera.render(obs)
            messages = [
                {
                    "role": "user",
                    "content": [{"type": "image", "image": frame}, {"type": "text", "text": text}],
                }
            ]
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                chat_template_kwargs={"enable_thinking": False},
                return_dict=True,
                return_tensors="pt",
            )
            inputs = inputs.to("cuda")
            start = time.perf_counter()
            with self.torch.inference_mode():
                generated = self.model.generate(
                    **inputs, max_new_tokens=160, do_sample=False, use_cache=True
                )
            self.torch.cuda.synchronize()
            raw = self.processor.batch_decode(
                generated[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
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
            frame.save(self.cache_dir / f"{key}.png")
        self.last_raw = record
        events = parse_events(raw)
        self.last_event, self.last_time = events, obs.time
        return events

    def probe(self, obs):
        event = self.infer(obs)
        return {
            "loaded": True,
            "gpu": self.torch.cuda.get_device_name(0),
            "load_seconds": self.load_seconds,
            "events": asdict(event),
            "inference": self.last_raw,
            "parameter_devices": sorted({str(p.device) for p in self.model.parameters()}),
            "quantized_linear_layers": sum(
                type(module).__name__ == "Linear4bit" for module in self.model.modules()
            ),
        }

    def close(self):
        self.camera.close()
