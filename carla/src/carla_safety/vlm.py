"""Code-as-World-VL behavior estimation through the vLLM OpenAI-compatible server.

Stage 2 of the pipeline (vLLM up, CARLA down). For every recorded episode and every VLM
issue time, send the chase-camera clip (16 frames, 10 fps) + the measured tracks and cache
the raw model text. Parsing/validation is done by `motion.parse_behaviors`, so prompt
variants can be re-scored without re-querying the model.

Generated text is never executed (except in the optional `code` variant, which is only
evaluated offline in a sandboxed subprocess by `evaluate.py`).
"""

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .config import Config
from .dataset import SPLITS, load_recording

BASE_URL = "http://localhost:8000/v1"
MODEL = "code-as-world-4b"

SCENE = """You are the prediction module of an autonomous car. The video is {n_frames} frames
({span:.1f} s, oldest first) from a camera mounted behind and above our car (the ego), looking
forward along a straight two-way road. {annot}

Road frame used for every number below: x = metres forward along our lane (our car is at
x={ego_x:.1f}, driving at {ego_v:.1f} m/s towards +x), y = metres to the left of the road centre
line. Our lane is y in [-{lw:.1f}, 0] (centre {lane_y:.2f}); the oncoming lane is y in [0, {lw:.1f}].
Curbs are at y = +-{lw:.1f}; sidewalks are beyond the curbs. A pedestrian crosswalk spans
x = {cw0:.1f} to {cw1:.1f}. Vehicles that stop for a crossing pedestrian stop before the crosswalk.

Tracked agents (measured by our tracker; current time t = {t:.1f} s):
{agents}
"""

TASK_JSON = """Estimate the near-future BEHAVIOR of every tracked agent over the next 5 s, using
the video (body orientation, gaze, walking toward/along the road, brake lights, slowing) and
the measured tracks. Allowed behaviors:
- vehicles: "yield" (will slow and stop before the crosswalk for a pedestrian, then resume) or
  "proceed" (keeps driving).
- pedestrians: "cross" (will walk across the road), "pause" (crosses but stops briefly in the
  road), "sidewalk" (turns / keeps walking along the sidewalk without crossing), "along"
  (walking along the sidewalk), "stand" (stays still).
Parameters (seconds, m/s, m/s^2): vehicles: reaction_s (0-2, delay before braking),
decel_mps2 (1-8), resume_after_s (0-15, time from now until it starts moving again);
pedestrians: entry_delay_s (0-8, time until it steps into the road; 0 if already in the road),
speed_mps (0-2.5), pause_s (0-4).
Return ONLY one JSON object, no reasoning, no code, in exactly this form:
{schema}"""

TASK_CODE = """Write a self-contained Python program that models every tracked agent as a
physical system (use the video and tracks to estimate speeds, accelerations and intent), and
define simulate(dt, steps) returning a dict {{agent_id: [(x, y), ...]}} with exactly `steps`
road-frame positions per agent at times dt, 2*dt, ... after now. Standard library only. Output
only the program in one ```python block."""

JSON_PREFILL = '<think>\n\n</think>\n\n{"agents": ['
CODE_PREFILL = "<think>\n\n</think>\n\n```python\n"

ANNOT_TEXT = {
    True: "Each tracked agent is outlined with a box labelled with its id (V = vehicle, P = pedestrian).",
    False: "",
}

VARIANTS = {
    # name: (annotated clip, history step seconds, task)
    "json_annot": dict(annotated=True, hist_step=0.4, task="json"),
    "json_raw": dict(annotated=False, hist_step=0.4, task="json"),
    "json_annot_dense": dict(annotated=True, hist_step=0.2, task="json"),
    "code_annot": dict(annotated=True, hist_step=0.4, task="code"),
}


def agent_label(spec):
    return f"{'V' if spec.kind == 'vehicle' else 'P'}{spec.index}"


def describe_agents(obs, config: Config, hist_step):
    lines = []
    stride = max(1, round(hist_step / config.history_dt))
    hist_idx = list(range(len(obs.history_times) - 1, -1, -stride))[::-1]
    for spec in obs.agents:
        j = spec.index
        p, v = obs.positions[j], obs.velocities[j]
        hist = ", ".join(
            f"({obs.history_positions[k, j, 0]:.1f},{obs.history_positions[k, j, 1]:.1f})"
            for k in hist_idx
        )
        if spec.kind == "vehicle":
            where = "our lane" if spec.role == "lead" else "oncoming lane"
            gap = p[0] - obs.ego_position[0]
            extra = f"{where}, {gap:+.1f} m ahead of us"
        else:
            if abs(p[1]) > config.road_edge:
                where = "left sidewalk" if p[1] > 0 else "right sidewalk (our side)"
            else:
                where = "IN THE ROAD"
            dist_cw = p[0] - config.crosswalk_x
            extra = f"{where}, {abs(p[1]) - config.road_edge:+.1f} m from the curb, {dist_cw:+.1f} m from crosswalk centre"
        lines.append(
            f'- id {j} "{agent_label(spec)}" {spec.kind}: position ({p[0]:.1f}, {p[1]:.1f}), '
            f"velocity ({v[0]:+.2f}, {v[1]:+.2f}) m/s, {extra}; past positions every "
            f"{hist_step:.1f} s: {hist}"
        )
    return "\n".join(lines)


def schema_example(obs):
    items = []
    for spec in obs.agents:
        if spec.kind == "vehicle":
            items.append(
                {"id": spec.index, "behavior": "proceed", "reaction_s": 0.5, "decel_mps2": 4.0,
                 "resume_after_s": 0.0}
            )
        else:
            items.append(
                {"id": spec.index, "behavior": "along", "entry_delay_s": 0.0, "speed_mps": 1.2,
                 "pause_s": 0.0}
            )
    return json.dumps({"agents": items})


def build_prompt(obs, config: Config, variant: str):
    v = VARIANTS[variant]
    text = SCENE.format(
        n_frames=config.clip_frames,
        span=(config.clip_frames - 1) / config.clip_fps,
        annot=ANNOT_TEXT[v["annotated"]],
        ego_x=obs.ego_position[0],
        ego_v=obs.ego_speed,
        lw=config.lane_width,
        lane_y=config.lane_y,
        cw0=config.crosswalk_x - config.crosswalk_half_width,
        cw1=config.crosswalk_x + config.crosswalk_half_width,
        t=obs.time,
        agents=describe_agents(obs, config, v["hist_step"]),
    )
    task = TASK_JSON.format(schema=schema_example(obs)) if v["task"] == "json" else TASK_CODE
    return text + "\n" + task


class VLMClient:
    def __init__(self, base_url=BASE_URL, model=MODEL, max_tokens=600, timeout=120):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout)
        self.model, self.max_tokens = model, max_tokens

    def query(self, clip_path, prompt, max_tokens=None, prefill=None):
        """`prefill` starts the assistant turn (e.g. an empty think block + '{"agents": [') so
        the no-think checkpoint answers in JSON instead of reasoning until max_tokens."""
        start = time.perf_counter()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": "file://" + str(Path(clip_path).resolve())}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        extra = {"chat_template_kwargs": {"enable_thinking": False}}
        if prefill:
            messages.append({"role": "assistant", "content": prefill})
            extra.update(add_generation_prompt=False, continue_final_message=True)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.0,
            max_tokens=max_tokens or self.max_tokens,
            extra_body=extra,
        )
        content = resp.choices[0].message.content or ""
        return {
            "raw": (prefill or "") + content,
            "finish_reason": resp.choices[0].finish_reason,
            "latency_s": time.perf_counter() - start,
            "usage": resp.usage.model_dump() if resp.usage else None,
        }


def cache_path(root, variant, seed):
    return Path(root) / variant / f"seed_{seed:05d}.jsonl"


def load_cache(root, variant, seed):
    path = cache_path(root, variant, seed)
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[round(r["t"], 1)] = r
    return rows


def run_recording(rec, variant, client, out_root="data/vlm", workers=2, times=None):
    """Query the VLM at every issue time of one recording (resumable)."""
    config = rec.config
    done = load_cache(out_root, variant, rec.seed)
    path = cache_path(out_root, variant, rec.seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    if times is None:  # issue times whose full forecast horizon lies inside the episode
        times = config.vlm_times[config.vlm_times <= config.duration - config.horizon + 1e-9]
    todo = [float(t) for t in times if round(float(t), 1) not in done]
    annotated = VARIANTS[variant]["annotated"]
    max_tokens = 1500 if VARIANTS[variant]["task"] == "code" else 600
    prefill = JSON_PREFILL if VARIANTS[variant]["task"] == "json" else CODE_PREFILL

    def one(t):
        obs = rec.observe(t)
        prompt = build_prompt(obs, config, variant)
        clip = rec.clip(t, annotated=annotated)
        try:
            result = client.query(clip, prompt, max_tokens, prefill)
        except Exception as exc:  # recorded so the forecast is marked unavailable, not hidden
            result = {"raw": None, "error": repr(exc), "latency_s": None}
        row = {
            "t": t,
            "seed": rec.seed,
            "variant": variant,
            "clip": str(clip),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt": prompt,
            **result,
        }
        with lock, path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, todo))
    return rows


def main():
    parser = argparse.ArgumentParser(description="Stage 2: Code-as-World behavior estimates")
    parser.add_argument("--split", choices=[*SPLITS, "all"], default="train")
    parser.add_argument("--variant", choices=list(VARIANTS), default="json_annot")
    parser.add_argument("--seeds", type=int, nargs="*")
    parser.add_argument("--limit", type=int, default=0, help="max episodes")
    parser.add_argument("--recordings", default="data/recordings")
    parser.add_argument("--out", default="data/vlm")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    seeds = args.seeds or [
        s for name in (SPLITS if args.split == "all" else [args.split]) for s in SPLITS[name]
    ]
    client = VLMClient()
    count = 0
    for seed in seeds:
        root = Path(args.recordings) / f"seed_{seed:05d}"
        if not (root / "meta.json").exists():
            print(f"seed {seed}: no recording, skipped")
            continue
        start = time.perf_counter()
        rows = run_recording(load_recording(root), args.variant, client, args.out, args.workers)
        lat = [r["latency_s"] for r in rows if r.get("latency_s")]
        print(
            f"seed {seed}: {len(rows)} queries in {time.perf_counter() - start:.1f}s"
            + (f" (mean latency {np.mean(lat):.2f}s)" if lat else "")
        )
        count += 1
        if args.limit and count >= args.limit:
            break


if __name__ == "__main__":
    main()
