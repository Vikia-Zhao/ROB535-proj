"""VLM-only latency: live Code-as-World queries, one at a time, no conformal / Gatekeeper.

    bash scripts/vllm_serve.sh
    uv run python scripts/vlm_only_latency.py [--seeds 10000 10006 ...]  -> outputs/latency/vlm_only.{jsonl,md}

Times per query: prompt building (CPU), the VLM request (video decode + prefill + decode on the
GPU, measured end-to-end from the client), and JSON parsing. Answers are NOT written to the
data/vlm cache.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from carla_safety.config import Config
from carla_safety.dataset import load_recording
from carla_safety.vlm import JSON_PREFILL, VARIANTS, VLMClient, build_prompt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "latency"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=[10000, 10006, 10012, 10019, 10025])
    ap.add_argument("--variant", default="json_annot")
    args = ap.parse_args()
    cfg = Config()
    client = VLMClient()
    annotated = VARIANTS[args.variant]["annotated"]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with (OUT / "vlm_only.jsonl").open("w") as f:
        first = True
        for seed in args.seeds:
            rec = load_recording(ROOT / "data" / "recordings" / f"seed_{seed:05d}", cfg)
            times = cfg.vlm_times[cfg.vlm_times <= cfg.duration - cfg.horizon + 1e-9]
            for t in map(float, times):
                t0 = time.perf_counter()
                obs = rec.observe(t)
                prompt = build_prompt(obs, cfg, args.variant)
                clip = rec.clip(t, annotated=annotated)
                t1 = time.perf_counter()
                r = client.query(clip, prompt, 600, JSON_PREFILL)
                t2 = time.perf_counter()
                raw = r["raw"]
                try:
                    json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
                    ok = True
                except ValueError:
                    ok = False
                t3 = time.perf_counter()
                row = {"seed": seed, "t": t, "prompt_s": t1 - t0, "vlm_s": t2 - t1, "parse_s": t3 - t2,
                       "total_s": t3 - t0, "json_ok": ok, "finish": r["finish_reason"],
                       "prompt_tokens": (r["usage"] or {}).get("prompt_tokens"),
                       "completion_tokens": (r["usage"] or {}).get("completion_tokens"), "warmup": first}
                first = False
                f.write(json.dumps(row) + "\n")
                f.flush()
                rows.append(row)
            print(f"seed {seed}: {len(times)} queries, mean VLM "
                  f"{np.mean([r['vlm_s'] for r in rows if r['seed'] == seed]):.2f} s", flush=True)

    R = [r for r in rows if not r["warmup"]]

    def s(k, scale=1.0):
        x = np.array([r[k] for r in R]) * scale
        return x.mean(), np.median(x), np.percentile(x, 95), x.max()

    v, p, q, tot = s("vlm_s"), s("prompt_s", 1000), s("parse_s", 1000), s("total_s")
    md = [
        f"VLM-only run: {len(R)} sequential live queries ({len(args.seeds)} test seeds, 1 warm-up "
        f"query excluded), Code-as-World-VL-4B on vLLM, RTX 5080, one request at a time.",
        "",
        "| stage | mean | median | p95 | max |", "|---|---|---|---|---|",
        f"| prompt + clip lookup (CPU) | {p[0]:.2f} ms | {p[1]:.2f} ms | {p[2]:.2f} ms | {p[3]:.2f} ms |",
        f"| VLM request (16-frame video -> JSON) | {v[0]:.2f} s | {v[1]:.2f} s | {v[2]:.2f} s | {v[3]:.2f} s |",
        f"| JSON parse (CPU) | {q[0]:.3f} ms | {q[1]:.3f} ms | {q[2]:.3f} ms | {q[3]:.3f} ms |",
        f"| **total per query** | **{tot[0]:.2f} s** | {tot[1]:.2f} s | {tot[2]:.2f} s | {tot[3]:.2f} s |",
        "",
        f"Mean prompt tokens {np.mean([r['prompt_tokens'] for r in R]):.0f}, completion tokens "
        f"{np.mean([r['completion_tokens'] for r in R]):.0f}; valid JSON "
        f"{sum(r['json_ok'] for r in R)}/{len(R)}; throughput {1 / v[0]:.2f} queries/s sequential.",
    ]
    (OUT / "vlm_only.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
