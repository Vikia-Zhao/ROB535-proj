"""Per-component compute latency: VLM inference vs motion model vs conformal tube vs Gatekeeper.

    uv run python scripts/latency_ablation.py   ->  outputs/latency/latency.{json,md}

VLM inference latency comes from the per-query wall times logged by vlm.py (vLLM, RTX 5080).
The other components are timed on CPU by running the Gatekeeper closed loop in kinsim on the
30 test seeds, with timers wrapped around each stage of Gatekeeper.decide.
"""

import json
import time
from pathlib import Path

import numpy as np

from carla_safety import gatekeeper as gk_mod
from carla_safety import kinsim
from carla_safety.config import Config
from carla_safety.conformal import Calibration
from carla_safety.dataset import load_recording
from carla_safety.evaluate import make_predictor

ROOT = Path(__file__).resolve().parents[1]
TEST = range(10000, 10030)
PREDICTORS = ["cv", "semantic", "oracle", "vlm:json_annot"]
OUT = ROOT / "outputs" / "latency"


class Timer:
    def __init__(self):
        self.samples = {}

    def wrap(self, name, fn):
        def timed(*a, **k):
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.samples.setdefault(name, []).append(time.perf_counter() - t)
        return timed


def stats(x):
    x = np.asarray(x) * 1000.0
    return {"n": int(len(x)), "mean_ms": float(x.mean()), "median_ms": float(np.median(x)),
            "p95_ms": float(np.percentile(x, 95)), "max_ms": float(x.max())}


def vlm_latency():
    lat = []
    for f in (ROOT / "data" / "vlm" / "json_annot").glob("*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("latency_s"):
                lat.append(r["latency_s"])
    return lat


def main():
    cfg = Config()
    recs = [load_recording(ROOT / "data" / "recordings" / f"seed_{s:05d}", cfg) for s in TEST]
    out = {"vlm_inference": stats(vlm_latency())}
    for name in PREDICTORS:
        pred, switch = make_predictor(name, cfg, recs, str(ROOT / "data" / "vlm"))
        cal = Calibration.load(ROOT / "data" / "calibration" / f"{name.replace(':', '_')}.npz", cfg, pred)
        T = Timer()
        pred.predict = T.wrap("motion_model", pred.predict)
        cal.tube = T.wrap("conformal_tube", cal.tube)
        orig_verify, orig_decide = gk_mod.verify, gk_mod.Gatekeeper.decide
        gk_mod.verify = T.wrap("gatekeeper_verify", orig_verify)
        gk_mod.Gatekeeper.decide = T.wrap("decision_total", orig_decide)
        try:
            for s in TEST:
                if switch is not None:
                    switch.activate(s)
                kinsim.run(s, cfg, pred, cal)
        finally:
            gk_mod.verify, gk_mod.Gatekeeper.decide = orig_verify, orig_decide
        row = {k: stats(v) for k, v in T.samples.items()}
        # verify runs several times per decision (prefix search); report it per decision too
        n_dec = row["decision_total"]["n"]
        row["gatekeeper_verify_per_decision_ms"] = float(np.sum(T.samples["gatekeeper_verify"]) * 1000 / n_dec)
        row["verify_calls_per_decision"] = len(T.samples["gatekeeper_verify"]) / n_dec
        out[name] = row
        print(name, {k: round(v["mean_ms"], 3) for k, v in row.items() if isinstance(v, dict)}, flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "latency.json").write_text(json.dumps(out, indent=2))
    v = out["vlm_inference"]
    lines = [
        "| stage | where | mean | p95 |", "|---|---|---|---|",
        f"| Code-as-World VLM inference (16-frame clip, ~216 output tokens) | GPU, vLLM | "
        f"{v['mean_ms'] / 1000:.2f} s | {v['p95_ms'] / 1000:.2f} s |",
    ]
    r = out["vlm:json_annot"]
    for k, label in [("motion_model", "VLM behaviors -> motion model rollouts"),
                     ("conformal_tube", "conformal occupancy tube"),
                     ("gatekeeper_verify_per_decision_ms", "Gatekeeper search + verification"),
                     ("decision_total", "whole safety filter per decision (CP + GK + motion)")]:
        if isinstance(r[k], dict):
            lines.append(f"| {label} | CPU | {r[k]['mean_ms']:.2f} ms | {r[k]['p95_ms']:.2f} ms |")
        else:
            lines.append(f"| {label} | CPU | {r[k]:.2f} ms | – |")
    lines += ["", "Per predictor, whole safety-filter decision (mean / p95 ms):", ""]
    for name in PREDICTORS:
        d = out[name]["decision_total"]
        lines.append(f"- {name}: {d['mean_ms']:.2f} / {d['p95_ms']:.2f} ms "
                     f"({out[name]['verify_calls_per_decision']:.1f} verify calls per decision)")
    (OUT / "latency.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
