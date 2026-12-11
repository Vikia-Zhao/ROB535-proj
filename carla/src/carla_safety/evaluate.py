"""Stage 3: calibrate and score predictors on recorded CARLA episodes (CPU only).

    uv run python -m carla_safety.evaluate --predictors cv semantic oracle vlm:json_annot
    uv run python -m carla_safety.evaluate --behavior-only --split train --predictors vlm:json_annot vlm:json_raw

Writes calibrations to data/calibration/<name>.npz and a summary to outputs/eval/.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import conformal
from .config import Config
from .dataset import SPLITS, load_split
from .motion import BehaviorPredictor, ConstantVelocityPredictor, SemanticPredictor
from .providers import CachedVLMProvider, OracleProvider, SeedSwitch, switching_run

GROUP = {
    "cross": "cross", "pause": "cross", "sidewalk": "along", "along": "along",
    "stand": "stand", "yield": "yield", "proceed": "proceed", "unknown": "unknown",
}


def make_predictor(name, config, recordings, vlm_root="data/vlm"):
    """Returns (predictor, switch | None)."""
    if name == "cv":
        return ConstantVelocityPredictor(config), None
    if name == "semantic":
        return SemanticPredictor(config), None
    by_seed = {r.seed: r for r in recordings}
    if name == "oracle":
        switch = SeedSwitch(
            lambda s: OracleProvider(by_seed[s].meta["episode"], config), {"provider": "oracle"}
        )
        return BehaviorPredictor(config, switch, name="oracle"), switch
    if name.startswith("vlm:"):
        variant = name.split(":", 1)[1]
        switch = SeedSwitch(
            lambda s: CachedVLMProvider(variant, s, vlm_root),
            {"provider": "code-as-world-4b-cached", "variant": variant},
        )
        return BehaviorPredictor(config, switch, name=f"code-as-world:{variant}"), switch
    raise ValueError(name)


def runs_for(recordings, switch):
    out = []
    for rec in recordings:
        run = (rec.truth, rec.observe, rec.agents)
        out.append(switching_run(run, rec.seed, switch) if switch else run)
    return out


def displacement_errors(recordings, predictor, switch, config, horizons=(1.0, 3.0, 5.0)):
    """ADE / FDE of the forecast mean per kind on the vlm issue grid."""
    k_idx = {h: int(round(h / config.forecast_dt)) for h in horizons}
    errs = {kind: {h: [] for h in horizons} for kind in ("vehicle", "pedestrian")}
    ade = {kind: [] for kind in ("vehicle", "pedestrian")}
    failures = 0
    for rec in recordings:
        if switch:
            switch.activate(rec.seed)
        predictor.reset()
        for t in np.arange(0, config.duration - config.horizon + 1e-9, config.decision_dt):
            obs = rec.observe(float(t))
            try:
                forecast = predictor.predict(obs)
            except (ValueError, RuntimeError):
                failures += 1
                continue
            if abs(t - round(t)) > 1e-6:  # score on the 1 s grid only
                continue
            truth = rec.truth(t + config.offsets)
            d = np.linalg.norm(forecast.mean - truth, axis=-1)  # (K, N)
            for spec in obs.agents:
                ade[spec.kind].append(float(d[1:, spec.index].mean()))
                for h, k in k_idx.items():
                    errs[spec.kind][h].append(float(d[k, spec.index]))
    out = {"forecast_failures": failures}
    for kind in errs:
        out[kind] = {"ADE": float(np.mean(ade[kind])) if ade[kind] else None}
        for h in horizons:
            out[kind][f"FDE@{h:.0f}s"] = float(np.mean(errs[kind][h])) if errs[kind][h] else None
    return out


def behavior_accuracy(recordings, name, config, vlm_root="data/vlm"):
    """Agreement of estimated vs true (oracle) behavior group, per agent role, on the vlm grid."""
    variant = name.split(":", 1)[1] if name.startswith("vlm:") else None
    stats = Counter()
    confusion = Counter()
    for rec in recordings:
        oracle = OracleProvider(rec.meta["episode"], config)
        if variant:
            provider = CachedVLMProvider(variant, rec.seed, vlm_root)
        elif name == "semantic":
            sem = SemanticPredictor(config)
            provider = sem.infer
        else:
            return None
        for t in config.vlm_times[config.vlm_times <= config.duration - config.horizon]:
            obs = rec.observe(float(t))
            truth = oracle(obs)
            est = provider(obs)
            stats["queries"] += 1
            if est is None:
                stats["invalid"] += 1
                continue
            for spec in obs.agents:
                role = spec.role if spec.kind == "vehicle" else (
                    "crosswalk_ped" if spec.index == 2 else "other_ped")
                g_true = GROUP[truth.get(spec.index).behavior]
                g_est = GROUP[est.get(spec.index).behavior]
                stats[f"{role}_n"] += 1
                stats[f"{role}_ok"] += g_true == g_est
                confusion[f"{role}:{g_true}->{g_est}"] += 1
    roles = sorted({k[:-2] for k in stats if k.endswith("_n")})
    out = {
        "queries": stats["queries"],
        "invalid_rate": stats["invalid"] / max(1, stats["queries"]),
        "accuracy": {r: stats[f"{r}_ok"] / max(1, stats[f"{r}_n"]) for r in roles},
        "confusion": dict(sorted(confusion.items())),
    }
    total_ok = sum(stats[f"{r}_ok"] for r in roles)
    total_n = sum(stats[f"{r}_n"] for r in roles)
    out["accuracy"]["all"] = total_ok / max(1, total_n)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictors", nargs="+", default=["cv", "semantic", "oracle"])
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--recordings", default="data/recordings")
    parser.add_argument("--vlm-root", default="data/vlm")
    parser.add_argument("--out", default="outputs/eval")
    parser.add_argument("--behavior-only", action="store_true")
    parser.add_argument("--split", default="test", help="split for --behavior-only / ADE scoring")
    parser.add_argument("--require-complete", action="store_true", help="require every report seed")
    args = parser.parse_args()
    config = Config()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = {s: load_split(s, args.recordings, config) for s in ("train", "cal", "test")}
    print({s: len(v) for s, v in splits.items()})
    if args.require_complete:
        for split, records in splits.items():
            missing = sorted(set(SPLITS[split]) - {r.seed for r in records})
            if missing:
                parser.error(f"Missing {split} recordings for seeds {missing}. Run the record stage.")
    summary = {}
    for name in args.predictors:
        start = time.time()
        row = {}
        if args.behavior_only:
            row["behavior"] = behavior_accuracy(splits[args.split], name, config, args.vlm_root)
            pred, switch = make_predictor(name, config, splits[args.split], args.vlm_root)
            row["displacement"] = displacement_errors(splits[args.split], pred, switch, config)
        else:
            everything = splits["train"] + splits["cal"] + splits["test"]
            pred, switch = make_predictor(name, config, everything, args.vlm_root)
            cal = conformal.fit(
                runs_for(splits["train"], switch), runs_for(splits["cal"], switch), pred, config,
                args.alpha, skip_failed_train=True,
            )
            safe = name.replace(":", "_")
            cal.save(Path("data/calibration") / f"{safe}.npz")
            cov = conformal.evaluate_coverage(runs_for(splits["test"], switch), pred, cal, config)
            row.update(q=cal.q, test_coverage=cov["coverage"], n_test=cov["n"],
                       cal_scores=cal.metadata["scores"])
            row["displacement"] = displacement_errors(splits["test"], pred, switch, config)
            row["behavior"] = behavior_accuracy(splits["test"], name, config, args.vlm_root)
        row["seconds"] = time.time() - start
        summary[name] = row
        disp = row["displacement"]
        print(
            f"{name:28s} q={row.get('q', float('nan')):6.3f} cov={row.get('test_coverage', float('nan')):.2f} "
            f"pedADE={disp['pedestrian']['ADE']:.2f} pedFDE5={disp['pedestrian']['FDE@5s']:.2f} "
            f"vehADE={disp['vehicle']['ADE']:.2f} fails={disp['forecast_failures']} "
            + (f"acc={row['behavior']['accuracy']}" if row.get("behavior") else "")
        )
    tag = "behavior" if args.behavior_only else "full"
    (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
