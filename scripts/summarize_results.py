"""Combine stage-3 prediction metrics and stage-4 closed-loop results into one table.

    uv run python scripts/summarize_results.py  ->  outputs/results.md, outputs/results.json
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/closed_loop")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("outputs")
LABELS = {
    "nominal": ("unfiltered cruise", None),
    "gk_cv": ("Gatekeeper + constant velocity", "cv"),
    "gk_semantic": ("Gatekeeper + hand-written semantic", "semantic"),
    "gk_vlm_json_annot": ("Gatekeeper + Code-as-World (json_annot)", "vlm:json_annot"),
    "gk_oracle": ("Gatekeeper + oracle behaviors (upper bound)", "oracle"),
    "only_vlm_json_annot": ("Ablation: Code-as-World only (no conformal, no Gatekeeper)", None),
    "gk_nocp_vlm_json_annot": ("Ablation: Gatekeeper + Code-as-World, no conformal (q = 0)", None),
}


def load_eval():
    out = {}
    # later files override earlier ones: this run's own eval wins
    for path in ("outputs/eval/summary_full.json", "outputs/eval_vlm/summary_full.json",
                 str(OUT / "eval" / "summary_full.json")):
        if Path(path).exists():
            out.update(json.loads(Path(path).read_text()))
    return out


def main():
    pred = load_eval()
    rows, table = {}, []
    labels = dict(LABELS)
    for d in sorted(ROOT.glob("gk_vlm_*")):  # any prompt variant that was run
        variant = d.name.removeprefix("gk_vlm_")
        labels.setdefault(d.name, (f"Gatekeeper + Code-as-World ({variant})", f"vlm:{variant}"))
    for key, (name, pkey) in labels.items():
        path = ROOT / key / "results.jsonl"
        if not path.exists():
            continue
        res = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        ttg = [r["time_to_goal"] for r in res if r["goal_reached"]]
        row = {
            "n": len(res),
            "collisions": sum(r["collision"] for r in res),
            "goal_rate": float(np.mean([r["goal_reached"] for r in res])),
            "mean_time_to_goal_s": float(np.mean(ttg)) if ttg else None,
            "certificate_losses": sum(r["certificate_lost"] for r in res),
            "min_clearance_m": float(min(r["min_clearance_m"] for r in res)),
        }
        p = pred.get(pkey or "", {})
        if p:
            row.update(
                q=p["q"], test_coverage=p["test_coverage"],
                ped_ADE=p["displacement"]["pedestrian"]["ADE"],
                ped_FDE5=p["displacement"]["pedestrian"]["FDE@5s"],
                veh_ADE=p["displacement"]["vehicle"]["ADE"],
                behavior_acc=(p.get("behavior") or {}).get("accuracy", {}).get("all"),
            )
        rows[key] = row

        def f(v, fmt):
            return "–" if v is None else format(v, fmt)

        table.append(
            f"| {name} | {row['n']} | {row['collisions']} | {row['goal_rate']:.2f} | "
            f"{f(row['mean_time_to_goal_s'], '.1f')} | {row['certificate_losses']} | "
            f"{row['min_clearance_m']:.2f} | {f(row.get('q'), '.2f')} | "
            f"{f(row.get('test_coverage'), '.2f')} | {f(row.get('ped_ADE'), '.2f')} | "
            f"{f(row.get('veh_ADE'), '.2f')} | {f(row.get('behavior_acc'), '.2f')} |"
        )
    header = (
        "| controller | episodes | collisions | goal rate | mean time to goal (s) | cert. losses | "
        "min clearance (m) | CP q | test coverage | ped ADE (m) | veh ADE (m) | behavior acc. |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    md = header + "\n" + "\n".join(table) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.md").write_text(md)
    (OUT / "results.json").write_text(json.dumps(rows, indent=2))
    print(md)


if __name__ == "__main__":
    main()
