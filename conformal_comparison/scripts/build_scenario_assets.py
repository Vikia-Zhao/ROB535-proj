"""Archive scenario evidence and build the recorded-video slide assets."""

import argparse
import csv
import html
import json
import shutil
from pathlib import Path

import imageio.v2 as imageio
from PIL import Image

COLORS = {
    "code-as-world": "#237b63",
    "semantic": "#1679ad",
    "constant-velocity": "#667681",
    "nominal": "#b94636",
}
LABELS = {
    "code-as-world": "VLM events",
    "semantic": "Hand-written events",
    "constant-velocity": "Constant velocity",
    "nominal": "Unfiltered driving",
}


def text(x, y, value, size=22, color="#00274c", anchor="start", weight=400):
    return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{html.escape(str(value))}</text>'


def comparison_figure(summary, evidence, destination):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1450 480" role="img" aria-label="Recorded distance travelled over time in each driving scenario"><rect width="1450" height="480" fill="white"/><g font-family="Arial, Helvetica, sans-serif">'
    ]
    for i, name in enumerate(COLORS):
        x = 80 + i * 350
        svg.append(f'<path d="M{x},25 h35" stroke="{COLORS[name]}" stroke-width="5"/>')
        svg.append(text(x + 46, 33, LABELS[name], 22))
    top, width, height = 100, 390, 285

    def py(p):
        return top + height - p / 90 * height

    for i, scenario in enumerate(summary["scenarios"]):
        left = 78 + i * 478

        def px(t, left=left):
            return left + t / summary["config"]["duration"] * width

        label = {"cross": "Crossing", "pause": "Pause in the road", "sidewalk": "Sidewalk"}[
            scenario["mode"]
        ]
        svg.append(text(left + width / 2, 80, label, 27, anchor="middle", weight=700))
        for p in (0, 20, 40, 60, 80):
            svg.append(
                f'<path d="M{left},{py(p):.2f} h{width}" stroke="#d8e1e7" stroke-width="1"/>'
            )
            svg.append(text(left - 13, py(p) + 7, p, 18, anchor="end"))
        for t in (0, 5, 10, 15, 20):
            svg.append(text(px(t), top + height + 28, t, 18, anchor="middle"))
        svg.append(
            f'<path d="M{left},{py(82):.2f} h{width}" stroke="#9daeb8" stroke-width="2" stroke-dasharray="5 5"/>'
        )
        svg.append(text(left + width, py(82) - 10, "Goal", 19, anchor="end"))
        for name in reversed(COLORS):
            with (evidence / scenario["mode"] / name / "trajectory.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            selected = rows[::4]
            if selected[-1] is not rows[-1]:
                selected.append(rows[-1])
            points = " ".join(
                f"{px(float(row['time'])):.2f},{py(float(row['x'])):.2f}" for row in selected
            )
            svg.append(
                f'<polyline points="{points}" fill="none" stroke="{COLORS[name]}" stroke-width="3.5"/>'
            )
            x, y = px(float(rows[-1]["time"])), py(float(rows[-1]["x"]))
            if scenario["runs"][name]["collision"]:
                svg.append(
                    f'<path d="M{x - 7},{y - 7} l14,14 m-14,0 l14,-14" stroke="{COLORS[name]}" stroke-width="3"/>'
                )
            else:
                svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="{COLORS[name]}"/>')
    svg.append(text(725, 454, "Simulation time (s)", 25, anchor="middle"))
    svg.append(
        '<text x="22" y="260" transform="rotate(-90 22 260)" fill="#00274c" font-size="23" text-anchor="middle">Distance travelled (m)</text>'
    )
    svg.append("</g></svg>")
    destination.write_text("\n".join(svg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/three-scenarios"))
    parser.add_argument("--evidence", type=Path, default=Path("data/scenarios"))
    parser.add_argument("--assets", type=Path, default=Path("slides/assets/scenarios"))
    args = parser.parse_args()
    summary = json.loads((args.input / "summary.json").read_text())
    if len(summary["scenarios"]) != 3 or any(
        set(s["runs"]) != set(COLORS) for s in summary["scenarios"]
    ):
        raise ValueError(
            "The slide comparison requires all four controllers in all three scenarios."
        )
    args.evidence.mkdir(parents=True, exist_ok=True)
    args.assets.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.input / "summary.json", args.evidence / "summary.json")
    for scenario in summary["scenarios"]:
        mode = scenario["mode"]
        destination = args.evidence / mode
        destination.mkdir(exist_ok=True)
        shutil.copy2(args.input / mode / "traffic.csv", destination / "traffic.csv")
        for name in scenario["runs"]:
            run_destination = destination / name
            run_destination.mkdir(exist_ok=True)
            for filename in ("metrics.json", "trajectory.csv", "decisions.json"):
                shutil.copy2(args.input / mode / name / filename, run_destination / filename)
            if name == "code-as-world":
                shutil.copy2(
                    args.input / mode / name / "model-responses.json",
                    run_destination / "model-responses.json",
                )
        video = args.input / mode / "code-as-world" / "simulation.mp4"
        shutil.copy2(video, args.assets / f"{mode}.mp4")
        # One frame at about four simulated seconds shows the different pedestrian actions.
        reader = imageio.get_reader(video)
        try:
            frame = reader.get_data(round(4 * reader.get_meta_data()["fps"]))
        finally:
            reader.close()
        Image.fromarray(frame).save(args.assets / f"{mode}.jpg", quality=92)
    comparison_figure(summary, args.evidence, args.assets / "comparison.svg")
    print(f"Archived evidence in {args.evidence}; slide assets in {args.assets}")


if __name__ == "__main__":
    main()
