"""Build verbatim request slides and a checked occupancy example from archived evidence.

Run with uv run python scripts/build_prediction_slides.py. No model inference.
"""

import base64
import gzip
import hashlib
import html
import json
from pathlib import Path

import numpy as np

from pred_safety_autdrive.code_as_world import PROMPT as OLD_PROMPT
from pred_safety_autdrive.maneuvers.calibration import Calibration
from pred_safety_autdrive.maneuvers.control import occupancy_at
from pred_safety_autdrive.maneuvers.prediction import DESCRIPTIONS, PROMPT, forecast, parse_events
from pred_safety_autdrive.maneuvers.world import Config, World
from pred_safety_autdrive.prediction import event_schema

ROOT = Path(__file__).resolve().parents[1]
SLIDES = ROOT / "slides"
DATA = ROOT / "data/maneuvers"


def block(text):
    return '<pre class="verbatim"><code>' + html.escape(text) + "</code></pre>\n"


def download(text, name, label):
    encoded = base64.b64encode(text.encode()).decode()
    return f'<a download="{name}" href="data:text/plain;base64,{encoded}">{label}</a>'


def measurements(value):
    """Reflow arrays without changing any keys, numbers, ordering, or records."""
    lines = ["{"]
    for key, item in value.items():
        if key == "history_positions_xy":
            lines.append(f'  "{key}": [')
            lines.extend("    " + json.dumps(row) + "," for row in item)
            lines[-1] = lines[-1].removesuffix(",")
            lines.append("  ],")
        else:
            lines.append(f'  "{key}": ' + json.dumps(item) + ",")
    lines[-1] = lines[-1].removesuffix(",")
    lines.append("}")
    result = "\n".join(lines)
    assert json.loads(result) == value
    return result


def slide(title, anchor, body, section="Method"):
    return f'\n## {title} {{#{anchor} .request-slide data-section="{section}"}}\n\n{body}\n'


def requests():
    text = (DATA / "vlm-example/input.txt").read_text()
    obs = json.loads((DATA / "vlm-example/measurements.json").read_text())
    raw = (DATA / "vlm-example/output.txt").read_text()
    prefix = PROMPT + DESCRIPTIONS["intersection"] + "\nMeasurements:\n"
    assert text.rstrip("\n") == prefix + json.dumps(obs)
    source = (
        "\n::: {.source}\n"
        + download(text, "vlm-input.txt", "Download the complete input text")
        + "\n:::\n"
    )
    output = slide(
        "The exact instruction text",
        "exact-vlm-prompt",
        "Intersection, episode 23000, time **8 s**. The two 7.0 m/s records below are the **example answer we supply in the input**.\n\n"
        + block(prefix)
        + source,
    )
    output += slide(
        "The complete measurements in that request",
        "recorded-vlm-input",
        "These values follow `Measurements:` in the same message. **Only whitespace changes below.** Actor order stays the same in every array.\n\n"
        + block(measurements(obs))
        + source,
    )
    output += slide(
        "The exact response to that request",
        "exact-vlm-response",
        ':::: {.columns}\n::: {.column width="48%"}\n'
        + block(raw)
        + '\n:::\n::: {.column width="48%"}\n'
        + "**First object:** crossing car.\n\n**Second object:** following car.\n\n"
        + "Both predict `continue`, target speed **7.8 m/s**, delay **0 s**.\n\n"
        + "The parser removes the empty thinking tag and code fence, then checks the JSON fields and numeric bounds.\n\n"
        + "A valid format does not establish that the forecast is correct.\n\n"
        + "::: {.source}\n"
        + download(raw, "vlm-output.txt", "Download the raw response")
        + "\n:::\n:::\n::::\n",
    )
    (SLIDES / "_vlm_request.qmd").write_text(output)

    descriptions = slide(
        "Exact scenario descriptions for all three families",
        "scenario-prompts",
        "Each request uses the same instruction block, followed by **one** of these descriptions and that scene’s measurements.\n\n"
        + "\n\n".join(
            f"### {title}\n\n" + block(DESCRIPTIONS[kind])
            for kind, title in [
                ("intersection", "Intersection"),
                ("lane_change", "Lane change"),
                ("overtaking", "Overtaking"),
            ]
        ),
        "Appendix",
    )
    (SLIDES / "_scenario_prompts.qmd").write_text(descriptions)

    old_dir = ROOT / "data/vlm-legacy-example"
    old = json.loads((old_dir / "response.json").read_text())
    assert hashlib.sha256(OLD_PROMPT.encode()).hexdigest() == old["descriptor"]["prompt_sha256"]
    old_prefix = OLD_PROMPT + json.dumps(event_schema()) + "\nMeasured observations:\n"
    old_input = old_prefix + json.dumps(old["observation"])
    (old_dir / "input.txt").write_text(old_input)
    (old_dir / "output.txt").write_text(old["raw"])
    source = (
        "\n::: {.source}\n"
        + download(old_input, "crosswalk-input.txt", "Download the complete crosswalk input text")
        + "\n:::\n"
    )
    old_output = slide(
        "Earlier crosswalk: exact instruction text",
        "legacy-prompt",
        "The archived prompt hash matches this source. The example JSON below is **part of the input**.\n\n"
        + block(old_prefix)
        + source,
        "Appendix",
    )
    old_output += slide(
        "Earlier crosswalk: complete measurements",
        "legacy-measurements",
        "Test seed 7, time **0 s**. Only whitespace changes below. All history timestamps are zero, so this initial request has no earlier-time history.\n\n"
        + block(measurements(old["observation"]))
        + source,
        "Appendix",
    )
    old_output += slide(
        "Earlier crosswalk: recorded input and response",
        "legacy-response",
        ':::: {.columns}\n::: {.column width="48%"}\n'
        + "![Crosswalk observation image](assets/model-input.png){width=100%}\n\n"
        + "The pedestrian is outside the road at **y = −5.4149 m**, moving toward it at **0.9674 m/s**.\n\n"
        + "The instruction explicitly says to use `cross` when approaching the crossing.\n\n"
        + ':::\n::: {.column width="48%"}\n'
        + block(old["raw"])
        + "\n:::\n::::\n",
        "Appendix",
    )
    (SLIDES / "_legacy_request.qmd").write_text(old_output)


def occupancy():
    config = Config()
    world = World("intersection", 23000, config)
    events = parse_events((DATA / "vlm-example/output.txt").read_text(), world.bounds)
    prediction = forecast(world.observe(8.0), config, world.kind, events)
    with np.load(DATA / "intersection/code-as-world.npz", allow_pickle=False) as archive:
        calibration = Calibration(
            archive["scales"], float(archive["q"]), json.loads(str(archive["metadata"]))
        )
    tube = calibration.tube(prediction, config, world)
    records = json.loads(
        gzip.decompress((DATA / "intersection/23000/code-as-world/forecasts.json.gz").read_bytes())
    )
    saved = next(row for row in records if row["time"] == 8.0)
    assert saved["status"] == "COMMIT" and saved["issued_at"] == 8.0
    for actual, expected in [
        (tube.centers, saved["centers"]),
        (tube.half_sizes, saved["half_sizes"]),
        (prediction.hypotheses, saved["hypotheses"]),
    ]:
        np.testing.assert_array_equal(actual, expected)
    j, k = 1, 10  # Following car, +2 seconds.
    radius = prediction.spread + calibration.q * calibration.scales
    lower, upper = prediction.mean - radius, prediction.mean + radius
    occupied_lo, occupied_hi = occupancy_at(tube, np.array([10.0]), world, config)
    data = {
        "episode": 23000,
        "issued_at": 8.0,
        "future_time": 10.0,
        "actor": "following_car",
        "q": calibration.q,
        "scales": calibration.scales[k, j].tolist(),
        "hypotheses": prediction.hypotheses[:, k, j].tolist(),
        "mean": prediction.mean[k, j].tolist(),
        "spread": prediction.spread[k, j].tolist(),
        "raw_center_lower": lower[k, j].tolist(),
        "raw_center_upper": upper[k, j].tolist(),
        "body_lower": (tube.centers[k, j] - tube.half_sizes[k, j]).tolist(),
        "body_upper": (tube.centers[k, j] + tube.half_sizes[k, j]).tolist(),
        "occupied_lower": occupied_lo[0, j].tolist(),
        "occupied_upper": occupied_hi[0, j].tolist(),
    }
    (DATA / "vlm-example/occupancy.json").write_text(json.dumps(data, indent=2) + "\n")

    def px(y):
        return 290 + (y - 14) * 74

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1400 500" role="img" aria-label="Four steps from predicted centers to occupied space, on the same position scale">',
        '<rect width="1400" height="500" fill="white"/>',
        '<g font-family="Arial" font-size="25" fill="#17364d">',
    ]
    bands = [
        (80, "1  Predicted centers", None, None, "#1679ad"),
        (180, "2  Center region", lower[k, j, 1], upper[k, j, 1], "#1679ad"),
        (280, "3  Add car body", data["body_lower"][1], data["body_upper"][1], "#237b63"),
        (380, "4  Between times", occupied_lo[0, j, 1], occupied_hi[0, j, 1], "#8756a6"),
    ]
    for y, label, lo, hi, color in bands:
        parts.append(
            f'<text x="10" y="{y + 8}" font-weight="bold">{label}</text><line x1="290" y1="{y}" x2="1326" y2="{y}" stroke="#dae1e6"/>'
        )
        if lo is not None:
            parts.append(
                f'<rect x="{px(lo):.3f}" y="{y - 15}" width="{px(hi) - px(lo):.3f}" height="30" fill="{color}" fill-opacity=".22" stroke="{color}" stroke-width="2"/><text x="{px(lo):.3f}" y="{y + 48}" text-anchor="middle">{lo:.2f}</text><text x="{px(hi):.3f}" y="{y + 48}" text-anchor="middle">{hi:.2f} m</text>'
            )
        else:
            for m, value in enumerate(prediction.hypotheses[:, k, j, 1]):
                parts.append(
                    f'<circle cx="{px(value):.3f}" cy="{y}" r="8" fill="{color}"/><text x="{px(value):.3f}" y="{y - 25 - m % 2 * 30}" text-anchor="middle">{value:.2f}</text>'
                )
    for tick in range(14, 29, 2):
        parts.append(
            f'<text x="{px(tick)}" y="480" text-anchor="middle" fill="#667681">{tick}</text>'
        )
    parts.append('<text x="10" y="480">Position y (m)</text></g></svg>')
    (SLIDES / "assets/maneuvers/occupancy-build.svg").write_text("".join(parts))
    occupancy_times(tube, world, config)
    print("Verified exact request data and occupancy against the saved COMMIT at 8 s.")


def occupancy_times(tube, world, config):
    """Show one actor's actual verification rectangles in separate time panels."""
    times = tube.issued_at + np.array([1.0, 2.0, 3.0])
    lower, upper = occupancy_at(tube, times, world, config)
    j = 1
    evidence = {
        "episode": 23000,
        "issued_at": tube.issued_at,
        "actor": "following_car",
        "interval_starts": times.tolist(),
        "interval_ends": (times + config.forecast_dt).tolist(),
        "lower_xy": lower[:, j].tolist(),
        "upper_xy": upper[:, j].tolist(),
    }
    (DATA / "vlm-example/occupancy-times.json").write_text(json.dumps(evidence, indent=2) + "\n")
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1400 580" role="img" aria-label="The same car’s occupied region at one, two, and three seconds ahead, with no trajectory lines">',
        '<rect width="1400" height="580" fill="white"/>',
        '<g font-family="Arial" fill="#17364d">',
    ]
    for i, time in enumerate(times):
        left = 20 + 465 * i
        center_x = left + 210
        # Common world coordinates and equal metric scale in every panel.
        scale = 10.0
        top = 100.0
        x = center_x + scale * (lower[i, j, 0] - 37.25)
        y = top + scale * (39.0 - upper[i, j, 1])
        width, height = scale * (upper[i, j] - lower[i, j])
        assert top <= y and y + height <= top + 450
        parts.extend(
            [
                f'<text x="{center_x}" y="34" font-size="32" font-weight="bold" text-anchor="middle">+{i + 1} s</text>',
                f'<text x="{center_x}" y="70" font-size="23" text-anchor="middle">Interval {time:.1f}–{time + config.forecast_dt:.1f} s</text>',
                f'<rect x="{left + 20}" y="{top}" width="380" height="450" fill="#f7f9fa"/>',
                f'<rect x="{center_x - 67.5}" y="{top}" width="90" height="450" fill="#e2e8ed"/>',
                f'<rect x="{left + 20}" y="{top + 345}" width="380" height="90" fill="#e2e8ed"/>',
                f'<rect x="{x:.6f}" y="{y:.6f}" width="{width:.6f}" height="{height:.6f}" fill="#a968d2" fill-opacity=".4" stroke="#754291" stroke-width="3"/>',
                f'<text x="{x + width + 14:.3f}" y="{y + height / 2:.3f}" font-size="23" fill="#754291">Car 2</text>',
            ]
        )
    parts.append("</g></svg>")
    (SLIDES / "assets/maneuvers/occupancy-times.svg").write_text("".join(parts))


if __name__ == "__main__":
    requests()
    occupancy()
