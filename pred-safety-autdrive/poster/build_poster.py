"""Build the research poster at the reference's exact 34 x 56 inch size.

The PDF and SVG are exports of the same vector drawing. Results come from
the archived bicycle-model experiment; no simulation or model inference runs.
"""

import base64
import json
from pathlib import Path
import subprocess

from latex_panels import compose_panels
from result_figures import draw_recorded_predictions

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = ROOT.parent / "poster"
OUT.mkdir(exist_ok=True)
(HERE / "review").mkdir(exist_ok=True)
W, H = 2448, 4032  # PDF points: 34 x 56 in; reference has no rotation.
NAVY = "#00274c"
INK = "#16242e"
GRAY = "#52606b"
YELLOW = "#ffcb05"
TEAL = "#007d87"
BLUE = "#087fa6"
GREEN = "#18804e"
PURPLE = "#8653a2"
RED = "#bf443b"
LIGHT = "#e4e9ed"
SERIF = "DejaVu Serif"
SANS = "DejaVu Sans"
matplotlib.rcParams.update({
    "font.family": SERIF,
    "mathtext.fontset": "dejavuserif",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "rob535-driving-poster",
})
fig = plt.figure(figsize=(34, 56), dpi=72, facecolor="white")
ax = fig.add_axes((0, 0, 1, 1))
ax.set(xlim=(0, W), ylim=(H, 0))
ax.axis("off")
renderer = fig.canvas.get_renderer()
texts = []


def text(x, y, value, size=32, color=INK, weight="normal", family=SERIF,
         ha="left", rotation=0, style="normal", url=None):
    obj = ax.text(x, y, value, fontsize=size, color=color, fontweight=weight,
                  fontfamily=family, ha=ha, va="top", rotation=rotation,
                  fontstyle=style, linespacing=1.18, url=url)
    if "$" in value:
        # Keep prose editable, but outline mathematical glyphs in SVG. Some
        # SVG editors misplace Matplotlib's individually positioned tspans.
        original_draw = obj.draw

        def draw_math(renderer, original=original_draw):
            with matplotlib.rc_context({"svg.fonttype": "path"}):
                original(renderer)

        obj.draw = draw_math
    texts.append(obj)
    return obj


def para(x, y, value, width, size=32, leading=42, **kw):
    prop = FontProperties(family=kw.get("family", SERIF), size=size,
                          weight=kw.get("weight", "normal"))
    lines = []
    for segment in value.split("\n"):
        current = ""
        for word in segment.split():
            candidate = (current + " " + word).strip()
            if current and renderer.get_text_width_height_descent(candidate, prop, False)[0] > width:
                lines.append(current)
                current = word
            else:
                current = candidate
        lines.append(current)
    for i, line in enumerate(lines):
        text(x, y + leading * i, line, size, **kw)
    return y + leading * len(lines)


def rect(x, y, w, h, fill="none", stroke="none", lw=1.5, **kw):
    patch = Rectangle((x, y), w, h, facecolor=fill, edgecolor=stroke, linewidth=lw, **kw)
    ax.add_patch(patch)
    return patch


def line(x1, y1, x2, y2, color=GRAY, lw=2, style="-"):
    ax.plot((x1, x2), (y1, y2), color=color, linewidth=lw, linestyle=style)


def arrow(x1, y1, x2, y2, color=NAVY, lw=3):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                mutation_scale=17, linewidth=lw, color=color))


def section(y, bottom, name):
    rect(22, y, 58, bottom - y, YELLOW)
    label = text(51, (y + bottom) / 2, name, 34.8, NAVY, weight="bold", rotation=90, ha="center")
    label.set_va("center")
    line(91, y, 2400, y, YELLOW, 4, (0, (5, 4)))


def heading(x, y, title, color=NAVY, size=48):
    text(x, y, title, size, color, "bold")


def image(x, y, w, h, path, crop=None, interpolation=None):
    im = Image.open(path).convert("RGB")
    if crop:
        im = im.crop(crop)
    ax.imshow(im, extent=(x, x + w, y + h, y), aspect="auto", zorder=1,
              interpolation=interpolation)


def check_bottom(actual, limit, name):
    if actual > limit:
        raise ValueError(f"{name} overflows by {actual-limit:.1f} points")


def car(x, y, color, length=76, width=35, outline=False, facing_left=False):
    """Top-view car; schematic dimensions only."""
    rect(x, y, length, width, "white" if outline else color, color if outline else NAVY, 2)
    rect(x + length * (.22 if facing_left else .66), y + 4, length * .12, width - 8, "#def1fa", NAVY, 1)
    for wheel_x in (x + 10, x + length - 20):
        rect(wheel_x, y - 4, 13, 5, INK)
        rect(wheel_x, y + width - 1, 13, 5, INK)


summary = json.loads((ROOT / "data/maneuvers/summary.json").read_text())
rows = summary["results"]
assert not summary["development"] and len(rows) == 27
counts = {}
for controller in ("code-as-world", "constant-velocity", "nominal"):
    records = [r for r in rows if r["controller"] == controller]
    assert len(records) == 9
    counts[controller] = {
        "goals": sum(r["goal"] for r in records),
        "collisions": sum(r["collision"] for r in records),
        "lost": sum(r["certificate_lost"] for r in records),
        "covered": sum(r.get("covered", False) for r in records),
    }
fresh = {}
for file in (ROOT / "data/maneuvers").glob("*/23*/code-as-world/model-responses.json"):
    for record in json.loads(file.read_text()):
        if not record["cache_hit"]:
            fresh[record["key"]] = record
latency = sum(r["latency_s"] for r in fresh.values()) / len(fresh)
cpu = json.loads((ROOT / "data/maneuvers/control-profile.json").read_text())
verification_ms = cpu["timings"]["candidate_verification"]["mean_ms"]
carla_assets = HERE / "assets/carla"
carla_results = json.loads((carla_assets / "results.json").read_text())

# Header follows the supplied reference: large serif title, authors, wordmark.
text(45, 43, "VLM-Guided Predictive Safety", 81, NAVY, "bold")
text(45, 145, "for Autonomous Driving", 81, NAVY, "bold")
image(1805, 70, 590, 118.59, HERE / "assets/university-of-michigan.png",
      interpolation="none")
text(2100, 215, "ROB 535  |  Team 13", 30, NAVY, family=SANS, ha="center")
text(48, 274, "Kaleb Ben Naveed, Madhumita Singh, Phillip Zacharoudis, and Weijia Zhao", 32, GRAY)
rect(116, 345, 2276, 113, "#fff6d5")
text(145, 365, "Objective:", 40, NAVY, "bold")
para(398, 361,
     "Leverage the predictive capabilities of VLMs for autonomous driving while ensuring safety under prediction uncertainty",
     1940, size=37, leading=47)

# Motivation: a pedestrian event changes the lead vehicle's motion. These are
# possible event sequences, not measured outcomes from the vehicle-only tests.
section(490, 920, "Motivation")
for xx in (116, 894):
    # Sidewalk, curb, road and crosswalk retain identical geometry in both views.
    rect(xx, 557, 700, 70, "#ece9e3")
    rect(xx, 627, 700, 145, "#edf1f4")
    line(xx, 627, xx + 700, 627, "#8896a0", 3)
    line(xx, 772, xx + 700, 772, "#8896a0", 2)
    for stripe_y in range(638, 761, 24):
        rect(xx + 555, stripe_y, 82, 12, "white")


def pedestrian(cx, head_y):
    """A recognizable pedestrian symbol; the same person in the two scenes."""
    ax.add_patch(Circle((cx, head_y), 10, facecolor=PURPLE, edgecolor=NAVY, linewidth=1))
    line(cx, head_y + 12, cx, head_y + 34, PURPLE, 6)
    line(cx, head_y + 19, cx - 15, head_y + 29, PURPLE, 5)
    line(cx, head_y + 19, cx + 15, head_y + 29, PURPLE, 5)
    line(cx, head_y + 34, cx - 12, head_y + 54, PURPLE, 5)
    line(cx, head_y + 34, cx + 12, head_y + 54, PURPLE, 5)


# Observed scene: no closing speed between the cars; pedestrian outside the road.
car(185, 702, BLUE, 94, 42)
car(469, 702, "#dc9c3e", 94, 42)
pedestrian(712, 568)
arrow(290, 723, 382, 723, BLUE, 3)
arrow(574, 723, 666, 723, "#b9842f", 3)

# One possible future: entering pedestrian -> lead braking -> gap closes.
car(1080, 702, BLUE, 94, 42)
car(1280, 702, "#dc9c3e", 94, 42)
rect(1278, 705, 6, 10, RED)
rect(1278, 731, 6, 10, RED)
pedestrian(1490, 680)
arrow(1490, 584, 1490, 660, PURPLE, 3)
arrow(1185, 723, 1277, 723, BLUE, 3)
arrow(828, 701, 882, 701, NAVY, 3)

# Motivation text uses the same LaTeX style as Gatekeeper.

# Preliminaries and method are composed from genuine LaTeX vector panels below.
section(940, 1740, "Preliminaries")
section(1760, 2750, "Method")

# Results: recorded MuJoCo runs at left; supplied CARLA evidence at right.
section(2770, 3785, "Results")
line(1246, 2790, 1246, 3770, "#aab4ba", 2)
heading(116, 2786, "MuJoCo")
heading(1280, 2786, "CARLA")
text(116, 2856, "Blue: ego motion. Purple dashes: traffic center forecast.", 23, INK)
text(116, 2885, "Filled car: start. Outline / shaded occupancy: end.", 22, INK)
trajectory_evidence = draw_recorded_predictions(fig, ROOT, W, H)
for i, (kind, label, interval) in enumerate((
        ("intersection", "Intersection", "6.6 to 7.6 s"),
        ("lane_change", "Lane change", "4 to 6 s"),
        ("overtaking", "Overtaking", "6 to 12 s"))):
    yy = (2918, 3148, 3368)[i]
    goals = sum(r["goal"] for r in rows if r["kind"] == kind and r["controller"] == "code-as-world")
    heading(116, yy, label, size=36)
    text(1216, yy + 4, f"{interval}  |  {goals}/3 goals", 24, GRAY, ha="right")
tx, ty = 116, 3588
rect(tx, ty, 1100, 32, "#eef2f5")
text(tx + 10, ty + 4, "Controller", 24, NAVY, "bold", SANS)
for xx, label in ((915, "Goals"), (1110, "Collisions")):
    text(xx, ty + 4, label, 24, NAVY, "bold", SANS, ha="center")
for i, (key, label) in enumerate((("code-as-world", "VLM + conformal + Gatekeeper"),
                                 ("nominal", "Nominal (no safety filter)"))):
    yy = ty + 35 + i * 34
    text(tx + 10, yy, label, 25, INK, family=SANS)
    text(915, yy, f"{counts[key]['goals']}/9", 26, NAVY, "bold", SANS, ha="center")
    text(1110, yy, str(counts[key]["collisions"]), 26, NAVY, "bold", SANS, ha="center")
    line(tx, yy + 31, tx + 1100, yy + 31, LIGHT, 1)
text(116, 3700, "Three runs per task: intersection, lane change, overtaking.", 23, GRAY)
text(116, 3728, "Failures: one lane-change deadlock; one overtaking timeout.", 23, GRAY)
text(116, 3756, "9/9 episodes covered; constant-speed traffic; paused inference.", 23, GRAY)

# CARLA scenario family, redrawn from the contact sheet's schematic (not a trace).
text(1280, 2849, "Town15: pedestrian crossings and lead-car braking.", 27, INK)
rect(1280, 2901, 1112, 75, "#f0f3f5", "#c6cdd3", 1)
line(1280, 2938, 2392, 2938, "#cba83d", 1.5, (0, (7, 5)))
for yy in range(2904, 2970, 13):
    rect(1810, yy, 45, 7, "white")
car(1334, 2943, RED, 67, 27)
car(1580, 2943, "#ce942f", 67, 27)
car(2205, 2907, PURPLE, 67, 27, facing_left=True)
arrow(2195, 2920, 2158, 2920, PURPLE, 2)
ax.add_patch(Circle((1832, 2971), 6, facecolor=PURPLE, edgecolor="none"))
arrow(1832, 2965, 1832, 2905, PURPLE, 2)
text(1280, 2878, "Red: our car", 21, RED)
text(1530, 2878, "Lead car", 21, INK)
text(1750, 2878, "Pedestrians", 21, PURPLE)
text(2170, 2878, "Oncoming", 21, PURPLE)

# Source frames stay unchanged; display crops and vector callouts aid visibility.
for row_index, example in enumerate(carla_results["examples"]):
    yy = 2990 + 300 * row_index
    heading(1280, yy, example["title"], size=29)
    text(2392, yy + 4, f"Seed {example['seed']}", 23, GRAY, ha="right")
    for col, frame in enumerate(example["frames"]):
        xx = 1280 + 376 * col
        text(xx + 180, yy + 39, f"t = {frame['time_s']:g} s", 24, NAVY, ha="center")
        if col < 2:
            arrow(xx + 310, yy + 52, xx + 425, yy + 52, GRAY, 1.5)
        path = carla_assets / frame["file"]
        left, top, right, bottom = frame["display_crop_px"]
        scale = 360 / (right - left)
        frame_height = (bottom - top) * scale
        frame_y = yy + 62
        # Keep fractional crop coordinates exact: display the original image
        # at uniform scale, then clip to the viewport without resampling it.
        with Image.open(path) as source:
            source_image = source.convert("RGB")
        viewport = Rectangle((xx, frame_y), 360, frame_height, transform=ax.transData)
        photograph = ax.imshow(source_image,
                               extent=(xx - left * scale, xx + (source_image.width - left) * scale,
                                       frame_y + (source_image.height - top) * scale, frame_y - top * scale),
                               aspect="auto", zorder=1, interpolation="none")
        photograph.set_clip_path(viewport)
        label = "Pedestrians" if len(frame["pedestrian_boxes_px"]) > 1 else "Pedestrian"
        label_x, label_y = frame["pedestrian_label_px"]
        label_x, label_y = xx + (label_x - left) * scale, frame_y + (label_y - top) * scale
        tag = text(label_x, label_y, label, 20, "white", "bold", SANS)
        tag.set_zorder(5)
        tag.set_bbox(dict(facecolor=NAVY, edgecolor=YELLOW, linewidth=1,
                          boxstyle="round,pad=0.2"))
        label_width = renderer.get_text_width_height_descent(
            label, FontProperties(family=SANS, weight="bold", size=20), False)[0]
        for x0, y0, x1, y1 in frame["pedestrian_boxes_px"]:
            assert left <= x0 < x1 <= right and top <= y0 < y1 <= bottom
            bx, by = xx + (x0 - left) * scale, frame_y + (y0 - top) * scale
            bw, bh = (x1 - x0) * scale, (y1 - y0) * scale
            box = rect(bx, by, bw, bh, "none", YELLOW, 1.8, zorder=4)
            box.set_path_effects([path_effects.Stroke(linewidth=3.6, foreground=NAVY),
                                  path_effects.Normal()])
            leader = FancyArrowPatch((label_x + label_width + 5, label_y + 12),
                                     (bx - 3, by + bh / 2), arrowstyle="->",
                                     mutation_scale=12, linewidth=1.8, color=YELLOW,
                                     zorder=3)
            leader.set_path_effects([path_effects.Stroke(linewidth=3.6, foreground=NAVY),
                                     path_effects.Normal()])
            ax.add_patch(leader)

# Preserve all comparisons in the supplied table, including the non-VLM filters.
tx, ty = 1280, 3585
rect(tx, ty, 1112, 32, "#eef2f5")
text(tx + 10, ty + 4, "Controller", 22, NAVY, "bold", SANS)
for xx, label in ((1915, "Goals"), (2060, "Collisions"), (2285, "Time to goal")):
    text(xx, ty + 4, label, 22, NAVY, "bold", SANS, ha="center")
for i, row in enumerate(carla_results["controllers"]):
    yy = ty + 32 + i * 27
    if i == 0:
        rect(tx, yy - 2, 1112, 27, "#fff6d5")
    text(tx + 10, yy, row["label"], 22, INK, family=SANS)
    text(1915, yy, f"{row['goals']}/{carla_results['test_seeds']}", 22, NAVY, "bold", SANS, ha="center")
    text(2060, yy, str(row["collisions"]), 22, NAVY, "bold", SANS, ha="center")
    text(2285, yy, f"{row['time_to_goal_s']:.1f} s", 22, NAVY, "bold", SANS, ha="center")
    line(tx, yy + 25, 2392, yy + 25, LIGHT, 1)
text(1280, 3759, "30 held-out seeds; physics ego; replayed traffic; cached VLM answers.", 21, GRAY)

# Compact, readable references. Links are active in the PDF and SVG.
line(116, 3810, 2392, 3810, YELLOW, 4)
refs = [
    (116, 3833, "[1] Kim et al. Predictive Semantic Safety: From Visual Physical Reasoning "
     "to Safety-Critical Control. arXiv:2609.34356, 2026.", "https://arxiv.org/abs/2609.34356"),
    (116, 3904, "[2] Agrawal, Chen & Panagou. Gatekeeper: Online Safety Verification and "
     "Control for Nonlinear Systems in Dynamic Environments. IEEE T-RO, 2024.", "https://arxiv.org/abs/2211.14361"),
    (1280, 3833, "[3] Angelopoulos & Bates. A Gentle Introduction to Conformal Prediction "
     "and Distribution-Free Uncertainty Quantification. arXiv:2107.07511, 2021.", "https://arxiv.org/abs/2107.07511"),
    (1280, 3904, "[4] MirroS Team. Code as Worlds: Agentic Discovery of Executable World "
     "Representations for Physical Reasoning. arXiv:2608.27549, 2026.", "https://arxiv.org/abs/2608.27549"),
]
for x, y, value, url in refs:
    para(x, y, value, 1110, size=23, leading=29, url=url)

# Check the actual rendered text extents against the physical page.
fig.canvas.draw()
for obj in texts:
    bounds = obj.get_window_extent(renderer)
    if bounds.x0 < 5 or bounds.y0 < 5 or bounds.x1 > W - 5 or bounds.y1 > H - 5:
        raise ValueError(f"Text extends outside page: {obj.get_text()!r} {bounds}")

# Scientific-plot labels must also stay inside the MuJoCo results column.
for plot in fig.axes[1:]:
    labels = [*plot.texts, *plot.get_xticklabels(), *plot.get_yticklabels(),
              plot.xaxis.label, plot.yaxis.label]
    for label in labels:
        if label.get_visible() and label.get_text():
            bounds = label.get_window_extent(renderer)
            if (bounds.x0 < 116 or bounds.x1 > 1216
                    or bounds.y0 < H - 3785 or bounds.y1 > H - 2770):
                raise ValueError(f"Plot label outside MuJoCo column: {label.get_text()!r}")

stem = OUT / "vlm-guided-predictive-safety-poster"
fig.savefig(stem.with_suffix(".pdf"), metadata={
    "Title": "VLM-Guided Predictive Safety for Autonomous Driving",
    "Author": "Kaleb Ben Naveed; Madhumita Singh; Phillip Zacharoudis; Weijia Zhao",
    "Subject": "34 x 56 inch research poster; MuJoCo results and supplied CARLA evaluation",
})
fig.savefig(stem.with_suffix(".svg"))

# Explicit physical units and embedded fonts make the SVG portable and editable.
svg_path = stem.with_suffix(".svg")
svg = svg_path.read_text()
svg = svg.replace('width="2448pt" height="4032pt"', 'width="34in" height="56in"', 1)
# Preserve the logo's source pixels while allowing smooth SVG zoom/display.
svg = svg.replace("image-rendering:crisp-edges;image-rendering:pixelated", "image-rendering:auto")
font_css = []
for family in (SERIF, SANS):
    for weight in ("normal", "bold"):
        for style in ("normal", "italic"):
            font = Path(findfont(FontProperties(family=family, weight=weight, style=style)))
            encoded = base64.b64encode(font.read_bytes()).decode()
            font_css.append(f"@font-face{{font-family:'{family}';font-weight:{weight};font-style:{style};"
                            f"src:url(data:font/ttf;base64,{encoded}) format('truetype');}}")
svg = svg.replace("<defs>", '<defs><style type="text/css">' + "".join(font_css) + "</style>", 1)
svg_path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n")
compose_panels(stem, HERE, H, [
    ("motivation", 116, 516, 2276, 400),
    ("preliminaries", 116, 966, 2276, 748),
    ("method", 116, 1790, 2276, 950),
])
subprocess.run([
    "pdftoppm", "-scale-to", "2600", "-singlefile", "-png",
    str(stem.with_suffix(".pdf")), str(HERE / "review/poster-preview"),
], check=True)
manifest = {
    "size_inches": [34, 56], "pdf_points": [2448, 4032],
    "objective": "Leverage the predictive capabilities of VLMs for autonomous driving while ensuring safety under prediction uncertainty",
    "reference": "Eclares_Poster_ICRA_2024_Final.pdf",
    "results_source": "data/maneuvers/summary.json", "counts": counts,
    "displayed_controllers": ["code-as-world", "nominal"],
    "trajectory_evidence": trajectory_evidence,
    "fresh_vlm_calls": len(fresh), "mean_vlm_seconds": latency,
    "mean_candidate_check_ms": verification_ms,
    "carla_status": "supplied CARLA contact-sheet results; raw episode logs not supplied",
    "carla_evidence": carla_results,
    "scope": "PSS event-to-occupancy pipeline with Gatekeeper, not the PSS backup-CBF filter",
    "method_input": {
        "image": "assets/vlm-input-lane-change.png",
        "record": "data/maneuvers/lane_change/23000/code-as-world/model-responses.json",
        "cache_key": "e8c05297743f379679b7be3ee0c950c0fb4d64c38037af7dab6468570c99fba1",
    },
    "method_flow": ["Observe", "Predict", "Forecast", "Occupancy", "Gatekeeper"],
    "method_worked_example": {
        "kind": "illustrative; not a recorded model response",
        "scene": "Traffic car approaches stopped traffic at 8 m/s",
        "action": "brake", "target_speed_mps": 2, "delay_seconds": 1,
        "meaning": "Hold current speed during the delay, then decelerate toward the target",
        "motion_model": "Bounded-rate speed update; distance = mean step speed times step duration",
    },
    "latex_sources": ["panel_style.tex", "motivation.tex", "preliminaries.tex", "method.tex"],
    "illustrations": ["motivation", "Gatekeeper", "conformal error and center region", "method panels 2-5"],
}
(OUT / "poster-evidence.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
