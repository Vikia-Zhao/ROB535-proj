"""Build the research poster at the reference's exact 34 x 56 inch size.

The PDF and SVG are exports of the same vector drawing. Results come from
the archived bicycle-model experiment; no simulation or model inference runs.
"""

import base64
import json
from pathlib import Path
import subprocess

from latex_panels import compose_panels

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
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
    label = text(51, (y + bottom) / 2, name, 29, NAVY, weight="bold", rotation=90, ha="center")
    label.set_va("center")
    line(91, y, 2400, y, YELLOW, 4, (0, (5, 4)))


def heading(x, y, title, color=NAVY, size=40):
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


def car(x, y, color, length=76, width=35, outline=False):
    """Top-view car, front facing right; schematic dimensions only."""
    rect(x, y, length, width, "white" if outline else color, color if outline else NAVY, 2)
    rect(x + length * .66, y + 4, length * .12, width - 8, "#def1fa", NAVY, 1)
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
text(712, 516, "Waiting at the curb", 27, PURPLE, family=SANS, ha="center")
text(232, 653, "Our car", 26, BLUE, family=SANS, ha="center")
text(516, 653, "Lead vehicle", 26, INK, family=SANS, ha="center")
arrow(290, 723, 382, 723, BLUE, 3)
arrow(574, 723, 666, 723, "#b9842f", 3)
text(466, 788, "Both vehicles travel at the same speed.", 27, INK, ha="center")

# One possible future: entering pedestrian -> lead braking -> gap closes.
car(1080, 702, BLUE, 94, 42)
car(1280, 702, "#dc9c3e", 94, 42)
rect(1278, 705, 6, 10, RED)
rect(1278, 731, 6, 10, RED)
pedestrian(1490, 680)
arrow(1490, 584, 1490, 660, PURPLE, 3)
text(1490, 516, "May enter the crosswalk", 27, PURPLE, family=SANS, ha="center")
text(1127, 653, "Our car", 26, BLUE, family=SANS, ha="center")
text(1327, 653, "Lead vehicle brakes", 26, RED, family=SANS, ha="center")
arrow(1185, 723, 1277, 723, BLUE, 3)
text(1244, 788, "The gap closes if our car maintains speed.", 27, INK, ha="center")
arrow(828, 701, 882, 701, NAVY, 3)

y = para(1674, 517,
    "A pedestrian waiting at the curb may enter the crosswalk, causing the lead vehicle to brake.",
    718, size=30, leading=39)
y = para(1674, y + 24,
    "With equal vehicle speeds and the pedestrian at the curb, constant-velocity "
    "time-to-collision predicts no conflict; it does not anticipate crossing or braking.",
    718, size=30, leading=39)
check_bottom(y, 822, "pedestrian motivation")
y = para(116, 840,
    "The vision-language model (VLM) should use scene context and recent behavior to predict "
    "whether and when the pedestrian crosses or pauses, and how the lead vehicle responds. "
    "Control must account for errors in these predictions.", 2276, size=29, leading=36)
check_bottom(y, 917, "motivation prediction requirement")

# Preliminaries and method are composed from genuine LaTeX vector panels below.
section(940, 1740, "Preliminaries")
section(1760, 2840, "Method")

# Results: current actual MuJoCo scenes, with clearly labeled physical cars.
section(2860, 3525, "MuJoCo results")
heading(116, 2884, "Three driving tasks; three held-out tests per task")
text(116, 2939, "Recorded MuJoCo scenes. Cyan is our car; labels identify the other vehicles. Outcomes use the full runs.", 27, GRAY)
labels = [("intersection", "Intersection", "Yield to crossing traffic"),
          ("lane_change", "Lane change", "Merge around a stopped car"),
          ("overtaking", "Overtaking", "Pass and return to our lane")]
for i, (kind, name, task) in enumerate(labels):
    xx = 116 + i * 776
    text(xx + 360, 2986, name, 33, NAVY, "bold", ha="center")
    image(xx, 3033, 720, 228, ROOT / f"slides/assets/maneuvers/{kind}-code-as-world-labeled.jpg",
          crop=(24, 180, 936, 469))
    reached = sum(r["goal"] for r in rows if r["kind"] == kind and r["controller"] == "code-as-world")
    text(xx + 360, 3272, f"{task}  |  {reached}/3 goals", 26, NAVY, ha="center")
tx, ty = 116, 3333
rect(tx, ty, 1100, 40, "#eef2f5")
text(tx + 10, ty + 5, "Controller", 24, NAVY, "bold", SANS)
for xx, label in ((915, "Goals"), (1110, "Collisions")):
    text(xx, ty + 5, label, 24, NAVY, "bold", SANS, ha="center")
for i, (key, label) in enumerate((("code-as-world", "VLM + conformal + Gatekeeper"),
                                 ("constant-velocity", "Velocity + conformal + Gatekeeper"),
                                 ("nominal", "Nominal (no safety filter)"))):
    yy = ty + 48 + i * 40
    text(tx + 10, yy, label, 25, INK, family=SANS)
    text(915, yy, f"{counts[key]['goals']}/9", 26, NAVY, "bold", SANS, ha="center")
    text(1110, yy, str(counts[key]["collisions"]), 26, NAVY, "bold", SANS, ha="center")
    line(tx, yy + 34, tx + 1100, yy + 34, LIGHT, 1)
text(116, 3502, "Per predictor/task: 4 training, 19 calibration, 3 test episodes.", 23, GRAY)
y = para(1280, 3333,
    "Both calibrated controllers: 9/9 episodes covered; no lost valid continuation. "
    "VLM failures: one lane-change deadlock; one overtaking timeout.\n"
    "Traffic holds constant speed in these tests. The velocity baseline finishes "
    "more tasks; a VLM advantage is not demonstrated.", 1110, size=27, leading=34)
check_bottom(y, 3520, "results interpretation")

# Keep a real, explicitly empty space for CARLA rather than inventing evidence.
section(3545, 3785, "CARLA - planned")
heading(116, 3570, "CARLA integration and evaluation", size=36)
y = para(116, 3626,
    "Connect camera and traffic measurements; recalibrate on CARLA episodes. "
    "Test braking and reactive traffic, with asynchronous prediction.\n"
    "Measure completion, collisions, coverage and latency.", 1070, size=27, leading=34)
check_bottom(y, 3775, "CARLA plan")
rect(1280, 3571, 1110, 102, "#fafbfd", "#aebac3", 2, linestyle=(0, (6, 5)))
text(1835, 3590, "Reserved for CARLA results", 33, NAVY, "bold", ha="center")
text(1835, 3638, "Integration and evaluation are pending.", 25, GRAY, ha="center")
y = para(1280, 3690,
    f"MuJoCo timing: VLM {latency:.2f} s/call ({len(fresh)} GPU calls, RTX 4060 Laptop); "
    f"verification {verification_ms:.2f} ms/candidate (CPU). "
    "Simulation pauses during VLM inference; operation is not real time.",
    1110, size=25, leading=29)
check_bottom(y, 3780, "timing limitation")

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
text(116, 3990, "Code and recorded results: github.com/Vikia-Zhao/ROB535-proj/tree/kaleb/pred-safety-autdrive",
     26, NAVY, family=SANS, url="https://github.com/Vikia-Zhao/ROB535-proj/tree/kaleb/pred-safety-autdrive")

# Check the actual rendered text extents against the physical page.
fig.canvas.draw()
for obj in texts:
    bounds = obj.get_window_extent(renderer)
    if bounds.x0 < 5 or bounds.y0 < 5 or bounds.x1 > W - 5 or bounds.y1 > H - 5:
        raise ValueError(f"Text extends outside page: {obj.get_text()!r} {bounds}")

stem = OUT / "vlm-guided-predictive-safety-poster"
fig.savefig(stem.with_suffix(".pdf"), metadata={
    "Title": "VLM-Guided Predictive Safety for Autonomous Driving",
    "Author": "Kaleb Ben Naveed; Madhumita Singh; Phillip Zacharoudis; Weijia Zhao",
    "Subject": "34 x 56 inch research poster; measured MuJoCo results and planned CARLA evaluation",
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
    ("preliminaries", 116, 966, 2276, 748),
    ("method", 116, 1790, 2276, 1040),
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
    "fresh_vlm_calls": len(fresh), "mean_vlm_seconds": latency,
    "mean_candidate_check_ms": verification_ms,
    "carla_status": "planned; no CARLA results reported",
    "scope": "PSS event-to-occupancy pipeline with Gatekeeper, not the PSS backup-CBF filter",
    "method_example": {
        "source": "data/maneuvers/lane_change/23000/code-as-world/model-responses.json",
        "cache_key": "e8c05297743f379679b7be3ee0c950c0fb4d64c38037af7dab6468570c99fba1",
        "actor": "approaching_car", "action": "continue", "target_speed_mps": 10.17,
        "delay_seconds": 0.0,
    },
    "latex_sources": ["panel_style.tex", "preliminaries.tex", "method.tex"],
    "illustrations": ["motivation", "Gatekeeper", "sorted calibration scores", "method panels 3-5"],
}
(OUT / "poster-evidence.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
