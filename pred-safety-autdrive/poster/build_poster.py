"""Build the research poster at the reference's exact 34 x 56 inch size.

The PDF and SVG are exports of the same vector drawing. Results come from
the archived bicycle-model experiment; no simulation or model inference runs.
"""

import base64
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import FancyArrowPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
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


def curve(points, color, lw=4, style="-"):
    codes = [MplPath.MOVETO] + [MplPath.CURVE4] * (len(points) - 1)
    ax.add_patch(PathPatch(MplPath(points, codes), facecolor="none",
                           edgecolor=color, linewidth=lw, linestyle=style))


def section(y, bottom, name):
    rect(22, y, 58, bottom - y, YELLOW)
    label = text(51, (y + bottom) / 2, name, 29, NAVY, weight="bold", rotation=90, ha="center")
    label.set_va("center")
    line(91, y, 2400, y, YELLOW, 4, (0, (5, 4)))


def heading(x, y, title, color=NAVY, size=40):
    text(x, y, title, size, color, "bold")


def image(x, y, w, h, path, crop=None):
    im = Image.open(path).convert("RGB")
    if crop:
        im = im.crop(crop)
    ax.imshow(im, extent=(x, x + w, y + h, y), aspect="auto", zorder=1)


def box(x, y, w, h, title, subtitle, fill, size=30):
    rect(x, y, w, h, fill, NAVY, 1.4)
    text(x + w / 2, y + 16, title, size, NAVY, "bold", SANS, ha="center")
    text(x + w / 2, y + 62, subtitle, 28, INK, family=SANS, ha="center")


def check_bottom(actual, limit, name):
    if actual > limit:
        raise ValueError(f"{name} overflows by {actual-limit:.1f} points")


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
image(1805, 67, 590, 124, HERE / "assets/michigan-robotics.png")
text(2100, 215, "ROB 535  |  Team 13", 30, NAVY, family=SANS, ha="center")
text(48, 274, "Kaleb Ben Naveed, Madhumita Singh, Phillip Zacharoudis, and Weijia Zhao", 32, GRAY)
rect(116, 345, 2276, 86, "#fff6d5")
text(145, 366, "Objective:", 40, NAVY, "bold")
text(398, 366, "Anticipate traffic motion and preserve a feasible backup while driving.", 38, INK)

# Motivation: define the question and the scope before introducing notation.
section(462, 775, "Introduction")
heading(116, 491, "Why prediction is needed")
y = para(116, 553,
    "A road can be clear now and occupied when our car reaches it. "
    "A driving decision must account for traffic motion, prediction error, "
    "and the time needed to stop or return to a safe lane.", 1075)
check_bottom(y, 755, "motivation")
heading(1280, 491, "Approach and scope")
y = para(1280, 553,
    "Following Predictive Semantic Safety [1], convert vision-language model "
    "(VLM) event predictions into future occupied regions. Gatekeeper [2] "
    "checks a driving trajectory together with its backup.\n"
    "MuJoCo first: a controlled car (ego) with ideal kinematic bicycle dynamics; "
    "two observed traffic cars on known routes.", 1110, size=31, leading=40)
check_bottom(y, 765, "intro scope")

# Preliminaries. The Gatekeeper figure is explicitly a schematic, not a run.
section(795, 1580, "Preliminaries")
heading(116, 824, "Gatekeeper: nominal + backup [2]")
text(116, 884, "Illustration: braking before a blocked road", 29, GRAY, style="italic")
gx, gy, gw, gh = 185, 968, 990, 300
rect(gx, gy + 102, gw, gh - 102, "#edf6eb")
rect(gx + 630, gy, 360, 92, "#eadff0", PURPLE, 2, hatch="//")
text(gx + 645, gy - 43, "Predicted occupancy", 27, PURPLE, family=SANS)
text(gx + 635, gy + 217, "Backup set B", 30, GREEN, "bold")
text(gx + 635, gy + 258, "stopped before the obstacle", 23, GREEN)
arrow(gx - 5, gy + gh + 12, gx + gw + 10, gy + gh + 12, GRAY, 1.8)
arrow(gx - 5, gy + gh + 12, gx - 5, gy - 20, GRAY, 1.8)
text(gx + 435, gy + gh + 29, "Future time", 27, GRAY)
position_label = text(gx - 63, gy + 145, "Forward position", 25, GRAY, rotation=90, ha="center")
position_label.set_va("center")
text(gx + 9, gy + gh + 29, "now", 26, GRAY)
text(gx + gw - 35, gy + gh + 29, "horizon", 26, GRAY, ha="right")
sx, sy = gx + 25, gy + gh - 15
ex, ey = gx + 890, gy - 3
line(sx, sy, ex, ey, BLUE, 4, "--")
for s, stop_delta, color, label in ((0.24, 51, GRAY, r"$\tau_1$"),
                                   (0.43, 55, GREEN, r"$\tau_2$"),
                                   (0.63, 58, RED, r"$\tau_3$")):
    px, py = sx + s * (ex - sx), sy + s * (ey - sy)
    curve([(px, py), (px + 95, py - 34), (px + 125, py - stop_delta),
           (px + 215, py - stop_delta)], color, 4)
    line(px + 215, py - stop_delta, gx + 965, py - stop_delta, color, 4)
    ax.scatter([px], [py], color=color, s=55, zorder=5)
    text(px - 10, py + 17, label, 30, color)
text(gx + 310, gy - 43, "nominal", 28, BLUE)
text(gx + 810, gy + 52, "reject", 25, RED, weight="bold")
text(gx + 680, gy + 115, "latest valid switch", 25, GREEN, weight="bold")
y = para(116, 1341,
    "Nominal follows the task; backup is a prescribed recovery. B contains "
    "terminal states with a safe continuation.\n"
    "Check input limits, collision avoidance, and entry into B. Choose the latest "
    "passing switch time τ; otherwise retain a valid previous plan.\n"
    "Continuation assumes known traffic routes and speed bounds, with no new "
    "cars. Tracking margins are empirical.", 1080, size=29, leading=37)
check_bottom(y, 1572, "Gatekeeper definition")

heading(1280, 824, "Split conformal prediction [3]")
y = para(1280, 886,
    "Freeze the predictor and fit error scales on training episodes. "
    "For each separate calibration episode, take its largest normalized position error:",
    1110, size=30, leading=39)
text(1835, 1021, r"$R_i=\max_{k,j,h}\left\|\frac{p_{ikjh}-\mu_{ikjh}}{\sigma_{jh}}\right\|_2$",
     43, NAVY, ha="center")
y = para(1280, 1118,
    "i: episode; k: observation time; j: traffic car; h: future step. "
    "p is true position; μ is the predicted mean. σ is the largest absolute "
    "training error per coordinate, floored at 0.1 m; division is coordinatewise. "
    "The norm is Euclidean length.", 1110, size=29, leading=37)
text(1835, 1280,
     r"$q=R_{(\lceil(N+1)(1-\alpha)\rceil)},\quad N=19,\quad\alpha=0.05$",
     36, NAVY, ha="center")
y = para(1280, 1344,
    "Sort N scores, with an additional +∞ score. The selected rank is 19, "
    "so q is the largest calibration score. α is the chosen miscoverage level.",
    1110, size=29, leading=37)
text(1835, 1426, r"$\Pr(R_{\mathrm{new}}\leq q)\geq 0.95$", 39, NAVY, ha="center")
text(1280, 1481,
     r"$R_{\mathrm{new}}$: score of a new episode. Exchangeability means that", 27)
text(1280, 1513,
     "reordering episodes leaves their joint distribution unchanged.", 27)
text(1280, 1545,
     "The bound covers joint position error; it is not collision risk.", 27)

# Method block diagram first, then four numbered steps.
section(1600, 2555, "Method")
heading(116, 1627, "From scene observations to a checked driving command")
xs = [116, 507, 898, 1289, 1680, 2101]
widths = [330, 330, 330, 330, 360, 291]
boxes = [
    ("Observations", "Image + positions\n+ velocities + history", "#eef2f5"),
    ("VLM", "Action + target speed\n+ event delay", "#dff2f8"),
    ("Motion model", "Future positions\nof each traffic car", "#dff2f8"),
    ("Occupancy", "Occupied regions\nat future times", "#ece3f3"),
    ("Gatekeeper", "Check nominal\n+ backup", "#e2f0e3"),
    ("Execute", "Acceleration\n+ steering", "#fff3d0"),
]
for x, w, (title, sub, fill) in zip(xs, widths, boxes, strict=True):
    box(x, 1700, w, 153, title, sub, fill)
for i in range(5):
    arrow(xs[i] + widths[i] + 6, 1775, xs[i + 1] - 8, 1775)
rect(1289, 1906, 330, 78, "#f3eef7", PURPLE)
text(1454, 1917, "Offline calibration\nerror bound qσ", 26, PURPLE, family=SANS, ha="center")
arrow(1454, 1902, 1454, 1858, PURPLE, 2)
rect(1680, 1906, 360, 78, "#edf6eb", GREEN)
text(1860, 1917, "Ego state + nominal\nand backup trajectories", 25, GREEN, family=SANS, ha="center")
arrow(1860, 1902, 1860, 1858, GREEN, 2)
text(116, 1903, "The VLM predicts traffic motion; the controller chooses our car's input.", 31, NAVY)
text(116, 1950, "Repeat with the next observation after executing 0.2 s of motion.", 29, GRAY)

heading(116, 2030, "1. Predict each traffic car's event", TEAL, 36)
y = para(116, 2087,
    "Input: one image; measured positions, velocities and recent history; "
    "known routes and speed bounds. Model: Code-as-World-VL-4B [4].\n"
    "The prompt defines continue (estimate continued speed) or brake (predict "
    "a slower target). Output per car: action, target speed from zero to its "
    "route bound (m/s), and delay before the change (0-4 s).", 1080, size=30, leading=39)
check_bottom(y, 2332, "VLM step")
heading(116, 2350, "2. Generate traffic positions", TEAL, 36)
y = para(116, 2406,
    "Generate three 8 s route-following forecasts: 95%, 100%, and 105% of "
    "the target speed, with 0, 0.2, and 0.4 s added delay. Their mean is μ; "
    "their coordinatewise maximum deviation is d.",
    1080, size=30, leading=39)
check_bottom(y, 2545, "motion step")

heading(1280, 2030, "3. Turn position error into occupancy", PURPLE, 36)
text(1835, 2088, r"$r=d+q\sigma,\qquad C=\mu+[-r,r]$", 39, NAVY, ha="center")
y = para(1280, 2151,
    "r is a vector of half-widths; C is the rectangle of possible car centers "
    "at one future time. Intersect C with the known route and speed bounds, "
    "then add the car's physical footprint.", 1110, size=29, leading=37)
check_bottom(y, 2273, "occupancy definition")
# A spatial set at ONE time, not a trajectory line or probability heatmap.
for x, title in ((1300, "Center hypotheses"), (1675, "Center region C"), (2050, "Occupied region")):
    text(x + 145, 2280, title, 25, NAVY, family=SANS, ha="center")
    rect(x, 2320, 290, 70, "#f3f5f6")
    line(x, 2355, x + 290, 2355, "#bac4cc", 2, "--")
ax.scatter([1390, 1437, 1484], [2355] * 3, s=65, color=PURPLE, zorder=5)
rect(1735, 2334, 170, 42, "#eee4f3", PURPLE, 2)
rect(2080, 2323, 230, 64, "#d1b9e0", PURPLE, 2)
rect(2160, 2340, 70, 30, "none", NAVY, 2)
arrow(1596, 2354, 1667, 2354, PURPLE, 2)
arrow(1971, 2354, 2042, 2354, PURPLE, 2)
text(1835, 2400, "One future time: dots are centers; the filled area includes the car body.",
     25, GRAY, ha="center")
heading(1280, 2444, "4. Check and execute", GREEN, 32)
y = para(1280, 2485,
    "Enclose adjacent rectangles and add bounded travel between times. "
    "Check ego and traffic at matching times; execute 0.2 s and repeat.",
    1110, size=27, leading=32)
check_bottom(y, 2551, "continuous occupancy")

# Results: genuine MuJoCo frames and data-derived counts.
section(2575, 3425, "MuJoCo results")
heading(116, 2602, "Three driving tasks; three held-out tests per task")
text(116, 2654,
     "Cyan: ego; amber/purple: traffic; lines: ego plan. Simulation frames from the first test of each task.",
     24, GRAY)
labels = [("intersection", "Intersection", "Yield to crossing traffic"),
          ("lane_change", "Lane change", "Merge around a stopped car"),
          ("overtaking", "Overtaking", "Pass and return to our lane")]
for i, (kind, name, task) in enumerate(labels):
    x = 116 + i * 776
    text(x + 350, 2689, name, 35, NAVY, "bold", ha="center")
    image(x, 2738, 720, 320, ROOT / f"slides/assets/maneuvers/{kind}-code-as-world.jpg",
          crop=(0, 180, 960, 607))
    text(x + 360, 3071, task, 29, NAVY, ha="center")
    reached = sum(r["goal"] for r in rows if r["kind"] == kind and r["controller"] == "code-as-world")
    text(x + 360, 3116, f"VLM + Gatekeeper: {reached}/3 goals", 29, TEAL, "bold", ha="center")

tx, ty = 116, 3185
rect(tx, ty, 1100, 46, "#eef2f5")
text(tx + 12, ty + 6, "Controller", 26, NAVY, "bold", SANS)
for x, label in ((870, "Goals"), (1025, "Collisions")):
    text(x, ty + 6, label, 26, NAVY, "bold", SANS, ha="center")
for i, (key, label) in enumerate((("code-as-world", "VLM + conformal + Gatekeeper"),
                                 ("constant-velocity", "Constant velocity + conformal + Gatekeeper"),
                                 ("nominal", "Nominal driving (no safety filter)"))):
    yy = ty + 53 + i * 44
    text(tx + 12, yy, label, 24, INK, family=SANS)
    text(870, yy, f"{counts[key]['goals']}/9", 27, NAVY, "bold", SANS, ha="center")
    text(1025, yy, str(counts[key]["collisions"]), 27, NAVY, "bold", SANS, ha="center")
    line(tx, yy + 37, tx + 1100, yy + 37, LIGHT, 1)
y = para(116, 3372,
    "Per predictor/task: 4 training, 19 calibration, 3 test episodes.\n"
    "Observation and forecast grid: 0.2 s; forecast horizon: 8 s.",
    1110, size=23, leading=26)
check_bottom(y, 3425, "result table")
y = para(1280, 3183,
    "Both calibrated controllers: 9/9 covered episodes and no lost checked continuation. "
    "VLM failures: one stopped lane-change deadlock; one pass without returning before timeout.\n"
    "Constant-speed traffic favors the velocity baseline. These nine tests "
    "do not establish a safety rate or a VLM advantage.", 1110, size=28, leading=35)
check_bottom(y, 3405, "results interpretation")

# Reserved CARLA evaluation area, with no invented numbers or simulator images.
section(3435, 3785, "CARLA - planned")
heading(116, 3461, "CARLA integration and evaluation")
y = para(116, 3524,
    "Connect camera images and traffic measurements to the same prediction "
    "and control interface. Recalibrate on separate CARLA episodes; "
    "repeat the three maneuvers with braking and reactive traffic.\n"
    "Measure goal completion, collisions, occupancy coverage, and latency. "
    "Run prediction asynchronously and account for forecast age.",
    1060, size=29, leading=37)
check_bottom(y, 3769, "CARLA plan")
rect(1280, 3470, 1110, 170, "#fafbfd", "#aebac3", 2, linestyle=(0, (6, 5)))
text(1835, 3504, "Reserved for CARLA results", 37, NAVY, "bold", ha="center")
text(1835, 3565, "Scene + occupancy figure  |  comparison across controllers", 25, GRAY, ha="center")
text(1835, 3600, "Integration and evaluation are pending.", 25, GRAY, ha="center")
y = para(1280, 3664,
    f"Current timing: VLM {latency:.2f} s/call ({len(fresh)} GPU calls, RTX 4060 Laptop); "
    f"candidate verification {verification_ms:.2f} ms/check (CPU replay). "
    "MuJoCo pauses during VLM inference; this is not real-time operation.",
    1110, size=27, leading=34)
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
font_css = []
for family in (SERIF, SANS):
    for weight in ("normal", "bold"):
        for style in ("normal", "italic"):
            font = Path(findfont(FontProperties(family=family, weight=weight, style=style)))
            encoded = base64.b64encode(font.read_bytes()).decode()
            font_css.append(f"@font-face{{font-family:'{family}';font-weight:{weight};font-style:{style};"
                            f"src:url(data:font/ttf;base64,{encoded}) format('truetype');}}")
svg = svg.replace("<defs>", '<defs><style type="text/css">' + "".join(font_css) + "</style>", 1)
svg_path.write_text(svg)
fig.savefig(HERE / "review/poster-preview.png", dpi=46)
manifest = {
    "size_inches": [34, 56], "pdf_points": [2448, 4032],
    "reference": "Eclares_Poster_ICRA_2024_Final.pdf",
    "results_source": "data/maneuvers/summary.json", "counts": counts,
    "fresh_vlm_calls": len(fresh), "mean_vlm_seconds": latency,
    "mean_candidate_check_ms": verification_ms,
    "carla_status": "planned; no CARLA results reported",
    "scope": "PSS event-to-occupancy pipeline with Gatekeeper, not the PSS backup-CBF filter",
}
(OUT / "poster-evidence.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
