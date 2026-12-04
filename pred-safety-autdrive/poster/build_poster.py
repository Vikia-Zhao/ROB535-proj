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
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch, Rectangle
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


def road(x, y, w, h=150):
    rect(x, y, w, h, "#f0f3f5")
    line(x, y + h / 2, x + w, y + h / 2, "#b0bcc5", 2, "--")
    line(x, y, x + w, y, "#b0bcc5", 1)
    line(x, y + h, x + w, y + h, "#b0bcc5", 1)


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

# Gatekeeper definitions precede the illustration and the decision rule.
section(940, 2080, "Preliminaries")
heading(116, 966, "Gatekeeper [2]")
text(116, 1025, r"$\dot{x}=f(x,u),\quad u\in\mathcal{U}$", 35, NAVY)
para(116, 1076,
     "x: our car's position, heading and speed; u: acceleration and steering. "
     "f: bicycle dynamics; U: allowed inputs. S(t): road states whose car body "
     "avoids predicted traffic occupancy at time t.",
     1090, size=28, leading=35)
text(116, 1190, r"Nominal policy $\pi_N$", 31, BLUE, "bold")
text(116, 1234, "Tracks the intended driving maneuver; safety is not assumed.", 28)
text(116, 1270, r"Backup policy $\pi_B$", 31, GREEN, "bold")
text(116, 1314, "A prescribed recovery that reaches and remains in a backup set.", 28)
text(116, 1354, r"Backup set $\mathcal{B}(t)$: states kept safe by $\pi_B$", 31, GREEN, "bold")
text(665, 1397, r"$\mathcal{B}(t)\subseteq\mathcal{S}(t),\quad x(t)\in\mathcal{B}(t)$", 34, NAVY, ha="center")
text(665, 1444, r"$\Longrightarrow\ x_B(s)\in\mathcal{B}(s),\ u_B(s)\in\mathcal{U}\quad\forall s\geq t$", 32, NAVY, ha="center")
text(116, 1491, r"$x_B,u_B$: state and input when the backup policy is applied.", 26)
text(116, 1527, "Example: zero speed in a lane region that stays clear of traffic.", 26)
text(116, 1563, r"Candidate $x^\tau$: simulate nominal, then backup", 31, NAVY, "bold")
text(130, 1610, r"$u^\tau(s)=\pi_N(s,x^\tau(s))\quad t\leq s<t+\tau$", 31, BLUE)
text(130, 1655, r"$u^\tau(s)=\pi_B(s,x^\tau(s))\quad t+\tau\leq s\leq t+T$", 31, GREEN)
text(116, 1702, r"$x^\tau(t)=x(t)$; $\tau$: switch delay; $T$: verification horizon.", 26)

# Small time-position schematic; B is a set of terminal STATES, not a green area.
gx, gy, gw = 175, 1747, 960
arrow(gx, gy + 155, gx + gw, gy + 155, GRAY, 1.5)
arrow(gx, gy + 155, gx, gy - 15, GRAY, 1.5)
rect(gx + 645, gy, 290, 50, "#eadff0", PURPLE, 1.5, hatch="//")
text(gx + 650, gy - 33, "Traffic occupancy", 23, PURPLE, family=SANS)
line(gx + 15, gy + 142, gx + 885, gy - 5, BLUE, 3, "--")
for px, py, target, color, label in (
    (gx + 220, gy + 107, gy + 88, GRAY, r"$\tau_1$"),
    (gx + 385, gy + 79, gy + 62, GREEN, r"$\tau_2$"),
    (gx + 570, gy + 48, gy + 24, RED, r"$\tau_3$"),
):
    curve([(px, py), (px + 100, py - 20), (px + 130, target), (px + 195, target)], color, 3)
    line(px + 195, target, gx + 925, target, color, 3)
    ax.scatter([px], [py], s=32, color=color, zorder=5)
    text(px - 12, py + 15, label, 25, color)
text(gx + 940, gy + 14, "reject", 22, RED)
text(gx + 940, gy + 53, "commit", 22, GREEN)
text(gx + 940, gy + 89, "valid", 22, GRAY)
text(gx - 32, gy + 4, "position", 21, GRAY, rotation=90)
text(gx, gy + 163, "future time →", 22, GRAY)
text(gx + 360, gy + 163, r"Flat valid tails: stopped states in $\mathcal{B}$ (schematic).", 22, GREEN)

# Verification and commitment are distinct: a rejected candidate is never executed.
text(116, 1950, r"Check $x^\tau(s)\in\mathcal{S}(s),\ u^\tau(s)\in\mathcal{U}\quad\forall s\in[t,t+T]$", 27)
text(116, 1985, r"and terminal state $x^\tau(t+T)\in\mathcal{B}(t+T)$.", 27)
text(116, 2018, r"Committed: $x^{\mathrm{com}}=x^{\tau^\star}$; $\tau^\star$ is the latest tested passing switch.", 27, GREEN, "bold")
text(116, 2050, "If none passes, retain the previous commitment while valid.", 25)

# Conformal: three actions and one coverage statement, no dense index paragraph.
heading(1280, 966, "Conformal prediction [3]")
text(1280, 1026, "Choose the prediction region from held-out errors.", 30, NAVY)
heading(1280, 1090, "1. Measure prediction errors", PURPLE, 33)
text(1835, 1144, r"$R_i=\max_{a\in\mathcal{I}}\left\|(p_{i,a}-\mu_{i,a})/\sigma_a\right\|_2$", 37, NAVY, ha="center")
y = para(1280, 1210,
    "One score R per calibration episode i. p is the observed position; μ is the "
    "predicted position. The index set I covers cars, forecast issue times and future steps.",
    1110, size=28, leading=35)
y = para(1280, y + 5,
    "σ: positive coordinate error scales fixed using training data. Divide each "
    "coordinate by its scale; take Euclidean length, then the largest error.",
    1110, size=27, leading=34)
check_bottom(y, 1410, "conformal scores")
heading(1280, 1422, "2. Select a calibration threshold", PURPLE, 33)
text(1835, 1474, r"$q=R_{(k)},\qquad k=\lceil(n+1)(1-\alpha)\rceil$", 36, NAVY, ha="center")
text(1280, 1525, "Sort n scores. α is the chosen miscoverage level.", 28)
text(1280, 1564, "Here: n = 19, α = 0.05 → k = 19 (largest score).", 28)
# Sorted-score graphic is schematic, not an invented calibration measurement.
for i in range(19):
    xx = 1330 + i * 47
    height = 18 + i * 2 + (i / 18) ** 4 * 24
    line(xx, 1680, xx, 1680 - height, PURPLE if i == 18 else "#aeb9c4", 9)
line(1310, 1680, 2250, 1680, LIGHT, 2)
text(1320, 1692, "smaller errors", 24, GRAY)
text(1780, 1692, "(illustration)", 23, GRAY, ha="center")
text(2190, 1597, "q", 30, PURPLE, "bold", ha="center")
text(2250, 1692, "larger errors", 24, GRAY, ha="right")
heading(1280, 1740, "3. Enlarge each predicted position", PURPLE, 33)
text(1835, 1795, r"$C_{\alpha,a}=\mu_a+[-q\sigma_a,\ q\sigma_a]$", 37, NAVY, ha="center")
text(1280, 1848, "C is a rectangle of possible car centers, not the car body.", 28)
text(1835, 1898, r"$\Pr\{p_{\mathrm{new},a}\in C_{\alpha,a}\ \mathrm{for\ all}\ a\in\mathcal{I}\}\geq1-\alpha$", 32, NAVY, ha="center")
y = para(1280, 1952,
    "Requires a frozen predictor and exchangeable episodes: reordering "
    "calibration/test episodes does not change their joint distribution. "
    "The 95% bound covers sampled positions, not collision risk.",
    1110, size=27, leading=34)
check_bottom(y, 2070, "conformal coverage")

# Five illustrated steps with explicit inputs and outputs; same reading order as arrows.
section(2100, 2840, "Method")
heading(116, 2125, "From observations to an executed driving command")
text(116, 2182, "Traffic prediction follows Predictive Semantic Safety [1]; Gatekeeper verifies our car. Panels 3-5 are illustrations.", 28, NAVY)
pxs = [116, 579, 1042, 1505, 1968]
pw, py, ph = 424, 2240, 482
for i, (x, title, fill) in enumerate(zip(pxs,
    ["Observe", "Predict behavior", "Predict positions", "Build occupancy", "Verify and execute"],
    ["#f3f5f7", "#eaf5fa", "#eaf5fa", "#f3edf7", "#eef5ee"], strict=True)):
    rect(x, py, pw, ph, fill, "#b6c2cc", 1.4)
    text(x + 16, py + 18, f"{i+1}. {title}", 29, NAVY, "bold", SANS)
    if i < 4:
        arrow(x + pw + 3, py + 235, pxs[i + 1] - 5, py + 235, NAVY, 2.5)
# 1: the image actually passed to the model in the archived lane-change run.
image(132, 2303, 392, 205, HERE / "assets/vlm-input-lane-change.png")
text(132, 2519, "Recorded VLM input image", 23, GRAY)
para(132, 2562, "Image + measured positions and velocities + recent history + known routes and speed bounds.",
     390, size=26, leading=33)
# 2: define both allowed actions before showing one actual response.
text(595, 2303, "Code-as-World-VL-4B [4]", 25, BLUE, "bold")
para(595, 2343, "continue: estimate continued speed.\nbrake: predict a slower speed.", 390, size=25, leading=33)
text(595, 2463, "Output for each traffic car:", 25, NAVY, "bold")
text(595, 2501, "action, target speed, delay", 25, INK)
rect(595, 2553, 390, 111, "white", "#bdd3df", 1)
text(610, 2565, "Recorded passing-car output:", 23, GRAY)
text(610, 2607, "continue  |  10.17 m/s  |  0 s", 24, BLUE, family=SANS)
text(595, 2682, "Delay = time until speed changes.", 22, GRAY)
# 3: multiple forecasts, clearly separated by horizon labels.
road(1058, 2320, 392, 160)
for hx, label in ((1092, "+1 s"), (1212, "+2 s"), (1352, "+3 s")):
    car(hx, 2390, "#c5dfec", 55, 27)
    text(hx + 27, 2345, label, 24, NAVY, family=SANS, ha="center")
text(1058, 2495, "Future positions, not controls", 24, BLUE, "bold")
para(1058, 2538,
     "Fixed motion code varies target speed and event delay to produce three forecasts along each route.",
     390, size=24, leading=30)
text(1058, 2658, r"$\mu$: mean position. $d$: maximum", 23, GRAY)
text(1058, 2687, "deviation in each coordinate.", 23, GRAY)
# 4: a single future time, physical body clearly inside a center-error expansion.
road(1521, 2320, 392, 160)
rect(1584, 2373, 265, 67, "#d6c2e4", PURPLE, 2)
car(1675, 2390, "#b17bd3", 76, 32)
text(1717, 2330, "At one future time", 23, PURPLE, ha="center")
text(1521, 2495, r"$r=d+q\sigma,\quad C=\mu+[-r,r]$", 26, NAVY)
text(1521, 2540, r"$O=(C\cap K)\oplus F$", 31, PURPLE)
para(1521, 2585, "C: possible centers; r: half-widths. K: centers allowed by route/speed limits. F: car body. ⊕ adds F at each center. O: occupied area.",
     390, size=23, leading=28)
# 5: no VLM judgment of safety; Gatekeeper checks candidates against these sets.
road(1984, 2320, 392, 160)
rect(2257, 2373, 105, 67, "#d6c2e4", PURPLE, 2)
car(2269, 2390, "#b17bd3", 70, 32)
car(2005, 2390, BLUE, 60, 28)
arrow(2075, 2405, 2290, 2405, RED, 2)
curve([(2075, 2405), (2125, 2405), (2135, 2448), (2205, 2448)], GREEN, 4)
text(2150, 2332, "reject", 24, RED)
text(2135, 2452, "backup", 23, GREEN)
para(1984, 2495, "Our car's state + policies + occupancy → test candidates and require entry into B.\nExecute the committed plan.",
     390, size=25, leading=32)
text(1984, 2675, "Output: acceleration, steering", 23, GREEN, "bold")
# Supplementary inputs and closed-loop timing, kept outside the main information flow.
text(1521, 2736, "↑ Calibration supplies q and σ", 23, PURPLE, family=SANS)
arrow(2370, 2768, 148, 2768, NAVY, 2)
text(1160, 2780, "Execute 0.2 s, observe again, and repeat. VLM events refresh every 8 s.", 26, NAVY, ha="center")
text(116, 2815, "Gatekeeper uses bicycle dynamics. Backup continuation assumes known traffic routes/speed bounds and no new cars; tracking margins are empirical.", 23, GRAY)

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
fig.savefig(HERE / "review/poster-preview.png", dpi=46)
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
    "illustrations": ["motivation", "Gatekeeper", "sorted calibration scores", "method panels 3-5"],
}
(OUT / "poster-evidence.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest, indent=2))
