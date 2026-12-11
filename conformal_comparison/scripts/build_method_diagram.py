"""Build the proposal's editable method diagram without a graphics dependency."""

import re
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

pdf = None
if "--pdf" in sys.argv:
    from reportlab.lib.colors import HexColor
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.pdfgen import canvas

    font_dir = Path("/usr/share/fonts/truetype/liberation")
    pdfmetrics.registerFont(TTFont("DiagramSans", str(font_dir / "LiberationSans-Regular.ttf")))
    pdfmetrics.registerFont(TTFont("DiagramSans-Bold", str(font_dir / "LiberationSans-Bold.ttf")))

    pdf = canvas.Canvas(str(OUT / "method_block_diagram.pdf"), pagesize=(940, 560))
    pdf.setTitle("VLM-guided predictive safety method diagram")
    pdf.setAuthor("ROB 535 Team 13")
    pdf.setSubject("Observation, prediction, Gatekeeper safety checking and vehicle control")
    pdf.scale(0.5, 0.5)

svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="1880" height="1120" '
    'viewBox="0 0 1880 1120" role="img" aria-labelledby="title desc">',
    '<title id="title">VLM-guided predictive safety for autonomous driving</title>',
    '<desc id="desc">Traffic observations enter Code-as-World, which estimates behavior. '
    "Motion models predict paths. Conformal prediction uses errors from separate calibration "
    "runs to construct possible occupied areas. Gatekeeper checks the ego driving plan and "
    "stopping backup against these areas, then sends a checked plan to the vehicle controller. "
    "Steering, throttle and brake act on the simulator. New observations and ego state close "
    "the loop. MuJoCo is the first validation platform; CARLA integration follows.</desc>",
    '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
    'markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
    '<path d="M 0 0 L 10 5 L 0 10 z" fill="#536677"/></marker></defs>',
    '<rect width="1880" height="1120" fill="#ffffff"/>',
    '<g font-family="Arial, Helvetica, sans-serif" fill="#172B3A">',
]


def text(x, y, lines, size=23, weight=400, anchor="middle", color="#172B3A", gap=30):
    for i, line in enumerate(lines):
        svg.append(
            f'<text x="{x}" y="{y + i * gap}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}" fill="{color}">'
            f"{escape(line)}</text>"
        )
        if pdf:
            pdf.setFillColor(HexColor(color))
            pdf.setFont("DiagramSans-Bold" if weight == 700 else "DiagramSans", size)
            draw = {
                "middle": pdf.drawCentredString,
                "start": pdf.drawString,
                "end": pdf.drawRightString,
            }[anchor]
            draw(x, 1120 - y - i * gap, line)


def box(
    x,
    y,
    w,
    h,
    title,
    lines,
    fill="#F1F4F6",
    stroke="#BAC6CF",
    dashed=False,
    title_size=25,
    body_size=22,
    body_y=None,
):
    dash = ' stroke-dasharray="8 6"' if dashed else ""
    svg.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="2"{dash}/>'
    )
    if pdf:
        pdf.setFillColor(HexColor(fill))
        pdf.setStrokeColor(HexColor(stroke))
        pdf.setLineWidth(2)
        pdf.setDash([8, 6] if dashed else [])
        pdf.roundRect(x, 1120 - y - h, w, h, 12, fill=1, stroke=1)
        pdf.setDash([])
    text(x + w / 2, y + 39, [title], size=title_size, weight=700)
    text(x + w / 2, y + (body_y or 79), lines, size=body_size, gap=29)


def path(d, dashed=False):
    dash = ' stroke-dasharray="8 6"' if dashed else ""
    svg.append(
        f'<path d="{d}" fill="none" stroke="#536677" stroke-width="2.5" '
        f'stroke-linejoin="round" stroke-linecap="round" marker-end="url(#arrow)"{dash}/>'
    )
    if pdf:
        tokens = re.findall(r"[MHV]|-?\d+(?:\.\d+)?", d)
        vertices = []
        i = 0
        x = y = 0
        while i < len(tokens):
            cmd = tokens[i]
            if cmd == "M":
                x, y = float(tokens[i + 1]), float(tokens[i + 2])
                i += 3
            elif cmd == "H":
                x = float(tokens[i + 1])
                i += 2
            elif cmd == "V":
                y = float(tokens[i + 1])
                i += 2
            else:
                raise ValueError(f"Unsupported path command: {cmd}")
            vertices.append((x, 1120 - y))
        route = pdf.beginPath()
        route.moveTo(*vertices[0])
        for point in vertices[1:]:
            route.lineTo(*point)
        pdf.setStrokeColor(HexColor("#536677"))
        pdf.setLineWidth(2.5)
        pdf.setLineCap(1)
        pdf.setLineJoin(1)
        pdf.setDash([8, 6] if dashed else [])
        pdf.drawPath(route)
        pdf.setDash([])
        x, y = vertices[-1]
        dx, dy = x - vertices[-2][0], y - vertices[-2][1]
        length = (dx * dx + dy * dy) ** 0.5
        dx, dy = dx / length, dy / length
        arrow = pdf.beginPath()
        arrow.moveTo(x, y)
        arrow.lineTo(x - 18 * dx + 8 * dy, y - 18 * dy - 8 * dx)
        arrow.lineTo(x - 18 * dx - 8 * dy, y - 18 * dy + 8 * dx)
        arrow.close()
        pdf.setFillColor(HexColor("#536677"))
        pdf.drawPath(arrow, fill=1, stroke=0)


text(80, 70, ["VLM-guided predictive safety"], size=38, weight=700, anchor="start")
text(
    80,
    112,
    ["Inputs, predictions, safety check and vehicle control"],
    size=25,
    anchor="start",
    color="#536677",
)
text(80, 197, ["1  Predict surrounding traffic"], size=27, weight=700, anchor="start")
text(80, 552, ["2  Check and select a driving plan"], size=27, weight=700, anchor="start")
text(80, 904, ["3  Apply control and observe again"], size=27, weight=700, anchor="start")

# Prediction branch.
box(
    80,
    235,
    270,
    150,
    "Traffic observations",
    ["Camera image", "Recent object motion"],
    title_size=24,
)
box(
    500,
    235,
    300,
    150,
    "Code-as-World VLM",
    ["Estimate behavior", "and timing"],
    fill="#ECF5FA",
    stroke="#91B8CB",
)
box(
    920,
    235,
    300,
    150,
    "Motion models",
    ["Convert behavior into", "future motion"],
    fill="#ECF5FA",
    stroke="#91B8CB",
)
box(
    1340,
    235,
    340,
    150,
    "Conformal prediction",
    ["Add uncertainty bounds", "to the predicted paths"],
    fill="#ECF5FA",
    stroke="#91B8CB",
)
path("M 350 310 H 500")
text(425, 293, ["Observations"], size=20)
path("M 800 310 H 920")
text(860, 265, ["Behavior", "estimates"], size=20, gap=24)
path("M 1220 310 H 1340")
text(1280, 265, ["Future", "paths"], size=20, gap=24)
path("M 215 385 V 449 H 1070 V 385")
text(640, 434, ["Current positions and speeds"], size=22)

# Calibration is a separate, earlier operation, not future information online.
box(
    1340,
    58,
    340,
    112,
    "Calibration runs",
    ["Past prediction errors", "(before testing)"],
    dashed=True,
    fill="#FFFFFF",
    title_size=24,
    body_size=20,
    body_y=68,
)
path("M 1510 170 V 235", dashed=True)

# Occupancy output enters the safety filter from above.
path("M 1510 385 V 474 H 1190 V 600")
text(1335, 430, ["Possible occupied areas", "over the next few seconds"], size=22, gap=27)

# Ego planning branch.
box(
    80,
    600,
    270,
    180,
    "Ego state + goal",
    ["Position and speed", "Route to follow"],
    title_size=24,
    body_y=88,
)
box(500, 600, 300, 180, "Driving plan", ["Proposed ego motion", "+ stopping backup"], body_y=88)
box(
    1000,
    600,
    380,
    180,
    "Gatekeeper",
    ["Check the plan and backup.", "Use a new valid plan, or", "keep the previous valid plan."],
    fill="#E8F4ED",
    stroke="#79AA91",
    title_size=29,
    body_size=22,
    body_y=84,
)
box(
    1500,
    600,
    300,
    180,
    "Vehicle controller",
    ["Turn the checked plan", "into vehicle commands"],
    title_size=24,
    body_y=88,
)
path("M 350 690 H 500")
path("M 800 690 H 1000")
text(900, 645, ["Plan +", "stopping backup"], size=20, gap=25)
path("M 1380 690 H 1500")
text(1440, 646, ["Checked", "plan"], size=20, gap=25)

# The simulator closes the feedback loop. It is one platform at a time.
box(
    940,
    946,
    860,
    104,
    "Vehicle in simulation",
    ["MuJoCo validation first  |  CARLA integration next"],
    title_size=26,
    body_size=23,
    body_y=77,
)
path("M 1650 780 V 946")
text(1624, 852, ["Vehicle commands"], size=22, anchor="end", gap=28)
path("M 940 998 H 40 V 310 H 80")
path("M 40 690 H 80")
text(490, 977, ["New camera image, motion history and ego state"], size=22)
svg.append("</g></svg>")

output = OUT / "method_block_diagram.svg"
output.write_text("\n".join(svg))
print(output)
if pdf:
    pdf.showPage()
    pdf.save()
    print(OUT / "method_block_diagram.pdf")
