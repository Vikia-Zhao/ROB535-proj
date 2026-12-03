"""Build editable SVG teaching diagrams for the Quarto presentation.

Run with uv run scripts/build_explanation_figures.py. Diagrams are schematic,
except the calibration scores read from the recorded data/code-as-world.npz.
"""
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
from html import escape
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "slides/assets/diagrams"
OUT.mkdir(parents=True, exist_ok=True)
NAVY, BLUE, GREEN, RED, GOLD, GRAY = "#00274c", "#1679ad", "#237b63", "#b94636", "#ffcb05", "#667681"


def text(x, y, label, size=27, color=NAVY, weight=400, anchor="start"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(label)}</text>'


def line(x1, y1, x2, y2, color=NAVY, width=3, dash="", arrow=False):
    return f'<path d="M{x1},{y1} L{x2},{y2}" fill="none" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"'+ (' marker-end="url(#arrow)"' if arrow else '') + '/>'


def rect(x, y, w, h, fill="white", stroke=NAVY, radius=4, width=2):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="{width}"/>'


def dot(x, y, color=BLUE, radius=8):
    return f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"/>'


def box(x, y, w, h, title, lines=(), fill="#f1f5f8", line_size=24):
    s = rect(x, y, w, h, fill)
    s += text(x+w/2, y+38, title, 28, weight=700, anchor="middle")
    for k, label in enumerate(lines):
        s += text(x+w/2, y+76+31*k, label, line_size, anchor="middle")
    return s


def save(name, content, height=450, title=""):
    (OUT / f"{name}.svg").write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1400 {height}" role="img" aria-label="{escape(title)}">'
        f'<title>{escape(title)}</title><defs><marker id="arrow" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 Z" fill="{NAVY}"/></marker></defs>'
        '<g font-family="Arial, Helvetica, sans-serif">'+content+'</g></svg>')


# A crosswalk encounter. No road or vehicle dimensions are needed to explain it.
s = rect(0, 90, 1400, 250, "#eef2f5", "none")
s += line(0, 211, 1400, 211, "#a6b2bb", 3, "24 20")
for x in range(1020, 1185, 34):
    s += rect(x, 92, 19, 246, "white", "none", 0)
for x, y, color, label, label_y in [(165, 250, NAVY, "Our car (ego)", 390), (630, 250, BLUE, "Lead car", 390), (1190, 125, GRAY, "Oncoming car", 65)]:
    s += rect(x, y, 150, 62, color, color, 12)
    s += rect(x+48, y+8, 57, 46, "#c7dae6", "none", 5)
    s += text(x+75, label_y, label, 27, weight=700, anchor="middle")
s += line(335, 281, 510, 281, NAVY, 4, arrow=True)
s += dot(1107, 404, RED, 15)+line(1107, 424, 1107, 455, RED, 7)
s += line(1107, 435, 1084, 453, RED, 6)+line(1107, 435, 1130, 453, RED, 6)
s += line(1107, 385, 1107, 315, RED, 3, "7 5", True)
s += text(960, 495, "Pedestrian may cross", 27, RED, 700)
s += text(770, 40, "Will the lead car brake?", 31, weight=700)
s += line(850, 55, 718, 233, GRAY, 2, "7 6")
save("scenario", s, 530, "Our car follows a lead car toward a pedestrian who may cross")

# First method slide: inputs and outputs explicitly named on the arrows.
s = box(20, 85, 220, 135, "Measurements", ["Image + road + history", "Positions + velocities"], line_size=20)
s += box(320, 85, 220, 135, "VLM", ["Predict traffic", "events"])
s += box(620, 85, 220, 135, "Motion models", ["Predict actor", "positions"])
s += box(950, 85, 260, 135, "Conformal bounds", ["Add calibrated", "prediction error"], "#e8f3ef")
s += line(240, 150, 320, 150, arrow=True)+line(540, 150, 620, 150, arrow=True)+line(840, 150, 950, 150, arrow=True)
s += text(580, 55, "Event parameters", 22, anchor="middle")+text(895, 55, "Future paths", 22, anchor="middle")
s += f'<path d="M130,220 V245 H730 V220" fill="none" stroke="{GRAY}" stroke-width="2" marker-end="url(#arrow)"/>'
s += text(420, 280, "Current positions and velocities", 22, GRAY, anchor="middle")
s += text(1080, 30, "Saved offline calibration", 24, GREEN, 700, "middle")+line(1080, 42, 1080, 85, GREEN, 2, "7 5", True)
s += box(20, 325, 220, 135, "Ego state", ["Our position", "and speed"])
s += box(320, 325, 280, 135, "Proposed ego plan", ["Drive, brake", "then wait"])
s += box(770, 325, 300, 135, "Gatekeeper", ["Check the whole plan", "Accept or retain"], "#fff5cb")
s += box(1180, 325, 200, 135, "Command", ["Accelerate", "or brake"])
s += line(240, 390, 320, 390, arrow=True)+line(600, 390, 770, 390, arrow=True)+line(1070, 390, 1180, 390, arrow=True)
s += f'<path d="M1080,220 V270 H920 V325" fill="none" stroke="{NAVY}" stroke-width="3" marker-end="url(#arrow)"/>'
s += text(720, 265, "Regions others may occupy", 25, GREEN, 700)
s += f'<path d="M1280,460 V530 H5 V150 H20" fill="none" stroke="{GRAY}" stroke-width="2.5" marker-end="url(#arrow)"/>'
s += text(680, 515, "MuJoCo executes the command. New measurements repeat the loop.", 24, GRAY, anchor="middle")
save("method", s, 565, "Block diagram from scene measurements through VLM, motion models, conformal bounds and Gatekeeper to acceleration")

# Three event-dependent paths. Colors distinguish variants, not probability weights.
s = text(40, 35, "One event estimate", 30, weight=700)
s += box(25, 105, 335, 180, "Pedestrian will cross", ["Entry now", "Walking speed 1.2 m/s", "Possible pause 1.2 s"])
s += line(370, 200, 485, 200, arrow=True)
s += text(1180, 15, "Progress over time (schematic)", 21, GRAY, anchor="middle")
for y, color, name, detail in [(75, BLUE, "Early", "Cross sooner and faster"), (210, GREEN, "Central", "Use the central timing and speed"), (345, "#92722d", "Late / paused", "Cross later, slower, with a pause")]:
    s += text(525, y, name, 29, color, 700)+text(525, y+37, detail, 25)
    offsets = {"Early": [40, 20, 0, -20, -40], "Central": [40, 40, 20, 0, -20], "Late / paused": [40, 40, 20, 20, 0]}[name]
    coordinates = list(zip([1000, 1090, 1180, 1270, 1360], [y+offset for offset in offsets]))
    s += line(990, y+50, 1370, y+50, GRAY, 1)+line(990, y+50, 990, y-45, GRAY, 1)
    points = ' '.join(f'{xx},{yy}' for xx, yy in coordinates)
    s += f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="5"/>'
    for xx, yy in coordinates: s += dot(xx,yy,color,6)
s += text(700, 465, "Each variant also predicts how the lead car brakes and resumes.", 30, weight=700, anchor="middle")
save("traffic-futures", s, 510, "Fixed motion models form three traffic futures from one VLM answer")

# Region construction, at one future time.
s = text(40, 45, "At one future time", 30, weight=700)
s += rect(90, 90, 550, 300, "#e3f0eb", GREEN, 3)
s += rect(245, 190, 210, 100, "#d7eaf4", BLUE, 8)
s += dot(350, 240, NAVY, 10)
for x,y in [(290,215),(350,240),(410,265)]: s+=dot(x,y,BLUE,9)
s += text(365, 430, "Region the actor may occupy", 29, GREEN, 700, "middle")
for y, title, detail in [(130, "Physical body", "The actor takes up space"),(245,"Forecast spread", "The three paths disagree"),(360,"Calibrated error", "Past forecast errors enlarge the region")]:
    s += text(755,y,title,31,weight=700)+text(755,y+42,detail,27)
save("occupied-region",s,470,"Actor body, spread among forecasts and calibrated prediction error form an occupied region")

# A decision as a descending search over nominal-driving durations.
s = text(20, 40, "Try longer driving first", 31, weight=700)
for y, width, accepted in [(90,700,False),(235,280,True)]:
    s += rect(20,y,width,65,BLUE,BLUE,0)+rect(20+width,y,300,65,GREEN,GREEN,0)+rect(320+width,y,1080-width-300,65,"#a6b2bb","#a6b2bb",0)
    s += text(30,y+110,"Drive",25,BLUE,700)+text(40+width,y+110,"Brake",25,GREEN,700)+text(350+width,y+110,"Wait",25,GRAY,700)
    s += text(1150,y+45,"Accept" if accepted else "Reject",35,GREEN if accepted else RED,700)
s += rect(790,65,140,110,"none",RED,2,4)+text(860,55,"Conflict",23,RED,700,"middle")
s += text(700,430,"Accept the first plan whose motion and final stop pass every check.",30,weight=700,anchor="middle")
save("candidate-search",s,470,"Gatekeeper shortens nominal driving until a complete stopping plan passes")

# Real calibration scores, loaded directly from the implementation artifact.
with np.load(ROOT / "data/code-as-world.npz") as data:
    import json
    metadata = json.loads(str(data["metadata"]))
    scores = np.asarray(metadata["scores"])
    q = float(data["q"])
s = text(35,40,"Learned predictor: one score per calibration episode",30,weight=700)
for i,value in enumerate(scores):
    x,h=60+i*65,float(value)*17
    s += rect(x,350-h,35,h,RED if value==q else BLUE,"none",0)
s += line(45,350,1330,350,GRAY,2)
s += text(240,410,"18 scores: 1.11–1.74",29,BLUE,700)+text(1035,52,f"Largest score: {q:.2f}",29,RED,700,"middle")
s += text(700,465,"With 19 calibration episodes, the 95% quantile selects this maximum.",29,weight=700,anchor="middle")
save("calibration-outlier",s,505,"Actual learned calibration scores with one outlier setting the conformal multiplier")
print(f"Built SVG diagrams in {OUT}")
