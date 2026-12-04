"""Build docs/pipeline_guide.pdf: how to run the end-to-end pipeline + ELI5 + results.

    uv run --with reportlab python scripts/build_pipeline_pdf.py
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, Preformatted,
    SimpleDocTemplate, Spacer, Table, TableStyle,
)

FONTS = Path("/usr/share/fonts/truetype/dejavu")
pdfmetrics.registerFont(TTFont("DV", str(FONTS / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DV-B", str(FONTS / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DVM", str(FONTS / "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV", boldItalic="DV-B")

ss = getSampleStyleSheet()
ACCENT = colors.HexColor("#1f4e79")
body = ParagraphStyle("body", parent=ss["Normal"], fontName="DV", fontSize=10, leading=14,
                      spaceAfter=6)
small = ParagraphStyle("small", parent=body, fontSize=8.5, leading=11)
title = ParagraphStyle("title", parent=ss["Title"], fontName="DV-B", fontSize=20, leading=24,
                       textColor=ACCENT, spaceAfter=4)
subtitle = ParagraphStyle("subtitle", parent=body, alignment=TA_CENTER, textColor=colors.grey)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="DV-B", fontSize=15, leading=19,
                    textColor=ACCENT, spaceBefore=10, spaceAfter=6)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="DV-B", fontSize=12, leading=15,
                    textColor=ACCENT, spaceBefore=8, spaceAfter=4)
code = ParagraphStyle("code", parent=body, fontName="DVM", fontSize=8.3, leading=10.5,
                      backColor=colors.HexColor("#f3f5f8"), borderColor=colors.HexColor("#d0d7e2"),
                      borderWidth=0.5, borderPadding=6, spaceBefore=4, spaceAfter=10)
cell = ParagraphStyle("cell", parent=body, fontSize=8.5, leading=10.5, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="DV-B")


def P(text, style=body):
    return Paragraph(text, style)


def bullets(items, style=body):
    return ListFlowable(
        [ListItem(P(t, style), leftIndent=12) for t in items],
        bulletType="bullet", bulletFontName="DV", start="•", leftIndent=12,
    )


def table(rows, widths, header=True, highlight_row=None):
    data = [[P(c, cellb if (header and i == 0) else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c5ccd8")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe8f3")))
    if highlight_row is not None:
        style.append(("BACKGROUND", (0, highlight_row), (-1, highlight_row),
                      colors.HexColor("#fff4d6")))
    t.setStyle(TableStyle(style))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("DV", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(0.75 * inch, 0.5 * inch, "ROB535 Team 13 — VLM-guided predictive safety in CARLA")
    canvas.drawRightString(letter[0] - 0.75 * inch, 0.5 * inch, f"page {doc.page}")
    canvas.restoreState()


story = []
story += [
    P("VLM-Guided Predictive Safety in CARLA", title),
    P("End-to-end pipeline: how to run it, what it does, and first results", subtitle),
    Spacer(1, 10),
]

# ---------------------------------------------------------------- pipeline at a glance
story += [P("The pipeline at a glance", h1)]
story += [table([
    ["Step", "What happens", "Code"],
    ["1. Traffic observations", "CARLA renders a chase-camera video behind the ego car; actor positions are read back as noisy tracks.", "record.py, carla_env.py"],
    ["2. Code-as-World VLM", "Watches a 1.5 s labelled clip + the tracks and outputs per-agent behaviour JSON (yield/proceed, cross/pause/sidewalk/along/stand + timing).", "vlm.py, providers.py"],
    ["3. Motion models", "Turn each behaviour into 3 future paths (early / on time / late) over 5 s.", "motion.py"],
    ["4. Conformal prediction", "Inflate the paths into occupancy boxes sized from past prediction errors (90% target coverage).", "conformal.py"],
    ["5. Gatekeeper", "Checks 'drive normally, then brake to a stop' plans against the boxes; commits the longest safe one, else keeps the last safe plan or brakes.", "gatekeeper.py"],
    ["6. Vehicle controller", "PI speed control + pure-pursuit steering drive the physics car in CARLA; repeat every 0.2 s.", "controller.py, closed_loop.py"],
], [1.45 * inch, 3.85 * inch, 1.5 * inch])]

# ---------------------------------------------------------------- run it
story += [P("How to run it", h1),
          P("Everything is driven by one script in the project root "
            "(<font name='DVM'>~/Downloads/ROB535-proj-main/ROB535-proj-main</font>):")]
story += [Preformatted(
    "cd ~/Downloads/ROB535-proj-main/ROB535-proj-main\n\n"
    "# full run: record -> Code-as-World -> calibrate -> closed loop -> results table\n"
    "bash scripts/run_pipeline.sh\n\n"
    "# reuse existing recordings, try another prompt variant\n"
    "STAGES=\"vlm evaluate closed_loop summary\" VARIANT=json_raw bash scripts/run_pipeline.sh\n\n"
    "# quick check on 3 seeds without videos\n"
    "TEST_SEEDS=\"10000 10001 10002\" VIDEO=0 STAGES=\"closed_loop summary\" \\\n"
    "    bash scripts/run_pipeline.sh", code)]
story += [KeepTogether([P("Stages", h2), table([
    ["Stage", "What it does", "GPU uses"],
    ["record", "CARLA records every seed: camera clips at each 1 s issue time + all actor states", "CARLA"],
    ["vlm", "Code-as-World answers for every clip (cached, resumable)", "vLLM"],
    ["evaluate", "Motion models + conformal calibration + prediction metrics", "CPU only"],
    ["closed_loop", "Gatekeeper drives the ego in CARLA on the test seeds, plus baselines", "CARLA"],
    ["summary", "Writes results.md for the run", "–"],
], [1.1 * inch, 4.6 * inch, 1.1 * inch])])]
story += [KeepTogether([P("Settings (environment variables)", h2), table([
    ["Variable", "Default", "Meaning"],
    ["STAGES", "record vlm evaluate closed_loop summary", "which stages to run"],
    ["SPLIT", "all", "seeds to record/query: train | cal | test | all"],
    ["VARIANT", "json_annot", "prompt variant (json_annot, json_raw, json_annot_dense, code_annot)"],
    ["PREDICTORS", "cv semantic oracle vlm:$VARIANT", "predictors to calibrate"],
    ["CONTROLLERS", "nominal + PREDICTORS", "closed-loop runs (nominal = unfiltered baseline)"],
    ["TEST_SEEDS", "10000 … 10029", "closed-loop test episodes"],
    ["ALPHA", "0.1", "conformal miscoverage (0.1 = 90% coverage target)"],
    ["VIDEO", "1", "0 skips closed-loop videos (faster)"],
    ["RUN_DIR", "outputs/run_&lt;timestamp&gt;", "where this run's log, eval/, closed_loop/ and results.md go"],
], [1.15 * inch, 2.35 * inch, 3.3 * inch])])]
story += [Spacer(1, 6), bullets([
    "<b>GPU switching:</b> CARLA and the Code-as-World server cannot share the 16 GB GPU, so the "
    "script stops one before starting the other.",
    "<b>Resumable:</b> recordings and cached model answers that already exist are reused.",
    "<b>Time:</b> about 4 hours from scratch (≈2 h recording, 50 min inference, 15 min "
    "calibration, 70 min closed loop); about 2 hours with recordings already made.",
    "<b>Seeds:</b> train 1000–1039 (error scales), calibration 4000–4099 (threshold; 17 recorded "
    "so far), test 10000–10029.",
])]

# ---------------------------------------------------------------- results
story += [PageBreak(), P("First end-to-end results (30 test seeds, CARLA physics ego)", h1)]
story += [table([
    ["Controller", "Crashes", "Goals", "Time to goal", "Cert. lost", "Cover.", "Ped. err (m)", "Behav. acc."],
    ["Unfiltered driving", "28 / 30", "2 / 30", "11.9 s", "–", "–", "–", "–"],
    ["Gatekeeper + constant speed", "0", "30 / 30", "27.3 s", "5", "0.60", "0.18", "–"],
    ["Gatekeeper + hand-written rules", "0", "30 / 30", "26.5 s", "6", "0.83", "0.99", "93%"],
    ["Gatekeeper + Code-as-World", "0", "30 / 30", "30.1 s", "5", "0.93", "0.59", "69%"],
    ["Gatekeeper + perfect knowledge (upper bound)", "0", "30 / 30", "25.4 s", "3", "0.73", "0.17", "–"],
], [1.9 * inch, 0.78 * inch, 0.62 * inch, 0.72 * inch, 0.66 * inch, 0.6 * inch, 0.72 * inch, 0.7 * inch],
    highlight_row=4)]
story += [Spacer(1, 6), P("Coverage = share of test episodes where the real motion stayed inside the "
                          "predicted margins (target 0.9). Pedestrian error = average distance between "
                          "predicted and actual path.", small)]
story += [bullets([
    "<b>Gatekeeper removes collisions:</b> 28/30 crashes without it, 0 with every predictor.",
    "<b>Code-as-World</b> is the only predictor that meets the 0.9 coverage target, but it is the "
    "slowest to the goal: its crosswalk-pedestrian accuracy is only 49%, so its margins are wider.",
    "<b>Calibration uses 17 episodes</b> so far; the other coverage numbers are noisy as a result.",
    "<b>Certificate losses</b> appear only in CARLA (0 in the CPU simulation) and caused no "
    "collisions; likely speed-tracking drift of the physics car, not yet investigated.",
    "<b>Staged setup:</b> the closed loop replays the model's cached answers from the recording "
    "run (same traffic, slightly different ego camera view).",
])]

# ---------------------------------------------------------------- ELI5
story += [P("Explain it like I'm five", h1),
          P("Imagine teaching a robot car to drive down a street with people and other cars, and "
            "never crash.")]
eli5 = [
    ("Make pretend streets.", "CARLA is a driving video game. We build a street with a car ahead of "
     "us, a car coming the other way, a person by the crosswalk, and a few random people on the "
     "sidewalks. A camera rides behind our car, like the view in a racing game."),
    ("Ask a smart helper what everyone will do.", "Code-as-World is an AI that watches short videos. "
     "We show it 1.5 seconds of the street with labels on everyone and ask: \"Is the person going "
     "to cross? When? How fast? Will the car ahead stop?\" It answers like a sports commentator: "
     "\"P2 is going to cross in about a second.\""),
    ("Turn guesses into paths.", "The motion model turns each answer into drawings of where everyone "
     "will be over the next 5 seconds. It draws three versions (a bit early, on time, a bit late) "
     "because nobody is perfectly predictable."),
    ("Add a safety bubble.", "The helper is sometimes wrong. We check how wrong it was on past "
     "practice runs, then puff up each predicted path into a bubble big enough to have been right "
     "90% of the time. That is conformal prediction."),
    ("The bouncer: Gatekeeper.", "Before our car does anything, it proposes \"drive normally for 3 "
     "seconds, then slam the brakes and stop.\" The Gatekeeper checks that neither part ever "
     "touches anyone's bubble. If safe, go. If not, try a shorter drive before braking. If nothing "
     "is safe, stick with the last safe plan, or brake."),
    ("Drive and repeat.", "The controller presses the gas, brake and steering wheel to follow the "
     "approved plan. Every 0.2 seconds it looks again and repeats."),
]
for i, (head, text) in enumerate(eli5, 1):
    story.append(KeepTogether([P(f"<b>{i}. {head}</b> {text}")]))
story += [P("The scoreboard", h2),
          P("Without the bouncer, the car crashed in 28 of 30 streets. With it, it crashed in none "
            "and still got to the end every time. Right now the smart helper is not great at guessing "
            "whether the crosswalk person will cross (right about half the time), so its bubbles are "
            "bigger and the car waits longer than with perfect guesses: 30 s versus 25 s. Making the "
            "helper guess better is what we optimize next."),
          P("One catch: the game and the smart helper cannot both fit on the graphics card at once. "
            "So we record the streets first, ask the helper about the recordings, then drive using "
            "its saved answers.")]

out = Path("docs/pipeline_guide.pdf")
out.parent.mkdir(exist_ok=True)
doc = SimpleDocTemplate(str(out), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                        topMargin=0.7 * inch, bottomMargin=0.8 * inch,
                        title="VLM-Guided Predictive Safety in CARLA — pipeline guide",
                        author="ROB535 Team 13")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print(out.resolve())
