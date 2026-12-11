from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "ROB_535_Team_13_Revised_Proposal.docx"
OUT.parent.mkdir(parents=True, exist_ok=True)
(ROOT / "outputs/proposal-review").mkdir(parents=True, exist_ok=True)
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.top_margin = sec.bottom_margin = Inches(0.65)
sec.left_margin = sec.right_margin = Inches(0.72)
sec.footer_distance = Inches(0.3)

for style_name in ["Normal", "Title", "Subtitle", "Heading 1", "Heading 2"]:
    s = doc.styles[style_name]
    s.font.name = "Arial"
    s.font.color.rgb = RGBColor(0, 0, 0)
    s._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "Arial")
for style in doc.styles:
    for border in list(style._element.iter(qn("w:pBdr"))):
        border.getparent().remove(border)
normal = doc.styles["Normal"]
normal.font.size = Pt(11)
normal.paragraph_format.line_spacing = 1.02
normal.paragraph_format.space_after = Pt(5)
normal.paragraph_format.widow_control = True
title = doc.styles["Title"]
title.font.size = Pt(17)
title.font.bold = True
title.paragraph_format.space_after = Pt(5)
title.paragraph_format.keep_with_next = True
head = doc.styles["Heading 1"]
head.font.size = Pt(12)
head.font.bold = True
head.paragraph_format.space_before = Pt(9)
head.paragraph_format.space_after = Pt(4)
head.paragraph_format.keep_with_next = True


def p(text, bold_prefix=None):
    para = doc.add_paragraph()
    if bold_prefix:
        para.add_run(bold_prefix).bold = True
        para.add_run(text)
    else:
        para.add_run(text)
    return para


def h(text):
    doc.add_paragraph(text, "Heading 1")


doc.add_paragraph("Predictive Safety for Autonomous Driving", "Title")
p("ROB 535 Project Proposal | Team 13 | November 16, 2026")
names = p("Kaleb Ben Naveed, Madhumita Singh, Phillip Zacharoudis, Weijia Zhao")
names.paragraph_format.space_after = Pt(7)

h("Objective and scope")
p(
    "We will test whether Code-as-World predictions, calibrated for uncertainty and checked by Gatekeeper, reduce collisions while allowing the vehicle to complete its route. We are validating the method in MuJoCo first, then integrating it into CARLA for closed-loop evaluation."
)
p(
    "The experiment uses one straight two-way road: an ego vehicle follows a lead car toward a crosswalk at 43 m, a pedestrian crosses, pauses or stays on the sidewalk, and an oncoming car stays in its lane. The goal is to reach 82 m within 22 simulation seconds. We vary initial gaps, walking speed, entry time and lead-car braking. Lane changes, turns and general urban driving are outside scope."
)

h("Method from observation to vehicle command")
p(
    "A camera image, road geometry and recent actor positions and velocities enter the pretrained model. Its output is validated JSON describing pedestrian behavior, crossing delay, walking speed, pause duration and lead-car response. Three fixed Python traffic models turn these parameters into early, nominal and delayed motion predictions over five seconds. We refresh the model every four simulation seconds and recompute trajectories from updated tracks every 0.2 seconds. Generated Python is not executed.",
    "1  Predict motion. ",
)
p(
    "Following Predictive Semantic Safety, we fit error scales on development episodes, then use separate calibration episodes to select a finite-sample split-conformal threshold. Each episode contributes its largest normalized position error across all actors, forecast issue times and horizon samples. The threshold expands predicted positions into occupied regions, including actor size and hypothesis spread. The 95% target concerns joint sampled-position coverage under exchangeable episodes; it is not a collision-avoidance probability.",
    "2  Bound prediction error. ",
)
p(
    "Every 0.2 simulation seconds, Gatekeeper tests a nominal driving segment followed by full braking. It accepts the longest tested segment whose complete trajectory avoids occupied regions and stops outside the crosswalk corridor, behind the lead car. Checks include motion between samples and an empirical tracking-error margin. If no new plan passes, it retains the original timestamped plan only while valid; otherwise it records uncertified emergency braking. Continued waiting relies on the traffic assumptions below.",
    "3  Select a checked plan. ",
)
p(
    "MuJoCo currently provides vehicle physics and controlled observations for checking the pipeline. For CARLA, we will synchronize RGB frames and simulator-provided tracks, map them into the same road coordinates, and convert the selected plan into throttle, brake and lane-holding commands. A bicycle-model rollout and tracker will be checked against CARLA braking and tracking measurements. We will recalibrate on CARLA episodes rather than reuse MuJoCo thresholds.",
    "4  Integrate CARLA. ",
)
p(
    "We assume known actor geometry, simulator-provided tracks, fixed vehicle lanes, no reversing, no rear vehicle, crosswalk-only pedestrian road entry and pedestrians that do not turn back. A new object detector and unrestricted generated world programs are outside scope.",
    "Implementation boundary. ",
)

doc.add_page_break()
h("Feasibility and validation plan")
p(
    "The MuJoCo prototype runs the model on an RTX 4060 Laptop GPU. A fresh-cache profile measured approximately 4.1 seconds per model update and 5.25 GB peak allocated GPU memory. We will use synchronous CARLA ticks that pause during inference; real-time operation is outside scope. CARLA and the model must pass a joint GPU memory test. If memory is insufficient, we will reduce rendering load or use a model server on a separate GPU or machine, if available."
)
p(
    "Progress remains an open problem: the current learned predictor completed only one of five held-out MuJoCo trials, with no collisions. We will examine overly large prediction regions using development episodes, freeze any changes, then recalibrate and evaluate on new episodes. Stopping indefinitely counts as failure to complete the route."
)

h("Evaluation and completion criteria")
p(
    "We plan at least 20 development, 39 calibration and 40 held-out test episodes per simulator, with disjoint seeds. On matched test scenarios, we will compare the same nominal planner under four configurations: no filter; a time-to-collision shield that brakes when constant-velocity motion predicts overlap within two seconds; Gatekeeper with calibrated constant-velocity prediction; and Gatekeeper with the Code-as-World predictor. True future trajectories are used only for offline fitting, calibration, scoring and diagnostics."
)
p(
    "We will report collision and route-completion rates, minimum clearance, distance and time to goal, braking intervention duration, occupied-region size, episode coverage with binomial confidence intervals, and mean/95th-percentile module latency. The desired operating result is zero collisions and at least 90% completion in the 40 test trials; these are evaluation targets, not guarantees. Delivery requires reproducible runs, verified CARLA observation/control interfaces, measured braking/tracking error and transparent reporting of any missed targets."
)

h("Milestones")
rows = [
    (
        "Nov 16–22",
        "Verify MuJoCo prediction and backup checks; test CARLA startup, synchronized sensors and GPU memory.",
    ),
    (
        "Nov 23–29",
        "Complete CARLA observation/control adapters and baselines; measure braking and tracking; collect development episodes.",
    ),
    (
        "Nov 30–Dec 6",
        "Freeze the pipeline; calibrate separately for each simulator; run matched held-out comparisons.",
    ),
    (
        "Dec 7–13",
        "Analyze failures and timing; deliver reproducible code, scenario videos, report and presentation.",
    ),
]
table = doc.add_table(rows=1, cols=2)
table.alignment = WD_TABLE_ALIGNMENT.CENTER
table.autofit = False
table.columns[0].width = Inches(1.12)
table.columns[1].width = Inches(5.94)
for cell, text in zip(table.rows[0].cells, ["Dates", "Deliverable"], strict=True):
    cell.text = text
for a, b in rows:
    cells = table.add_row().cells
    cells[0].text, cells[1].text = a, b
for i, row in enumerate(table.rows):
    trpr = row._tr.get_or_add_trPr()
    trpr.append(OxmlElement("w:cantSplit"))
    if i == 0:
        trpr.append(OxmlElement("w:tblHeader"))
    for j, cell in enumerate(row.cells):
        cell.width = Inches(1.12 if j == 0 else 5.94)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        tcpr = cell._tc.get_or_add_tcPr()
        borders = OxmlElement("w:tcBorders")
        for side in ["top", "left", "bottom", "right"]:
            edge = OxmlElement("w:" + side)
            for attr, value in [("val", "single"), ("sz", "4"), ("color", "D9D9D9")]:
                edge.set(qn("w:" + attr), value)
            borders.append(edge)
        tcpr.append(borders)
        margins = OxmlElement("w:tcMar")
        for side, value in [("top", "65"), ("bottom", "65"), ("left", "90"), ("right", "90")]:
            margin = OxmlElement("w:" + side)
            margin.set(qn("w:w"), value)
            margin.set(qn("w:type"), "dxa")
            margins.append(margin)
        tcpr.append(margins)
        if i == 0:
            shade = OxmlElement("w:shd")
            shade.set(qn("w:fill"), "E8EEF2")
            tcpr.append(shade)
        for para in cell.paragraphs:
            para.paragraph_format.space_after = Pt(0)
            para.paragraph_format.line_spacing = 1.0
            if j == 0:
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in para.runs:
                run.font.size = Pt(10)
                run.bold = i == 0

h("Team responsibilities and deliverables")
p(
    "Madhumita and Weijia: prediction, calibration and coverage analysis. Kaleb and Phillip: Gatekeeper, CARLA integration, baselines and control evaluation. We will deliver the uv-managed pred-safety-autdrive repository, experiment configurations, calibration records, results and recorded demonstrations."
)

refs = p("Technical basis: ")
refs.paragraph_format.space_before = Pt(3)
refs.paragraph_format.space_after = Pt(0)


def link(para, label, url):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT

    rel = para.part.relate_to(url, RT.HYPERLINK, is_external=True)
    el = OxmlElement("w:hyperlink")
    el.set(qn("r:id"), rel)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "000000")
    props.append(color)
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    props.append(underline)
    size = OxmlElement("w:sz")
    size.set(qn("w:val"), "18")
    props.append(size)
    run.append(props)
    text = OxmlElement("w:t")
    text.text = label
    run.append(text)
    el.append(run)
    para._p.append(el)


for i, (label, url) in enumerate(
    [
        ("Gatekeeper", "https://arxiv.org/abs/2211.14361"),
        ("Predictive Semantic Safety", "https://arxiv.org/abs/2609.34356"),
        ("Code-as-World", "https://github.com/MirroS-Lab/Code-as-World"),
        (
            "CARLA synchronous mode",
            "https://carla.readthedocs.io/en/latest/adv_synchrony_timestep/",
        ),
    ]
):
    if i:
        refs.add_run(" | ")
    link(refs, label, url)
for run in refs.runs:
    run.font.size = Pt(9)

footer = sec.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
field = OxmlElement("w:fldSimple")
field.set(qn("w:instr"), "PAGE")
footer._p.append(field)
for run in footer.runs:
    run.font.size = Pt(9)
doc.core_properties.title = "Predictive Safety for Autonomous Driving"
doc.core_properties.subject = (
    "ROB 535 Team 13 project proposal with MuJoCo validation and CARLA integration"
)
doc.core_properties.author = "Kaleb Ben Naveed; Madhumita Singh; Phillip Zacharoudis; Weijia Zhao"
doc.core_properties.keywords = "ROB 535, Gatekeeper, conformal prediction, MuJoCo, CARLA"
doc.save(OUT)
all_text = (
    "\n".join(p.text for p in doc.paragraphs)
    + "\n"
    + "\n".join(c.text for row in table.rows for c in row.cells)
)
(ROOT / "outputs/proposal-review/proposal-text.txt").write_text(all_text)
print(f"{OUT}\nWords: {len(all_text.split())}")
