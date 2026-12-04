"""Rebuild the final 34 x 56 inch SVG and PDF from the poster artwork and layout."""
import argparse
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import re
import subprocess
import sys

from lxml import etree as ET
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import RectangleObject
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
STEM = "vlm-guided-predictive-safety-poster"
SVG = "{http://www.w3.org/2000/svg}"
HREF = "{http://www.w3.org/1999/xlink}href"


def by_id(root, name):
    return root.xpath(".//*[@id=$name]", name=name)[0]


def assemble_svg(base, layout):
    poster = deepcopy(layout)
    artwork = by_id(poster, "kaleb-artwork")
    backgrounds = by_id(artwork, "method-stage-backgrounds")
    for node in base:
        if node.tag == SVG + "g":
            if node.get("id") == "latex-method":
                artwork.append(backgrounds)
            artwork.append(deepcopy(node))
    for node in reversed([n for n in base if n.tag != SVG + "g"]):
        poster.insert(0, deepcopy(node))
    return ET.tostring(poster, encoding="utf-8", xml_declaration=True)


def bounds(node, page_height):
    x, y, w, h = (float(node.get(k)) for k in ("x", "y", "width", "height"))
    return x, page_height - y - h, x + w, page_height - y


def paint(canvas, node, height, url=None):
    """Paint the final layout's vector rectangles, text and active hyperlinks."""
    if node.tag in (SVG + "g", SVG + "a"):
        for child in node:
            paint(canvas, child, height, node.get(HREF, url))
        return
    if node.tag == SVG + "rect":
        x, y, right, top = bounds(node, height)
        fill = node.get("fill", "none")
        stroke = node.get("stroke", "none")
        if fill not in ("none", "transparent"):
            canvas.setFillColor(HexColor(fill))
        if stroke != "none":
            canvas.setStrokeColor(HexColor(stroke))
            canvas.setLineWidth(float(node.get("stroke-width", 1)))
        canvas.rect(x, y, right-x, top-y, stroke=stroke != "none", fill=fill not in ("none", "transparent"))
        if url:
            canvas.linkURL(url, (x, y, right, top))
        return
    if node.tag != SVG + "text":
        raise ValueError(f"Unsupported final layout element: {node.tag}")
    style = dict(item.split(":", 1) for item in node.get("style").split(";") if item)
    x = float(node.get("x"))
    y = height - float(node.get("y"))
    size = float(style["font-size"].removesuffix("px"))
    bold = style["font-weight"] == "bold"
    if "serif" in style["font-family"].split(","):
        font = "Times-Bold" if bold else "Times-Roman"
    else:
        font = "Helvetica-Bold" if bold else "Helvetica"
    anchor = style["text-anchor"]
    canvas.setFont(font, size)
    canvas.setFillColor(HexColor(style["fill"]))
    draw = {"start": canvas.drawString, "middle": canvas.drawCentredString, "end": canvas.drawRightString}
    draw[anchor](x, y, node.text)
    if url:
        width = stringWidth(node.text, font, size)
        left = x - {"start": 0, "middle": width/2, "end": width}[anchor]
        canvas.linkURL(url, (left, y-4, left+width, y+size))


def assemble_pdf(base_pdf, layout):
    _, _, width, height = map(float, layout.get("viewBox").split())
    writer = PdfWriter()
    page = writer.add_blank_page(width, height)
    original = PdfReader(base_pdf).pages[0]
    # Reference hyperlinks are drawn again at their final positions.
    original.pop("/Annots", None)
    for group in layout.findall(SVG + "g"):
        if group.get("id") == "results-layout":
            continue
        transform = re.fullmatch(r"translate\(([^ ]+) ([^)]+)\) scale\(([^)]+)\)", group.get("transform"))
        dx, dy, scale = map(float, transform.groups())
        clip_id = group[0].get("clip-path").removeprefix("url(#").removesuffix(")")
        for box in by_id(layout, clip_id):
            original.cropbox = RectangleObject(bounds(box, height))
            move = Transformation().scale(scale).translate(dx, height*(1-scale)-dy)
            page.merge_transformed_page(original, move)
    buffer = BytesIO()
    canvas = Canvas(buffer, pagesize=(width, height))
    canvas.saveState()
    canvas.setBlendMode("Multiply")
    paint(canvas, by_id(layout, "method-stage-backgrounds"), height)
    canvas.restoreState()
    paint(canvas, by_id(layout, "results-layout"), height)
    canvas.save()
    page.merge_page(PdfReader(buffer).pages[0])
    return writer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, help="Reuse an existing Kaleb base PDF/SVG pair")
    parser.add_argument("--output", type=Path, default=HERE / "build" / "final")
    args = parser.parse_args()
    if args.base_dir is None:
        subprocess.run([sys.executable, "-X", "utf8", str(HERE / "poster" / "build_poster.py")], check=True)
    base = (args.base_dir or HERE / "build") / STEM
    output = args.output.resolve() / STEM
    if base.resolve() == output:
        parser.error("Choose a separate output directory for the final files.")
    layout = ET.parse(HERE / "final-layout.svg").getroot()
    svg = assemble_svg(ET.parse(base.with_suffix(".svg")).getroot(), layout)
    pdf = assemble_pdf(base.with_suffix(".pdf"), layout)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".svg").write_bytes(svg)
    pdf.write(output.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
