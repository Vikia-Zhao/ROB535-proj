"""Compile poster panels with LaTeX and merge their vectors into both exports."""

from io import BytesIO
import re
import subprocess
from xml.etree import ElementTree as ET

from pypdf import PdfReader, PdfWriter


def compose_panels(stem, directory, page_height, panels):
    writer = PdfWriter(clone_from=stem.with_suffix(".pdf"))
    svg_path = stem.with_suffix(".svg")
    poster_svg = svg_path.read_text()
    fragments = []
    for name, x, y, width, height in panels:
        result = subprocess.run([
            "tectonic", "--keep-logs", "--outdir", "review", f"{name}.tex",
        ], cwd=directory, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"LaTeX failed for {name}:\n{result.stdout}\n{result.stderr}")
        log = (directory / "review" / f"{name}.log").read_text()
        if "Overfull" in log or "Missing character" in log:
            raise ValueError(f"Inspect the LaTeX layout/font warnings in review/{name}.log")
        pdf_path = directory / "review" / f"{name}.pdf"
        panel = PdfReader(pdf_path)
        if len(panel.pages) != 1 or tuple(map(float, panel.pages[0].mediabox[2:])) != (width, height):
            raise ValueError(f"Unexpected page geometry for {name}")
        # Absolute TikZ nodes can overflow without a TeX overfull-box warning.
        bounds = subprocess.run(
            ["pdftotext", "-bbox", str(pdf_path), "-"],
            check=True, capture_output=True, text=True,
        )
        for word in ET.fromstring(bounds.stdout).iter("{http://www.w3.org/1999/xhtml}word"):
            box = {k: float(v) for k, v in word.attrib.items()}
            if (box["xMin"] < -0.1 or box["yMin"] < -0.1
                    or box["xMax"] > width + 0.1 or box["yMax"] > height + 0.1):
                raise ValueError(f"Text outside {name} panel: {word.text!r} {box}")
        writer.pages[0].merge_translated_page(panel.pages[0], x, page_height - y - height)

        # Cairo emits paths for all glyphs, preserving actual TeX math spacing.
        panel_svg = pdf_path.with_suffix(".svg")
        subprocess.run(["pdftocairo", "-svg", str(pdf_path), str(panel_svg)], check=True)
        source = panel_svg.read_text()
        # Each Cairo SVG starts its glyph IDs from zero: namespace all references.
        identifiers = re.findall(r'\bid="([^"]+)"', source)
        for identifier in sorted(identifiers, key=len, reverse=True):
            replacement = f"{name}-{identifier}"
            source = source.replace(f'id="{identifier}"', f'id="{replacement}"')
            source = source.replace(f'="#{identifier}"', f'="#{replacement}"')
            source = source.replace(f"url(#{identifier})", f"url(#{replacement})")
        root = ET.fromstring(source)
        children = "".join(ET.tostring(child, encoding="unicode") for child in root)
        fragments.append(f'<g id="latex-{name}" transform="translate({x},{y})">{children}</g>')
    buffer = BytesIO()
    writer.write(buffer)
    stem.with_suffix(".pdf").write_bytes(buffer.getvalue())
    svg_path.write_text(poster_svg.replace("</svg>", "\n".join(fragments) + "\n</svg>"))
