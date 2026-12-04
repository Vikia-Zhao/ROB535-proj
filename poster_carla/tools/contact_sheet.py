"""Build poster_carla/CONTACT_SHEET.pdf: every option on its own labelled tile, for picking.

    uv run --with matplotlib python poster_carla/tools/contact_sheet.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from PIL import Image  # noqa: E402

BASE = Path(__file__).resolve().parents[1]
GROUPS = [
    ("Results figures (charts, tables, diagrams)", sorted((BASE / "figures").glob("*.png"))),
    ("CARLA side-by-side and filmstrips", sorted(p for p in (BASE / "carla_stills").glob("*.png")
                                                 if p.name.startswith(("sidebyside", "filmstrip")))),
    ("CARLA stills", sorted(p for p in (BASE / "carla_stills").glob("*.png")
                            if not p.name.startswith(("sidebyside", "filmstrip")))),
]
PER_PAGE = (3, 2)  # rows, cols


with PdfPages(BASE / "CONTACT_SHEET.pdf") as pdf:
    for title, files in GROUPS:
        n = PER_PAGE[0] * PER_PAGE[1]
        for start in range(0, len(files), n):
            fig, axes = plt.subplots(*PER_PAGE, figsize=(11, 8.5))
            fig.suptitle(f"{title}  ({start // n + 1}/{(len(files) + n - 1) // n})", color="#00274c",
                         family="DejaVu Serif", weight="bold")
            for ax in axes.flat:
                ax.axis("off")
            for ax, f in zip(axes.flat, files[start:start + n]):
                im = Image.open(f).convert("RGB")
                im.thumbnail((1200, 1200))
                ax.imshow(im)
                ax.set_title(f.name, fontsize=7, color="#52606b")
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
print("wrote", BASE / "CONTACT_SHEET.pdf")
