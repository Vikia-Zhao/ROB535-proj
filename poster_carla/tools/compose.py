"""Side-by-side and filmstrip composites from the CARLA stills (PIL only)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

D = Path(__file__).resolve().parents[1] / "carla_stills"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BAR, FG, BG = (24, 28, 36), (255, 255, 255), (255, 255, 255)


def font(s):
    try:
        return ImageFont.truetype(FONT, s)
    except OSError:
        return ImageFont.load_default(size=s)


def centered(d, text, box, f, fill=FG):
    b = d.textbbox((0, 0), text, font=f)
    d.text(((box[0] + box[2] - b[2] - b[0]) / 2, (box[1] + box[3] - b[3] - b[1]) / 2), text, font=f, fill=fill)


def sidebyside(seed, tl, cam="chase"):
    L = Image.open(D / f"seed{seed}_nominal_t{tl}_{cam}.png").convert("RGB")
    R = Image.open(D / f"seed{seed}_gk_vlm_json_annot_t{tl}_{cam}.png").convert("RGB")
    w, h = L.size
    gap, bar = 12, 120
    out = Image.new("RGB", (2 * w + gap, h + bar), BG)
    d = ImageDraw.Draw(out)
    for i, (im, txt, col) in enumerate(((L, "No safety filter — collision", (200, 50, 45)),
                                        (R, "VLM + conformal + Gatekeeper", (30, 140, 70)))):
        x = i * (w + gap)
        out.paste(im, (x, bar))
        d.rectangle([x, 0, x + w, bar], fill=BAR)
        d.rectangle([x, bar - 10, x + w, bar], fill=col)
        centered(d, txt, (x, 0, x + w, bar - 10), font(58))
    out.save(D / f"sidebyside_seed{seed}_t{tl}.png")


def filmstrip(seed, items, cam):
    ims = [Image.open(D / f"seed{seed}_gk_vlm_json_annot_t{tl}_{cam}.png").convert("RGB") for tl, _ in items]
    w, h = ims[0].size
    s = 0.5
    w2, h2 = int(w * s), int(h * s)
    gap, bar = 8, 60
    out = Image.new("RGB", (len(ims) * w2 + (len(ims) - 1) * gap, h2 + bar), BG)
    d = ImageDraw.Draw(out)
    for i, (im, (tl, t)) in enumerate(zip(ims, items)):
        x = i * (w2 + gap)
        out.paste(im.resize((w2, h2), Image.LANCZOS), (x, bar))
        d.rectangle([x, 0, x + w2, bar], fill=BAR)
        centered(d, f"t = {t:g} s", (x, 0, x + w2, bar), font(36))
    out.save(D / f"filmstrip_seed{seed}_gk_vlm_{cam}.png")


sidebyside(10019, "04.4")
sidebyside(10006, "05.7")
F19 = [("02.0", 2.0), ("06.0", 6.0), ("22.0", 22.0), ("28.0", 28.0)]
F06 = [("04.0", 4.0), ("08.5", 8.5), ("22.0", 22.0), ("27.5", 27.5)]
for cam in ("chase", "overview"):
    filmstrip(10019, F19, cam)
    filmstrip(10006, F06, cam)
