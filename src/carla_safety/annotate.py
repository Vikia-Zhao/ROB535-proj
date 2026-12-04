"""Camera projection of agent 3-D boxes + set-of-marks drawing (PIL). Reusable for recorded
and closed-loop clips (anything that provides per-frame world box corners + camera pose).

Labels: vehicles "V<i>", pedestrians "P<i>", where i is the AgentSpec index (the id the VLM
must use in its JSON), e.g. V0 (lead), V1 (oncoming), P2 (crosswalk pedestrian), P3, P4 ...
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Distinct, high-contrast colours (RGB). Vehicles warm, pedestrians cool/bright.
VEHICLE_COLORS = [(255, 215, 0), (255, 140, 0)]
PED_COLORS = [(0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 255, 255), (255, 105, 180),
              (0, 191, 255), (173, 255, 47), (255, 69, 0)]
MIN_AREA_PX = 12.0
OCCLUDED_DRAW_LIMIT = 0.85


def agent_label(spec):
    return f"{'V' if spec.kind == 'vehicle' else 'P'}{spec.index}"


def agent_color(spec, n_vehicles_seen=None):
    if spec.kind == "vehicle":
        return VEHICLE_COLORS[spec.index % len(VEHICLE_COLORS)]
    return PED_COLORS[(spec.index - 2) % len(PED_COLORS)]


# ---------------------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------------------


def carla_matrix(cam):
    """4x4 camera-to-world matrix for pose (x, y, z, pitch_deg, yaw_deg, roll_deg) (CARLA)."""
    x, y, z, pitch, yaw, roll = cam
    p, yw, r = math.radians(pitch), math.radians(yaw), math.radians(roll)
    cy, sy, cr, sr, cp, sp = math.cos(yw), math.sin(yw), math.cos(r), math.sin(r), math.cos(p), math.sin(p)
    return np.array([
        [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr, x],
        [sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr, y],
        [sp, -cp * sr, cp * cr, z],
        [0.0, 0.0, 0.0, 1.0],
    ])


def project(points, cam, intr):
    """points (M,3) world -> (uv (M,2), depth (M,)); depth = distance along the optical axis."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    w2c = np.linalg.inv(carla_matrix(cam))
    pc = (w2c @ np.c_[pts, np.ones(len(pts))].T).T  # x forward, y right, z up
    depth = pc[:, 0]
    safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
    u = intr["fx"] * pc[:, 1] / safe + intr["cx"]
    v = intr["fy"] * -pc[:, 2] / safe + intr["cy"]
    return np.stack([u, v], axis=1), depth


def box_2d(corners, cam, intr):
    """Axis-aligned image box of an 8-corner 3-D box. Returns dict(bbox, visible, depth, ...)."""
    uv, depth = project(corners, cam, intr)
    front = depth > 0.3
    W, H = intr["width"], intr["height"]
    if front.sum() == 0:
        return {"bbox": None, "visible": False, "depth": float(depth.mean()), "area": 0.0}
    if front.sum() < 8:
        # partially behind the camera: clip the behind-camera corners onto the near plane
        pc = []
        w2c = np.linalg.inv(carla_matrix(cam))
        P = (w2c @ np.c_[np.asarray(corners, float), np.ones(8)].T).T[:, :3]
        edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]
        pts = [P[i] for i in range(8) if P[i, 0] > 0.3]
        for a, b in edges:
            if (P[a, 0] > 0.3) != (P[b, 0] > 0.3):
                t = (0.3 - P[a, 0]) / (P[b, 0] - P[a, 0])
                pts.append(P[a] + t * (P[b] - P[a]))
        pts = np.array(pts)
        uv = np.stack([intr["fx"] * pts[:, 1] / pts[:, 0] + intr["cx"],
                       intr["fy"] * -pts[:, 2] / pts[:, 0] + intr["cy"]], axis=1)
        front = np.ones(len(uv), bool)
    x0, y0 = uv[front].min(axis=0)
    x1, y1 = uv[front].max(axis=0)
    full_area = max(x1 - x0, 0) * max(y1 - y0, 0)
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W - 1), min(y1, H - 1)
    area = max(cx1 - cx0, 0) * max(cy1 - cy0, 0)
    visible = bool(area >= MIN_AREA_PX)
    return {
        "bbox": [float(cx0), float(cy0), float(cx1), float(cy1)] if visible else None,
        "visible": visible,
        "depth": float(np.mean(depth[depth > 0.3])) if (depth > 0.3).any() else float(depth.mean()),
        "area": float(area),
        "in_frame": float(area / full_area) if full_area > 0 else 0.0,
    }


def _overlap_frac(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    return ix * iy / area


def frame_boxes(specs, corners, ego_corners, cam, intr):
    """Per-agent projected boxes for one frame. `occluded` = fraction of the box covered by
    the box of a nearer agent / the ego (box-level estimate, not pixel level)."""
    boxes = []
    for i, spec in enumerate(specs):
        b = box_2d(corners[i], cam, intr)
        b.update(index=spec.index, kind=spec.kind, label=agent_label(spec))
        boxes.append(b)
    ego_b = box_2d(ego_corners, cam, intr)
    for b in boxes:
        occ = 0.0
        if b["visible"]:
            others = [o for o in boxes if o is not b and o["visible"] and o["depth"] < b["depth"]]
            if ego_b["visible"] and ego_b["depth"] < b["depth"]:
                others.append(ego_b)
            for o in others:
                occ = max(occ, _overlap_frac(b["bbox"], o["bbox"]))
        b["occluded"] = float(occ)
        b["drawn"] = bool(b["visible"] and occ < OCCLUDED_DRAW_LIMIT)
    return boxes


# ---------------------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------------------

_FONTS = {}


def _font(size):
    if size not in _FONTS:
        try:
            _FONTS[size] = ImageFont.load_default(size=size)
        except TypeError:  # old Pillow
            _FONTS[size] = ImageFont.load_default()
    return _FONTS[size]


def draw_boxes(rgb, boxes, specs, font_size=15, width=2):
    """Return an annotated copy of an (H,W,3) uint8 frame."""
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    d = ImageDraw.Draw(img)
    font = _font(font_size)
    by_index = {s.index: s for s in specs}
    # far to near so near boxes stay on top
    for b in sorted([b for b in boxes if b.get("drawn")], key=lambda b: -b["depth"]):
        spec = by_index[b["index"]]
        col = agent_color(spec)
        x0, y0, x1, y1 = b["bbox"]
        d.rectangle([x0, y0, x1, y1], outline=col, width=width)
        text = b["label"]
        tb = d.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0] + 6, tb[3] - tb[1] + 4
        tx, ty = x0, y0 - th if y0 - th >= 0 else y0
        tx = min(max(tx, 0), img.width - tw)
        d.rectangle([tx, ty, tx + tw, ty + th], fill=col)
        d.text((tx + 3, ty + 1 - tb[1]), text, fill=(0, 0, 0), font=font)
    return np.asarray(img)


def write_video(frames, path, fps):
    import imageio.v2 as imageio

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(path), fps=fps, codec="libx264", quality=8, macro_block_size=1,
                            pixelformat="yuv420p") as w:
        for f in frames:
            w.append_data(f)


def read_video(path):
    import imageio.v2 as imageio

    r = imageio.get_reader(str(path))
    frames = [np.asarray(f) for f in r]
    r.close()
    return frames


def clip_indices(issue_index, config, stride):
    """Tick indices of the 16 clip frames ending at the issue tick (clamped at tick 0)."""
    n = config.clip_frames
    return [max(0, issue_index - stride * (n - 1 - j)) for j in range(n)]


def annotate_clip(clip_path, json_path, out_path, specs, fps=10):
    """Draw the stored boxes onto a clip video -> annotated copy (re-encodes)."""
    meta = json.loads(Path(json_path).read_text())
    frames = read_video(clip_path)
    out = [draw_boxes(f, fr["boxes"], specs) for f, fr in zip(frames, meta["frames"])]
    write_video(out, out_path, fps)
