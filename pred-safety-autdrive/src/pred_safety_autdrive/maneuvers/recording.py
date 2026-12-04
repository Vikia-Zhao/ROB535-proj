"""Labeled MuJoCo state and separate, time-aligned future occupancy snapshots."""

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from ..visualization import font
from .control import occupancy_at
from .world import BODY, KINDS, TITLES

TRAFFIC = ("#ffc065", "#d7a1ff")
EGO = "#44d4ff"
BACKGROUND, ROAD = "#101d2b", "#344656"
PANEL_W, MAP_H = 912, 360
LOOKAHEADS = (1.0, 2.0, 3.0)
ROLES = {
    "intersection": ("crossing car", "following car"),
    "lane_change": ("stopped car", "passing car"),
    "overtaking": ("slow car", "oncoming car"),
}


def footprint(center, yaw, half=BODY):
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return corners @ rotation.T + center


def future_snapshot(now, ahead, plan, tube, prediction, world):
    """Use the saved forecast's absolute time; never query future ground truth."""
    future = now + ahead
    if tube is None or prediction is None or not tube.times[0] <= future <= tube.times[-1]:
        return None
    times = prediction.issued_at + prediction.offsets
    if not times[0] <= future <= times[-1]:
        return None
    lower, upper = occupancy_at(tube, future, world, world.config)
    means = np.array(
        [[np.interp(future, times, prediction.mean[:, j, k]) for k in range(2)] for j in range(2)]
    )
    ego = None
    if plan is not None and plan.times[0] <= future <= plan.times[-1]:
        ego = np.array([np.interp(future, plan.times, plan.states[:, k]) for k in range(3)])
    index = int(
        np.clip(
            np.floor((future - tube.issued_at) / world.config.forecast_dt + 1e-8),
            0,
            len(tube.offsets) - 2,
        )
    )
    return dict(
        time=future,
        lower=lower,
        upper=upper,
        means=means,
        ego=ego,
        interval=(tube.times[index], tube.times[index + 1]),
    )


def view_rotation(kind):
    # Fit the intersection's northbound traffic along the wide panel dimension.
    return np.array([[0.0, 1.0], [-1.0, 0.0]]) if kind == "intersection" else np.eye(2)


def map_view(state, current, snapshots, kind):
    """A shared equal-scale viewport, so changing panels cannot change apparent size."""
    ego_points = [state[:2]]
    points = [np.atleast_2d(state[:2]), current]
    for shot in snapshots:
        if shot:
            points.extend((shot["lower"], shot["upper"]))
            if shot["ego"] is not None:
                points.append(np.atleast_2d(shot["ego"][:2]))
                ego_points.append(shot["ego"][:2])
    rotation = view_rotation(kind)
    points = np.concatenate(points)
    # A car that has already traveled far away must not shrink our car to a dot.
    points = points[np.linalg.norm(points - state[:2], axis=1) < 65] @ rotation.T
    low, high = points.min(axis=0) - [8, 8], points.max(axis=0) + [8, 8]
    span = np.maximum(high - low, [50, 20])
    scale = min((PANEL_W - 70) / span[0], (MAP_H - 60) / span[1])
    scale = max(scale, 6.0 if kind == "intersection" else 8.0)
    origin = (low + high) / 2
    ego_points = np.array(ego_points) @ rotation.T
    half_view = np.array([PANEL_W, MAP_H]) / (2 * scale)
    # Keep our current and planned poses in view when limiting zoom-out.
    origin = np.clip(
        origin, ego_points.max(axis=0) - half_view + 5, ego_points.min(axis=0) + half_view - 5
    )
    return origin @ rotation, scale


def car(draw, xy, center, yaw, color):
    """The icon has the actual physical footprint; its front window shows heading."""
    draw.polygon([xy(p) for p in footprint(center, yaw)], fill=color, outline="#08111a", width=2)
    forward, sideways = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    front = center + 0.9 * forward
    draw.line([xy(front - 0.58 * sideways), xy(front + 0.58 * sideways)], fill="#0c2230", width=3)


def labels(draw, items, width=PANEL_W, height=MAP_H):
    """Attach readable identity labels to the exact car center with short leaders."""
    occupied = []
    for (px, py), title, color, below in items:
        if not (0 <= px <= width and 0 <= py <= height):
            title += " (off view)"
            cx, cy = float(np.clip(px, 12, width - 12)), float(np.clip(py, 12, height - 12))
            delta = np.array([px - cx, py - cy])
            delta /= np.linalg.norm(delta)
            side = np.array([-delta[1], delta[0]])
            tip = np.array([cx, cy])
            draw.polygon(
                [
                    tuple(tip + 9 * delta),
                    tuple(tip - 7 * delta + 6 * side),
                    tuple(tip - 7 * delta - 6 * side),
                ],
                fill=color,
            )
            px, py = cx, cy
        f = font(19)
        bbox = draw.textbbox((0, 0), title, font=f)
        tw, th = bbox[2] + 18, 31
        x = float(np.clip(px - tw / 2, 6, width - tw - 6))
        preferred = py + 25 if below else py - 59
        choices = [preferred, py - 59, py + 25, py - 96, py + 62, py - 133, py + 99]
        for candidate in choices:
            y = float(np.clip(candidate, 4, height - th - 4))
            box = (x, y, x + tw, y + th)
            if not any(
                box[0] < b[2] + 4 and box[2] > b[0] - 4 and box[1] < b[3] + 4 and box[3] > b[1] - 4
                for b in occupied
            ):
                break
        occupied.append(box)
        endpoint = (np.clip(px, x + 6, x + tw - 6), y if py < y else y + th)
        draw.line([(px, py), endpoint], fill=color, width=2)
        draw.rounded_rectangle(box, radius=5, fill=BACKGROUND, outline=color, width=1)
        draw.text((x + 9, y + 3), title, font=f, fill=color)


class Recorder:
    def __init__(self, sim, output, *, video=True):
        self.sim, self.output = sim, output
        self.renderer = mujoco.Renderer(sim.model, height=MAP_H, width=PANEL_W)
        self.cam = mujoco.MjvCamera()
        self.cam.azimuth = 180 if sim.world.kind == "intersection" else 90
        self.cam.elevation = -90
        self.writer = (
            imageio.get_writer(
                str(output / "simulation.mp4"),
                fps=20,
                codec="libx264",
                quality=8,
                macro_block_size=16,
                ffmpeg_log_level="error",
            )
            if video
            else None
        )
        self.poster_written = False

    def projection(self, origin, scale):
        def xy(position):
            point = view_rotation(self.sim.world.kind) @ (np.asarray(position) - origin)
            return (float(PANEL_W / 2 + scale * point[0]), float(MAP_H / 2 - scale * point[1]))

        return xy

    def current_view(self, origin, scale):
        # Render the actual MuJoCo state, without any predicted paths or shapes.
        self.cam.lookat[:] = [*origin, 0]
        self.cam.distance = (
            MAP_H / scale / (2 * np.tan(np.deg2rad(self.sim.model.vis.global_.fovy) / 2))
        )
        mujoco.mj_forward(self.sim.model, self.sim.data)
        self.sim.model.vis.headlight.ambient[:] = [0.5, 0.5, 0.5]
        self.renderer.update_scene(self.sim.data, camera=self.cam)
        image = Image.fromarray(self.renderer.render())
        cameras = self.renderer.scene.camera
        position = (cameras[0].pos + cameras[1].pos) / 2
        forward, up = cameras[0].forward, cameras[0].up
        right = np.cross(forward, up)
        vertical = cameras[0].frustum_top - cameras[0].frustum_bottom
        horizontal = vertical * PANEL_W / MAP_H

        def project(point):
            relative = np.r_[point, 0.75] - position
            depth = np.dot(relative, forward)
            sx, sy = (
                cameras[0].frustum_near
                * np.array([np.dot(relative, right), np.dot(relative, up)])
                / depth
            )
            return PANEL_W * (0.5 + sx / horizontal), MAP_H * (0.5 - sy / vertical)

        world, now = self.sim.world, self.sim.data.time
        items = [(project(self.sim.state[:2]), "OUR CAR", EGO, True)]
        # Current truth is used only to label the rendered simulator bodies.
        for j, center in enumerate(world.positions(now)):
            items.append((project(center), f"{j + 1}: {ROLES[world.kind][j]}", TRAFFIC[j], False))
        labels(ImageDraw.Draw(image), items)
        ImageDraw.Draw(image).text(
            (14, MAP_H - 30),
            self.compass,
            font=font(18),
            fill="white",
            stroke_width=2,
            stroke_fill=BACKGROUND,
        )
        return image

    @property
    def compass(self):
        return "North →   East ↓" if self.sim.world.kind == "intersection" else "East →   North ↑"

    def prediction_view(self, shot, origin, scale):
        panel = Image.new("RGB", (PANEL_W, MAP_H), BACKGROUND)
        draw = ImageDraw.Draw(panel)
        xy = self.projection(origin, scale)
        world = self.sim.world

        def rectangle(lo, hi, **style):
            corners = np.array([xy([lo[0], hi[1]]), xy([hi[0], lo[1]])])
            draw.rectangle([tuple(corners.min(axis=0)), tuple(corners.max(axis=0))], **style)

        rectangle([-1000, -4.5], [1000, 4.5], fill=ROAD)
        if world.kind == "intersection":
            rectangle([30.5, -1000], [39.5, 1000], fill=ROAD)
        draw.line([xy([-1000, 0]), xy([1000, 0])], fill="#8e9ba5", width=1)
        for y in (-4.5, 4.5):
            draw.line([xy([-1000, y]), xy([1000, y])], fill="#bcc9d1", width=1)
        if shot is None:
            draw.rounded_rectangle((110, 130, 802, 222), radius=8, fill=BACKGROUND)
            draw.text(
                (145, 146), "No saved forecast at this future time", font=font(28), fill="white"
            )
            draw.text(
                (145, 184),
                "An expired forecast is not extended or shifted.",
                font=font(22),
                fill="#c5d4de",
            )
            return panel
        overlay = Image.new("RGBA", panel.size)
        boxes = ImageDraw.Draw(overlay)
        for j, color in enumerate(TRAFFIC):
            lo, hi = shot["lower"][j], shot["upper"][j]
            corners = np.array([xy([lo[0], hi[1]]), xy([hi[0], lo[1]])])
            boxes.rectangle(
                [tuple(corners.min(axis=0)), tuple(corners.max(axis=0))],
                fill=color + "65",
                outline=color,
                width=2,
            )
        panel = Image.alpha_composite(panel.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(panel)
        items = []
        for j, center in enumerate(shot["means"]):
            yaw = np.arctan2(world.directions[j, 1], world.directions[j, 0])
            car(draw, xy, center, yaw, TRAFFIC[j])
            items.append((xy(center), f"{j + 1}: {ROLES[world.kind][j]}", TRAFFIC[j], False))
        if shot["ego"] is not None:
            ego = shot["ego"]
            car(draw, xy, ego[:2], ego[2], EGO)
            items.insert(0, (xy(ego[:2]), "OUR CAR: planned", EGO, True))
        labels(draw, items)
        draw.text((14, MAP_H - 30), self.compass, font=font(18), fill="white")
        length = 10 * scale
        draw.line(
            [(PANEL_W - 30 - length, MAP_H - 20), (PANEL_W - 30, MAP_H - 20)], fill="white", width=2
        )
        draw.text((PANEL_W - 30 - length, MAP_H - 48), "10 m", font=font(18), fill="white")
        return panel

    def frame(self, plan, tube, prediction, status):
        state, now, world = self.sim.state, self.sim.data.time, self.sim.world
        shots = [future_snapshot(now, ahead, plan, tube, prediction, world) for ahead in LOOKAHEADS]
        origin, scale = map_view(state, world.observe(now).positions, shots, world.kind)
        image = Image.new("RGB", (1920, 1200), BACKGROUND)
        draw = ImageDraw.Draw(image)
        draw.text((24, 18), TITLES[KINDS.index(world.kind)], font=font(34), fill="white")
        draw.text(
            (24, 64),
            f"Simulation time {now:.2f} s   |   Our speed {state[3]:.1f} m/s",
            font=font(24),
            fill="#c5d4de",
        )
        status_text = {
            "COMMIT": "New plan accepted",
            "RETAIN": "Following the previously accepted plan",
            "BACKUP": "Executing a checked backup",
            "TERMINAL": "Continuing the terminal backup",
            "EMERGENCY_UNCERTIFIED": "Braking without a safety certificate",
        }.get(status, status)
        draw.text((980, 64), status_text, font=font(23), fill="#c5d4de")
        panels = [(24, 112), (984, 112), (24, 588), (984, 588)]
        x, y = panels[0]
        draw.text((x, y), f"NOW  |  t = {now:.2f} s  |  MuJoCo", font=font(27), fill="white")
        image.paste(self.current_view(origin, scale), (x, y + 46))
        draw.text(
            (x, y + 414),
            "Actual cars now. Future estimates are shown in the other three panels.",
            font=font(20),
            fill="#c5d4de",
        )
        for (x, y), ahead, shot in zip(panels[1:], LOOKAHEADS, shots, strict=True):
            draw.text(
                (x, y),
                f"IN {ahead:.0f} SECOND{'S' if ahead > 1 else ''}  |  t = {now + ahead:.2f} s  |  Prediction",
                font=font(27),
                fill="white",
            )
            image.paste(self.prediction_view(shot, origin, scale), (x, y + 46))
            if shot:
                start, end = shot["interval"]
                label = f"Shading includes the car body, prediction error, and motion over {start:.1f}-{end:.1f} s."
            else:
                label = "No occupied region is drawn beyond the original forecast horizon."
            draw.text((x, y + 414), label, font=font(18), fill="#c5d4de")
        draw.line((24, 1058, 1896, 1058), fill="#41566b", width=1)
        draw.text(
            (24, 1074),
            "Future car icon = estimated position and physical size",
            font=font(24),
            fill="white",
        )
        draw.text(
            (984, 1074),
            "Shaded rectangle = area the traffic car could occupy",
            font=font(24),
            fill="white",
        )
        draw.text(
            (24, 1112),
            "The four panels share one map scale. Labels identify the same vehicle in every panel.",
            font=font(22),
            fill="#c5d4de",
        )
        origin_text = (
            f"Forecast issued at {tube.issued_at:.2f} s" if tube else "No saved traffic forecast"
        )
        draw.text(
            (24, 1154),
            f"{origin_text}   |   Future panels use predictions, not future simulator states. Playback omits VLM inference pauses.",
            font=font(20),
            fill="#a4bdcb",
        )
        if self.writer:
            self.writer.append_data(np.array(image))
        if not self.poster_written and now >= 4:
            image.save(self.output / "poster.jpg")
            image.save(self.output / "prediction-occupancy.png")
            self.poster_written = True
        return image

    def close(self):
        if self.writer:
            self.writer.close()
        self.renderer.close()
