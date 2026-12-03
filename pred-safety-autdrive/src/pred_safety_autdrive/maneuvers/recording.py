"""MuJoCo video beside the exact time-indexed occupancy checked by Gatekeeper."""

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from ..visualization import font
from .control import occupancy_at
from .world import BODY, KINDS, TITLES

TRAFFIC = ("#ffc065", "#d7a1ff")
NOMINAL, BACKUP, EGO = "#4de0a1", "#ff8375", "#44d4ff"


def footprint(center, yaw, half=BODY):
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
    rotation = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return corners @ rotation.T + center


class Recorder:
    def __init__(self, sim, output):
        self.sim, self.output = sim, output
        self.renderer = mujoco.Renderer(sim.model, height=640, width=960)
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 60, 90, -65
        self.writer = imageio.get_writer(
            str(output / "simulation.mp4"),
            fps=20,
            codec="libx264",
            quality=8,
            macro_block_size=16,
            ffmpeg_log_level="error",
        )
        self.poster_written = False

    def occupancy_map(self, plan, tube, prediction):
        now, state, world = self.sim.data.time, self.sim.state, self.sim.world
        panel = Image.new("RGB", (640, 640), "#142333")
        draw = ImageDraw.Draw(panel)
        # Equal metric scale on both axes; clip at the map boundary.
        scale, origin = 8.0, np.array([state[0] + 14, 0.0])

        def xy(position):
            point = np.asarray(position) - origin
            return (float(320 + scale * point[0]), float(325 - scale * point[1]))

        def rectangle(lo, hi, **style):
            draw.rectangle([xy([lo[0], hi[1]]), xy([hi[0], lo[1]])], **style)

        rectangle([-1000, -4.5], [1000, 4.5], fill="#304151")
        if world.kind == "intersection":
            rectangle([30.5, -1000], [39.5, 1000], fill="#304151")
        draw.line([xy([-1000, 0]), xy([1000, 0])], fill="#8e9ba5", width=1)
        # Measured poses are outlines. Forecasts, not hidden future ground truth,
        # determine every future path and filled occupied rectangle.
        obs = world.observe(now)
        for j in range(2):
            yaw = np.arctan2(world.directions[j, 1], world.directions[j, 0])
            draw.polygon(
                [xy(p) for p in footprint(obs.positions[j], yaw)], outline=TRAFFIC[j], width=2
            )
        draw.polygon([xy(p) for p in footprint(state[:2], state[2])], fill=EGO)
        if prediction is not None:
            mask = prediction.issued_at + prediction.offsets >= now
            for hypothesis in prediction.hypotheses:
                for j in range(2):
                    points = [xy(p) for p in hypothesis[mask, j]]
                    if len(points) > 1:
                        draw.line(points, fill=TRAFFIC[j], width=2)
        if plan is not None:
            for i in range(len(plan.states) - 1):
                if plan.times[i + 1] < now:
                    continue
                color = NOMINAL if i * plan.dt < plan.prefix else BACKUP
                draw.line([xy(plan.states[i, :2]), xy(plan.states[i + 1, :2])], fill=color, width=3)
        future = now + 2.0
        valid = tube is not None and tube.times[0] <= future <= tube.times[-1]
        if valid:
            lower, upper = occupancy_at(tube, future, world, world.config)
            overlay = Image.new("RGBA", panel.size)
            boxes = ImageDraw.Draw(overlay)
            for j, color in enumerate(TRAFFIC):
                lo, hi = lower[j], upper[j]
                boxes.rectangle(
                    [xy([lo[0], hi[1]]), xy([hi[0], lo[1]])],
                    fill=color + "55",
                    outline=color,
                    width=3,
                )
                boxes.text(xy([lo[0], hi[1] + 2.7]), f"Car {j + 1}", font=font(18), fill=color)
            panel = Image.alpha_composite(panel.convert("RGBA"), overlay).convert("RGB")
            draw = ImageDraw.Draw(panel)
            if plan and plan.times[0] <= future <= plan.times[-1]:
                predicted_ego = np.array(
                    [np.interp(future, plan.times, plan.states[:, k]) for k in range(3)]
                )
                draw.polygon(
                    [xy(p) for p in footprint(predicted_ego[:2], predicted_ego[2])],
                    outline=EGO,
                    width=3,
                )
                draw.text(
                    xy(predicted_ego[:2] + [0, -4.8]), "Our car at +2 s", font=font(17), fill=EGO
                )
        draw.rectangle((0, 0, 640, 77), fill="#142333")
        draw.text((22, 12), "Predictions + occupancy", font=font(27), fill="white")
        draw.text(
            (22, 48),
            f"Filled regions: t + 2 s = {future:.2f} s"
            if valid
            else "No saved occupancy at t + 2 s",
            font=font(19),
            fill="#c5d4de",
        )
        draw.rectangle((0, 555, 640, 640), fill="#142333")
        draw.text((22, 565), "Lines: traffic forecasts and our plan", font=font(19), fill="#c5d4de")
        draw.text(
            (22, 595),
            "Boxes: car size + uncertainty + between-step motion",
            font=font(17),
            fill="#c5d4de",
        )
        draw.line([(530, 535), (610, 535)], fill="white", width=2)
        draw.text((535, 505), "10 m", font=font(18), fill="white")
        return panel

    def frame(self, plan, tube, prediction, status):
        state, now = self.sim.state, self.sim.data.time
        self.cam.lookat[:] = [np.clip(state[0] + 12, 20, 63), 0, 0]
        self.sim.model.vis.headlight.ambient[:] = [0.5, 0.5, 0.5]
        self.renderer.update_scene(self.sim.data, camera=self.cam)
        scene = self.renderer.scene
        paths = []
        if plan:
            for i in range(0, len(plan.states), 8):
                if plan.times[i] >= now:
                    paths.append(
                        (
                            plan.states[i, :2],
                            [0.3, 0.9, 0.6, 1] if i * plan.dt < plan.prefix else [1, 0.5, 0.45, 1],
                        )
                    )
        if prediction:
            for i, t in enumerate(prediction.issued_at + prediction.offsets):
                if t >= now:
                    for j, color in enumerate(([1, 0.75, 0.4, 1], [0.84, 0.63, 1, 1])):
                        paths.append((prediction.mean[i, j], color))
        for point, color in paths:
            if scene.ngeom >= scene.maxgeom:
                break
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.12, 0, 0]),
                np.r_[point, 0.2],
                np.eye(3).ravel(),
                np.array(color, dtype=np.float32),
            )
            scene.ngeom += 1
        image = Image.new("RGB", (1600, 896), "#101b29")
        image.paste(Image.fromarray(self.renderer.render()), (0, 80))
        image.paste(self.occupancy_map(plan, tube, prediction), (960, 80))
        draw = ImageDraw.Draw(image)
        draw.text((25, 20), TITLES[KINDS.index(self.sim.world.kind)], font=font(32), fill="white")
        draw.text(
            (25, 740),
            f"t = {now:.2f} s    Speed {state[3]:.1f} m/s    {status.replace('_', ' ')}",
            font=font(26),
            fill="white",
        )
        draw.text(
            (25, 790),
            "Cyan: our car    Green: nominal plan    Coral: backup    Amber / purple: traffic",
            font=font(23),
            fill="#c5d4de",
        )
        origin = f"Forecast issued at {tube.issued_at:.2f} s" if tube else "No forecast certificate"
        draw.text(
            (25, 840),
            f"Kinematic bicycle in MuJoCo  |  {origin}  |  Playback omits inference pauses",
            font=font(21),
            fill="#a4bdcb",
        )
        self.writer.append_data(np.array(image))
        if not self.poster_written and now >= 4:
            image.save(self.output / "poster.jpg")
            image.save(self.output / "prediction-occupancy.png")
            self.poster_written = True

    def close(self):
        self.writer.close()
        self.renderer.close()
