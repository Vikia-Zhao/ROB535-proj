import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import AGENTS
from .scene import scene_xml


def font(size):
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()


def camera():
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [39, 0, 0]
    cam.distance, cam.azimuth, cam.elevation = 64, 90, -58
    return cam


class ObservationCamera:
    """Render only observed tracks, never future states or the ego candidate.

    A fixed traffic-camera view is identical during calibration and deployment.
    Tracks currently come from a simulated sensor, not image detection.
    """

    def __init__(self):
        self.model = mujoco.MjModel.from_xml_string(scene_xml())
        self.data = mujoco.MjData(self.model)
        self.data.qpos[0] = -1000  # Remove ego (including its decorative geometry).
        self.renderer = mujoco.Renderer(self.model, height=384, width=640)
        self.cam = camera()
        self.cam.lookat[:] = [40, 0, 0]
        self.cam.distance = 39

    def render(self, obs):
        for i, name in enumerate(AGENTS):
            index = self.model.body(name).mocapid[0]
            self.data.mocap_pos[index] = [*obs.positions[i], 0]
            self.data.mocap_quat[index] = [0, 0, 0, 1] if name == "oncoming" else [1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera=self.cam)
        return Image.fromarray(self.renderer.render())

    def close(self):
        self.renderer.close()


class Recorder:
    def __init__(self, sim, output, fps):
        self.sim, self.output = sim, Path(output)
        self.renderer = mujoco.Renderer(sim.model, height=576, width=1280)
        self.cam = camera()
        self.writer = imageio.get_writer(
            self.output / "simulation.mp4",
            fps=fps,
            codec="libx264",
            quality=8,
            macro_block_size=16,
            ffmpeg_log_level="error",
        )
        self.next_step = 0
        self.snapshots = set()

    def geom(self, kind, size, pos, color):
        scene = self.renderer.scene
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(
            scene.geoms[scene.ngeom],
            kind,
            np.array(size, dtype=float),
            np.array(pos, dtype=float),
            np.eye(3).ravel(),
            np.array(color, dtype=np.float32),
        )
        scene.ngeom += 1

    def add(self, decision, trace, collided):
        self.cam.lookat[:] = [np.clip(self.sim.ego.x + 15, 20, 67), 0, 0]
        self.cam.distance, self.cam.elevation = 45, -48
        self.sim.model.vis.headlight.ambient[:] = [0.4, 0.4, 0.4]
        self.sim.model.vis.headlight.diffuse[:] = [0.7, 0.7, 0.7]
        self.renderer.update_scene(self.sim.data, camera=self.cam)
        now = float(self.sim.data.time)
        plan = decision.plan
        for i in range(0, len(plan.times), 8):
            if plan.times[i] < now:
                continue
            nominal = plan.times[i] < plan.issued_at + plan.prefix
            color = [0.2, 0.95, 0.65, 0.9] if nominal else [0.95, 0.35, 0.30, 0.85]
            self.geom(mujoco.mjtGeom.mjGEOM_SPHERE, [0.11, 0, 0], [plan.xs[i], -1.8, 0.2], color)
        if decision.tube is not None:
            tube = decision.tube
            for k in (10, 20, 30):
                for j in (0, 1):
                    half = np.minimum(tube.half_sizes[k, j], [15, 7])
                    if not np.isfinite(half).all():
                        continue
                    color = [0.96, 0.65, 0.12, 0.10] if j == 0 else [0.92, 0.24, 0.4, 0.10]
                    self.geom(
                        mujoco.mjtGeom.mjGEOM_BOX, [*half, 0.03], [*tube.centers[k, j], 0.13], color
                    )
        frame = Image.new("RGB", (1280, 800), "#101b29")
        frame.paste(Image.fromarray(self.renderer.render()), (0, 0))
        draw = ImageDraw.Draw(frame)
        draw.rectangle((0, 0, 1280, 78), fill="#101b29")
        draw.text((28, 12), "PREDICTIVE SEMANTIC SAFETY", font=font(23), fill="#f3f6fa")
        draw.text(
            (29, 45),
            "CROSSWALK  /  CAUSAL TRAFFIC FORECAST  /  VERIFIED BRAKING BACKUP",
            font=font(13),
            fill="#9fb3c9",
        )
        status_color = "#ef7280" if collided or not decision.certified else "#68dfbd"
        label = "COLLISION" if collided else decision.status.replace("_", " ")
        draw.text((28, 596), label, font=font(25), fill=status_color)
        event = decision.tube.event if decision.tube else decision.reason
        draw.text((28, 635), event[:95], font=font(18), fill="#d7e3ee")
        draw.text(
            (28, 668),
            "Green: nominal prefix     Coral: braking suffix     Shaded: future occupancy",
            font=font(15),
            fill="#93abc0",
        )
        draw.text(
            (28, 705),
            f"TIME  {now:05.2f} s       SPEED  {self.sim.ego.speed:4.1f} m/s       PREFIX  {decision.prefix:.1f} s",
            font=font(19),
            fill="#eaf1f6",
        )
        draw.text(
            (28, 748),
            "Simulation research prototype  |  Position tracking + event hypotheses + episode conformal calibration",
            font=font(13),
            fill="#93abc0",
        )
        # Compact time history shows intervention without obscuring the 3D scene.
        x0, y0, w, h = 925, 620, 320, 120
        draw.text((x0, 590), "EGO SPEED", font=font(14), fill="#b7c9db")
        draw.line((x0, y0 + h, x0 + w, y0 + h), fill="#496078", width=1)
        points = [
            (x0 + row["time"] / self.sim.config.duration * w, y0 + h - row["speed"] / 10 * h)
            for row in trace
        ]
        if len(points) > 1:
            draw.line(points, fill="#55c5e5", width=3)
        self.writer.append_data(np.asarray(frame))
        for target in (0, 3, 6, 10, 15):
            if now >= target and target not in self.snapshots:
                frame.save(self.output / f"frame-{target:02d}s.png")
                self.snapshots.add(target)
        frame.save(self.output / "latest.png") if collided else None

    def close(self):
        self.writer.close()
        self.renderer.close()


def write_benchmark_summary(path, results):
    Path(path).write_text(json.dumps(results, indent=2, allow_nan=False))
