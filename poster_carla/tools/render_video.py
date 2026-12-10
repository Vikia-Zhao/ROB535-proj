"""Replay whole closed-loop runs in CARLA and record poster/presentation videos (20 fps).

    uv run python poster_carla/tools/render_video.py [--only seed:controller] [--size 1280x720]

Per run: <seed>_<controller>_{chase,overview}.mp4 with a HUD (time, speed, Gatekeeper status).
Then side-by-side videos (no filter | VLM + conformal + Gatekeeper) per seed and camera.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_stills as rs  # noqa: E402

carla = rs.carla
ROOT = rs.ROOT
OUT = ROOT / "poster_carla" / "videos"
FPS = 20
RUNS = [(10019, "nominal"), (10019, "gk_vlm_json_annot"), (10006, "nominal"), (10006, "gk_vlm_json_annot"),
        (10019, "only_vlm_json_annot"), (10019, "gk_nocp_vlm_json_annot")]
CAMS = ("chase", "overview")
TITLE = {"nominal": "No safety filter", "gk_vlm_json_annot": "VLM + conformal + Gatekeeper",
         "only_vlm_json_annot": "VLM only (no conformal, no Gatekeeper)",
         "gk_nocp_vlm_json_annot": "VLM + Gatekeeper, no conformal"}
STATUS_COLOR = {"COMMIT": (8, 127, 166), "RETAIN_BACKUP": (206, 148, 47), "HOLD_TERMINAL": (134, 83, 162),
                "CERTIFIED_BRAKE": (134, 83, 162), "EMERGENCY_UNCERTIFIED": (176, 88, 42),
                "VLM_CRUISE": (8, 127, 166), "VLM_BRAKE": (134, 83, 162)}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(size):
    try:
        return ImageFont.truetype(FONT, size)
    except OSError:
        return ImageFont.load_default()


def hud(img, ctl, t, speed, status, crashed):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im, "RGBA")
    W, H = im.size
    s = H / 720
    d.rectangle([0, 0, W, int(56 * s)], fill=(22, 36, 46, 210))
    d.text((int(18 * s), int(12 * s)), TITLE[ctl], font=font(int(28 * s)), fill="white")
    txt = f"t = {t:5.2f} s    {speed:4.1f} m/s"
    tw = d.textlength(txt, font=font(int(26 * s)))
    d.text((W - tw - int(18 * s), int(14 * s)), txt, font=font(int(26 * s)), fill="white")
    if status and ctl != "nominal":
        f = font(int(24 * s))
        tw = d.textlength(status, font=f)
        x0, y0 = int(18 * s), H - int(52 * s)
        d.rounded_rectangle([x0, y0, x0 + tw + int(24 * s), y0 + int(38 * s)], radius=int(8 * s),
                            fill=STATUS_COLOR.get(status, (82, 96, 107)) + (230,))
        d.text((x0 + int(12 * s), y0 + int(6 * s)), status, font=f, fill="white")
    if crashed:
        f = font(int(64 * s))
        msg = "COLLISION"
        tw = d.textlength(msg, font=f)
        d.rectangle([0, int(70 * s), W, int(170 * s)], fill=(176, 88, 42, 220))
        d.text(((W - tw) / 2, int(82 * s)), msg, font=f, fill="white")
    return np.asarray(im)


def load_extra(seed, ctl):
    import csv
    d = ROOT / "data" / "closed_loop" / ctl / f"seed_{seed:05d}"
    rows = list(csv.DictReader(open(d / "trajectory.csv")))
    return [float(r["speed"]) for r in rows], [r["status"] for r in rows]


def render_run(session, cfg, seed, ctl, hold_s):
    ep = rs.sample_episode(seed, cfg)
    t_log, pose = rs.load_traj(seed, ctl)
    speed, status = load_extra(seed, ctl)
    crashed_run = len(t_log) > len(speed)  # load_traj appended the collision pose
    paths = {c: OUT / f"{seed}_{ctl}_{c}.mp4" for c in CAMS}
    writers = {c: imageio.get_writer(paths[c], fps=FPS, codec="libx264", quality=8, macro_block_size=8)
               for c in CAMS}
    scene = rs.CarlaScene(session.client, cfg, ep, ego_mode="kinematic", session=session, camera=False)
    with scene:
        rig = rs.Rig(scene, cfg)
        fr = scene.frame
        n = len(t_log)
        for k in range(-rs.WARMUP, n):  # warm-up ticks at t = 0 (walker animation, TAA)
            kk = max(k, 0)
            scene.index = kk
            scene._command_agents(kk)
            x, y, yaw = pose[kk]
            scene.ego.set_transform(fr.carla_transform(carla, float(x), float(y), float(yaw), z_off=0.0))
            rig.place_free(float(x))
            fid = scene.world.tick()
            imgs = rig.grab(fid)
            if k < 0:
                continue
            crashed = crashed_run and k == n - 1
            sp = speed[min(kk, len(speed) - 1)]
            st = status[min(kk, len(status) - 1)]
            for c in CAMS:
                f = hud(imgs[c], ctl, float(t_log[kk]), sp, st, crashed)
                reps = int(hold_s * FPS) if crashed or k == n - 1 else 1
                for _ in range(reps):
                    writers[c].append_data(f)
            if k % 100 == 0:
                print(f"[{seed} {ctl}] t={t_log[kk]:5.2f} x={x:6.2f}", flush=True)
    for w in writers.values():
        w.close()
    print("wrote", *paths.values(), flush=True)
    return True


def side_by_side(seed, cam):
    """Nominal (left) freezes on its collision frame while the Gatekeeper run (right) continues."""
    p = OUT / f"{seed}_sidebyside_{cam}.mp4"
    ra = imageio.get_reader(OUT / f"{seed}_nominal_{cam}.mp4")
    rb = imageio.get_reader(OUT / f"{seed}_gk_vlm_json_annot_{cam}.mp4")
    w = imageio.get_writer(p, fps=FPS, codec="libx264", quality=8, macro_block_size=8)
    it_a, fa = iter(ra), None
    for fb in rb:
        fa = next(it_a, fa)
        gap = np.full((fb.shape[0], 8, 3), 255, np.uint8)
        w.append_data(np.concatenate([fa, gap, fb], axis=1))
    w.close()
    ra.close()
    rb.close()
    print("wrote", p, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="seed:controller ...")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--hold", type=float, default=2.0, help="seconds to hold the final frame")
    args = ap.parse_args()
    rs.W, rs.H = (int(v) for v in args.size.split("x"))
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = rs.Config()
    client = carla.Client("localhost", 2000)
    client.set_timeout(120.0)
    with rs.CarlaSession(client, cfg) as session:
        for seed, ctl in RUNS:
            if args.only and f"{seed}:{ctl}" not in args.only:
                continue
            render_run(session, cfg, seed, ctl, args.hold)
    for seed in sorted({s for s, c in RUNS if not args.only or f"{s}:{c}" in args.only}):
        for cam in CAMS:
            if all((OUT / f"{seed}_{c}_{cam}.mp4").exists() for c in ("nominal", "gk_vlm_json_annot")):
                side_by_side(seed, cam)


if __name__ == "__main__":
    main()
