"""Prepare the live poster from archived evidence; does not rerun simulations.

Run from the repository root:
    uv run --no-project python webpage/scripts/prepare_assets.py
Requires ffmpeg and the pinned origin/madhu commit in the local Git object store.
"""
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "webpage"
PROJECT = ROOT / "pred-safety-autdrive"
CARLA_REF = "0360c921ad1af1e8fd7be2e509341d18c1a07fc9"


def git_bytes(path):
    return subprocess.check_output(["git", "show", f"{CARLA_REF}:{path}"], cwd=ROOT)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    for folder in ("assets/videos", "assets/images", "data"):
        (WEB / folder).mkdir(parents=True, exist_ok=True)
    sources = {}
    for kind in ("intersection", "lane_change", "overtaking"):
        stem = f"{kind}-code-as-world"
        for suffix, destination in (
            (".mp4", f"assets/videos/mujoco-{kind}.mp4"),
            ("-labeled.jpg", f"assets/images/mujoco-{kind}.jpg"),
        ):
            source = PROJECT / "slides/assets/maneuvers" / (stem + suffix)
            shutil.copy2(source, WEB / destination)
            sources[destination] = {"path": str(source.relative_to(ROOT)),
                                    "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    for name in ("input.txt", "output.txt", "measurements.json", "occupancy.json", "occupancy-times.json"):
        shutil.copy2(PROJECT / "data/maneuvers/vlm-example" / name, WEB / "data" / name)
    shutil.copy2(PROJECT / "slides/assets/maneuvers/model-input.png", WEB / "assets/images/model-input.png")
    shutil.copy2(PROJECT / "poster/assets/university-of-michigan.svg", WEB / "assets/images/university-of-michigan.svg")
    shutil.copy2(ROOT / "poster/vlm-guided-predictive-safety-poster.pdf", WEB / "assets/poster.pdf")
    shutil.copy2(PROJECT / "data/maneuvers/summary.json", WEB / "data/mujoco-summary.json")
    shutil.copy2(PROJECT / "data/maneuvers/control-profile.json", WEB / "data/control-profile.json")
    shutil.copy2(ROOT / "poster/poster-evidence.json", WEB / "data/poster-evidence.json")
    controllers = {}
    for key in ("gk_vlm_json_annot", "gk_cv", "gk_semantic", "gk_oracle", "nominal"):
        rows = [json.loads(line) for line in git_bytes(f"data/closed_loop/{key}/results.jsonl").splitlines() if line.strip()]
        successes = [r["time_to_goal"] for r in rows if r["goal_reached"]]
        controllers[key] = {
            "runs": len(rows), "goals": sum(r["goal_reached"] for r in rows),
            "collisions": sum(r["collision"] for r in rows),
            "mean_time_to_goal_s": sum(successes) / len(successes),
            "time_denominator": len(successes),
        }
    write_json(WEB / "data/carla-results.json",
               {"source_commit": CARLA_REF, "source_branch": "madhu", "results": controllers})
    for seed in (10006, 10019):
        source = f"poster_carla/videos/{seed}_sidebyside_overview.mp4"
        payload = git_bytes(source)
        destination = f"assets/videos/carla-{seed}.mp4"
        # Keep source dimensions, frame rate, timeline and all original annotations.
        # Re-encode only for web transfer size, with metadata at the beginning.
        with tempfile.TemporaryDirectory(prefix="rob535-video-") as temporary:
            original = Path(temporary) / "source.mp4"
            original.write_bytes(payload)
            if not (WEB / destination).exists():
                subprocess.run([
                    "ffmpeg", "-v", "error", "-y", "-i", str(original),
                    "-c:v", "libx264", "-preset", "medium", "-crf", "25",
                    "-pix_fmt", "yuv420p", "-threads", "2", "-an",
                    "-movflags", "+faststart", str(WEB / destination),
                ], check=True)
        subprocess.run([
            "ffmpeg", "-v", "error", "-y", "-ss", "4", "-i", str(WEB / destination),
            "-frames:v", "1", "-q:v", "2", str(WEB / f"assets/images/carla-{seed}.jpg"),
        ], check=True)
        sources[destination] = {"path": source, "commit": CARLA_REF,
                                "source_sha256": hashlib.sha256(payload).hexdigest(),
                                "transcode": "H.264 CRF 25, original dimensions/rate, faststart"}
    write_json(WEB / "data/media-provenance.json", sources)
    print("Prepared recorded media, exact VLM example, occupancy and verified results.")


if __name__ == "__main__":
    main()
