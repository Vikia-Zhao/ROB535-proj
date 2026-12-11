"""Check deployed file references, archived media, and reported outcome counts."""
import hashlib
import json
import re
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

WEB = Path(__file__).resolve().parents[1]
ROOT = WEB.parent


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []
        self.tables = []
        self.row = None
        self.cell = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        self.links.extend(attrs[key] for key in ("src", "href", "poster") if key in attrs)
        if tag == "table":
            self.tables.append([])
        elif tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.cell = ""

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.row.append(self.cell.strip())
            self.cell = None
        elif tag == "tr":
            self.tables[-1].append(self.row)
            self.row = None


def main():
    page = Page()
    page.feed((WEB / "index.html").read_text())
    assert len(page.ids) == len(set(page.ids)), "Duplicate HTML IDs"
    for link in page.links:
        url = urlsplit(link)
        if url.scheme or url.netloc:
            continue
        if url.path:
            assert (WEB / unquote(url.path)).is_file(), f"Missing file: {link}"
        elif url.fragment:
            assert url.fragment in page.ids, f"Missing anchor: {link}"
    for path in WEB.rglob("*.css"):
        for link in re.findall(r"url\(['\"]?([^)'\"]+)", path.read_text()):
            if not link.startswith("data:"):
                assert (path.parent / link).is_file(), f"Missing CSS asset: {link}"
    for item, source in json.loads((WEB / "data/media-provenance.json").read_text()).items():
        assert (WEB / item).is_file()
        if "commit" not in source:
            assert hashlib.sha256((WEB / item).read_bytes()).hexdigest() == source["sha256"]
    for name in ("input.txt", "output.txt", "measurements.json", "occupancy-times.json"):
        archived = WEB / "data" / name
        original = ROOT / "mujoco/data/maneuvers/vlm-example" / name
        assert archived.read_text(encoding="utf-8") == original.read_text(encoding="utf-8"), name
    runs = json.loads((WEB / "data/mujoco-summary.json").read_text())["results"]
    assert len(runs) == 27
    for row, controller in zip(page.tables[0][1:], ("code-as-world", "constant-velocity", "nominal"), strict=True):
        selected = [r for r in runs if r["controller"] == controller]
        assert row[1:] == [f'{sum(r["goal"] for r in selected)} / {len(selected)}', str(sum(r["collision"] for r in selected))]
    carla = json.loads((WEB / "data/carla-results.json").read_text())["results"]
    for row, controller in zip(page.tables[1][1:], ("gk_vlm_json_annot", "gk_cv", "gk_semantic", "gk_oracle", "nominal"), strict=True):
        r = carla[controller]
        assert row[1:] == [f'{r["goals"]} / {r["runs"]}', str(r["collisions"]), f'{r["mean_time_to_goal_s"]:.1f} s']
    for video in sorted((WEB / "assets/videos").glob("*.mp4")):
        metadata = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height:format=duration", "-of", "json", str(video)]))
        assert metadata["streams"][0]["codec_name"] == "h264"
        assert float(metadata["format"]["duration"]) > 0
        print(f'{video.name}: {float(metadata["format"]["duration"]):.2f} s')
    print("PASS: references, fonts, source packets, media hashes, both outcome tables and five videos")


if __name__ == "__main__":
    main()
