# Live poster

Published at <https://kalebbennaveed.github.io/rob-535-predictive-autonomous-driving/>.
This copy comes from Kaleb Ben Naveed's [original website source](https://github.com/Vikia-Zhao/ROB535-proj/tree/c538866/webpage). The hosted site and its slides are maintained separately.

This is a static HTML/CSS/JavaScript page. It needs no build service or application server.
KaTeX 0.16.22 and its fonts are served locally; its MIT license is in `vendor/katex/LICENSE`.
The page is unlisted (`noindex,nofollow`, no homepage link), but publicly accessible.

## Preview

From the repository root:

```sh
python -m http.server 8766 --bind 127.0.0.1 --directory webpage
```

Open <http://127.0.0.1:8766/>. Opening the HTML directly as a file will prevent browsers
from fetching the archived JSON and text examples.

## Content and evidence

- `gatekeeper.js` adapts the **six-step animation from `pred-safety-autdrive/slides/teaching.js`**.
  It preserves the same double-integrator example, switching times, candidate rejection,
  accepted trajectory and controls. The safe/backup sets are labeled S/B to match the poster.
  These values are illustrative, not experimental outcomes.
- `app.js` provides the conformal worked example, traffic-motion example, recorded occupancy
  viewer and MuJoCo scenario selector. It never runs a VLM or either simulator.
- `data/input.txt`, `output.txt`, `measurements.json` and `assets/images/model-input.png`
  belong to the same archived MuJoCo call: intersection, seed 23000, time 8 s.
- `data/occupancy-times.json` stores the actual verifier's whole-car regions over three
  future intervals. Display coordinates are rotated so route progress is horizontal;
  the physical aspect ratio and scale are preserved.
- All three MuJoCo recordings are the first held-out seed, 23000. The overtaking video
  is a timeout, explicitly labeled as such. The aggregate table uses all nine runs.
- CARLA videos and 150 controller-run records come from commit
  `0360c921ad1af1e8fd7be2e509341d18c1a07fc9` on `madhu`, under `poster_carla/videos`
  and `data/closed_loop`. The recordings are rendered replays of logged trajectories.
  The underlying experiments use physics-controlled ego motion, replayed traffic and
  cached VLM predictions. CARLA uses a different prediction schema and longitudinal
  Gatekeeper rollout; the page describes that distinction.
- `media-provenance.json` identifies source files and hashes. CARLA time-to-goal means
  exclude failed runs; the nominal controller's mean has only two successful samples.

## Rebuild assets

The checked-in assets are sufficient to serve the page. To regenerate them, install
FFmpeg and make the pinned CARLA commit available in the local Git object store:

```sh
git fetch origin madhu
python webpage/scripts/prepare_assets.py
python webpage/scripts/validate.py
```

The archived poster PDF and poster evidence are kept as published. The script copies existing MuJoCo videos, archives the exact input/output packet, and
recomputes the CARLA table from run logs. CARLA MP4s are transcoded to H.264 CRF 25 with
their original dimensions, frame rate, timeline and annotations; `faststart` permits
progressive playback. Existing web transcodes are reused. Remove just those generated
MP4s first if intentionally re-encoding. No experiment is rerun.
