# Driving poster

`output/vlm-guided-predictive-safety-poster.pdf` and the adjacent SVG are the same
single-page poster at **34 × 56 inches, portrait**. This exactly matches the
2448 × 4032 point page of the supplied `Eclares_Poster_ICRA_2024_Final.pdf`.
There is no added bleed or automatic fit-to-page scaling. Print at 100%.

The layout follows the reference's serif typography, yellow section rail,
horizontal sections, and Michigan Robotics wordmark. The wordmark image was
cropped from the supplied reference. Other figures are newly drawn or cropped
from this project's recorded MuJoCo frames.

## Rebuild with uv

Run from `pred-safety-autdrive`:

```sh
MPLCONFIGDIR=/tmp/rob535-poster-mpl uv run --no-project --python 3.12 \
  --with matplotlib==3.8.2 --with pillow==10.2.0 \
  python poster/build_poster.py
```

The builder requires a Python version supported by Matplotlib 3.8.2 (for example
3.12). It reads archived results, not a new simulation. It also writes an evidence
manifest and a PNG review image. The PDF embeds its fonts. The SVG embeds fonts
and images, keeps prose editable, and outlines equations to preserve mathematical
spacing across SVG renderers.

## Evidence and scope

- Outcome counts: `data/maneuvers/summary.json` (27 bicycle-model runs).
- Images: first-test frames in `slides/assets/maneuvers/*-code-as-world.jpg`.
- GPU timing: 36 unique non-cache-hit test responses under
  `data/maneuvers/*/23*/code-as-world/model-responses.json`.
- CPU verification timing: `data/maneuvers/control-profile.json`.
- Calibration and occupancy: `src/pred_safety_autdrive/maneuvers/calibration.py`.
- VLM prompt and motion forecasts: `src/pred_safety_autdrive/maneuvers/prediction.py`.

The poster presents the implemented PSS-style event-to-motion-to-occupancy
pipeline with Gatekeeper as the safety filter. It does not claim to implement
PSS's backup-CBF optimization. The Gatekeeper plot and the small occupancy
construction diagram are explanatory illustrations, not recorded trajectories.
The three MuJoCo scene images and outcome counts are recorded evidence.
CARLA integration/evaluation is explicitly planned; its results panel is reserved.

All modifications for this artifact belong to the `kaleb` branch. No runtime
simulation, calibration, report, or slide files are changed by this builder.
