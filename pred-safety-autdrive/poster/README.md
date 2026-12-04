# Driving poster

`output/vlm-guided-predictive-safety-poster.pdf` and the adjacent SVG are the same
single-page poster at **34 × 56 inches, portrait**. This exactly matches the
2448 × 4032 point page of the supplied `Eclares_Poster_ICRA_2024_Final.pdf`.
There is no added bleed or automatic fit-to-page scaling. Print at 100%.

The layout follows the reference's serif typography, yellow section rail,
horizontal sections, and University of Michigan wordmark. The two-line wordmark
matches the user's supplied reference; its vector source is archived in
`assets/university-of-michigan.svg` from
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:University_of_Michigan_logo.svg).
The adjacent PNG is a high-resolution rendering, embedded without downsampling.
Other figures are newly drawn or cropped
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
- Results images: the **current MuJoCo scene** cropped from first-test frames in
  `slides/assets/maneuvers/*-code-as-world-labeled.jpg`. These show physical cars,
  with labels identifying our car and both traffic cars. The videos separately
  show forecasts at +1, +2 and +3 seconds.
- Method input image: `assets/vlm-input-lane-change.png`, copied unchanged from
  the model cache for lane-change seed 23000 at simulation time 0. The example
  output is the passing car's recorded `continue`, 10.17 m/s, 0 s response in
  `data/maneuvers/lane_change/23000/code-as-world/model-responses.json`.
- GPU timing: 36 unique non-cache-hit test responses under
  `data/maneuvers/*/23*/code-as-world/model-responses.json`.
- CPU verification timing: `data/maneuvers/control-profile.json`.
- Calibration and occupancy: `src/pred_safety_autdrive/maneuvers/calibration.py`.
- VLM prompt and motion forecasts: `src/pred_safety_autdrive/maneuvers/prediction.py`.

The objective uses the user's supplied wording exactly. The motivation restores
the original car-pedestrian interaction: a pedestrian at a crosswalk may enter the
road, prompting the lead vehicle to brake and reducing the following car's gap.
It distinguishes constant-velocity time-to-collision from predicting the crossing
and braking events. The figure is a motivating schematic, not a new measured
result or a claim that only a VLM could predict these events. Gatekeeper defines
the nominal policy, backup policy, invariant backup set, candidate trajectory and
committed trajectory before stating the acceptance conditions. Conformal
prediction is organized as score, calibration threshold and prediction region.
The method has five illustrated steps with explicit observations, VLM outputs,
motion forecasts, occupied regions and executed commands.

The poster presents the implemented PSS-style event-to-motion-to-occupancy
pipeline with Gatekeeper as the safety filter. It does not claim to implement
PSS's backup-CBF optimization. Motivation, Gatekeeper, sorted calibration scores
and method panels 3-5 are explanatory illustrations, not measured trajectories
or calibration values. The Gatekeeper backup-set condition is the nominal
invariance requirement; empirical tracking margins do not establish the paper's
robust theorem. Conformal coverage is joint over sampled positions in one new
episode, marginal over exchangeable calibration/test episodes, not collision
probability. The three MuJoCo scene images and outcome counts are recorded evidence.
CARLA integration/evaluation is explicitly planned; its results panel is reserved.

All modifications for this artifact belong to the `kaleb` branch. No runtime
simulation, calibration, report, or slide files are changed by this builder.
