# Driving poster

[The exported PDF](../../poster/vlm-guided-predictive-safety-poster.pdf) and the adjacent SVG in the repository's top-level `poster/` folder are the same
single-page poster at **34 × 56 inches, portrait**. This exactly matches the
2448 × 4032 point page of the supplied `Eclares_Poster_ICRA_2024_Final.pdf`.
There is no added bleed or automatic fit-to-page scaling. Print at 100%.

The layout follows the reference's serif typography, yellow section rail,
horizontal sections, and University of Michigan wordmark. The two-line wordmark
matches the user's supplied reference; its vector source is archived in
`assets/university-of-michigan.svg` from
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:University_of_Michigan_logo.svg).
The adjacent PNG is a high-resolution rendering, embedded without downsampling.
Other figures are newly drawn, taken from this project's recorded MuJoCo runs,
or extracted from the user-supplied CARLA contact sheet.

## Rebuild with uv

Run from `pred-safety-autdrive`:

```sh
MPLCONFIGDIR=/tmp/rob535-poster-mpl UV_CACHE_DIR=/tmp/uv-cache uv run --no-project --python 3.12 \
  --with matplotlib==3.8.2 --with pillow==10.2.0 --with pypdf==6.21.4 \
  python poster/build_poster.py
```

Install Tectonic, Poppler (`pdftocairo`, `pdftoppm`, `pdftotext`), and the DejaVu
Serif / DejaVu Math TeX Gyre fonts. The first Tectonic run downloads its TeX
packages; later runs use its cache. If the default cache is not writable, set
`XDG_CACHE_HOME` to a writable directory.

The builder requires a Python version supported by Matplotlib 3.8.2 (for example
3.12). It reads archived results, not a new simulation. It also writes an evidence
manifest and a PNG review image. The motivation, preliminaries and method use `motivation.tex`,
`preliminaries.tex` and `method.tex`, with one shared typography definition in `panel_style.tex`: 38.4 bp regular body text (previously 32 bp) and
48 bp bold titles. The yellow left-side section titles are 34.8 pt (previously
29 pt), and the MuJoCo scenario titles are 36 pt (previously 30 pt).
All three panels select standard Computer Modern text and
math through `standardlatexfonts`.
Tectonic compiles the actual LaTeX; `latex_panels.py` merges
those vector pages into the PDF and their Cairo vector exports into the SVG.
Both formats preserve equation spacing. These panels remain editable through
the TeX sources; their SVG glyphs are outlined. The motivation is a transparent LaTeX text overlay on the existing car/pedestrian
drawing; its scene geometry is preserved and explanatory prose is compressed.
Body text, equations, captions and table entries are 120% of their previous
sizes. Already-enlarged section and method headings retain their sizes. Text
was compressed and reflowed without changing the page dimensions. The three
conformal steps, symbol definitions, equations and coverage assumptions remain.
Other poster prose remains
SVG text with embedded fonts. No panel is rasterized. The builder checks text bounds
and rejects missing glyphs or overfull TeX boxes.

## Evidence and scope

- Outcome counts: `data/maneuvers/summary.json` (27 bicycle-model runs). The
  displayed table compares VLM + conformal + Gatekeeper with the nominal
  controller, nine runs each. The archived velocity-baseline results are retained
  in the data and evidence manifest but omitted from this poster at the user's request.
- Results figures: `result_figures.py` draws three spatial views from saved
  `trajectory.csv` and `forecasts.json.gz`: intersection seed 23000 at 6.6-7.6 s,
  lane-change seed 23000 at 4-6 s, and overtaking seed 23001 at 6-12 s. Each view
  shows recorded ego motion, its physical footprints at the interval endpoints,
  and a traffic forecast issued at the interval start. The shaded occupancy
  belongs to the interval end and includes the traffic car body; the dashed
  line is its center forecast. Distant cars outside each view are omitted.
  The views are from completed runs; displayed per-task and overall counts
  include all test runs, including both failures. These are vector graphics,
  with no position-versus-time graph. Physical vehicle dimensions and equal
  road-axis scales preserve footprint geometry. Source paths, times and plotted
  coordinates are stored separately for each scenario in the evidence manifest.
- Method input image: `assets/vlm-input-lane-change.png`, copied unchanged from
  the model cache for lane-change seed 23000 at simulation time 0. The VLM panel
  shows its output fields and the allowed actions, not a recorded response.
- GPU timing: 36 unique non-cache-hit test responses under
  `data/maneuvers/*/23*/code-as-world/model-responses.json`.
- CPU verification timing: `data/maneuvers/control-profile.json`.
- CARLA figures and results: the user-supplied contact sheet, archived at
  `../../poster/sources/CARLA_CONTACT_SHEET.pdf`. `assets/carla/results.json`
  records its SHA-256, source pages, embedded image indices, frame timestamps,
  and the full five-controller table transcribed from page 2. The CARLA panel
  starts with the Town15 scenario schematic, then shows three timestamped
  overview frames each for seeds 10006 and 10019, followed by the table.
  Original 420-pixel-wide PDF images are preserved without generative edits,
  trajectory overlays, or inferred camera geometry. Fractional background
  crops are applied by vector clipping, without resampling or stretching the
  source; the ego car and all boxed people remain visible. Manually checked
  pedestrian boxes are the only overlays on the stills: no leader lines or text
  labels. Their source-pixel coordinates and crops are recorded in
  `assets/carla/results.json`. These are figure annotations, not detector output.
  MuJoCo views retain equal x/y scales and include the complete displayed
  trajectories and occupied regions. Display limits and scale factors are
  included in the evidence manifest. The timestamps and table are vector text. The source's 30 held-out seeds use physics ego, replayed
  exogenous traffic, and cached VLM answers. Raw CARLA episode logs were not
  provided, so these numbers are reported from the supplied evidence rather
  than independently recomputed. All four safety-filter variants report
  30/30 goals and zero collisions; these results do not establish a VLM safety
  advantage over the other Gatekeeper predictors. The method's detailed
  prompt example continues to describe the local MuJoCo implementation;
  the supplied CARLA figures do not establish identical predictor internals.
- Calibration and occupancy: `src/pred_safety_autdrive/maneuvers/calibration.py`.
- VLM prompt and motion forecasts: `src/pred_safety_autdrive/maneuvers/prediction.py`.

The objective uses the user's supplied wording exactly. The motivation restores
the original car-pedestrian interaction: a pedestrian at a crosswalk may enter the
road, prompting the lead vehicle to brake and reducing the following car's gap.
It distinguishes constant-velocity time-to-collision from predicting the crossing
and braking events. The figure is a motivating schematic, not a new measured
result or a claim that only a VLM could predict these events. Gatekeeper defines
the nominal tracking policy, backup policy and invariant backup set. It defines a candidate as nominal tracking followed by backup control,
checks candidate state and input constraints over the verification horizon,
and requires terminal entry into the backup set. It then chooses the latest
passing switch or retains the old commitment. The preliminaries include a braking figure with three switching times and
label the rejected, committed, and earlier valid candidates. The description
uses the paper's nominal construction (Definitions 5–8), without presenting its
robust theorem. The schematic uses position and velocity,
not a claim that an arbitrary stopped car is safe in moving traffic. Conformal
prediction starts with its purpose: form prediction regions with a chosen
coverage level. The preliminaries use a general calibration sample size n and
miscoverage level alpha, without experiment-specific values or numerical toy
examples. They compare a prediction and observation at the same future time,
define R_i as the maximum scaled error across a complete driving episode, and
select the finite-sample order statistic at rank ceil((n+1)(1-alpha)); q is
infinite if that rank exceeds n. The predicted center is expanded by q times
the training scales. The implemented error is the scaled 2D Euclidean norm over
every car, issued forecast and future step. Calibration counts remain in the
saved experiment artifacts. The rectangle is a center region, not the car footprint.
The method uses one left-to-right row: Observe, Predict, Forecast, Occupancy,
Gatekeeper. Each numbered stage has a visual and a brief description carrying
its inputs and outputs. The stage columns have 69 pt gutters; the separate
output-box row was removed because it repeated those descriptions. The return
arrow names acceleration and steering and is separated from the example below.
Below the row, a compact "Possible choices" block explains that the prompt
limits the action vocabulary to the motion model's supported behaviors:
continue or brake. Speed and delay remain numerical predictions. A short prompt
and a JSON response show a traffic car
approaching stopped traffic at 8 m/s: brake, target_speed 2 m/s, delay 1 s.
This means maintain the measured speed for the delay, then decelerate toward the
target; it does not mean the target is reached at the end of the delay.
The example is explanatory, not a recorded VLM call or an additional result.
Choices, example prompt, JSON response and motion model form four columns with
90 pt gutters and arrows beside their contents, clear of the headings. The
example holds the initial speed during
the delay, then approaches the target at a bounded rate. Travel during each
step is the average of its endpoint speeds times the step duration, matching
the traffic forecast integrator. The reflowed method panel is 900 pt high. The
results section is split vertically: recorded MuJoCo evidence on the left and
supplied CARLA scenarios, still sequences, and results on the right. The VLM label omits the
checkpoint size. Forecast dots represent alternative car centers at one future time; the
occupancy graphic labels the possible-center boundary and the filled area that
includes the car body. Descriptions explain the conformal margin, route/speed
restriction and footprint expansion. Gatekeeper uses bicycle-model candidates,
checks occupancy and constraints, and requires entry into the backup set.
Acceleration and steering close the loop through the next observation.

The poster presents the implemented PSS-style event-to-motion-to-occupancy
pipeline with Gatekeeper as the safety filter. It does not claim to implement
PSS's backup-CBF optimization. Motivation, Gatekeeper, the conformal error/center-region diagrams
and method panels 2-5 and the prompt/response example are explanatory illustrations, not measured trajectories
or calibration values. The preliminaries use simplified notation: the backup set is B (C_k in the
paper), S denotes a safe-state set, and time zero is the current update. The
candidate must evolve under vehicle dynamics from the current state; it is not
the raw planner reference. The paper's nominal guarantee needs an initially
valid commitment, conservative safe-set predictions that remain valid after
updates, and exact tracking under its controller assumptions. Empirical tracking
margins do not establish its robust theorem. The implementation uses a fixed
8 s verification horizon with finitely many tested switch delays and checks
retained commitments; the paper defines the terminal time as switch delay plus
a fixed backup duration. These are not asserted to be identical constructions.
Known traffic routes, bounded speeds and no new cars are assumed for the
implemented backup continuation. VLM events update every 8 s; numerical
forecasts and control updates occur every 0.2 s, with simulation paused during
model inference. Conformal coverage is joint over sampled positions in one new
episode, marginal over exchangeable calibration/test episodes, not collision
probability. The MuJoCo trajectory/forecast plots and outcome counts are
recorded evidence. Their source paths, timestamps and plotted coordinates are
included in the top-level `poster/poster-evidence.json`. The CARLA evidence is
recorded separately in that manifest, including its source and limitations.
The MuJoCo table does not establish a VLM advantage over the velocity baseline
that is omitted from that comparison.

All modifications for this artifact belong to the `kaleb` branch. No runtime
simulation, calibration, report, or slide files are changed by this builder.
