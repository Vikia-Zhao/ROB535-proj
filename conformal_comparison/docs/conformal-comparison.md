# MuJoCo crosswalk conformal comparison

From `conformal_comparison/`:

```sh
uv sync --frozen
MUJOCO_GL=disable uv run python -m pred_safety_autdrive.compare_conformal \
  --output outputs/conformal-comparison/semantic.json
```

The command runs the hand-written CPU semantic predictor and the closed-loop
MuJoCo crosswalk controller. It takes the predictor, target miscoverage, training
seeds, calibration seeds, and reference scales from the checked-in
`data/semantic.npz`. Pass `--methods box-aligned spread-adaptive` to run a
subset alongside the baseline. Use a fresh output filename for each run.
The JSON contains per-episode coverage, occupancy area, and controller metrics.
The branch's calibration changes are scoped to the crosswalk benchmark.

Each method calibrates one score per complete episode at 95% target coverage.
Training uses seeds 1000–1127, calibration uses 4000–4063, and the default test
uses 10000–10039. The fitted quantities use training or calibration episodes
only. Gatekeeper uses the same motion model, sample grid, and explicit map
support across runs.

## Methods

The trajectory predictor supplies the same forecasts to every method. Calibration
selects a threshold from the complete-episode scores. Each method turns that
threshold into position bounds at every forecast step, adds the actor's physical
footprint, and applies the scenario's motion constraints.

| Method | What the episode score measures | What Gatekeeper checks |
| --- | --- | --- |
| **Normalized L2 split CP** | Kaleb’s baseline takes the largest normalized Euclidean distance from the mean forecast across all actors, horizons, and forecast issues. | One axis-aligned rectangle per actor at each step. It encloses the calibrated ellipse and includes forecast spread. |
| **Box-aligned CP** | Takes the largest normalized absolute error in either coordinate across the episode. It uses the same training scales as the L2 baseline. | One directly calibrated rectangle per actor at each step, with forecast spread added. |
| **Spread-adaptive CP** | Uses a training-only linear fit per actor and coordinate to scale errors by how much the forecast hypotheses disagree. It then takes the largest normalized L2 error across the episode. | One rectangle per actor at each step. The calibrated margin depends on forecast disagreement, and the original additive spread is retained. |
| **Multimodal CP** | At each issue, scores each complete hypothesis by its worst normalized coordinate error across all actors and horizons, then keeps the best hypothesis score. The episode score is the worst of those issue scores. | A union of rectangles, one per hypothesis for each actor at each step. Gatekeeper checks the swept occupancy of every tube. |
| **Conformalized quantile regression (CQR)** | Learns the 10th and 90th percentiles of signed forecast error from training data. The score is the largest normalized amount by which the truth falls outside those bounds anywhere in the episode. | One rectangle per actor at each step. Its bounds can extend farther on one side of the forecast, such as behind a lead car that tends to brake sooner than predicted. |

Multimodal CP uses one complete hypothesis per forecast issue when scoring
coverage. The hypothesis can change at the next issue. CQR fits piecewise-constant
bounds by actor, horizon, coordinate, and forecast feature group. In the
crosswalk, those features are whether the predicted position starts within 8 m
longitudinally of the crosswalk and whether the initial predicted speed is at
least 1 m/s.

The JSON reports coverage of the statistical score and coverage of the
delivered occupancy after applying vehicle support and adding actor geometry.
Occupancy coverage requires one complete member per issue for multimodal tubes.
Area is the mean per-actor rectangle or rectangle-union area on the forecast
grid, before Gatekeeper's swept checks and additional map constraints. Stopped
time counts physics steps with absolute ego speed below 0.1 m/s.

## Measured results

MuJoCo 3.8.1, NumPy 2.5.5, 40 matched test episodes.

| Method | Whole-episode coverage | Mean area (m²) | Area change | Goals | Collisions | Certificate losses | Mean stopped time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normalized L2 split CP | 39/40 | 24.15 | Reference | 40/40 | 0 | 0 | 2.95 |
| Box-aligned | 39/40 | 22.19 | −8.1% | 40/40 | 0 | 0 | 2.98 |
| Spread-adaptive | 40/40 | 46.00 | +90.5% | 40/40 | 0 | 0 | 2.98 |
| Multimodal | 39/40 | 22.12 | −8.4% | 40/40 | 0 | 0 | 2.98 |
| Quantile regression | 39/40 | 23.24 | −3.8% | 40/40 | 0 | 0 | 2.94 |

Score and delivered-occupancy coverage agreed on every test episode. All
methods with 39/40 coverage missed the same sidewalk episode, seed 10019.
Every method issued finite occupancies at all 4,440 evaluated forecast times.
Mean goal time was approximately 17.09 s for all methods, and the largest
paired change on any seed was 0.06 s. The smaller regions did not translate into
a meaningful driving improvement in this benchmark.

Box-aligned CP is the simplest result to carry forward from this experiment.
It recovered nearly all the observed area reduction of the tube union and uses
the single-box verifier. The tested spread-adaptive fit traded nearly twice
the area for one additional covered episode. These are held-out results for the
CPU semantic predictor on this scenario family.

## Intersection, lane change, and overtaking

```sh
MUJOCO_GL=disable uv run python -m pred_safety_autdrive.maneuvers.compare_conformal \
  --output outputs/conformal-comparison/maneuvers
```

The maneuver comparison reruns nominal driving, normalized L2 split CP, and
the four variants in MuJoCo. Each CP method runs with constant velocity and
with Kaleb's exact archived Code-as-World responses. The original inference
cache lookup is used, with any cache miss treated as an error. Training seeds
21000–21003, calibration seeds 22000–22018, and held-out seeds 23000–23002
match the archive, separately for each maneuver and predictor.

The maneuver variants reuse Kaleb's route and speed support, actor dimensions,
and controller criteria. For quantile regression, the crosswalk-distance
feature becomes distance along the relevant route axis to a fixed scenario
reference: the ego lane at the intersection, the nominal stopped-car position
for lane change, and the nominal lead-car start for overtaking. The experiment
reports per-actor area after route support and before swept verification.
`comparison.json` includes per-episode metrics and archive checks. Each run
directory contains the ego trajectory and decision history.

### Measured maneuver results

Each row contains three held-out seeds. The percentages are changes in mean
occupancy area relative to normalized L2 split CP for the same scenario and predictor.

| Maneuver | Predictor | Normalized L2 CP area (m²) | Box-aligned | Spread-adaptive | Multimodal | Quantile regression |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Intersection | constant-velocity | 10.17 | -0.3% | -3.2% | -0.3% | -3.1% |
| Intersection | code-as-world | 19.66 | 0.0% | +5.1% | -26.4% | -24.6% |
| Lane change | constant-velocity | 8.70 | -0.2% | -0.4% | -0.2% | -0.7% |
| Lane change | code-as-world | 13.45 | 0.0% | +0.9% | -7.8% | -27.3% |
| Overtaking | constant-velocity | 9.85 | -0.1% | -1.3% | -0.1% | -0.5% |
| Overtaking | code-as-world | 24.81 | 0.0% | -9.7% | -29.8% | -15.1% |

All five CP methods covered and completed all nine maneuver episodes per
predictor, with zero collisions and zero certificate losses. All 27 original
baseline trajectories (including nominal) reproduced to within numerical
roundoff. Nominal collided on all nine seeds.

With Code-as-World forecasts, multimodal CP reduced mean overtaking goal time
from 16.00 to 14.28 s and mean intersection goal time from 14.39 to 14.26 s.
Mean lane-change goal time stayed at 14.68 s for every method. With constant
velocity, every method matched the normalized L2 baseline’s completion times on every seed. Three
test seeds per maneuver are enough to reproduce the demos and too few to
estimate reliable coverage or collision rates.
