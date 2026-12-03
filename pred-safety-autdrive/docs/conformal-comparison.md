# MuJoCo crosswalk conformal comparison

From `pred-safety-autdrive`:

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

- **Normalized L2 split CP.** Kaleb’s baseline takes the maximum normalized Euclidean error
  and adds both the conformal margin and the forecast spread to the actor box.
- **Box-aligned.** The maximum normalized coordinate error calibrates the
  axis-aligned box directly. It uses the baseline scales and additive spread.
- **Spread-adaptive.** A per-actor, per-coordinate linear fit uses normalized
  hypothesis spread to estimate normalized absolute error. A nonnegative
  slope and positive intercept keep scales positive. The score is an episode
  maximum of the normalized Euclidean error. The additive spread is retained.
- **Multimodal.** Each issue is scored against the best complete joint
  hypothesis, using its worst normalized coordinate error across all actors and
  horizons. The episode score is the worst issue score. Gatekeeper verifies
  every member of the union and tests whether a retained observation is
  consistent with at least one member. The legacy renderer's enclosing box is
  only a display.
- **Quantile regression.** A piecewise-constant model estimates 10th and 90th
  signed-error quantiles by actor, horizon, coordinate, and forecast feature
  group. The features indicate whether the forecast starts within 8 m
  longitudinally of the crosswalk and whether initial predicted speed is at
  least 1 m/s. Calibration expands this asymmetric interval using the maximum
  normalized exceedance in each episode.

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
