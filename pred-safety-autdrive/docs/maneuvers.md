# Intersection, lane change, and overtaking

The new experiments live in `src/pred_safety_autdrive/maneuvers`. They use a centre-of-mass kinematic bicycle controlled by acceleration and front steering angle, executed in MuJoCo. The earlier crosswalk implementation and its evidence remain separate.

## Run the experiments

From `pred-safety-autdrive`, on branch `kaleb`:

```bash
uv sync --frozen --extra gpu
uv run --extra gpu python scripts/download_model.py
uv run --extra gpu python scripts/run_maneuvers.py \
  --checkpoint checkpoints/code-as-world-4b \
  --render --output outputs/maneuvers-final
uv run --extra gpu python scripts/profile_maneuvers.py --input outputs/maneuvers-final
uv run python scripts/build_maneuver_assets.py --input outputs/maneuvers-final
uv run --extra gpu python scripts/audit_bicycle.py --input outputs/maneuvers-final
quarto render slides/method.qmd
```

The VLM requires CUDA. The runner does not silently substitute another predictor when the GPU/model is unavailable. Without `--checkpoint`, it runs the constant-velocity and nominal baselines; such a partial run cannot produce the full slide comparison. Use a fresh output directory to measure fresh GPU inference. A repeat in the same directory reuses matching calibration and responses, with cache hits marked in the response records.

`--kind intersection`, `--kind lane_change`, or `--kind overtaking` limits a run to one family. `--development` uses seeds 110 and 111 instead of the reported test seeds. Rendering uses EGL; each recorded run produces an MP4, poster, scene XML, trajectory CSV, decisions, and metrics. Model responses retain their measured inputs, output text, pinned checkpoint identity, GPU device, generation latency, and cache-hit status.

## What differs between the scenes

- **Intersection:** our car drives east through a four-way junction. Two northbound cars have priority. The backup must stop completely before the junction or finish crossing and stop beyond it.
- **Lane change:** a stopped car blocks our lane. A faster car approaches from behind in the adjacent lane. A backup may return to our lane and stop clear of the blockage, or finish the merge only when a stop behind the passing vehicle is safe.
- **Overtaking:** a slow car travels ahead in our lane, with oncoming traffic in the other lane. The backup must return to our lane. It may stop behind the slow car, or return ahead and cruise at 6 m/s, above the lead car's known maximum of 3.5 m/s. Stopping ahead of that moving car, or in the opposing lane, is rejected.

These are separate road/traffic families, not new labels for pedestrian variants. Other cars remain on prescribed routes at sampled constant speeds. They do not respond to our vehicle. No additional vehicles enter later. These restrictions make the terminal continuations meaningful, but limit transfer to real traffic.

## Input to output

1. **Measurements:** noisy traffic positions and velocities, recent history, road directions, and the ego state. A MuJoCo camera reconstructs the current traffic scene from those measurements. It omits the controlled car. Distant actors can leave the fixed camera view while their numeric measurements remain available. The predictor never receives a seed, hidden future, or sampled true speed.
2. **VLM:** the pinned Code-as-World-VL-4B model returns two actor records. Each contains `action` (`continue` or `brake`), `target_speed`, and `delay`. An array and an equivalent `actors` wrapper are accepted. Exact fields, numeric types, finiteness, and bounds are checked. No generated program executes.
3. **Numerical forecasts:** three fixed variants perturb target speed by factors .95/1/1.05 and delay by 0/.2/.4 s. Known routes and speed bounds constrain each rollout. A brake prediction cannot increase speed. Fresh measurements initialize every forecast; VLM parameters refresh every eight simulated seconds, with delay counting down between updates.
4. **Conformal regions:** training-only error scales and a separately calibrated multiplier enlarge the mean trajectory. Body size and variant spread are added. Known route and bounded-speed support restrict the regions.
5. **Gatekeeper:** simulate nominal motion followed by an allowed backup for several switch times. Check the complete swept, rotated footprint against traffic regions and road boundaries, and require entry into the appropriate terminal set. Store the first accepted plan and its original forecast/timestamps.
6. **Execution:** MuJoCo executes the next .2 s of motion commands at .02 s physics steps. If no new candidate passes, retain a valid previous continuation. A backup-only plan is checked if no saved continuation remains. If none is valid, the controller brakes and records `EMERGENCY_UNCERTIFIED`.

The state is `[x, y, heading, speed]`. Inputs are `[acceleration, front_steering_angle]`. The bicycle uses wheelbase 2.7 m and equal front/rear axle distances. With `beta = atan(0.5 tan(steering))`, its centre velocity is `v [cos(heading+beta), sin(heading+beta)]` and yaw rate is `v cos(beta) tan(steering)/2.7`. Acceleration is bounded to [-5.5, 2] m/s², steering to ±0.45 rad, and `v² abs(tan(steering))/2.7` to 3 m/s². Reverse motion is disabled. Steering is instantaneous, with no steering-rate state or tire-force/slip model.

The MuJoCo body retains x/y/yaw joints, but these are not independent driving inputs. `bicycle.Simulation` removes their separate actuators. It applies generalized forces to impose the bicycle velocity constraint before `mj_step` integrates the pose. It does not cancel contact forces or overwrite the integrated ego position. The candidate model matches this discrete motion before contact. A stopped car cannot move sideways or rotate by steering. The front wheels display the commanded steering angle.

Pure pursuit steers toward the requested lane. A stopping backup returns toward its lane while moving, then brakes. A cruise backup returns ahead of the lead car and holds 6 m/s on a straight path. Every candidate must pass the complete road, occupancy, and terminal checks. The terminal stop footprint must remain within its lane. The cruise terminal state has zero heading and a small lane-centre offset that its continuation holds fixed.

## Predictions and occupancy in the recordings

The current recording has four labeled panels. Top left shows the actual MuJoCo state now. The other panels show predictions one, two, and three seconds ahead. Each vehicle has the same name and color throughout: cyan is our car; amber and purple are the other two cars. Future traffic-car icons show the forecast mean and physical footprint. Their surrounding shaded rectangles include prediction error, car size, adjacent-knot union, and bounded travel between forecast samples. These are the exact rectangles returned by `occupancy_at`. The cyan future icon is our planned footprint. Neither the icons nor the shading uses future ground truth.

All four panels share a metric scale. The intersection view rotates every panel together to make the northbound traffic easier to see; compass labels show the orientation. Zoom-out is limited so a departing vehicle cannot make our car disappear into a few pixels. An edge arrow and an explicit off-view label identify vehicles outside the window; this display crop does not change the controller's occupancy check. Forecast-center paths are no longer drawn across times. The car icon is a reference estimate inside an occupied region, not a claim that the position has no uncertainty. The full shaded rectangle, rather than just the icon, enters the collision check.

A retained plan keeps its own forecast and absolute issue time. The display never shifts an old forecast to start at the present. If the saved forecast ends before the displayed future time, the map says it has no saved occupancy there. Each run saves `forecasts.json.gz` with the hypotheses and calibrated tube used at every decision. The recording labels the displayed future time and the original issue time.

To regenerate the display without changing the experiment, replay the archived controls:

```bash
MUJOCO_GL=egl uv run python scripts/rerecord_maneuvers.py
MUJOCO_GL=egl uv run python scripts/rerecord_maneuvers.py --controller constant-velocity
uv run python scripts/build_maneuver_assets.py \
  --input outputs/bicycle-final --profile outputs/bicycle-profile/profile.json \
  --recordings outputs/clear-recordings
```

The replay reconstructs accepted and retained plans from the saved forecasts and checks every control and MuJoCo state against the archive at tolerance 1e-9. It performs no VLM generation. `video-replay.json` and `video-render-device.json` retain the verification and rendering-device evidence. The six updated recordings use NVIDIA EGL on the RTX 4060 Laptop GPU; selecting its vendor explicitly on this machine uses `__EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json`. Original result counts and latency measurements remain unchanged. Use `--preview-at 4.02` for one still instead of a full video.

## Calibration and evaluation

Every family and calibrated predictor uses four training episodes (21000–21003), nineteen calibration episodes (22000–22018), and three different tests (23000–23002). VLM weights remain fixed. Training fits a positive coordinate scale from maximum errors, pooling issue times with a .1 m floor. Each calibration episode contributes a single score: the largest normalized Euclidean position error over both actors, all 121 issue times, and all 41 forecast offsets. At alpha .05, the finite-sample rank selects the maximum of the nineteen scores. An invalid required forecast contributes infinity.

Coverage scoring always completes this fixed grid, including forecasts after the controller reaches its goal or collides. Actor-only observations are independent of ego control. Source/config/predictor/checkpoint identities are checked when calibration is loaded. All checked-in calibration belongs to this frozen prediction pipeline; an edited predictor or scene must be calibrated again. Changing only the ego dynamics does not change these exogenous actor-only observations, forecasts, or calibration scores. The bicycle runs therefore reuse the unchanged, fingerprint-checked traffic calibration, regenerate test VLM answers on the GPU, and rerun every controller. New scenario families do not reuse the old crosswalk bounds.

Coverage is marginal over exchangeable episodes **within a family**. It is not a claim of 95% collision avoidance or a guarantee for each scene. The implementation uses empirical tracking margins rather than establishing the original Gatekeeper theorem's robust tracking assumptions. The traffic here is deliberately simple, so constant velocity is a strong baseline and no VLM advantage should be assumed.

The first test seed in every family is recorded, regardless of its outcome. `data/maneuvers/summary.json` is the source for the results slides. Per-run directories retain trajectories, decisions, contact-based collision outcomes, complete-grid coverage, and timings. `minimum_aabb_clearance_m` is a conservative rectangle separation, not an exact distance between oriented bodies; contact detection determines collision. Simulation pauses during model inference. Video playback therefore omits those wall-clock pauses.

## Code map

- `world.py`: frozen traffic distributions, noisy measurements, and camera scene. Its older planar simulator remains for compatibility with the archived experiment; current runs import `bicycle.Simulation`.
- `bicycle.py`: bounded bicycle model and MuJoCo execution.
- `prediction.py`: model input/output, scene camera, caching, three motion variants, constant-velocity baseline.
- `calibration.py`: training scales, episode scores, fingerprints, occupied regions.
- `control.py`: nominal motion, backup controllers, terminal sets, swept checks, retained commitments.
- `experiment.py`: closed-loop execution, forecast archive, metrics and timing.
- `recording.py`: labeled MuJoCo state and three time-indexed occupancy views.
- `scripts/run_maneuvers.py`: separate calibration and matched evaluation for each family.
- `scripts/build_maneuver_assets.py`: archive evidence and generate slide numbers and figures.

The original experiment remains reproducible through `autodrive` and `scripts/run_scenarios.py`; its calibration and reported results should not be mixed with this extension.

`profile_maneuvers.py` isolates CPU forecast, calibration-region, candidate, verification, and retention times using recorded model responses. It performs no new VLM inference and fails on a missing cached response. Those replay timings are labeled separately from the original fresh GPU/control measurements.

The current bicycle results are 7/9 goals for VLM + Gatekeeper and 9/9 for the constant-velocity baseline. Neither calibrated controller collides or loses certification. The two VLM timeouts are reported, not excluded. All 27 measured command sequences replay in MuJoCo, and the audit reconstructs 1,370 saved occupied-region records from their forecast hypotheses and frozen calibration. These are feasibility checks, not a population safety estimate.
