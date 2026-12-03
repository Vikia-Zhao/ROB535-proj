# Intersection, lane change, and overtaking

The new experiments live in `src/pred_safety_autdrive/maneuvers`. They extend the ego motion from one-dimensional braking to forward, lateral, and heading acceleration in native MuJoCo. The earlier crosswalk implementation and its evidence remain separate.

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
quarto render slides/method.qmd
```

The VLM requires CUDA. The runner does not silently substitute another predictor when the GPU/model is unavailable. Without `--checkpoint`, it runs the constant-velocity and nominal baselines; such a partial run cannot produce the full slide comparison. Use a fresh output directory to measure fresh GPU inference. A repeat in the same directory reuses matching calibration and responses, with cache hits marked in the response records.

`--kind intersection`, `--kind lane_change`, or `--kind overtaking` limits a run to one family. `--development` uses seeds 110 and 111 instead of the reported test seeds. Rendering uses EGL; each recorded run produces an MP4, poster, scene XML, trajectory CSV, decisions, and metrics. Model responses retain their measured inputs, output text, pinned checkpoint identity, GPU device, generation latency, and cache-hit status.

## What differs between the scenes

- **Intersection:** our car drives east through a four-way junction. Two northbound cars have priority. The backup must stop completely before the junction or finish crossing and stop beyond it.
- **Lane change:** a stopped car blocks our lane. A faster car approaches from behind in the adjacent lane. A backup may return to our lane and stop clear of the blockage, or finish the merge only when a stop behind the passing vehicle is safe.
- **Overtaking:** a slow car travels ahead in our lane, with oncoming traffic in the other lane. The backup must return to our lane. It may stop behind the slow car, or return ahead and cruise at 4 m/s, above the lead car's known maximum of 3.5 m/s. Stopping ahead of that moving car, or in the opposing lane, is rejected.

These are separate road/traffic families, not new labels for pedestrian variants. Other cars remain on prescribed routes at sampled constant speeds. They do not respond to our vehicle. No additional vehicles enter later. These restrictions make the terminal continuations meaningful, but limit transfer to real traffic.

## Input to output

1. **Measurements:** noisy traffic positions and velocities, recent history, road directions, and the ego state. A MuJoCo camera reconstructs the current traffic scene from those measurements. It omits the controlled car. Distant actors can leave the fixed camera view while their numeric measurements remain available. The predictor never receives a seed, hidden future, or sampled true speed.
2. **VLM:** the pinned Code-as-World-VL-4B model returns two actor records. Each contains `action` (`continue` or `brake`), `target_speed`, and `delay`. An array and an equivalent `actors` wrapper are accepted. Exact fields, numeric types, finiteness, and bounds are checked. No generated program executes.
3. **Numerical forecasts:** three fixed variants perturb target speed by factors .95/1/1.05 and delay by 0/.2/.4 s. Known routes and speed bounds constrain each rollout. A brake prediction cannot increase speed. Fresh measurements initialize every forecast; VLM parameters refresh every eight simulated seconds, with delay counting down between updates.
4. **Conformal regions:** training-only error scales and a separately calibrated multiplier enlarge the mean trajectory. Body size and variant spread are added. Known route and bounded-speed support restrict the regions.
5. **Gatekeeper:** simulate nominal motion followed by an allowed backup for several switch times. Check the complete swept, rotated footprint against traffic regions and road boundaries, and require entry into the appropriate terminal set. Store the first accepted plan and its original forecast/timestamps.
6. **Execution:** MuJoCo executes the next .2 s of motion commands at .02 s physics steps. If no new candidate passes, retain a valid previous continuation. A backup-only plan is checked if no saved continuation remains. If none is valid, the controller brakes and records `EMERGENCY_UNCERTIFIED`.

The ego is a physical planar rigid body with x/y translation and yaw, driven by force and torque actuators. It is not teleported. The candidate integrator matches MuJoCo's semi-implicit Euler dynamics in tests. It is also **not an Ackermann steering or tire-dynamics model**: it can translate sideways while stopped. That simplification is especially relevant to the lane-change maneuver.

## Calibration and evaluation

Every family and calibrated predictor uses four training episodes (21000–21003), nineteen calibration episodes (22000–22018), and three different tests (23000–23002). VLM weights remain fixed. Training fits a positive coordinate scale from maximum errors, pooling issue times with a .1 m floor. Each calibration episode contributes a single score: the largest normalized Euclidean position error over both actors, all 121 issue times, and all 41 forecast offsets. At alpha .05, the finite-sample rank selects the maximum of the nineteen scores. An invalid required forecast contributes infinity.

Coverage scoring always completes this fixed grid, including forecasts after the controller reaches its goal or collides. Actor-only observations are independent of ego control. Source/config/predictor/checkpoint identities are checked when calibration is loaded. All checked-in calibration belongs to this frozen prediction pipeline; an edited predictor or scene must be calibrated again. New scenario families do not reuse the old crosswalk bounds.

Coverage is marginal over exchangeable episodes **within a family**. It is not a claim of 95% collision avoidance or a guarantee for each scene. The implementation uses empirical tracking margins rather than establishing the original Gatekeeper theorem's robust tracking assumptions. The traffic here is deliberately simple, so constant velocity is a strong baseline and no VLM advantage should be assumed.

The first test seed in every family is recorded, regardless of its outcome. `data/maneuvers/summary.json` is the source for the results slides. Per-run directories retain trajectories, decisions, contact-based collision outcomes, complete-grid coverage, and timings. `minimum_aabb_clearance_m` is a conservative rectangle separation, not an exact distance between oriented bodies; contact detection determines collision. Simulation pauses during model inference. Video playback therefore omits those wall-clock pauses.

## Code map

- `world.py`: distributions, bounded noisy measurements, road geometry, native MuJoCo simulation.
- `prediction.py`: model input/output, scene camera, caching, three motion variants, constant-velocity baseline.
- `calibration.py`: training scales, episode scores, fingerprints, occupied regions.
- `control.py`: nominal motion, backup controllers, terminal sets, swept checks, retained commitments.
- `experiment.py`: closed-loop execution, recording, metrics and timing.
- `scripts/run_maneuvers.py`: separate calibration and matched evaluation for each family.
- `scripts/build_maneuver_assets.py`: archive evidence and generate slide numbers and figures.

The original experiment remains reproducible through `autodrive` and `scripts/run_scenarios.py`; its calibration and reported results should not be mixed with this extension.

`profile_maneuvers.py` isolates CPU forecast, calibration-region, candidate, verification, and retention times using recorded model responses. It performs no new VLM inference and fails on a missing cached response. Those replay timings are labeled separately from the original fresh GPU/control measurements.
