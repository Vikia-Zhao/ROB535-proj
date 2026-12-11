# Predictive semantic safety for autonomous driving

[Conformal-method comparison commands and results](docs/conformal-comparison.md)

MuJoCo experiments combining VLM traffic forecasts, episode-level conformal prediction, and Gatekeeper trajectory commitments.

**The current slides use three new maneuvers: intersection crossing, lane change around a stopped car, and overtaking with oncoming traffic.** They have planar ego motion, separate calibration, and scenario-specific stop or cruise backups. See [the maneuver guide](docs/maneuvers.md) for reproduction, inputs/outputs, and assumptions.

The sections below document the earlier crosswalk benchmark, retained for reproducibility. Its results and calibration are separate from the new maneuvers.

## The scenario

A cyan ego car follows an amber lead vehicle along a straight two-way urban road. A pedestrian approaches a zebra crossing at x = 43 m. Crossing intent causes the lead driver to yield, so a currently clear driving segment can become unsafe before its braking backup finishes. Purple opposing traffic occupies the other lane and also yields to the pedestrian.

The ego stays in its lane, slows or stops upstream, and resumes after the crossing clears. Randomized episodes vary crossing versus walking along the sidewalk, crossing pauses, walking speed, curb delay, lead reaction time, braking strength, initial following distance, and ego speed. The goal is x = 82 m. A benign sidewalk variant checks that stopping forever does not count as success.

## Run with uv

Python 3.12 is selected by `.python-version`; dependencies are pinned in `uv.lock`.

```bash
git clone https://github.com/Vikia-Zhao/ROB535-proj.git
cd ROB535-proj/conformal_comparison
uv sync --frozen
uv run autodrive demo --render
```

The checked-in CPU calibration is tied to the source fingerprint. If changing the predictor, observation process, or configuration, refit it:

```bash
uv run autodrive calibrate --train-episodes 128 --calibration-episodes 64
uv run autodrive demo --render --output outputs/demo
uv run autodrive demo --viewer --realtime
uv run autodrive demo --mode sidewalk --render --output outputs/sidewalk
uv run autodrive demo --mode pause --render --output outputs/pause
```

`--render` writes `simulation.mp4`, representative PNG frames, `trajectory.csv`, `decisions.json`, `metrics.json`, and the standalone `scene.xml`. Headless rendering defaults to EGL. `--viewer` requires a desktop display and uses GLFW. Headless metrics and tests need no graphics context.

## Real Code-as-World on the GPU

The learned backend loads **MirroS-Lab/Code-as-World-VL-4B** at revision `e40376ec0273abfee74132b7593ed6e39e650f3a`. NF4 double quantization with BF16 compute is used for an 8 GB GPU; all model layers are assigned to CUDA, with no automatic CPU fallback. Model code from the checkpoint is not executed (`trust_remote_code=False`). The normal CPU `semantic` predictor is a separate hand-written baseline, not an alias for the model.

```bash
uv sync --extra gpu
uv run --extra gpu python scripts/download_model.py
uv run --extra gpu autodrive doctor
uv run --extra gpu autodrive model-probe
uv run --extra gpu autodrive calibrate --predictor code-as-world --train-episodes 8 --calibration-episodes 19
uv run --extra gpu autodrive demo --predictor code-as-world --render --output outputs/code-as-world
```

`model-probe` performs actual image-and-track inference and saves device placement, model output, latency, and GPU allocation in `outputs/model-probe/gpu-model-verification.json`. The model sees a current MuJoCo traffic-camera image reconstructed from observed tracks plus the measured recent track history. It predicts a validated JSON event description, which the numerical model turns into multiple metric trajectories. Generated Python is never executed.

Semantic inference runs every four simulation seconds; numerical forecasts and Gatekeeper updates run every 0.2 s. The simulation pauses during inference. This is an offline research simulation, not a real-time VLM controller. Requests and responses are cached under `outputs/model-cache`. Invalid model outputs are rejected and never silently replaced with the CPU predictor. GPU model calibration is separate from CPU calibration; the latter cannot certify the learned backend.

The optional fused-attention kernels are not required: Transformers can use its native PyTorch implementation on CUDA. A fast-kernel fallback message does not mean CPU inference. The probe records the actual parameter devices.

Inside a restricted sandbox, NVIDIA devices may be hidden even when the host GPU works. Run GPU checks and rendering with host device access. No driver modification is required for that situation.

## Algorithm and relationship to PSS

1. **Observe:** current positions, velocities, and 0.4 s of past tracks with reproducible sensor noise. Predictors receive no seed, hidden intent, reaction delay, future states, or simulator policy parameters.
2. **Infer events:** approaching/crossing/pausing versus walking along the sidewalk; anticipate the lead car yielding. The CPU backend uses explicit heuristics; the learned backend uses the pinned Code-as-World checkpoint.
3. **Execute hypotheses:** early, nominal, and delayed/paused behavior programs generate trajectories. Keep their mean and coordinatewise spread.
4. **Calibrate occupancy:** fit positive normalization scales using training episodes only. For each disjoint calibration episode, compute one maximum normalized Euclidean position error over every agent, issue time, and horizon sample (both coordinates enter the same vector norm). Select rank `ceil((n+1)*(1-alpha))`, including the infinite atom. Occupancy is the physical footprint plus hypothesis spread plus `q * scale`. This is a conservative rectangular outer bound of PSS-style calibrated ellipsoidal position regions, plus geometric footprint and hypothesis spread. Known no-reversing support tightens the vehicle regions.
5. **Propose:** try nominal prefixes from 3.0 s down to 0.2 s. Append maximum lane-preserving braking and a stopped tail, all within the five-second forecast horizon.
6. **Verify and commit:** apply the explicit map support (fixed vehicle lanes, pedestrian overlap with the ego lane only inside the crossing, and nondecreasing pedestrian y), then test swept bounding boxes across the forecast and ego rollout. Add the known componentwise actor-speed bound times half the forecast sample spacing. Require a fully stopped terminal state outside the pedestrian corridor and behind the non-reversing lead vehicle. Accept the longest passing prefix.
7. **Retain:** if no new candidate passes, keep the previous trajectory and its original timestamped forecast while its support, tracking, and current observation consistency remain valid. Never extrapolate a forecast beyond its timestamped support. After reaching a verified stopped terminal state, `HOLD_TERMINAL` preserves that state using the explicit no-reversing/lane/crossing contract, without needing an expired forecast. If no certificate is available, report `EMERGENCY_UNCERTIFIED` and brake; do not label the result safe by construction.

PSS motivates event-conditioned occupancy, shape bounds, hypothesis spread, calibration, and backup feasibility. This project uses trajectory commitment rather than PSS's continuous Backup-CBF QP. It is an adaptation, not a reproduction of the paper's robot, perception, experiments, or safety theorem.

## Physics and safety scope

- The ego has planar slide/slide/yaw joints and mass/inertia. A force actuator drives it in MuJoCo; its nominal/backup rollouts match the semi-implicit integration. It is not teleported through a precomputed video.
- Vehicles and pedestrian have physical collision geometry. Traffic actors follow prescribed mocap trajectories; contact can affect the dynamic ego, but does not alter actor intentions. Tire/suspension dynamics and steering maneuvers are outside this first scenario.
- The fixed MJCF geometry is checked at startup: unsupported lane, crosswalk, and ego dimensions raise an error. Configured braking and acceleration bounds are applied to the MuJoCo actuator and preserved in exported MJCF. Changing configuration still requires matching calibration.
- The tracking sensor is simulated, not an image detector. The learned backend uses rendered images as semantic evidence; geometry comes from the noisy tracks.
- Actors are exogenous, never reverse, and stay in prescribed lanes/crossing corridors. Pedestrian y is nondecreasing, including waits and sidewalk motion. There is no uncontrolled rear vehicle. These assumptions support both the finite-horizon map constraints and the terminal stopped-state contract. The verifier does not admit lane changes, jaywalking, or a pedestrian turning back. The HUD shows raw calibrated boxes (size-clipped for visibility), while verification applies the full numerical regions and these map constraints.
- Conformal coverage is **marginal over exchangeable episodes on the specified finite sample grid**. It is not conditional on acceptance, is not a continuous-time or all-time driving guarantee, and does not cover unseen agents, new distributions, or ego-reactive traffic.
- Statistical calibration covers the sampled positions. Between two covered endpoint positions separated by h seconds, a trajectory with componentwise speed bound L differs from the interpolation by at most L*h/2. The verifier adds this deterministic padding before swept checks. That continuous-between-samples implication is conditional on both the episode coverage event and the stated speed contract. Collisions and physical clearance are also measured at the 50 Hz MuJoCo step.
- This is the nominal, disturbance-free discrete simulation version of Gatekeeper. The 0.12 m tracking allowance is an engineering margin; it is not a derived ISS bound and does not establish Gatekeeper Definition 9's robust guarantee under arbitrary disturbances. The tested force model matches the rollout numerically.
- A correct model load does not establish correct pedestrian-intent predictions. Those require separate calibration and evaluation.

## Evaluate and test

```bash
uv run autodrive evaluate --episodes 40 --start-seed 10000 --output outputs/evaluate
uv run autodrive calibrate --predictor constant-velocity --train-episodes 128 --calibration-episodes 64
uv run autodrive evaluate --predictor constant-velocity --episodes 40 --start-seed 10000 --output outputs/evaluate-cv
uv run autodrive demo --controller nominal --output outputs/nominal
uv run pytest -q
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
```

Final training seeds start at 1000, calibration at 4000, and final held-out evaluation at 10000. Seeds 2000-2063, 3000-3019, 5000-5039, 6000-6039 and 9000-9039 were used during development/controller audits and are not presented as the final evaluation. `--train-start-seed` and `--calibration-start-seed` make the split explicit; pass `--start-seed 10000` for the final evaluation (the CLI's generic default remains 6000). Evaluation rejects overlapping seeds. Each evaluation reports collision, goal completion, certificate loss, complete-episode prediction coverage, and measured computation time separately. An unfiltered cruise controller is an intentionally unsafe baseline. The calibrated constant-velocity Gatekeeper is a stronger comparison; no improvement claim should be made from a single video.

## Recorded results and limitations

The final CPU semantic and constant-velocity controllers both reached all 40 goals with zero collisions or lost certificates on seeds 10000-10039. Complete-episode prediction coverage was 39/40 and 36/40 respectively. The learned Code-as-World controller had zero collisions and zero lost certificates on five held-out episodes, with 5/5 prediction coverage, but reached only 1/5 goals within 22 seconds. Its small calibration set produced a large threshold (`q = 16.4027`), so conservative waiting limits progress: all four timeouts were sidewalk episodes that stopped near x = 38.57 m. The successful seed-7 crossing video is a demonstration, not evidence of broad learned-controller reliability. Its goal time is 20.06 simulated seconds.

The crosswalk regression tests remain alongside the new planar-dynamics, terminal-set, and invalid-forecast checks in `tests/test_maneuvers.py`. The earlier audit also replayed both 40-episode numerical baselines with matching outcomes. Device evidence is saved in `outputs/model-probe/gpu-model-verification.json` and `outputs/render-verification.json`; compact evaluation results are in `data/validation-summary.json`. The model and renderer use the RTX 4060 Laptop GPU; native MuJoCo physics runs on CPU.

## Quarto presentation and timing

`slides/method.qmd` follows the driving problem, Gatekeeper and conformal preliminaries, the method block diagram, and measured results. The current deck covers the three road families described in the maneuver guide, with measured videos and separate calibration. Appendix slides contain equations, pseudocode, assumptions, and references. The rendered `slides/method.html` is self-contained, including all three scenario videos. Open it locally, use arrow keys or section links to navigate, and press **S** for speaker notes.

```bash
uv run scripts/build_explanation_figures.py
quarto render slides/method.qmd
uv run python -m http.server 8765 --bind 127.0.0.1 --directory slides
```

Then open `http://127.0.0.1:8765/method.html`. Install Quarto separately to rebuild the presentation; the Quarto executable is not included in this repository.

The checked-in slide assets can be rendered immediately. `scripts/build_explanation_figures.py` generates schematic SVG diagrams and a plot of the saved learned calibration scores. The interactive Gatekeeper and conformal examples in `slides/teaching.js` are illustrative. Use their **Next step** or **Play** controls. Gatekeeper shows candidate motion in position–speed space, including switching times and the invariant backup set. Conformal prediction shows calibration pairs, errors, the ranked threshold, and the region for a new outcome. The current VLM input example comes from the first intersection test; the earlier seed-7 response remains in the archived report evidence. `scripts/build_slide_evidence.py` remains an optional raw-evidence export utility for `_results.qmd` and `_timings.qmd`; the revised main deck no longer includes those verbose exports. Do not replace recorded results with new numbers until those experiments have been rerun. Fresh timing measurements use `scripts/profile_pipeline.py` and `scripts/profile_calibration.py`.

### Archived crosswalk demonstrations

The earlier demonstration suite contains a crossing, a pedestrian pausing in the road, and a pedestrian staying on the sidewalk. These are variants of the old crosswalk scenario, not the current three-maneuver results. Seed 12000 fixes the initial conditions and sensor noise across these three modes. Each runs with the frozen VLM, both calibrated numerical baselines, and unfiltered cruise. The scenario label is never given to a predictor.

```bash
uv sync --frozen --extra gpu
uv run --extra gpu python scripts/run_scenarios.py --render
uv run python scripts/build_scenario_assets.py
quarto render slides/method.qmd
```

The runner requires an empty output directory and uses a fresh response cache for each VLM run. To repeat an experiment, pass a new `--output` and give that directory to the asset builder with `--input`. The checkpoint defaults to `checkpoints/code-as-world-4b`; `--checkpoint` accepts another local path. A CPU-only run can use `--predictors constant-velocity semantic` without `--render`. The slide asset builder requires the complete four-controller comparison and all three recorded VLM videos.

The VLM reached the goal at 19.90 s in the crossing and 21.08 s with the pedestrian pause. It timed out after 22 s in the sidewalk case, where all six model responses still predicted crossing. Neither collision nor loss of a checked continuation occurred in these three VLM runs. Both calibrated baselines reached all three goals. These are controlled demonstrations, separate from the randomized test set above; they do not estimate success probability or per-mode conformal coverage. Full metrics, decision logs, trajectories, and raw model responses are archived in [`data/scenarios`](data/scenarios/README.md). The older seed-7 computation profile remains separate from these new runs.

The optional document builders are separate from simulation dependencies:

```bash
uv run python scripts/build_method_diagram.py
uv run --with reportlab python scripts/build_method_diagram.py --pdf
uv run --with python-docx python scripts/build_proposal.py
```

The PDF builder uses Liberation Sans fonts from `/usr/share/fonts/truetype/liberation/` on Linux. The existing PDF, SVG, PNG, and Word document are included, so these optional builders are not required to run the simulation.

The profiler uses a fresh response cache and synchronizes CUDA generation. `outputs/profile/timings.json` contains inclusive/exclusive call counts, mean, median, p95, maximum and totals. Parent timings overlap child timings and must not be added. GPU vision encoding, prompt prefill and autoregressive decoding are measured together, not per layer. Calibration replay timings are explicitly distinguished from fresh VLM inference cost. The simulator pauses for model inference, so video playback does not show the inference delay.

## Paper alignment and exact calibration definition

Gatekeeper Definition 6 / Eq. (21) motivates `rollout`: the feasible candidate follows the nominal input then the backup. Definition 7 / Eqs. (22)-(23) motivate the complete-trajectory and terminal-set checks. Definition 8 / Eqs. (24)-(26) and Algorithm 1 motivate searching switching times in descending order and retaining the old commitment on rejection. The terminal continuation is stationary and invariant only for this scenario's specified traffic contracts. The original theorem's deterministic conservative-perception and robust tracking assumptions are not automatically inherited from learned forecasts.

PSS Eqs. (5)-(6) motivate the executable event hypotheses, mean, and hypothesis spread. Eqs. (7)-(8) motivate the following **single score for each complete episode c**:

```text
R_c = max over (agent j, issue time k, horizon time tau)
      || D_(j,k,tau)^(-1) (p_true - p_mean) ||_2
q   = ceil((n_cal + 1) * (1 - alpha))-th order statistic
      of {R_1, ..., R_n_cal, +infinity}
```

`D` is a positive diagonal xy scale fixed using training episodes only. PSS uses a scalar scale and circular regions; diagonal scaling is the explicit adaptation here, producing ellipses. The rectangle with half-width `q * diag(D)` encloses each ellipse. Adding coordinatewise hypothesis spread and known footprint gives an outer occupancy bound analogous to PSS Eqs. (9)-(12). Errors are measured from the **mean**, not the nearest hypothesis; hypothesis spread is never subtracted from the calibration residual. Missing required predictions contribute infinity.

All issue times and horizon samples are fixed before calibration, actors are exogenous, and calibration/evaluation use the same observation and predictor pipeline. Runtime early termination does not invalidate calibration over the larger fixed index set. Source fingerprints and model/runtime identities reject mismatched calibration records. PSS Section IV-F motivates retaining absolute timestamps, rejecting incomplete updates, and explicitly reporting uncertified emergency responses. PSS Eq. (17)'s Backup-CBF QP is intentionally replaced with the requested Gatekeeper commitment mechanism.

## Code map

- `world.py`: private randomized actor behaviors and noisy observations.
- `prediction.py`: explicit event hypotheses and numerical rollouts; constant-velocity baseline.
- `code_as_world.py`: actual CUDA model loading, schema validation, inference, and caching.
- `conformal.py`: episode scores, finite-sample quantile, pipeline identity, occupancy construction.
- `gatekeeper.py`: prefix/suffix candidates, swept verification, persistent commitment.
- `scene.py`, `simulation.py`: procedural MJCF, dynamic ego, contacts, experiment loop.
- `visualization.py`: observed-scene camera, annotated video, prediction and backup overlays.
- `cli.py`: executable demo, calibration, evaluation, and model diagnostics.

## Sources

Design follows the supplied scenario discussion and the local reference repositories in the parent workspace. This implementation is original code; it does not vendor their robot assets or model-serving code.

- [Gatekeeper paper](https://arxiv.org/abs/2211.14361), Definitions 6-9, Algorithm 1, and Assumptions 1-4.
- [Predictive Semantic Safety paper](https://arxiv.org/abs/2609.34356), especially event hypotheses, joint episode calibration, and backup feasibility.
- [PSS reference implementation](https://github.com/AlKeshi/predictive-semantic-safety).
- [Code-as-World reference implementation](https://github.com/MirroS-Lab/Code-as-World) and [official 4B checkpoint](https://huggingface.co/MirroS-Lab/Code-as-World-VL-4B).
- [MuJoCo Python API](https://mujoco.readthedocs.io/en/stable/python.html) and [MJCF reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html).

## Report and audit

The [LaTeX report and archived evidence](https://github.com/kalebbennaveed/rob-535-report) define the implemented method and reproduce its analysis. [The unlisted slides](https://kalebbennaveed.github.io/rob-535-predictive-autonomous-driving/update-slides/) provide the detailed input/output walkthrough. Compact post-cleanup verification is recorded in `data/audit-summary.json`.
