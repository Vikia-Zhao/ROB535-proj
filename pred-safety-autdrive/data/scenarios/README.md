# Three driving demonstrations

These records were generated on 2026-12-03 with the code on branch `kaleb`. The suite uses the existing traffic modes with seed 12000, holding initial conditions and sensor noise fixed. The cases differ in pedestrian behavior: crossing, a 1.0748 s pause in the ego lane, and a turn along the sidewalk. The lead car yields in the first two cases and continues moving in the third.

Each case runs unfiltered nominal cruise, a constant-velocity predictor with Gatekeeper, a hand-written event predictor with Gatekeeper, and Code-as-World with Gatekeeper. Each calibrated predictor uses its own unchanged calibration file from `data/`. Loading verifies the frozen pipeline fingerprint. The seed is disjoint from every training and calibration split. The scenario mode is ground truth and never enters the predictor interface.

This is a controlled demonstration suite, not a random test sample. Do not add its outcomes to the randomized evaluation counts or interpret the results as per-scenario coverage guarantees. No new conformal coverage measurement was made for these selected cases.

## Contents

- `summary.json`: complete parameters, outcomes, GPU device placement, and source hashes.
- `<mode>/traffic.csv`: ground-truth actor positions, used only for evaluating and explaining results.
- `<mode>/<controller>/metrics.json`: arrival, collision, minimum clearance, stopped time, decision counts, and timing.
- `<mode>/<controller>/trajectory.csv`: the ego state and applied acceleration after each 0.02 s MuJoCo step.
- `<mode>/<controller>/decisions.json`: the status, switching duration, and reason at each 0.2 s decision.
- `<mode>/code-as-world/model-responses.json`: all raw VLM responses, measured inputs, model identity, device, and generation latency.
- The three videos and four-second poster frames are in `slides/assets/scenarios/`. Videos show the actual MuJoCo runs at simulation speed and omit the wall-clock pauses for model inference.

Arrival time is defined only when the car reaches the goal without a collision. A timeout is the fixed 22 s limit. Stopped time counts physics samples with speed below 0.1 m/s and includes brief stop-and-creep intervals. Minimum clearance is the minimum planar footprint separation across all three actors at sampled physics steps, not exclusively the following gap. Unfiltered cruise has no certificate, so its `certificate_lost=false` field is not a safety result.

The VLM uses CUDA on an NVIDIA GeForce RTX 4060 Laptop GPU, with fresh per-scenario response caches: 5, 6, and 6 generation calls respectively. All model parameters reside on `cuda:0`. Native MuJoCo physics runs on CPU. The reported run wall times include recording and exclude model initialization; they are not directly comparable to the unrendered baseline wall times. The simulation pauses during model calls.

## Reproduce

From `pred-safety-autdrive`, install GPU extras and download the pinned checkpoint as described in the project README, then run:

```bash
uv run --extra gpu python scripts/run_scenarios.py --render --output outputs/three-scenarios
uv run python scripts/build_scenario_assets.py --input outputs/three-scenarios
```

The runner refuses a nonempty output directory. Pick a new path for each rerun. It exports the exact MJCF into each raw run directory. The asset builder archives the tabular evidence and generates the comparison plot from the saved trajectories without rerunning or modifying the controller.
