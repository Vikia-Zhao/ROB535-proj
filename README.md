# VLM-Guided Predictive Safety for Autonomous Driving

University of Michigan · ROB 535 · Fall 2026

[Final poster (PDF)](final-poster/vlm-guided-predictive-safety-poster.pdf) · [Editable poster (SVG)](final-poster/vlm-guided-predictive-safety-poster.svg) · [Poster source](final-poster/source/) · [Reproduction guide](docs/reproduction.md) · [Interactive demo and videos](https://kalebbennaveed.github.io/rob-535-predictive-autonomous-driving/)

We study how vision-language forecasts and conformal occupancy regions affect a Gatekeeper safety filter for autonomous driving. Two simulator implementations evaluate the approach in different traffic scenarios.

## Method

![Project pipeline from traffic observations through Code-as-World, conformal prediction, Gatekeeper, and simulator control](docs/figures/project-pipeline.svg)

*Project pipeline adapted from the proposal. CARLA reuses cached VLM answers during closed-loop evaluation. MuJoCo uses scenario-specific stop or cruise backups.*

| Experiment | Implementation and run instructions | Recorded evidence |
| --- | --- | --- |
| MuJoCo intersection, lane change, and overtaking | [Maneuver guide](mujoco/docs/maneuvers.md) | [Per-run archive](mujoco/data/maneuvers/), [summary](mujoco/data/maneuvers/summary.json) |
| CARLA Town15 controller comparison and ablations | [CARLA guide](carla/README.md) | [Controller table](carla/outputs/results.md), [per-run data](carla/data/closed_loop/), [latency](carla/outputs/latency/) |
| MuJoCo conformal-method comparison | [Comparison guide](conformal_comparison/docs/conformal-comparison.md) | [Measured maneuver results](conformal_comparison/docs/conformal-comparison.md#measured-maneuver-results), [archived inputs](conformal_comparison/data/maneuvers/) |

Start with the reproduction guide for archived results, source revisions, and requirements for fresh runs.
