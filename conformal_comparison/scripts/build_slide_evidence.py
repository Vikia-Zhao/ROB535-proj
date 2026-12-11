"""Generate editable Quarto evidence slides from measured output files."""

import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SLIDES = ROOT / "slides"
ASSETS = SLIDES / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def read(relative):
    return json.loads((ROOT / relative).read_text())


def notes(text):
    return f"\n::: {{.notes}}\n{text}\n:::\n"


def table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
        + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    )


profile = read("outputs/profile/timings.json")
metrics = profile["metrics"]
summary = {}
for name, folder in (
    ("CPU semantic", "final-evaluation"),
    ("Constant velocity", "final-evaluation-cv"),
    ("Code-as-World", "final-evaluation-model"),
):
    result = read(f"outputs/{folder}/summary.json")
    summary[name] = {
        key: result[key]
        for key in (
            "episodes",
            "collisions",
            "goals_reached",
            "certificates_lost",
            "covered_episodes",
        )
    }
    summary[name]["seeds"] = [row["seed"] for row in result["results"]]
    summary[name]["mean_episode_duration_s"] = float(
        np.mean([row["simulation_time_s"] for row in result["results"]])
    )
(ROOT / "data/validation-summary.json").write_text(json.dumps(summary, indent=2))
(ROOT / "data/profile-summary.json").write_text(json.dumps(profile, indent=2))
for source, destination in (
    ("outputs/code-as-world/frame-03s.png", "scene.png"),
    ("outputs/code-as-world/simulation.mp4", "simulation.mp4"),
    ("outputs/nominal/latest.png", "nominal-collision.png"),
):
    shutil.copyfile(ROOT / source, ASSETS / destination)
requests = [
    p
    for p in (ROOT / "outputs/profile").glob("fresh-cache-*/*.json")
    if json.loads(p.read_text())["observation"]["time"] == 0
]
request = max(requests, key=lambda p: p.stat().st_mtime)
shutil.copyfile(request.with_suffix(".png"), ASSETS / "model-input.png")

rows = [
    [
        {
            "CPU semantic": "Hand-written traffic rules",
            "Constant velocity": "Keep current velocity",
            "Code-as-World": "Code-as-World",
        }[name],
        r["episodes"],
        r["goals_reached"],
        r["collisions"],
        r["certificates_lost"],
        r["covered_episodes"],
    ]
    for name, r in summary.items()
]
results = f"""## One recorded run with Code-as-World {{#recorded-learned-model-run}}

<video controls preload="metadata" src="assets/simulation.mp4" style="max-height: 480px"></video>

Seed 7, forced crossing: **goal reached in {metrics["simulation_time_s"]:.2f} simulated seconds**, with no collision.

Playback follows simulation time. The simulator pauses during model inference, so those waits do not appear in the video.
""" + notes(
    "Recorded by the actual CUDA Code-as-World backend with a fresh response cache during profiling. "
    f"Minimum measured footprint clearance was {metrics['min_clearance_m']:.3f} m. "
    f"Statuses: {metrics['statuses']}. Playback hides inference pauses because frames are sampled on simulation time. "
    "Source: outputs/code-as-world/metrics.json, trajectory.csv, decisions.json and simulation.mp4."
)
results += """
## What the experiment counts

- **Goal reached:** the ego car reaches x = 82 m without collision, within the 22 s limit.
- **Collision:** MuJoCo reports ego contact, or the checked vehicle/pedestrian footprints overlap.
- **Lost certificate:** at least one decision has no accepted new plan, valid retained plan, or valid stopped state. The controller applies emergency braking without a safety certificate.
- **Covered episode:** every checked surrounding-actor position lies inside its calibrated prediction region, over the complete evaluation grid.

Prediction coverage and collision avoidance measure different things. A prediction can miss while the ego still avoids a collision.
""" + notes(
    "A certificate means the implemented verifier accepted the plan under its stated assumptions. "
    "The lost-certificate flag is set by EMERGENCY_UNCERTIFIED. Coverage is assessed separately by replaying "
    "111 forecast issue times from 0 to 22 s, all 51 horizon samples from 0 to 5 s, and all three actors. "
    "It checks max normalized Euclidean position error <= q, using the calibrated ellipses around the mean. "
    "It does not simply count collision-free frames, and it is not a continuous-time guarantee. "
    "Sources: src/pred_safety_autdrive/simulation.py, cli.py and conformal.py."
)
results += "\n## Code-as-World reached the goal in only 1 of 5 trials\n\n" + table(
    ["Predictor", "Trials", "Goals reached", "Collisions", "Lost certificate", "Covered"], rows
)
results += "\n\n**All four learned-model timeouts were sidewalk episodes.** The ego stopped near **x = 38.57 m** until the 22 s limit. None collided or lost its certificate.\n\nThe CPU predictors use the same 40 trials. Code-as-World uses the first five. These results show no goal-completion advantage for the learned predictor.\n"
results += notes(
    "Sources: outputs/final-evaluation/summary.json, outputs/final-evaluation-cv/summary.json and "
    "outputs/final-evaluation-model/summary.json; compact copy in data/validation-summary.json. "
    "Both CPU baselines use the same 40 episodes. Learned seed 10000 crosses and reaches the goal in 20.68 simulated seconds. "
    "Seeds 10001–10004 all stay on the sidewalk and time out at x=38.5666–38.5772 m. "
    "All five satisfy the separate episode position-coverage test. "
    "This five-episode subset is too small and unbalanced to estimate performance over the 60/25/15 scenario mixture. "
    "CPU/CV: seeds 10000–10039. "
    "Learned model: seeds 10000–10004. Training and calibration use separate episodes. "
    "Earlier seeds 2000–2063, 3000–3019, 5000–5039, 6000–6039 and 9000–9039 informed development/controller audits. "
    "The final controller was frozen before the 10000 series."
)
quantiles = []
for name in ("semantic", "constant-velocity", "code-as-world"):
    with np.load(ROOT / f"data/{name}.npz") as record:
        metadata = json.loads(str(record["metadata"]))
        quantiles.append(
            [
                {
                    "semantic": "Hand-written traffic rules",
                    "constant-velocity": "Keep current velocity",
                    "code-as-world": "Code-as-World",
                }[name],
                len(metadata["training_seeds"]),
                len(metadata["calibration_seeds"]),
                f"{float(record['q']):.4f}",
            ]
        )
results += "\n## A large error set the learned multiplier q to 16.4\n\n" + table(
    ["Predictor", "Training episodes", "Calibration episodes", "Multiplier q"], quantiles
)
results += "\n\n**q multiplies the training error scale** to set the position-error allowance. It has no units. Compare q together with its scales. Larger allowances can force the car to wait.\n\nTraining episodes set the error scales. Calibration episodes set q. Neither step changes the model's weights.\n\nOne learned calibration episode had a very large error score. We kept it, so q remained **16.4027**.\n"
results += notes(
    "The Code-as-World q is the maximum of 19 scores at alpha=.05. Episode 4015 produced score 16.4026957. "
    "Other learned calibration scores ranged approximately 1.109–1.742. "
    "This is evidence of a failure mode in prediction/normalization, not proof that the model is accurate. "
    "Known map and no-return support reduce physically impossible parts of those large uncertainty boxes. "
    "Sources: metadata embedded in data/semantic.npz, data/constant-velocity.npz, data/code-as-world.npz."
)
results += """
## A safe stop can still fail the driving task

The final learned controller failed to finish **all four sidewalk trials**, even though the pedestrian stayed out of the road.

- The large calibrated prediction regions can still include the crossing.
- Gatekeeper rejects forward plans that cannot pass its checks, then finishes the accepted braking plan.
- The ego remains in **`HOLD_TERMINAL`**, meaning a checked stopped position, near **x = 38.57 m**.
- The **22 s** time limit arrives before the car reaches the **82 m** goal.

The crossing video shows one successful case. The sidewalk failures show that retaining a stopping plan does not guarantee progress.
""" + notes(
    "Final failure evidence: outputs/final-evaluation-model/summary.json and each seed's decisions.json and trajectory.csv. "
    "Seeds 10001–10004 spend respectively 53, 54, 64 and 58 decisions in HOLD_TERMINAL, with no certificate loss. "
    "Large uncertainty and the stopping checks restrict progress even on benign sidewalk episodes. "
    "The observed failures do not by themselves identify whether the semantic label, normalization, hypothesis spread or their combination is responsible. "
    "Earlier development runs without map constraints lost certification near x=6.09 m. "
    "Adding lane/crossing and nondecreasing pedestrian-y support allowed the crossing demonstration to complete, "
    "but did not resolve these final sidewalk failures. The learned calibration threshold remains 16.4027."
)
results += """
## What the automated tests check

- Calibration selects the required ranked score, returns infinity when data are insufficient, and keeps the data splits separate.
- An accepted ego plan includes a complete stop outside the crossing. Changed predictor code invalidates old calibration.
- Bad predictions, changed traffic assumptions, and excessive tracking error trigger the required fallback behavior.
- Retaining a previous plan and holding a stopped state follow their validity checks.
- MuJoCo motion matches the checked plans. The code rejects unsupported geometry and keeps actuator limits consistent.

**39 regression tests pass.** They check implementation behavior and do not prove the papers' full safety theorems.
""" + notes(
    "Sources: tests/test_safety.py, tests/test_simulation_config.py and tests/test_cli.py. "
    "The audit added checks for fixed geometry, actuator bounds, exported scene consistency and GPU diagnostics on machines without NVIDIA tools. "
    "Unit tests and empirical episodes serve different purposes. No predictor or calibration fingerprint changed during this cleanup."
)
(SLIDES / "_results.qmd").write_text(results)


def timing_table(names):
    rows = []
    for key, title in names:
        r = profile["timings"][key]
        t = r["inclusive_ms"]
        rows.append([title, r["calls"], f"{t['mean']:.3f}", f"{t['p95']:.3f}", f"{t['max']:.3f}"])
    return table(["Measured work", "Times run", "Mean ms", "p95 ms", "Max ms"], rows)


timings = f"""## We timed one complete run, including real GPU inference

- We measured the seed-7 crossing run while recording its video.
- **Fresh cache** means no saved model answers were available. Every scheduled model update ran on the GPU.
- Timers measured real elapsed time and waited for GPU generation to finish before stopping.
- Hardware: **{profile["gpu"]}**, with four PyTorch CPU threads.
- Work measured: **{profile["timings"]["semantic_update"]["calls"]} model updates**, **{profile["timings"]["complete_gatekeeper_decision"]["calls"]} driving decisions**, and **{profile["timings"]["native_mj_step"]["calls"]} physics steps**.

These are measurements from one run. Six model calls are too few to establish a reliable worst-case latency.
""" + notes(
    "Source: scripts/profile_pipeline.py and outputs/profile/timings.json. "
    "Timers wrap the existing methods without changing the frozen predictor source. "
    "Exclusive timing subtracts only measured child methods; it still includes uninstrumented operations. "
    "GPU image encoding, prompt prefill and autoregressive decoding are included together in generation. "
    "A fresh disk-cache directory prevents response replay from being counted as model inference."
)
timings += """
## How to read the timing tables

- **Times run:** how many times that operation executed during this episode.
- **Mean:** average duration of one call. **Max:** the slowest observed call.
- **p95:** a summary of slower calls. For 100 calls, roughly 95 take no longer than this value. It is not a guaranteed time limit.
- **ms:** milliseconds. **1,000 ms = 1 second.**
- A row marked **includes substeps** already contains the time of work performed inside it. Adding it to those substeps would count time twice.

For example, the complete model update includes image preparation, generation, and response parsing.
""" + notes(
    "The code records nested inclusive and exclusive timers. Displayed tables use inclusive time: "
    "elapsed time from entering to leaving each function, including measured child calls. "
    "The raw JSON also gives exclusive time, calculated by subtracting measured child calls, "
    "and includes median and total durations. Uninstrumented work remains in exclusive time. "
    "p95 uses numpy.quantile(samples, 0.95), with interpolation. Source: scripts/profile_pipeline.py."
)
timings += (
    "\n## Time to turn an observation into the model's JSON answer {.timing-detail}\n\n"
    + timing_table(
        [
            ("observation_image", "Render the input image"),
            ("image_text_preprocessing", "Prepare image and prompt for the model"),
            ("cuda_generate", "Generate the answer on the GPU"),
            ("decode_tokens", "Convert generated tokens to text"),
            ("parse_validate_json", "Read JSON and check allowed values"),
            ("semantic_update", "Complete model update (includes substeps)"),
        ]
    )
)
timings += "\n\nGPU generation includes image encoding, processing the prompt, and generating answer tokens. Those internal stages were not timed separately.\n"
timings += notes(
    "All values are per call in milliseconds. The semantic-update parent also includes prompt/cache handling, tensor transfers and saving the request. Source: outputs/profile/timings.json."
)
timings += "\n## Time to predict traffic and check an ego plan {.timing-detail}\n\n" + timing_table(
    [
        ("observe_tracks", "Measure current actor positions/history"),
        ("reuse_semantic_event", "Reuse JSON and reduce its entry delay"),
        ("hypotheses_mean_spread", "Compute 3 traffic futures, mean and spread"),
        ("conformal_occupancy", "Add calibrated error and physical size"),
        ("ego_candidate_rollout", "Compute one possible ego trajectory"),
        ("swept_and_terminal_verification", "Check separation and the final stopped state"),
        ("retain_commitment", "Recheck previous plan (includes substeps)"),
    ]
)
timings += "\n\nOne driving decision may try several ego trajectories, so some operations run more than 101 times.\n"
timings += notes(
    "Candidates and verification run multiple times in one decision; their call counts therefore exceed the number of decisions. Retention includes its verification child. Calibration threshold fitting is an offline procedure, not repeated at each online decision. Source: outputs/profile/timings.json."
)
timings += "\n## Time to advance MuJoCo and record the video {.timing-detail}\n\n" + timing_table(
    [
        ("native_mj_step", "Advance ego physics in MuJoCo"),
        ("physics_and_actor_step", "Move actors and ego (includes physics)"),
        ("footprint_clearance", "Measure ego-to-actor separation"),
        ("mujoco_contact_check", "Check MuJoCo contacts for collision"),
        ("opengl_render_readback", "Render an image and copy it from the GPU"),
        ("video_frame_and_hud", "Save an annotated frame (includes render)"),
    ]
)
timings += "\n\nPhysics advances every 0.02 simulated seconds. Video frames are saved every 0.05 simulated seconds.\n"
timings += notes(
    "OpenGL rows combine observation-camera images and recording frames. Video-frame time also includes overlay geometry, PIL drawing, frame encoding pipe writes and snapshot saving. Video finalization is a one-time close operation, listed in raw timings. Physics runs at 50 Hz; frames are recorded at 20 Hz. Source: outputs/profile/timings.json."
)
gate = profile["timings"]["complete_gatekeeper_decision"]["inclusive_ms"]
semantic = profile["timings"]["semantic_update"]["inclusive_ms"]
fast = (
    gate["total"]
    - semantic["total"]
    - profile["timings"]["reuse_semantic_event"]["inclusive_ms"]["total"]
) / profile["timings"]["complete_gatekeeper_decision"]["calls"]
timings += f"""
## A {metrics["simulation_time_s"]:.0f}-second drive took about {metrics["wall_time_s"]:.0f} seconds to compute

- **Simulation time: {metrics["simulation_time_s"]:.2f} s.** Time experienced by the cars and pedestrian in MuJoCo.
- **Wall time: {metrics["wall_time_s"]:.2f} s.** Real elapsed time to compute and record the episode, excluding setup.
- Each model update takes **{semantic["mean"] / 1000:.2f} s on average**. The simulator pauses while waiting for it.
- Driving decisions average **{gate["mean"]:.1f} ms**, including occasional model calls. The slowest takes **{gate["max"] / 1000:.2f} s**.
- Decision work excluding model inference and answer reuse averages **{fast:.2f} ms**.

The requested decision interval is 0.2 simulated seconds. Blocking for model inference prevents real-time operation.
""" + notes(
    "The fast-control average is computed from total decision time minus semantic-update and semantic-reuse totals, divided by decision count. "
    "It is not a measured p95. Wall time also includes rendering and simulator bookkeeping. "
    "Using the response cache changes subsequent wall times and must not be reported as fresh model performance."
)
timings += f"""
## The model and renderer use the GPU

| Measurement | Observed value |
|---|---:|
| Initialize predictor, including imports and model | {profile["setup_seconds"]:.2f} s |
| Model construction within that initialization | {profile["model_constructor_seconds"]:.2f} s |
| Load the saved calibration | {profile["calibration_load_ms"]:.2f} ms |
| Create the MuJoCo world | {profile["timings"]["mujoco_world_setup"]["inclusive_ms"]["mean"]:.2f} ms |
| Initialize video rendering and encoding | {profile["timings"]["video_setup"]["inclusive_ms"]["mean"]:.2f} ms |
| Peak GPU memory allocated to PyTorch tensors | {profile["peak_cuda_allocated_gb"]:.3f} GB |

All model parameters reside on **cuda:0**, the NVIDIA GPU. OpenGL also reports the **RTX 4060 Laptop GPU** for rendering. MuJoCo physics runs on the CPU.
""" + notes(
    "Setup is one warm-filesystem measurement, not a cold-disk or download benchmark. "
    "Peak memory is torch.cuda.max_memory_allocated, not total device usage or reserved memory. "
    "Model proof: outputs/model-probe/gpu-model-verification.json; rendering proof: outputs/render-verification.json. "
    "MuJoCo 3.8.1; NVIDIA driver 560.28.03; Torch 2.9.0; Transformers 5.11.0; bitsandbytes 0.50.2. "
    "Full raw timings include exclusive mean/median/p95/max/total and video finalization."
)
calibration_profile = read("outputs/profile/calibration-timings.json")
(ROOT / "data/calibration-profile-summary.json").write_text(
    json.dumps(calibration_profile, indent=2)
)
cal_t = calibration_profile["timings"]
fresh_estimate_s = (
    calibration_profile["would_require_fresh_semantic_requests"] * semantic["mean"] / 1000
)
timings += f"""
## Reusing saved model answers makes calibration much faster

This measurement loads previously generated JSON answers from disk. It still recomputes trajectories, errors, scales, and q.

| Work measured with saved model answers | Cost |
|---|---:|
| Full fit using 8 training and 19 calibration episodes | {calibration_profile["elapsed_s"]:.3f} s |
| Compute prediction errors for one complete episode | {cal_t["episode_prediction_errors"]["inclusive_ms"]["mean"]:.3f} ms mean |
| Find the largest scaled error in one calibration episode | {cal_t["episode_max_score"]["inclusive_ms"]["mean"]:.3f} ms mean |
| Select the ranked score that becomes q | {cal_t["finite_sample_quantile"]["inclusive_ms"]["mean"]:.3f} ms |

**{calibration_profile["new_model_requests"]} new model calls** occurred during this measurement. These are timings for replay with saved answers.

""" + notes(
    "Source: scripts/profile_calibration.py and outputs/profile/calibration-timings.json. "
    "Model is already loaded. All 27 episodes contain 111 numerical forecasts, for 2,997 total. "
    "Cached replay still runs observations, numerical hypotheses, training normalization, scores and quantile. "
    "Its q and scale arrays are checked against the saved calibration. The complete-fit time also includes "
    "array construction, normalization and metadata/source hashing."
)
timings += f"""
## Calibration with new model answers would take longer

- Each of the **27 episodes** requests six model updates.
- Starting without saved answers therefore requires **162 GPU model updates**.
- At the measured mean of **{semantic["mean"] / 1000:.2f} s per update**, those calls would take approximately **{fresh_estimate_s / 60:.1f} minutes**.
- Loading the model and computing the remaining calibration steps add to that time.

**This is an estimate.** We measured the saved-answer replay on the previous slide and the six fresh model updates in the recorded run.
""" + notes(
    "Source: scripts/profile_calibration.py and outputs/profile/calibration-timings.json. "
    "The fresh estimate scales a six-call online mean, so output lengths and hardware load can change actual cost."
)
(SLIDES / "_timings.qmd").write_text(timings)
print("Generated evidence slides and copied local media")
