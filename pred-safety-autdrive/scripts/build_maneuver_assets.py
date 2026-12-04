"""Archive the new experiments and derive slide values directly from measured results."""

import argparse
import csv
import html
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from pred_safety_autdrive.maneuvers.prediction import DESCRIPTIONS, PROMPT

KINDS = ("intersection", "lane_change", "overtaking")
LABELS = ("Intersection", "Lane change", "Overtaking")


def text(x, y, value, size=24, color="#00274c", anchor="start", weight=400):
    return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{html.escape(str(value))}</text>'


def overview(path):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1450 420"><defs><marker id="arr" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7Z" fill="#007c91"/></marker></defs><g font-family="Arial, Helvetica, sans-serif">'
    ]
    for i, (label, subtitle) in enumerate(
        zip(
            LABELS,
            (
                "Yield to crossing traffic",
                "Merge after a faster car passes",
                "Pass, then return to our lane",
            ),
            strict=True,
        )
    ):
        left = i * 485
        svg.append(text(left + 230, 36, label, 30, anchor="middle", weight=700))
        svg.append(text(left + 230, 78, subtitle, 22, anchor="middle"))
        svg.append(f'<rect x="{left + 20}" y="145" width="425" height="150" fill="#e3e9ed"/>')
        svg.append(
            f'<path d="M{left + 20},220 h425" stroke="white" stroke-width="3" stroke-dasharray="15 10"/>'
        )
        if i == 0:
            svg.append(f'<rect x="{left + 245}" y="105" width="85" height="235" fill="#e3e9ed"/>')
            svg.append(
                f'<rect x="{left + 294}" y="295" width="20" height="42" rx="3" fill="#df9b32"/>'
            )
            svg.append(f'<path d="M{left + 304},290 v-115" stroke="#df9b32" stroke-width="4"/>')
            path_data = f"M{left + 80},260 H{left + 230}"
            svg.append(text(left + 230, 385, "Stop outside the junction", 22, anchor="middle"))
        elif i == 1:
            svg.append(
                f'<rect x="{left + 250}" y="245" width="47" height="25" rx="3" fill="#df9b32"/>'
            )
            svg.append(
                f'<rect x="{left + 40}" y="170" width="47" height="25" rx="3" fill="#a072b1"/>'
            )
            path_data = f"M{left + 90},260 H{left + 145} C{left + 205},260 {left + 160},182 {left + 225},182 H{left + 400}"
            svg.append(
                text(left + 230, 385, "A rear vehicle makes merging unsafe", 22, anchor="middle")
            )
        else:
            svg.append(
                f'<rect x="{left + 235}" y="245" width="47" height="25" rx="3" fill="#df9b32"/>'
            )
            svg.append(
                f'<rect x="{left + 385}" y="170" width="47" height="25" rx="3" fill="#a072b1"/>'
            )
            svg.append(f'<path d="M{left + 375},182 h-45" stroke="#a072b1" stroke-width="4"/>')
            path_data = f"M{left + 70},260 C{left + 155},260 {left + 110},182 {left + 190},182 H{left + 285} C{left + 365},182 {left + 320},260 {left + 405},260"
            svg.append(
                text(left + 230, 385, "Oncoming traffic limits passing time", 22, anchor="middle")
            )
        svg.append(f'<rect x="{left + 55}" y="248" width="44" height="24" rx="3" fill="#007c91"/>')
        svg.append(
            f'<path d="{path_data}" fill="none" stroke="#007c91" stroke-width="4" marker-end="url(#arr)"/>'
        )
    svg.append("</g></svg>")
    path.write_text("\n".join(svg))


def paths_figure(source, path):
    colors = {"constant-velocity": "#667681", "code-as-world": "#007c91", "nominal": "#b94636"}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1450 440"><g font-family="Arial, Helvetica, sans-serif">'
    ]
    for i, kind in enumerate(KINDS):
        left, top, width, height = 65 + 480 * i, 80, 390, 260
        svg.append(text(left + width / 2, 40, LABELS[i], 28, anchor="middle", weight=700))
        for x in (0, 20, 40, 60, 80, 100):
            px = left + x / 100 * width
            svg.append(f'<path d="M{px},{top} v{height}" stroke="#e0e7eb"/>')
            svg.append(text(px, top + height + 25, x, 18, anchor="middle"))
        for y, label in ((-2.25, "Our lane"), (2.25, "Other lane")):
            py = top + height / 2 - y * 36
            svg.append(f'<path d="M{left},{py} h{width}" stroke="#cbd5dc" stroke-dasharray="6 5"/>')
            svg.append(text(left + 4, py - 10, label, 16, color="#667681"))
        for controller, color in colors.items():
            with (source / kind / "23000" / controller / "trajectory.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            points = " ".join(
                f"{left + float(r['x']) / 100 * width:.2f},{top + height / 2 - float(r['y']) * 36:.2f}"
                for r in rows[::3]
            )
            svg.append(
                f'<polyline points="{points}" stroke="{color}" stroke-width="{7 if controller == "constant-velocity" else 3.5}" stroke-dasharray="{"7 5" if controller == "nominal" else "none"}" fill="none"/>'
            )
            if controller == "nominal":
                x = left + float(rows[-1]["x"]) / 100 * width
                y = top + height / 2 - float(rows[-1]["y"]) * 36
                svg.append(
                    f'<path d="M{x - 7},{y - 7} l14,14 m-14,0 l14,-14" stroke="{color}" stroke-width="3"/>'
                )
        svg.append(text(left + width / 2, 404, "Forward position (m)", 21, anchor="middle"))
    svg.append("</g></svg>")
    path.write_text("\n".join(svg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("outputs/maneuvers-final"))
    parser.add_argument(
        "--profile", type=Path, default=Path("outputs/maneuver-profile/profile.json")
    )
    parser.add_argument(
        "--recordings", type=Path, help="Verified MuJoCo replays with the labeled four-panel view"
    )
    args = parser.parse_args()
    source = args.input
    poster_suffix = "-labeled" if args.recordings else ""
    assets = Path("slides/assets/maneuvers")
    evidence = Path("data/maneuvers")
    assets.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(parents=True, exist_ok=True)
    overview(assets / "overview.svg")
    summary = json.loads((source / "summary.json").read_text())
    rows = summary["results"]
    if summary["development"] or len(rows) != 27:
        raise ValueError("Expected 27 measured test runs, not development data")
    shutil.copy2(source / "summary.json", evidence / "summary.json")
    for kind in KINDS:
        for filename in ("constant-velocity.npz", "code-as-world.npz"):
            target = evidence / kind / filename
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / kind / filename, target)
        for seed in range(23000, 23003):
            for controller in ("nominal", "constant-velocity", "code-as-world"):
                run = source / kind / str(seed) / controller
                target = evidence / kind / str(seed) / controller
                target.mkdir(parents=True, exist_ok=True)
                for file in (
                    "metrics.json",
                    "trajectory.csv",
                    "decisions.json",
                    "scene.xml",
                    "model-responses.json",
                    "forecasts.json.gz",
                ):
                    if (run / file).exists():
                        shutil.copy2(run / file, target / file)
        for controller in ("constant-velocity", "code-as-world"):
            run = (args.recordings or source) / kind / "23000" / controller
            if args.recordings:
                proof = json.loads((run / "replay.json").read_text())
                result = next(
                    r
                    for r in rows
                    if (r["kind"], r["seed"], r["controller"]) == (kind, 23000, controller)
                )
                if (proof["kind"], proof["seed"], proof["controller"]) != (kind, 23000, controller):
                    raise ValueError("Recording identity does not match the results")
                if (
                    proof["max_state_error"] > 1e-9
                    or abs(proof["final_replayed_time"] - result["simulated_seconds"]) > 1e-8
                ):
                    raise ValueError("Recording does not reproduce the complete measured run")
                target = evidence / kind / "23000" / controller
                shutil.copy2(run / "replay.json", target / "video-replay.json")
                shutil.copy2(run / "render-device.json", target / "video-render-device.json")
            shutil.copy2(run / "simulation.mp4", assets / f"{kind}-{controller}.mp4")
            shutil.copy2(run / "poster.jpg", assets / f"{kind}-{controller}{poster_suffix}.jpg")
    if (source / "render-device.json").exists():
        shutil.copy2(source / "render-device.json", evidence / "render-device.json")
    if (source / "replay-audit.json").exists():
        shutil.copy2(source / "replay-audit.json", evidence / "replay-audit.json")
    cache = evidence / "model-cache"
    cache.mkdir(exist_ok=True)
    for file in (source / "model-cache").glob("*.json"):
        shutil.copy2(file, cache / file.name)
    responses = json.loads(
        (source / "intersection/23000/code-as-world/model-responses.json").read_text()
    )
    first = next(r for r in responses if r["observation"]["time"] == 8.0)
    example = evidence / "vlm-example"
    example.mkdir(exist_ok=True)
    (example / "input.txt").write_text(
        PROMPT
        + DESCRIPTIONS["intersection"]
        + "\nMeasurements:\n"
        + json.dumps(first["observation"])
    )
    (example / "output.txt").write_text(first["raw"])
    (example / "measurements.json").write_text(json.dumps(first["observation"], indent=2) + "\n")
    shutil.copy2(source / "model-cache" / (first["key"] + ".png"), assets / "model-input.png")
    paths_figure(source, assets / "paths.svg")
    Image.open(source / "intersection/23000/code-as-world/prediction-occupancy.png").crop(
        (960, 80, 1600, 720)
    ).save(assets / "occupancy-map.png")
    slide = """## Three different driving maneuvers {#driving-scenarios data-section="Results"}

![Intersection, lane change around a stopped car, and overtaking on a two-way road.](assets/maneuvers/overview.svg){.diagram}

The road geometry, relative traffic direction, and required backup change between scenarios.

::: {.notes}
These are separate scenario generators with separate calibration. Results use three matched test seeds per family. Videos show the first test seed, 23000, chosen before evaluation. Previous crosswalk variants remain archived and are not the three scenarios shown here.
:::

"""
    descriptions = (
        "Yield to northbound traffic, then cross the junction.",
        "Let the faster car pass, then merge around the stopped car.",
        "Wait for oncoming traffic, pass the slow car, and return to our lane.",
    )
    if args.recordings:
        Image.open(args.recordings / "lane_change/23000/code-as-world/poster.jpg").crop(
            (24, 634, 936, 994)
        ).save(assets / "occupancy-labeled.png")
        slide += """## Read the cars and the uncertainty separately {#reading-simulation data-section="Results"}

This is the lane-change forecast **2 seconds ahead**. Each traffic car is shown inside its occupied region.

![Our planned car, the stopped car, and the passing car with its surrounding occupied region.](assets/maneuvers/occupancy-labeled.png){height=390px}

**Solid car:** forecast position and physical size. **Shaded rectangle:** the area it could occupy, including prediction error and motion between forecast samples.

The videos show **the actual MuJoCo scene now**, followed by separate **+1 s, +2 s, and +3 s** views. Open a video full screen to inspect its labels.

::: {.notes}
The car labels identify the same vehicles across all four panels. Every panel shares a metric scale; the intersection view is rotated consistently to fit its traffic direction, with compass labels. No center trajectory is drawn across different future times. Future shapes come from the saved forecasts and occupancy_at, never from future ground truth. These are MuJoCo replays of the original controls; every replayed state and reconstructed control agrees with the archive within 1e-9. Render-device records identify the NVIDIA GPU. Outcome counts and original inference timings have not been reevaluated or replaced.
:::

"""
    anchors = ("recorded-run", "scenario-lane-change", "scenario-overtaking")
    for kind, label, description, anchor in zip(KINDS, LABELS, descriptions, anchors, strict=True):
        result = next(
            r
            for r in rows
            if r["kind"] == kind and r["seed"] == 23000 and r["controller"] == "code-as-world"
        )
        outcome = (
            f"Reached the goal in {result['simulated_seconds']:.2f} s"
            if result["goal"]
            else ("Collision" if result["collision"] else "Timed out at 24 s")
        )
        state = (
            "No collision or lost continuation."
            if not result["collision"] and not result["certificate_lost"]
            else "See the recorded failure in the summary."
        )
        slide += f"""## {label} {{#{anchor} .scenario-slide data-section="Results"}}

{description}

<video controls preload="metadata" poster="assets/maneuvers/{kind}-code-as-world{poster_suffix}.jpg" src="assets/maneuvers/{kind}-code-as-world.mp4" aria-label="Recorded VLM Gatekeeper {label.lower()} maneuver in MuJoCo"></video>

**{outcome}.** {state}

::: {{.notes}}
Source: data/maneuvers/{kind}/23000/code-as-world. These are measured outcomes for the first test seed. Wall time including recording and excluding initialization: {result["wall_seconds"]:.2f} s. Coverage of the complete sampled episode: {result["covered"]}. The remaining two tests are included in the following results table. The corresponding constant-velocity video is archived beside this video in slides/assets/maneuvers.
:::

"""
    passing = next(
        r
        for r in rows
        if r["kind"] == "overtaking"
        and r["seed"] == 23000
        and r["controller"] == "constant-velocity"
    )
    slide += f"""## Overtaking with the constant-velocity baseline {{#overtaking-baseline .scenario-slide data-section="Results"}}

Same traffic, bicycle model, and Gatekeeper. This controller uses constant-velocity traffic forecasts.

<video controls preload="metadata" poster="assets/maneuvers/overtaking-constant-velocity{poster_suffix}.jpg" src="assets/maneuvers/overtaking-constant-velocity.mp4" aria-label="Constant velocity Gatekeeper overtaking comparison in MuJoCo"></video>

**{"Completed the pass and returned" if passing["goal"] else "Did not complete the maneuver"} in {passing["simulated_seconds"]:.2f} s.**

::: {{.notes}}
This is the same preselected first test seed, 23000, as the preceding VLM video. Both controllers use separately calibrated occupancy and the same bicycle dynamics, nominal controller, candidate prefixes, and backup contracts. The VLM run times out at 24 s before returning to its lane. Source: data/maneuvers/overtaking/23000/constant-velocity and code-as-world.
:::

"""
    slide += """## Results across all nine test episodes {#results data-section="Results"}

| Controller | Goals reached | Collisions | Lost continuations | Covered episodes |
|---|---:|---:|---:|---:|
"""
    for controller, label in (
        ("code-as-world", "VLM + Gatekeeper"),
        ("constant-velocity", "Constant velocity + Gatekeeper"),
        ("nominal", "Nominal driving"),
    ):
        r = [row for row in rows if row["controller"] == controller]
        lost = str(sum(x["certificate_lost"] for x in r)) if controller != "nominal" else "—"
        covered = f"{sum(x['covered'] for x in r)} / 9" if controller != "nominal" else "—"
        slide += f"| {label} | **{sum(x['goal'] for x in r)} / 9** | {sum(x['collision'] for x in r)} | {lost} | {covered} |\n"
    slide += """
Three tests per maneuver. Each calibrated predictor uses its own frozen error bounds.

::: {.takeaway}
The bicycle constraint exposes two VLM-controller timeouts. Constant velocity completes all nine tests in this constant-speed traffic setting.
:::

::: {.notes}
Counts are computed from data/maneuvers/summary.json. A covered episode has every indexed two-dimensional actor-position error inside the calibrated region. Coverage and collision avoidance are separate measurements. Nominal driving has no certificate or conformal region. Nine tests per controller are too few to estimate a safety rate reliably. The comparison uses equal training/calibration/test counts for the two predictors.
:::

## Two runs keep a backup but miss the goal {#bicycle-failures data-section="Results"}

### Lane change, test 23002

The car stops close to the blockage. The available forward-only candidates cannot finish a safe merge from that stopped position.

### Overtaking, test 23000

The car enters the opposing lane and advances past the slow car, but has not returned when the **24 s** episode ends.

**Neither run collides or loses its checked continuation. A valid backup does not guarantee progress toward the goal.**

::: {.notes}
Measured final states: lane change x=28.52 m, y=-2.19 m, stopped behind the blockage, with TERMINAL decisions at the end. Overtaking x=86.54 m, y=2.35 m, with a retained/committed return-and-cruise backup. These failures refer to the available finite candidate search and episode deadline. They do not prove that no feasible trajectory exists. The same matched traffic is completed by the constant-velocity baseline. Test cases were not used to retune the final bicycle controller. Source: data/maneuvers/summary.json and corresponding trajectories/decisions.
:::

## Recorded paths differ across the maneuvers {#scenario-comparison data-section="Results"}

![Actual first-test ego trajectories in each road family.](assets/maneuvers/paths.svg){.diagram}

**Teal:** VLM + Gatekeeper. **Gray:** constant velocity + Gatekeeper. **Red:** nominal driving; × marks collision.

::: {.source}
Measured x–y paths for seed 23000. Lateral spacing is enlarged to make lane changes visible; this is not an equal-scale map.
:::

::: {.notes}
Source: the three controllers’ trajectory.csv files under data/maneuvers/*/23000. Intersection motion remains in the original lane. The lane-change route ends in the adjacent lane. The constant-velocity overtaking run returns to the original lane; the VLM run remains in the opposing lane when its time limit expires. Each trace ends on arrival, collision, or timeout. Overlapping traces may obscure one another; the outcome table includes every run.
:::

"""
    fresh = {}
    for file in source.glob("*/23*/code-as-world/model-responses.json"):
        for record in json.loads(file.read_text()):
            if not record["cache_hit"]:
                fresh[record["key"]] = record
    if not fresh:
        raise ValueError("Fresh GPU measurements required for the reported inference timings")
    records = list(fresh.values())
    generation = [record["latency_s"] for record in records]
    vlm_rows = [r for r in rows if r["controller"] == "code-as-world"]

    def weighted(module):
        count = sum(r["module_times"][module]["calls"] for r in vlm_rows)
        return count, sum(r["module_times"][module]["total_s"] for r in vlm_rows) / count * 1000

    slide += f"""## VLM inference still blocks real-time control {{#compute-time data-section="Results"}}

**Fresh VLM generation:** {np.mean(generation):.2f} s per call on average, across {len(generation)} GPU calls in test episodes.

The control loop requests a decision every **0.2 simulated seconds**. Model events refresh every **8 simulated seconds**.

Simulation pauses while the VLM runs. The videos show simulation time.

::: {{.takeaway}}
A deployment would need asynchronous prediction and safety checks that account for the age of each forecast.
:::

::: {{.notes}}
Source: data/maneuvers/model-cache/*.json. Generation timing includes prompt processing, GPU generation and synchronized completion; camera rendering occurs before this timer. Mean is {np.mean(generation):.6f} s, maximum {max(generation):.6f} s. These are unique fresh generations during control and complete-grid coverage scoring for the nine bicycle test episodes. Historical training/calibration generation times and repeated cache reads are excluded. The traffic-only calibration is unchanged because the actor observations do not depend on the ego dynamics. Peak allocated memory: {max(x["peak_allocated_gb"] for x in records):.3f} GB. Device: {records[0]["gpu"]}. Native MuJoCo physics runs on CPU. Initialization is excluded from runtime metrics. No worst-case latency claim is made.
:::

## Module timing measurements {{#module-times data-section="Appendix"}}

| Operation in the nine VLM control runs | Calls | Mean per call |
|---|---:|---:|
"""
    for module, label in (
        ("decision", "Complete decision, including occasional model update"),
        ("physics", "Native MuJoCo step"),
        ("render", "Video frame and overlay"),
    ):
        count, mean = weighted(module)
        slide += f"| {label} | {count} | {mean:.3f} ms |\n"
    slide += """
Decision timing includes prediction and Gatekeeper. Rendering is outside it. Initialization and offline calibration are excluded.

::: {.notes}
These are inclusive timings measured by experiment.py; they must not be added to nested VLM-generation timings. Frame timing covers the first test seed of each family, because only those runs record video. The complete decision mean includes infrequent expensive GPU calls as well as reuse decisions. Per-call samples are not independent latency guarantees. Source: each VLM metrics.json under data/maneuvers.
:::

"""
    profile = json.loads(args.profile.read_text())
    shutil.copy2(args.profile, evidence / "control-profile.json")
    slide += """## CPU safety checks {#safety-times data-section="Appendix"}

| Operation | Calls | Mean per call |
|---|---:|---:|
"""
    labels = {
        "traffic_rollouts": "Three traffic motion forecasts",
        "conformal_regions": "Calibrated occupied regions",
        "ego_candidate": "One complete ego candidate",
        "candidate_verification": "One candidate safety check",
        "retained_plan_check": "Saved-plan validity check",
    }
    for name, label in labels.items():
        item = profile["timings"][name]
        slide += f"| {label} | {item['calls']} | {item['mean_ms']:.3f} ms |\n"
    slide += """
Measured during three control replays using recorded VLM answers, with rendering disabled.

::: {.notes}
These are CPU measurements for seed 23000 in each family. The replay uses the same observation-to-cache lookup and numerical controller, but performs no GPU inference. It isolates the safety modules from fresh model generation. Timings are inclusive; the retained-plan check can contain a terminal rollout, so nested totals must not be added. Source: data/maneuvers/control-profile.json and scripts/profile_maneuvers.py. The earlier timing slide reports the original fresh control runs separately.
:::

"""
    main_slides, timings = slide.split("## Module timing measurements", 1)
    Path("slides/_maneuver_results.qmd").write_text(main_slides)
    Path("slides/_maneuver_timings.qmd").write_text("## Module timing measurements" + timings)
    print(f"Archived {len(rows)} runs, {len(records)} fresh test GPU responses, and six videos.")


if __name__ == "__main__":
    main()
