# ROB535-proj — VLM-guided predictive safety in CARLA

CARLA 1.0 (UE5) port of the MuJoCo pipeline in
[`Vikia-Zhao/ROB535-proj@kaleb`](https://github.com/Vikia-Zhao/ROB535-proj/tree/kaleb/pred-safety-autdrive):
Code-as-World-VL-4B behavior estimates → executable motion models → episode-level split
conformal occupancy → Gatekeeper (nominal prefix + braking backup) → vehicle controller →
CARLA. See [`DESIGN.md`](DESIGN.md) for the module contract.

```
Traffic observations (chase-camera video + tracks) ─► Code-as-World VLM ─► behavior JSON
      ▲                                                                        │
      │                                     motion models (3 hypotheses/agent) ◄┘
      │                                                │
      │              conformal prediction (calibrated on recorded CARLA episodes)
      │                                                │ occupancy tubes
      │   ego state + goal ─► nominal plan + brake backup ─► GATEKEEPER ─► PID + pure pursuit
      └──────────────────────────────── CARLA (physics ego, replayed exogenous traffic) ◄┘
```

## Scenario

Town15, a straight two-way road (one 3.5 m lane per direction, sidewalks). The ego (Tesla
Model 3, physics) starts at x = 0 and must reach x = 95 m within 40 s. Traffic per seed
(`scenario.py`, hidden parameters never shown to predictors):

- lead car in the ego lane and an oncoming car, each yielding to a crossing pedestrian or not;
- a pedestrian near the crosswalk (x = 45 m) who crosses, pauses in the road, or turns along
  the sidewalk;
- 1–3 random pedestrians on either sidewalk who walk along, stand, or jaywalk.

A chase camera sits 7 m behind / 3.2 m above the ego. All non-ego actors are exogenous and
replayed kinematically, so a seed produces identical traffic in every pass.

## Run everything

```bash
bash scripts/run_pipeline.sh                      # record → VLM → calibrate → closed loop → table
STAGES="vlm evaluate closed_loop summary" VARIANT=json_raw bash scripts/run_pipeline.sh
TEST_SEEDS="10000 10001 10002" VIDEO=0 STAGES="closed_loop summary" bash scripts/run_pipeline.sh
```

Each run writes `outputs/run_<timestamp>/` (log, eval/, closed_loop/, results.md). Stages are
resumable and the script switches the GPU between CARLA and vLLM itself.

## One GPU → staged pipeline

CARLA rendering (~9 GB) and the vLLM server (~13 GB) cannot share the 16 GB RTX 5080:

| stage | servers | command |
|---|---|---|
| 1 record | CARLA | `uv run python -m carla_safety.record --split all` |
| 2 infer | vLLM | `uv run python -m carla_safety.vlm --split all --variant json_annot` |
| 3 calibrate + score | none | `uv run python -m carla_safety.evaluate --predictors cv semantic oracle vlm:json_annot` |
| 4 closed loop | CARLA | `uv run python -m carla_safety.closed_loop --controller gatekeeper --predictor vlm:json_annot --seeds 10000 ...` |

Servers: `scripts/carla_server.sh start|stop`, `scripts/vllm_serve.sh`, `scripts/vllm_stop.sh`.
In stage 4 the Gatekeeper uses the Code-as-World answers cached in stage 2 for that seed (the
traffic is identical; only the ego's own camera viewpoint differs from the recording pass,
because the ego drives differently under the Gatekeeper). This is the main limitation of the
staged setup.

Seeds: train 1000–1039 (conformal scales), calibration 4000–4099 (quantile), test 10000–10029.

## Ablation: what each safety layer buys

Two extra controllers use the same cached Code-as-World answers as the full pipeline
(`src/carla_safety/ablation.py`):

| label | controller |
|---|---|
| `only_vlm_json_annot` | VLM only: brake whenever the cruise plan meets a predicted agent box (no conformal, no Gatekeeper) |
| `gk_nocp_vlm_json_annot` | Gatekeeper with the conformal margin removed (q = 0) |

```bash
uv run python -m carla_safety.closed_loop --controller vlm_only --predictor vlm:json_annot --seeds 10000 ...
uv run python -m carla_safety.closed_loop --controller gatekeeper --no-conformal --predictor vlm:json_annot --seeds ...
```

Both run by default in `scripts/run_pipeline.sh` (`CONTROLLERS` entries `only:vlm:<variant>` and
`nocp:vlm:<variant>`). Compute latency: `scripts/latency_ablation.py` (safety filter, CPU) and
`scripts/vlm_only_latency.py` (live VLM queries).

## Code-as-World prompting

Each query sends a 16-frame, 10 fps clip with numbered boxes on the tracked agents (V0, P2, …)
plus the measured road-frame tracks, and asks for one JSON object of per-agent behaviors
(`yield/proceed`, `cross/pause/sidewalk/along/stand` + timing parameters). The no-think
checkpoint still starts a `<think>` block and runs out of tokens, so the assistant turn is
pre-filled with an empty think block and `{"agents": [`. Out-of-range numbers are clipped and
unknown behaviors fall back to constant velocity for that agent only (counted in
`provider_stats`); unparseable answers make the forecast unavailable, and the Gatekeeper then
retains its last certified plan or brakes.

## CPU regression (no CARLA)

```bash
uv run pytest -q
uv run python scripts/kinsim_eval.py --durations 40
uv run python scripts/kinsim_oracle.py
```

## Code map (`src/carla_safety`)

`config.py`, `types.py`, `scenario.py` (ground truth + noisy observations), `carla_road.py`,
`carla_env.py`, `record.py`, `annotate.py` (CARLA side), `vlm.py` (Code-as-World client and
prompts), `providers.py` (cached VLM / oracle behaviors), `motion.py`, `conformal.py`,
`gatekeeper.py`, `controller.py`, `kinsim.py`, `dataset.py`, `evaluate.py`, `closed_loop.py`.
