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

## Reproduce the report

Run the following commands from `carla/`. Use Python 3.12 and
[uv](https://docs.astral.sh/uv/getting-started/installation/). The base environment
supports CPU tests and the saved controller table on its own.

```bash
uv sync --frozen
uv run --no-sync pytest -q
uv run --no-sync python -X utf8 scripts/summarize_results.py data/closed_loop outputs/reproduced
```

Compare `outputs/reproduced/results.md` with [the seven reported rows](outputs/results.md).
This recalculates driving metrics from 210 archived runs and reads the saved prediction
metrics in `outputs/eval*/`. The live server test is opt-in.

### Install the simulator for fresh runs

Use Linux x86-64 with Bash, NVIDIA GPU drivers, `curl`, `netcat` and `setsid`.
The original run used an RTX 5080 with 16 GB VRAM. Download the Linux package for
[CARLA 1.0, Unreal Engine 5.8](https://github.com/carla-simulator/carla/releases/tag/1.0)
and extract it using the [CARLA installation guide](https://carla-ue5.readthedocs.io/en/latest/download/).
Use the matching Python API wheel shipped with the simulator. Set these paths for your
machine in the shell that runs the pipeline.

```bash
export CARLA_PACKAGE_ROOT="$HOME/Carla-1.0-Linux-Shipping"
wheel="$CARLA_PACKAGE_ROOT/PythonAPI/carla/dist/carla-1.0-cp312-cp312-linux_x86_64.whl"
uv pip install --python .venv/bin/python --no-deps "$wheel"
uv run --no-sync python -c 'import carla; print(carla.__file__)'
```

The package runner defaults to `$CARLA_PACKAGE_ROOT/Skills/ue58/run-carla-ue58-server/scripts/run_server.sh`.
Set `CARLA_RUNNER` to the absolute path of that script if installed elsewhere.
Run the wheel installation again after an exact `uv sync`. The pipeline uses
`uv run --no-sync` to preserve the external wheel. Use a dedicated simulator host
because the pipeline switches between CARLA and vLLM by stopping their processes.

### Run the reported configuration with saved VLM answers

The repository includes the 87 response logs in `data/vlm/json_annot/`.
The record stage regenerates the camera clips and simulator states needed for evaluation.
Run in a fresh checkout so local caches and calibration files belong to this experiment.

```bash
VIDEO=0 STAGES="record evaluate closed_loop summary" bash scripts/run_pipeline.sh
```

The shared split is 40 training seeds (1000–1039), 17 calibration seeds (4000–4016)
and 30 test seeds (10000–10029), with `ALPHA=0.1`. The larger 4000–4099 range in
early project notes was the planned pool. The report uses the 17 recorded calibration
episodes. The pipeline checks the split before fitting and writes calibration files
under `data/calibration/`. Check `outputs/run_*/results.md` against the archive.
New physics runs can vary with hardware and simulator timing.

### Run fresh Code-as-World inference

For a new inference run use a separate checkout, install the simulator as above,
and prepare a dedicated vLLM environment. The commands follow the
[upstream inference setup](https://github.com/MirroS-Lab/Code-as-World#installation)
and [4B checkpoint instructions](https://huggingface.co/MirroS-Lab/Code-as-World-VL-4B).
The upstream requirements currently specify vLLM 0.19.1 and Transformers 5.11.0.
The original CARLA archive does not pin the upstream checkout or model revision.
Keep the archived replies for comparisons with the paper.

```bash
export CAW_ROOT="$HOME/Code-as-World"
export CAW_WEIGHTS="$CAW_ROOT/weights/4b"
git clone https://github.com/MirroS-Lab/Code-as-World.git "$CAW_ROOT"
uv venv --python 3.12 "$CAW_ROOT/.venv"
uv pip install --python "$CAW_ROOT/.venv/bin/python" -r "$CAW_ROOT/requirements/inference.txt"
uvx --from huggingface_hub hf download MirroS-Lab/Code-as-World-VL-4B --local-dir "$CAW_WEIGHTS"
"$CAW_ROOT/.venv/bin/vllm" --version
```

The VLM stage resumes an existing cache. For a fresh run, move the original
cache aside once in this checkout. The shell stops if the backup already exists.

```bash
(
  set -e
  test ! -e data/vlm/json_annot.archive
  mv data/vlm/json_annot data/vlm/json_annot.archive
  VIDEO=0 bash scripts/run_pipeline.sh
)
```

The server reads local clips from `carla/data/recordings/` and uses the upstream
`code_as_world/templates/qwen3_5_no_think.jinja` template. The vLLM log defaults
to `/tmp/vllm-caw.log`. Set `VIDEO=1` for rendered closed-loop recordings.

### Measure latency

After recording the test seeds, run these commands in the fresh checkout. They
write new measurements to `outputs/latency/`. The first script times the CPU
decision in the kinematic simulator and reads VLM timings from the JSONL logs.
The second script sends live sequential queries on five test seeds.

```bash
uv run --no-sync python scripts/latency_ablation.py
bash scripts/carla_server.sh stop
bash scripts/vllm_serve.sh
uv run --no-sync python scripts/vlm_only_latency.py
bash scripts/vllm_stop.sh
```

## Pipeline options

```bash
bash scripts/run_pipeline.sh                      # record → VLM → calibrate → closed loop → table
STAGES="vlm evaluate closed_loop summary" VARIANT=json_raw bash scripts/run_pipeline.sh
TEST_SEEDS="10000 10001 10002" VIDEO=0 STAGES="closed_loop summary" bash scripts/run_pipeline.sh
```

Each run writes `outputs/run_<timestamp>/` (log, eval/, closed_loop/, results.md). Stages are
resumable and the script switches the GPU between CARLA and vLLM itself. Use a new RUN_DIR for each closed-loop run because the log is append-only.

## One GPU → staged pipeline

CARLA rendering (~9 GB) and the vLLM server (~13 GB) cannot share the 16 GB RTX 5080:

| stage | servers | command |
|---|---|---|
| 1 record | CARLA | `uv run --no-sync python -m carla_safety.record --split all` |
| 2 infer | vLLM | `uv run --no-sync python -m carla_safety.vlm --split all --variant json_annot` |
| 3 calibrate + score | none | `uv run --no-sync python -m carla_safety.evaluate --predictors cv semantic oracle vlm:json_annot` |
| 4 closed loop | CARLA | `uv run --no-sync python -m carla_safety.closed_loop --controller gatekeeper --predictor vlm:json_annot --seeds 10000 ...` |

Servers: `scripts/carla_server.sh start|stop`, `scripts/vllm_serve.sh`, `scripts/vllm_stop.sh`.
In stage 4 the Gatekeeper uses the Code-as-World answers cached in stage 2 for that seed (the
traffic is identical; only the ego's own camera viewpoint differs from the recording pass,
because the ego drives differently under the Gatekeeper). This is the main limitation of the
staged setup.

Seeds: train 1000–1039 (conformal scales), calibration 4000–4016 (quantile), test 10000–10029.

## Ablation: what each safety layer buys

Two extra controllers use the same cached Code-as-World answers as the full pipeline
(`src/carla_safety/ablation.py`):

| label | controller |
|---|---|
| `only_vlm_json_annot` | VLM only: brake whenever the cruise plan meets a predicted agent box (no conformal, no Gatekeeper) |
| `gk_nocp_vlm_json_annot` | Gatekeeper with the conformal margin removed (q = 0) |

```bash
uv run --no-sync python -m carla_safety.closed_loop --controller vlm_only --predictor vlm:json_annot --seeds 10000 ...
uv run --no-sync python -m carla_safety.closed_loop --controller gatekeeper --no-conformal --predictor vlm:json_annot --seeds ...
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
uv run --no-sync pytest -q
uv run --no-sync python scripts/kinsim_eval.py --durations 40
uv run --no-sync python scripts/kinsim_oracle.py
```

## Code map (`src/carla_safety`)

`config.py`, `types.py`, `scenario.py` (ground truth + noisy observations), `carla_road.py`,
`carla_env.py`, `record.py`, `annotate.py` (CARLA side), `vlm.py` (Code-as-World client and
prompts), `providers.py` (cached VLM / oracle behaviors), `motion.py`, `conformal.py`,
`gatekeeper.py`, `controller.py`, `kinsim.py`, `dataset.py`, `evaluate.py`, `closed_loop.py`.
