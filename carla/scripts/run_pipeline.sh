#!/usr/bin/env bash
# End-to-end VLM-guided predictive safety pipeline in CARLA.
#
#   bash scripts/run_pipeline.sh                    # all stages
#   STAGES="vlm evaluate closed_loop" bash scripts/run_pipeline.sh   # skip recording
#   VARIANT=json_raw STAGES="vlm evaluate closed_loop" bash scripts/run_pipeline.sh
#   TEST_SEEDS="10000 10001 10002" bash scripts/run_pipeline.sh       # quick run
#
# Stages (in order):
#   record       CARLA records every seed (camera clips + actor states)      [CARLA on]
#   vlm          Code-as-World estimates behaviours from every clip          [vLLM on]
#   evaluate     motion models + conformal calibration + prediction metrics  [CPU]
#   closed_loop  Gatekeeper drives the ego in CARLA, compared to baselines   [CARLA on]
#   summary      writes $RUN_DIR/results.md
#
# CARLA and vLLM cannot share the GPU, so this script stops one before starting the other.
# Every stage is resumable: existing recordings and cached VLM answers are reused.
set -euo pipefail
cd "$(dirname "$0")/.."

STAGES=${STAGES:-"record vlm evaluate closed_loop summary"}
SPLIT=${SPLIT:-all}                       # which seeds to record / query: train|cal|test|all
VARIANT=${VARIANT:-json_annot}            # prompt variant (see src/carla_safety/vlm.py VARIANTS)
PREDICTORS=${PREDICTORS:-"cv semantic oracle vlm:$VARIANT"}
# "nominal" = unfiltered baseline; ablations of the VLM pipeline:
#   only:vlm:<variant>  VLM forecast drives braking directly (no conformal, no Gatekeeper)
#   nocp:vlm:<variant>  Gatekeeper with the conformal margin removed (q = 0)
CONTROLLERS=${CONTROLLERS:-"nominal $PREDICTORS only:vlm:$VARIANT nocp:vlm:$VARIANT"}
TEST_SEEDS=${TEST_SEEDS:-$(seq -s ' ' 10000 10029)}
ALPHA=${ALPHA:-0.1}
RUN_DIR=${RUN_DIR:-outputs/run_$(date +%Y%m%d_%H%M%S)}
VIDEO=${VIDEO:-1}                         # 0 = skip closed-loop videos (faster)

mkdir -p "$RUN_DIR"
LOG="$RUN_DIR/pipeline.log"
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }
has() { [[ " $STAGES " == *" $1 "* ]]; }

carla_up()  { bash scripts/vllm_stop.sh >/dev/null 2>&1 || true
              nc -z localhost 2000 2>/dev/null || bash scripts/carla_server.sh start | tail -1; }
vllm_up()   { bash scripts/carla_server.sh stop >/dev/null 2>&1 || true
              curl -sf localhost:8000/v1/models >/dev/null || bash scripts/vllm_serve.sh | tail -1; }

say "run dir: $RUN_DIR | stages: $STAGES | variant: $VARIANT | test seeds: $(wc -w <<<"$TEST_SEEDS")"

if has record; then
  say "1/4 record: starting CARLA"; carla_up
  uv run --no-sync python -u -m carla_safety.record --split "$SPLIT" 2>&1 | grep -v '^\[env\]' | tee -a "$LOG"
fi

if has vlm; then
  say "2/4 vlm: starting Code-as-World server"; vllm_up
  uv run --no-sync python -u -m carla_safety.vlm --split "$SPLIT" --variant "$VARIANT" 2>&1 | tee -a "$LOG"
fi

if has evaluate; then
  say "3/4 evaluate: motion models + conformal calibration ($PREDICTORS)"
  uv run --no-sync python -u -m carla_safety.evaluate --require-complete --predictors $PREDICTORS --alpha "$ALPHA" \
      --out "$RUN_DIR/eval" 2>&1 | grep -v '^{' | tee -a "$LOG"
fi

if has closed_loop; then
  say "4/4 closed loop: starting CARLA"; carla_up
  extra=(); [[ "$VIDEO" == 0 ]] && extra=(--no-video)
  for c in $CONTROLLERS; do
    say "closed loop: $c"
    if [[ "$c" == nominal ]]; then args=(--controller nominal)
    elif [[ "$c" == only:* ]]; then args=(--controller vlm_only --predictor "${c#only:}")
    elif [[ "$c" == nocp:* ]]; then args=(--controller gatekeeper --no-conformal --predictor "${c#nocp:}")
    else args=(--controller gatekeeper --predictor "$c"); fi
    uv run --no-sync python -u -m carla_safety.closed_loop "${args[@]}" --seeds $TEST_SEEDS \
        --out "$RUN_DIR/closed_loop" "${extra[@]}" 2>&1 | grep -v '^\[env\]' | tee -a "$LOG"
  done
fi

if has summary; then
  say "summary"
  # pairs closed-loop runs with prediction metrics from $RUN_DIR/eval (falls back to outputs/eval*)
  uv run --no-sync python scripts/summarize_results.py "$RUN_DIR/closed_loop" "$RUN_DIR" | tee -a "$LOG"
  say "done: $RUN_DIR/results.md"
fi
