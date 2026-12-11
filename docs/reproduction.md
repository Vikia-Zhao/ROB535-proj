# Reproduce the experiments

Clone the repository and use the directory named in each section. Each experiment has its own Python dependencies and lockfile. The source revisions below identify the imported experiment code and archives.

| Experiment | Source revision | Evaluation split |
| --- | --- | --- |
| MuJoCo maneuvers | [c538866](https://github.com/Vikia-Zhao/ROB535-proj/tree/c538866/pred-safety-autdrive) | 23000–23002 per maneuver |
| CARLA Town15 | [c21e0eb](https://github.com/Vikia-Zhao/ROB535-proj/tree/c21e0eb) | 10000–10029 |
| MuJoCo conformal variants | [55b868a](https://github.com/Vikia-Zhao/ROB535-proj/tree/55b868a/pred-safety-autdrive) | 23000–23002 per maneuver and 10000–10039 for the separate crosswalk benchmark |

## MuJoCo maneuvers

The [maneuver archive](../mujoco/data/maneuvers/) contains trajectories, predictions, metrics, and model responses. Follow the [maneuver guide](../mujoco/docs/maneuvers.md) to replay archived controls with EGL or to rerun inference with the pinned Code-as-World checkpoint on CUDA. The replay checks the saved control and state sequences. You can inspect the archive and its summary without CUDA.

## CARLA Town15

From the repository root, regenerate the seven-row controller comparison from the saved per-episode records and forecast summaries. This path uses Python and NumPy without running CARLA or vLLM.

```bash
cd carla
python -X utf8 scripts/summarize_results.py data/closed_loop outputs/reproduced
```

Compare the output with [the recorded table](../carla/outputs/results.md). For the [CARLA installation and run commands](../carla/README.md#reproduce-the-report), use Linux x86-64, Python 3.12 and CARLA 1.0 (UE5.8). Set `CARLA_PACKAGE_ROOT` for the simulator. The reported split uses 40 training, 17 calibration and 30 test episodes. The [cached run](../carla/README.md#run-the-reported-configuration-with-saved-vlm-answers) regenerates simulator states and uses saved VLM responses. For [fresh inference](../carla/README.md#run-fresh-code-as-world-inference), set `CAW_ROOT` and optionally `CAW_WEIGHTS`. The full pipeline alternates between CARLA and vLLM on one GPU.

## MuJoCo conformal variants

Run the commands below from the repository root in a POSIX shell. The maneuver comparison reuses the checked-in model-response cache. The crosswalk experiment uses the hand-written CPU predictor. See the [comparison guide](../conformal_comparison/docs/conformal-comparison.md) for the result tables, score definitions, and seed splits.

```bash
cd conformal_comparison
uv sync --frozen
MUJOCO_GL=disable uv run python -m pred_safety_autdrive.maneuvers.compare_conformal \
  --output outputs/conformal-comparison/maneuvers
MUJOCO_GL=disable uv run python -m pred_safety_autdrive.compare_conformal \
  --output outputs/conformal-comparison/semantic.json
```

## Poster

The [poster source](../final-poster/source/) has separate build instructions. Rebuilding the PDF renders the saved trajectories and the table values stored in its SVG layout. Use the experiment instructions above to recalculate results.
