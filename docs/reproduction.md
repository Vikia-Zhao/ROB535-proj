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

Compare the output with [the recorded table](../carla/outputs/results.md). For a fresh run, use [the CARLA pipeline guide](../carla/README.md) with Linux, Python 3.12, CARLA 1.0 (UE5), and a GPU. The original setup alternates between CARLA and vLLM on the same GPU. Before using the launch scripts, set the CARLA runner and package paths in [carla_server.sh](../carla/scripts/carla_server.sh) and the Code-as-World server directory, weights, and media path in [vllm_serve.sh](../carla/scripts/vllm_serve.sh) to match your installation. Update the CARLA wheel path in [pyproject.toml](../carla/pyproject.toml) and refresh the lockfile for that local path. The closed-loop controller uses cached VLM answers from the recording pass with the same exogenous traffic seed.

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
