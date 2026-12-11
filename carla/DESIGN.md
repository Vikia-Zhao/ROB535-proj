# CARLA VLM-guided predictive safety — design contract

Port of the MuJoCo pipeline in `Vikia-Zhao/ROB535-proj@kaleb` (`pred-safety-autdrive/`,
local clone: `/home/haashim/Downloads/ref/ROB535-proj/pred-safety-autdrive`) to CARLA 1.0.
Read that repo's `README.md`, `prediction.py`, `conformal.py`, `gatekeeper.py` before
changing the corresponding module here: we keep its algorithms, generalised to N agents.

```
Traffic observations (chase-camera video + noisy tracks)
   -> Code-as-World VLM (behavior estimates JSON, one query per 1.0 s)
   -> Motion models (behavior -> 3 executable trajectory hypotheses per agent)
   -> Conformal prediction (episode-level split CP -> occupancy tubes)
   -> Gatekeeper (nominal prefix + braking backup, verify, commit / retain / hold)
   -> Vehicle controller (PID speed + pure-pursuit lane keeping -> CARLA VehicleControl)
   -> CARLA (closed loop)
```

## Hard constraint: one GPU (16 GB)

CARLA rendering and the vLLM Code-as-World server **cannot run at the same time**.
Therefore the pipeline is staged:

1. **Record** (CARLA up, vLLM down): `carla-safety record` replays each seed's exogenous
   traffic, drives the ego with an *oracle* longitudinal driver, and stores chase-camera
   clips at every VLM issue time plus all actor states read back from CARLA.
2. **Infer** (vLLM up, CARLA down): `carla-safety vlm` sends each stored clip + track JSON to
   Code-as-World and caches the parsed behavior estimates (`vlm/<prompt>/<seed>.json`).
3. **Calibrate** (CPU): forecasts from cached estimates vs recorded truth on train/cal seeds.
4. **Closed loop** (CARLA up, vLLM down): `carla-safety closed-loop` runs the Gatekeeper with
   the *cached* estimates for that seed (traffic is exogenous and replayed identically; only
   the ego camera viewpoint differs from the recording pass — documented limitation).

Server helpers: `scripts/carla_server.sh start|stop|probe`, `scripts/vllm_serve.sh`
(stop vLLM with `pkill -f "vllm serve weights/4b"`). Always stop one before starting the other.

## Frames and units

Everything inside the pipeline is in the **road frame** (`src/carla_safety/config.py`):
x along the ego lane direction (ego starts at x=0, goal at `goal_x`), y to the left of the
road centre line. Ego lane centre y = -lane_width/2, oncoming lane y = +lane_width/2, curbs at
y = +-lane_width. SI units, seconds, radians (road frame), CARLA degrees only inside
`carla_env.py`.

## Seeds (disjoint, never reuse across roles)

| split | seeds | episodes |
|---|---|---|
| train (CP scales, prompt tuning) | 1000-1039 | 40 |
| calibration (CP quantile) | 4000-4099 | 100 |
| test (held-out reporting + closed loop) | 10000-10029 | 30 |

## Modules (src/carla_safety)

| module | owner | purpose |
|---|---|---|
| `config.py`, `types.py`, `scenario.py` | orchestrator | geometry, dataclasses, exogenous ground truth, `make_observation` |
| `carla_env.py` | CARLA agent | road selection, frame transform, spawn/replay actors, chase camera, ego control, collisions |
| `record.py` | CARLA agent | stage 1 recording |
| `annotate.py` | CARLA agent | draw agent IDs / boxes on clip frames (set-of-marks for the VLM) |
| `motion.py` | safety agent | behavior schema, motion models, CV + hand-written semantic baselines |
| `conformal.py` | safety agent | per-kind training scales, episode-max score, quantile, tubes |
| `gatekeeper.py` | safety agent | rollout / verify / commit / retain / hold, N agents |
| `controller.py` | safety agent | PID + pure pursuit (pure python, no carla import) |
| `kinsim.py` | safety agent | CPU closed loop with a point-mass ego (fast regression tests, no CARLA) |
| `vlm.py` | VLM agent | prompt variants, OpenAI client, parse/validate, cache, batch runner |
| `closed_loop.py` | CARLA agent | stage 4 |
| `evaluate.py`, `cli.py` | orchestrator | metrics and command line |

## Recording format (`data/recordings/seed_XXXXX/`)

- `meta.json`: seed, split, map name, road frame (`origin` xyz, `yaw_deg` of +x in CARLA, lane
  width), `config` descriptor, `agents` (list of AgentSpec dicts + CARLA blueprint id),
  `episode` (hidden `Episode.to_dict()` — evaluation only, never shown to predictors),
  camera intrinsics, `clips` list.
- `states.npz`: `times (T,)` at sim_dt, `positions (T,N,2)`, `yaws (T,N)` (road frame, read back
  from CARLA actors), `ego (T,4)` = x, y, speed, yaw (road frame), `cam (T,6)` world pose.
- `video.mp4`: full 20 fps chase-camera video (debug / slides).
- `clips/t_XX.X.mp4` and `clips_annot/t_XX.X.mp4`: 16 frames at 10 fps ending at issue time
  t (frames before t=0 repeat the first frame). `clips/t_XX.X.json`: the per-frame projected
  2-D boxes of each agent (index, kind, bbox, visible flag) used for annotation.

## Behavior schema (VLM output, validated in `motion.py`)

```json
{"agents": [
  {"id": 0, "behavior": "yield",  "reaction_s": 0.4, "decel_mps2": 4.0, "resume_after_s": 3.0},
  {"id": 1, "behavior": "proceed"},
  {"id": 2, "behavior": "cross",  "entry_delay_s": 1.0, "speed_mps": 1.4, "pause_s": 0.0},
  {"id": 3, "behavior": "along",  "speed_mps": 1.2}
]}
```
Vehicle behaviors: `yield | proceed`. Pedestrian behaviors: `cross | pause | sidewalk |
along | stand`. Missing agents fall back to the constant-velocity hypothesis **for that agent
only** and are flagged; malformed JSON makes the whole forecast invalid (Gatekeeper must then
retain / brake, never silently substitute another predictor).

## Metrics (result maximisation)

1. Behavior accuracy vs hidden labels; ADE/FDE at 1/3/5 s per kind (VLM vs CV vs semantic).
2. CP: q, test-episode coverage, mean tube area.
3. Closed loop on test seeds: collision rate, goal rate, time-to-goal, certificate losses,
   min clearance — for nominal (unfiltered), GK+CV, GK+semantic, GK+VLM.
