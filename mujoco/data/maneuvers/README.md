# Three maneuver experiments

This archive contains the intersection, lane-change, and overtaking experiments. It does not reuse the old crosswalk calibration or pool the old results.

`summary.json` contains 27 measured runs: three test seeds × three scene families × three controllers. Each family has independent `constant-velocity.npz` and `code-as-world.npz` calibration files. Four training episodes fit scales, nineteen separate episodes set the conformal threshold, and seeds 23000–23002 are tests. The first test seed in each family is recorded, without selection based on success.

Each run retains metrics, decisions, the full ego trajectory, and its MuJoCo scene XML. Learned-model runs also retain model responses and input measurements; cache-hit flags distinguish generation during control from repeated calls when scoring the complete forecast grid. `model-cache/` preserves every unique raw GPU response used in training, calibration, and testing, including timings and runtime/checkpoint identity. Original images can be reconstructed from their recorded observed positions and the frozen camera; the input example shown in the deck is also saved in `slides/assets/maneuvers/model-input.png`.

Videos and posters for both calibrated controllers are in `slides/assets/maneuvers/`. Main result slides play the VLM recordings. Native MuJoCo integrates ego dynamics on CPU; rendering and learned inference use the RTX 4060 Laptop GPU. `render-device.json` records the OpenGL device. The videos show simulation time, omitting inference pauses.

The controller uses simplified planar force/heading dynamics, prescribed constant-speed traffic, and scenario-specific terminal stop/cruise contracts. Prediction coverage is a marginal sampled-episode statement under exchangeability, not a collision-probability guarantee. The nine tests per controller are a feasibility demonstration, not a safety-rate estimate.

See `docs/maneuvers.md` and `scripts/run_maneuvers.py` for reproduction and the exact input/output pipeline. `scripts/build_maneuver_assets.py` builds the slide tables and figures directly from this evidence.
