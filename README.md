# ROB535-proj
VLM-Guided Predictive Safety for Autonomous Driving

## MuJoCo predictive safety prototype

[`pred-safety-autdrive/`](pred-safety-autdrive/) contains the MuJoCo simulation,
Code-as-World predictor adapter, conformal calibration, Gatekeeper controller,
tests, calibration data, diagrams, and Quarto slides. It uses Python 3.12 and `uv`.

```bash
git clone --branch kaleb https://github.com/Vikia-Zhao/ROB535-proj.git
cd ROB535-proj/pred-safety-autdrive
uv sync --frozen
uv run autodrive demo
uv run pytest -q
```

See the [project README](pred-safety-autdrive/README.md) for GPU model setup,
rendering, calibration, evaluation, and the method's assumptions and limitations.
Model weights, virtual environments, inference caches, and raw experiment outputs
are downloaded or generated locally and are excluded from Git.

- [Method slides](pred-safety-autdrive/slides/method.html): self-contained HTML with the simulation video.
- [Method diagram](pred-safety-autdrive/docs/figures/method_block_diagram.pdf): vector PDF.
- [Proposal](pred-safety-autdrive/docs/ROB_535_Team_13_Revised_Proposal.docx): editable Word document.
- [Poster](poster/): PDF and SVG at 34 × 56 inches, with recorded-result provenance.

The root-level CARLA files contain scenario, camera-capture, and VLM experiments.
The poster also includes separately supplied CARLA results; their contact-sheet
source and limitations are documented in [poster/](poster/). Raw CARLA episode
logs were not supplied with those results. The MuJoCo pipeline remains a separate
prototype in this checkout.
