# Editable poster source

The published [PDF](../vlm-guided-predictive-safety-poster.pdf) and [editable SVG](../vlm-guided-predictive-safety-poster.svg) are one 34 × 56 inch page. This directory contains the source and recorded inputs for a fresh build from a checkout of main.

| To edit | Open |
| --- | --- |
| Motivation, preliminaries and equations | [motivation.tex](poster/motivation.tex), [preliminaries.tex](poster/preliminaries.tex), [panel_style.tex](poster/panel_style.tex) |
| Five-stage method diagram and worked example | [method.tex](poster/method.tex) |
| Base layout, title, authors, CARLA stills and scenario diagram | [build_poster.py](poster/build_poster.py), [assets](poster/assets/) |
| Recorded MuJoCo trajectory drawings | [result_figures.py](poster/result_figures.py), [data/maneuvers](data/maneuvers/) |
| Final stage colors, result headings, comparison tables, reference text and positions | [final-layout.svg](final-layout.svg) |
| PDF/SVG composition | [build_final.py](build_final.py), [latex_panels.py](poster/latex_panels.py) |

The layout file is an SVG template. Its five stage frames are in the group named `method-stage-backgrounds`. The displayed table values, captions and references are in `results-layout`. Edit these values when updating results, since the final comparison tables are typeset from that group. The build uses the same layout for both exports.

## Rebuild

Use Python 3.12, Tectonic, the Poppler commands `pdftotext`, `pdftocairo` and `pdftoppm`, and the DejaVu Serif, DejaVu Sans and DejaVu Math TeX Gyre fonts. Tectonic downloads its TeX bundle on first use. From this directory run:

```sh
python -m pip install -r requirements.txt
python build_final.py
```

The first step of the build draws the recorded results and compiles the LaTeX panels. The second step applies the final layout. Review the PDF and SVG under `build/final/` before copying them to `final-poster/`. After editing only the final layout, use `python build_final.py --base-dir build` to reuse the first step's PDF and SVG.

## Data and provenance

Kaleb's base artwork, scripts, image assets and recorded data come from [commit c38e3ee](https://github.com/Vikia-Zhao/ROB535-proj/tree/c38e3ee/pred-safety-autdrive/poster). The original builder's output directory has been redirected to the local build directory. The included inputs cover the summary and verification timings, nine model-response logs, and the saved trajectories, forecasts and metrics used for the three plotted examples.

The separate three-seed overtaking comparison comes from [Phillip's MuJoCo experiment](https://github.com/Vikia-Zhao/ROB535-proj/blob/55b868a/pred-safety-autdrive/docs/conformal-comparison.md#measured-maneuver-results). The CARLA controller table and figure inputs are recorded in [results.json](poster/assets/carla/results.json).
