# Poster options for the CARLA results column

Open `CONTACT_SHEET.pdf` to browse every option with its filename.

- `figures/`: charts, tables and top-down diagrams in the poster's palette (PNG 300 dpi + vector PDF).
  Regenerate: `uv run --with matplotlib python poster_carla/tools/make_figures.py`
- `carla_stills/`: 1920x1080 CARLA renders (Medium quality) of test seeds 10019 (lead car brakes for a
  pedestrian) and 10006 (pedestrian crosses), no filter vs VLM + conformal + Gatekeeper, cameras
  `chase`, `chase_boxes`, `overview`, `topdown`; plus `sidebyside_*` and `filmstrip_*`.
  Regenerate (needs CARLA): `poster_carla/tools/render_stills.py`, then `poster_carla/tools/compose.py`.
- `videos/`: 20 fps 1280x720 replays of the closed-loop runs with a HUD (time, speed, Gatekeeper status):
  `<seed>_<controller>_{chase,overview}.mp4` and `<seed>_sidebyside_{chase,overview}.mp4`.
  Regenerate (needs CARLA): `uv run python poster_carla/tools/render_video.py`. Not in git (`*.mp4` is ignored).
- `latex/`: LaTeX versions of the tables, plus caption options.
