# VLM-Guided Predictive Safety for Autonomous Driving

- [PDF poster](vlm-guided-predictive-safety-poster.pdf)
- [SVG poster](vlm-guided-predictive-safety-poster.svg)
- [Recorded-result provenance](poster-evidence.json)

Both exports are **34 × 56 inches, portrait**. Print at 100% scale.
The results show intersection, lane-change, and overtaking scenarios in MuJoCo;
the CARLA column shows a pedestrian crossing and a lead car braking for a
pedestrian, with timestamped still sequences and the supplied controller table.

The CARLA evidence comes from the [supplied contact sheet](sources/CARLA_CONTACT_SHEET.pdf).
Its table reports 30 held-out seeds with a physics-controlled ego vehicle,
replayed traffic, and cached VLM answers. The original frame PNGs are preserved
at the resolution embedded in that PDF. The displayed views crop background
and add vector pedestrian labels, arrows, and boxes. These are manually checked
figure annotations, not detector output. Both CARLA scene content and MuJoCo
geometry are displayed at exactly **120% of their scale in commit `70e339d`**,
without stretching. This is scene magnification within the existing poster
columns, not a change to the 34 × 56 inch page dimensions. The left-hand section
titles, MuJoCo heading, and its scenario headings are also 20% larger.

The motivation's explanatory prose is 27% shorter and the conformal explanation
29% shorter than that version, excluding equations and figure labels. Definitions,
the three conformal steps, finite-sample threshold, and coverage assumptions remain.
Raw CARLA trajectories and
episode logs were not supplied; the still sequences show motion over time,
not reconstructed trajectory overlays. Table values are transcribed from the
contact sheet, not recomputed from raw runs.

[Editable sources and rebuild instructions](../pred-safety-autdrive/poster/README.md)
are maintained with the simulation project. Rebuilding writes the final exports
directly to this folder.
