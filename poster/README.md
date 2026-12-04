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
replayed traffic, and cached VLM answers. The frames are extracted without
alteration at the resolution embedded in that PDF. Raw CARLA trajectories and
episode logs were not supplied; the still sequences show motion over time,
not reconstructed trajectory overlays. Table values are transcribed from the
contact sheet, not recomputed from raw runs.

[Editable sources and rebuild instructions](../pred-safety-autdrive/poster/README.md)
are maintained with the simulation project. Rebuilding writes the final exports
directly to this folder.
