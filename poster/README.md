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
and add only yellow pedestrian bounding boxes, without leader lines or overlaid
text labels. These are manually checked figure annotations, not detector output.

Body text and equations are **38.4 pt, up from 32 pt**. Captions, table text,
and other ordinary text are also 20% larger; already-enlarged section and method
titles retain their sizes. Wording and line breaks were tightened to fit the
same **34 × 56 inch** page. The motivation, all three conformal steps, symbol
definitions, coverage assumptions, and all result scenarios remain.
The method uses one five-stage row with wider gutters, followed by a separately
spaced prompt/JSON/motion example. Repeated output boxes were removed, and the
example arrows sit beside the content rather than the headings.
Raw CARLA trajectories and
episode logs were not supplied; the still sequences show motion over time,
not reconstructed trajectory overlays. Table values are transcribed from the
contact sheet, not recomputed from raw runs.

[Editable sources and rebuild instructions](../pred-safety-autdrive/poster/README.md)
are maintained with the simulation project. Rebuilding writes the final exports
directly to this folder.
