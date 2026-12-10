| controller | episodes | collisions | goal rate | mean time to goal (s) | cert. losses | min clearance (m) | CP q | test coverage | ped ADE (m) | veh ADE (m) | behavior acc. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| unfiltered cruise | 30 | 28 | 0.07 | 11.9 | 0 | -0.21 | – | – | – | – | – |
| Gatekeeper + constant velocity | 30 | 0 | 1.00 | 27.3 | 5 | 1.03 | 1.38 | 0.60 | 0.18 | 0.80 | – |
| Gatekeeper + hand-written semantic | 30 | 0 | 1.00 | 26.5 | 6 | 0.95 | 1.52 | 0.83 | 0.99 | 0.50 | 0.93 |
| Gatekeeper + Code-as-World (json_annot) | 30 | 0 | 1.00 | 30.1 | 5 | 1.03 | 1.68 | 0.93 | 0.59 | 0.75 | 0.69 |
| Gatekeeper + oracle behaviors (upper bound) | 30 | 0 | 1.00 | 25.4 | 3 | 1.03 | 1.33 | 0.73 | 0.17 | 0.31 | – |
| Ablation: Code-as-World only (no conformal, no Gatekeeper) | 30 | 0 | 1.00 | 17.8 | 0 | 0.32 | – | – | – | – | – |
| Ablation: Gatekeeper + Code-as-World, no conformal (q = 0) | 30 | 10 | 0.67 | 13.3 | 14 | -0.24 | – | – | – | – | – |
