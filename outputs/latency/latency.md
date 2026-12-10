| stage | where | mean | p95 |
|---|---|---|---|
| Code-as-World VLM inference (16-frame clip, ~216 output tokens) | GPU, vLLM | 3.30 s | 3.83 s |
| VLM behaviors -> motion model rollouts | CPU | 0.16 ms | 0.23 ms |
| conformal occupancy tube | CPU | 0.07 ms | 0.08 ms |
| Gatekeeper search + verification | CPU | 0.71 ms | – |
| whole safety filter per decision (CP + GK + motion) | CPU | 1.55 ms | 2.31 ms |

Per predictor, whole safety-filter decision (mean / p95 ms):

- cv: 1.40 / 2.19 ms (7.1 verify calls per decision)
- semantic: 1.56 / 2.38 ms (7.1 verify calls per decision)
- oracle: 1.52 / 2.34 ms (6.9 verify calls per decision)
- vlm:json_annot: 1.55 / 2.31 ms (7.2 verify calls per decision)
