VLM-only run: 179 sequential live queries (5 test seeds, 1 warm-up query excluded), Code-as-World-VL-4B on vLLM, RTX 5080, one request at a time.

| stage | mean | median | p95 | max |
|---|---|---|---|---|
| prompt + clip lookup (CPU) | 0.30 ms | 0.29 ms | 0.35 ms | 0.50 ms |
| VLM request (16-frame video -> JSON) | 3.19 s | 3.29 s | 3.30 s | 3.38 s |
| JSON parse (CPU) | 0.011 ms | 0.011 ms | 0.017 ms | 0.019 ms |
| **total per query** | **3.19 s** | 3.29 s | 3.30 s | 3.38 s |

Mean prompt tokens 1925, completion tokens 246; valid JSON 179/179; throughput 0.31 queries/s sequential.
