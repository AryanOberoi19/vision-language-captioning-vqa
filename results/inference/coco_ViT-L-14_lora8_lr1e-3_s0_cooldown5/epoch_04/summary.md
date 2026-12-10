# Inference cost, batch 1, 500 test items per pass (mean ± sd over repeats)

| Precision | Task | Decoding | Repeats | J/item above idle | J/item incl. idle | encoder J | decoding J | Latency median ms | p95 ms | Idle W | Peak Metal MB | Size MB | Agreement |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | caption | beam3 | 5 | 1.701 ± 0.010 | 1.711 ± 0.010 | 0.955 ± 0.001 | 0.746 ± 0.010 | 165 | 183 | 0.060 ± 0.005 | 2094 | 1761 | 100.0% |
| fp32 | vqa | greedy | 5 | 1.137 ± 0.003 | 1.142 ± 0.003 | 0.955 ± 0.002 | 0.182 ± 0.002 | 75 | 85 | 0.056 ± 0.015 | 2078 | 1761 | 100.0% |

## Energy by component (J per item incl. idle, mean over repeats; share of the total)

| Precision | Task | Decoding | CPU | GPU | DRAM | g CO2e per 1,000 items |
|---|---|---|---|---|---|---|
| fp32 | caption | beam3 | 0.276 (16%) | 1.138 (67%) | 0.296 (17%) | 0.35 |
| fp32 | vqa | greedy | 0.102 (9%) | 0.909 (80%) | 0.130 (11%) | 0.23 |

GFLOPs (fp32, CPU count over 3 images): encoder 155.5 per image; caption decoding (beam3) 15.09; answer decoding 4.14.

Encoder and decoding columns are per item, above idle. Agreement: share of first-repeat outputs identical to the batched evaluation's (scripts/05_evaluate.py). Energy covers the SoC (CPU, GPU) and DRAM only; CO2e uses J per item incl. idle at 727 g/kWh (CEA, Indian grid), PUE 1.
