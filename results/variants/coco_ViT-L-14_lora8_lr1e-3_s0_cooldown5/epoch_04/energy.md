# Inference cost per configuration, batch 1, 500 test items per task, 3 repetitions (mean ± sd)

| Configuration | Task | Decoding | J/item above idle | J/item incl. idle | vs FP32 | encoder J | decoding J | Latency median ms | p95 ms | Size MiB | Memory MB | Same output as batch 64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | caption | beam3 | 1.751 ± 0.024 | 1.764 ± 0.025 | 1.00 ± 0.00 | 0.981 ± 0.007 | 0.770 ± 0.017 | 166 | 184 | 1761 | 1764 | 100.0% |
| fp32 | vqa | greedy | 1.169 ± 0.008 | 1.176 ± 0.010 | 1.00 ± 0.00 | 0.981 ± 0.007 | 0.189 ± 0.005 | 76 | 86 | 1761 | 1764 | 100.0% |
| enc_fp16 | caption | beam3 | 1.514 ± 0.013 | 1.527 ± 0.016 | 0.87 ± 0.02 | 0.743 ± 0.011 | 0.771 ± 0.021 | 162 | 180 | 1182 | 1185 | 100.0% |
| enc_fp16 | vqa | greedy | 0.933 ± 0.010 | 0.939 ± 0.008 | 0.80 ± 0.01 | 0.743 ± 0.011 | 0.190 ± 0.002 | 71 | 81 | 1182 | 1185 | 100.0% |
| enc_int8 | caption | beam3 | 3.198 ± 0.038 | 3.226 ± 0.044 | 1.83 ± 0.01 | 2.421 ± 0.017 | 0.777 ± 0.023 | 342 | 362 | 894 | 896 | 83.8% |
| enc_int8 | vqa | greedy | 2.606 ± 0.017 | 2.627 ± 0.020 | 2.23 ± 0.01 | 2.421 ± 0.017 | 0.185 ± 0.000 | 252 | 260 | 894 | 896 | 98.4% |
| enc_nf4 | caption | beam3 | 1.729 ± 0.021 | 1.743 ± 0.025 | 0.99 ± 0.01 | 0.959 ± 0.005 | 0.770 ± 0.022 | 172 | 190 | 753 | 756 | 100.0% |
| enc_nf4 | vqa | greedy | 1.148 ± 0.007 | 1.155 ± 0.008 | 0.98 ± 0.01 | 0.959 ± 0.005 | 0.189 ± 0.004 | 82 | 92 | 753 | 756 | 100.0% |
| dec_fp16 | caption | beam3 | 1.616 ± 0.011 | 1.629 ± 0.015 | 0.92 ± 0.01 | 0.981 ± 0.007 | 0.636 ± 0.007 | 154 | 170 | 1460 | 1462 | 96.0% |
| dec_fp16 | vqa | greedy | 1.126 ± 0.007 | 1.132 ± 0.008 | 0.96 ± 0.00 | 0.981 ± 0.007 | 0.145 ± 0.002 | 74 | 82 | 1460 | 1462 | 99.2% |
| dec_int8 | caption | beam3 | 3.235 ± 0.060 | 3.266 ± 0.069 | 1.85 ± 0.04 | 0.981 ± 0.007 | 2.254 ± 0.060 | 372 | 422 | 1349 | 1359 | 79.6% |
| dec_int8 | vqa | greedy | 1.529 ± 0.009 | 1.541 ± 0.011 | 1.31 ± 0.00 | 0.981 ± 0.007 | 0.549 ± 0.002 | 134 | 160 | 1349 | 1359 | 97.4% |
| dec_nf4 | caption | beam3 | 2.525 ± 0.021 | 2.538 ± 0.025 | 1.44 ± 0.01 | 0.981 ± 0.007 | 1.544 ± 0.016 | 161 | 180 | 1294 | 1297 | 94.8% |
| dec_nf4 | vqa | greedy | 1.251 ± 0.004 | 1.257 ± 0.006 | 1.07 ± 0.00 | 0.981 ± 0.007 | 0.270 ± 0.005 | 76 | 86 | 1294 | 1297 | 99.6% |
| both_fp16 | caption | beam3 | 1.379 ± 0.002 | 1.391 ± 0.004 | 0.79 ± 0.01 | 0.743 ± 0.011 | 0.636 ± 0.010 | 148 | 164 | 881 | 882 | 95.4% |
| both_fp16 | vqa | greedy | 0.886 ± 0.013 | 0.892 ± 0.011 | 0.76 ± 0.02 | 0.743 ± 0.011 | 0.143 ± 0.002 | 68 | 76 | 881 | 882 | 98.8% |
| both_int8 | caption | beam3 | 4.706 ± 0.041 | 4.751 ± 0.052 | 2.69 ± 0.02 | 2.421 ± 0.017 | 2.285 ± 0.028 | 545 | 599 | 481 | 490 | 73.2% |
| both_int8 | vqa | greedy | 2.976 ± 0.016 | 3.002 ± 0.014 | 2.55 ± 0.02 | 2.421 ± 0.017 | 0.555 ± 0.013 | 309 | 333 | 481 | 490 | 95.2% |
| both_nf4 | caption | beam3 | 2.492 ± 0.024 | 2.506 ± 0.029 | 1.42 ± 0.02 | 0.959 ± 0.005 | 1.533 ± 0.024 | 166 | 186 | 286 | 288 | 94.8% |
| both_nf4 | vqa | greedy | 1.228 ± 0.007 | 1.235 ± 0.007 | 1.05 ± 0.01 | 0.959 ± 0.005 | 0.269 ± 0.003 | 82 | 91 | 286 | 288 | 98.8% |
| fp32 | caption | greedy | 1.565 ± 0.015 | 1.576 ± 0.014 | 0.89 ± 0.02 | 0.981 ± 0.007 | 0.585 ± 0.022 | 130 | 146 | 1761 | - | 100.0% |
| fp32 | caption | beam5 | 1.923 ± 0.021 | 1.937 ± 0.025 | 1.10 ± 0.01 | 0.981 ± 0.007 | 0.942 ± 0.016 | 177 | 196 | 1761 | - | 100.0% |

## Energy by component (J per item incl. idle, mean over repetitions)

| Configuration | Task | Decoding | CPU | GPU | DRAM | g CO2e per 1,000 items |
|---|---|---|---|---|---|---|
| fp32 | caption | beam3 | 0.321 (18%) | 1.147 (65%) | 0.297 (17%) | 0.36 |
| fp32 | vqa | greedy | 0.116 (10%) | 0.928 (79%) | 0.132 (11%) | 0.24 |
| enc_fp16 | caption | beam3 | 0.310 (20%) | 0.953 (62%) | 0.263 (17%) | 0.31 |
| enc_fp16 | vqa | greedy | 0.119 (13%) | 0.724 (77%) | 0.096 (10%) | 0.19 |
| enc_int8 | caption | beam3 | 0.596 (18%) | 2.265 (70%) | 0.365 (11%) | 0.65 |
| enc_int8 | vqa | greedy | 0.390 (15%) | 2.039 (78%) | 0.198 (8%) | 0.53 |
| enc_nf4 | caption | beam3 | 0.369 (21%) | 1.124 (64%) | 0.250 (14%) | 0.35 |
| enc_nf4 | vqa | greedy | 0.165 (14%) | 0.903 (78%) | 0.087 (8%) | 0.23 |
| dec_fp16 | caption | beam3 | 0.331 (20%) | 1.103 (68%) | 0.195 (12%) | 0.33 |
| dec_fp16 | vqa | greedy | 0.115 (10%) | 0.909 (80%) | 0.107 (9%) | 0.23 |
| dec_int8 | caption | beam3 | 0.860 (26%) | 2.114 (65%) | 0.292 (9%) | 0.66 |
| dec_int8 | vqa | greedy | 0.253 (16%) | 1.153 (75%) | 0.134 (9%) | 0.31 |
| dec_nf4 | caption | beam3 | 0.540 (21%) | 1.830 (72%) | 0.168 (7%) | 0.51 |
| dec_nf4 | vqa | greedy | 0.160 (13%) | 1.003 (80%) | 0.095 (8%) | 0.25 |
| both_fp16 | caption | beam3 | 0.330 (24%) | 0.901 (65%) | 0.159 (11%) | 0.28 |
| both_fp16 | vqa | greedy | 0.118 (13%) | 0.703 (79%) | 0.071 (8%) | 0.18 |
| both_int8 | caption | beam3 | 1.137 (24%) | 3.252 (68%) | 0.361 (8%) | 0.96 |
| both_int8 | vqa | greedy | 0.532 (18%) | 2.268 (76%) | 0.201 (7%) | 0.61 |
| both_nf4 | caption | beam3 | 0.576 (23%) | 1.808 (72%) | 0.122 (5%) | 0.51 |
| both_nf4 | vqa | greedy | 0.207 (17%) | 0.978 (79%) | 0.050 (4%) | 0.25 |
| fp32 | caption | greedy | 0.259 (16%) | 1.033 (66%) | 0.285 (18%) | 0.32 |
| fp32 | caption | beam5 | 0.306 (16%) | 1.316 (68%) | 0.316 (16%) | 0.39 |

Per item = the configuration's encoder window (J per image) + its decoding window (J per item), same repetition. vs FP32: ratio to the FP32 reference of the same repetition and task. Encoder and decoding columns are above idle. Size: parameters and buffers as stored, quantization scales included. Memory: GPU memory held by tensors (weights, caches, activations) with encoder and decoder loaded together, highest value after each of 20 captions and 20 answers, fresh process; the Metal driver's total (allocated in large chunks) is in memory.json. Same output as batch 64: share of first-repetition outputs identical to 05_evaluate.py's (batch 64) for the same configuration. Energy covers the SoC (CPU, GPU) and DRAM; CO2e uses J incl. idle at 727 g/kWh, PUE 1.
