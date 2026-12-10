# Inference cost per configuration, batch 1, 500 test items per task, 3 repetitions (mean ± sd)

| Configuration | Task | Decoding | J/item above idle | J/item incl. idle | vs FP32 | encoder J | decoding J | Latency median ms | p95 ms | Size MiB | Memory MB | Same output as batch 64 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | caption | beam3 | 4.092 ± 0.189 | 11.618 ± 0.101 | 1.00 ± 0.00 | 2.490 ± 0.032 | 1.602 ± 0.179 | 251 | 330 | 1761 | 1771 | 100.0% |
| fp32 | vqa | greedy | 2.690 ± 0.044 | 5.654 ± 0.040 | 1.00 ± 0.00 | 2.490 ± 0.032 | 0.200 ± 0.023 | 100 | 122 | 1761 | 1771 | 100.0% |
| enc_fp16 | caption | beam3 | 2.380 ± 0.021 | 8.495 ± 0.058 | 0.73 ± 0.01 | 0.736 ± 0.038 | 1.644 ± 0.057 | 204 | 282 | 1182 | 1193 | 99.2% |
| enc_fp16 | vqa | greedy | 0.948 ± 0.029 | 2.536 ± 0.073 | 0.45 ± 0.01 | 0.736 ± 0.038 | 0.212 ± 0.035 | 51 | 74 | 1182 | 1193 | 100.0% |
| enc_int8 | caption | beam3 | 2.264 ± 0.127 | 11.254 ± 0.077 | 0.97 ± 0.01 | 0.615 ± 0.084 | 1.649 ± 0.049 | 303 | 388 | 894 | 904 | 85.0% |
| enc_int8 | vqa | greedy | 0.833 ± 0.099 | 5.237 ± 0.035 | 0.93 ± 0.01 | 0.615 ± 0.084 | 0.218 ± 0.035 | 147 | 187 | 894 | 904 | 98.0% |
| enc_nf4 | caption | beam3 | 2.379 ± 0.264 | 9.243 ± 0.113 | 0.80 ± 0.00 | 0.854 ± 0.081 | 1.525 ± 0.186 | 230 | 311 | 753 | 765 | 99.4% |
| enc_nf4 | vqa | greedy | 1.046 ± 0.078 | 3.358 ± 0.088 | 0.59 ± 0.01 | 0.854 ± 0.081 | 0.192 ± 0.023 | 76 | 101 | 753 | 765 | 99.8% |
| dec_fp16 | caption | beam3 | 3.230 ± 0.166 | 10.868 ± 0.140 | 0.94 ± 0.01 | 2.490 ± 0.032 | 0.739 ± 0.151 | 254 | 335 | 1460 | 1476 | 93.6% |
| dec_fp16 | vqa | greedy | 2.617 ± 0.052 | 5.575 ± 0.052 | 0.99 ± 0.01 | 2.490 ± 0.032 | 0.127 ± 0.033 | 99 | 122 | 1460 | 1476 | 99.2% |
| dec_int8 | caption | beam3 | 2.996 ± 0.313 | 18.634 ± 0.173 | 1.60 ± 0.01 | 2.490 ± 0.032 | 0.505 ± 0.282 | 523 | 687 | 1349 | 1359 | 77.0% |
| dec_int8 | vqa | greedy | 2.586 ± 0.072 | 6.932 ± 0.051 | 1.23 ± 0.01 | 2.490 ± 0.032 | 0.096 ± 0.041 | 142 | 195 | 1349 | 1359 | 95.2% |
| dec_nf4 | caption | beam3 | 3.192 ± 0.256 | 12.587 ± 0.020 | 1.08 ± 0.01 | 2.490 ± 0.032 | 0.702 ± 0.237 | 313 | 411 | 1294 | 1305 | 94.0% |
| dec_nf4 | vqa | greedy | 2.566 ± 0.063 | 5.840 ± 0.036 | 1.03 ± 0.00 | 2.490 ± 0.032 | 0.076 ± 0.032 | 109 | 138 | 1294 | 1305 | 99.6% |
| both_fp16 | caption | beam3 | 1.458 ± 0.160 | 7.785 ± 0.043 | 0.67 ± 0.01 | 0.736 ± 0.038 | 0.722 ± 0.180 | 210 | 292 | 881 | 896 | 93.8% |
| both_fp16 | vqa | greedy | 0.861 ± 0.036 | 2.448 ± 0.035 | 0.43 ± 0.01 | 0.736 ± 0.038 | 0.125 ± 0.025 | 51 | 72 | 881 | 896 | 99.6% |
| both_int8 | caption | beam3 | 1.328 ± 0.259 | 18.312 ± 0.174 | 1.58 ± 0.02 | 0.615 ± 0.084 | 0.714 ± 0.177 | 569 | 735 | 481 | 491 | 75.8% |
| both_int8 | vqa | greedy | 0.710 ± 0.127 | 6.447 ± 0.065 | 1.14 ± 0.01 | 0.615 ± 0.084 | 0.095 ± 0.046 | 193 | 242 | 481 | 491 | 94.0% |
| both_nf4 | caption | beam3 | 1.400 ± 0.159 | 10.150 ± 0.120 | 0.87 ± 0.01 | 0.854 ± 0.081 | 0.546 ± 0.176 | 293 | 394 | 286 | 297 | 94.0% |
| both_nf4 | vqa | greedy | 0.954 ± 0.111 | 3.562 ± 0.031 | 0.63 ± 0.01 | 0.854 ± 0.081 | 0.100 ± 0.046 | 86 | 116 | 286 | 297 | 98.8% |
| fp32 | caption | greedy | 3.357 ± 0.103 | 9.893 ± 0.068 | 0.85 ± 0.00 | 2.490 ± 0.032 | 0.867 ± 0.077 | 219 | 289 | 1761 | - | 100.0% |
| fp32 | caption | beam5 | 5.638 ± 0.261 | 13.259 ± 0.135 | 1.14 ± 0.01 | 2.490 ± 0.032 | 3.148 ± 0.239 | 253 | 333 | 1761 | - | 100.0% |

Per item = the configuration's encoder window (J per image) + its decoding window (J per item), same repetition. vs FP32: ratio to the FP32 reference of the same repetition and task. Encoder and decoding columns are above idle. Size: parameters and buffers as stored, quantization scales included. Memory: GPU memory held by tensors (weights, caches, activations) with encoder and decoder loaded together, highest value after each of 20 captions and 20 answers, fresh process; the CUDA allocator's reserved total is in memory.json. Same output as batch 64: share of first-repetition outputs identical to 05_evaluate.py's (batch 64) for the same configuration. Energy covers the GPU board only (NVML; no CPU or DRAM counters on this platform); no CO2e is given, since the data centre's grid intensity and PUE are unknown.
