# RQ1: accuracy-cost frontiers, Colab T4 (coco_ViT-L-14_lora8_lr1e-3_s0_cooldown5 epoch_04.pt, Karpathy test)

Dominance: a configuration dominates another if it is not worse on either axis and better on at least one. Accuracy differences count when the paired 95 % bootstrap interval of the difference excludes zero (1,000 resamples of the test images, shared by all configurations); cost differences when they exceed the pooled sd over the repetitions (energy, latency) or 1 % (size, memory). Energy above idle (methodology §8). Accuracy in points (x 100).

Cost measured on Colab T4 (results/variants/coco_ViT-L-14_lora8_lr1e-3_s0_cooldown5/epoch_04_t4/energy.json); accuracy is the Mac's full Karpathy-test evaluation at batch 64. batch_check_t4.md scores this platform's batch-1 outputs on the 500-item subset against it.


## CIDEr vs energy (captions)

Frontier: Both INT8, Both NF4, Both FP16

| Configuration | CIDEr [95 % CI] | energy (J) | On frontier | Dominated by |
|---|---|---|---|---|
| Both INT8 | 115.6 [113.7, 117.7] | 1.328 ± 0.259 | yes |  |
| Both NF4 | 114.9 [112.9, 117.0] | 1.400 ± 0.159 | yes |  |
| Both FP16 | 115.3 [113.3, 117.4] | 1.458 ± 0.160 | yes |  |
| Encoder INT8 | 115.6 [113.7, 117.6] | 2.264 ± 0.127 |  | Both FP16, Both INT8, Both NF4 |
| Encoder NF4 | 115.5 [113.6, 117.6] | 2.379 ± 0.264 |  | Both FP16, Both INT8, Both NF4 |
| Encoder FP16 | 115.2 [113.2, 117.3] | 2.380 ± 0.021 |  | Encoder INT8, Both FP16, Both INT8, Both NF4 |
| Decoder INT8 | 115.0 [113.0, 117.2] | 2.996 ± 0.313 |  | Encoder FP16, Encoder INT8, Encoder NF4, Both FP16, Both INT8, Both NF4 |
| Decoder NF4 | 114.7 [112.8, 116.8] | 3.192 ± 0.256 |  | Encoder FP16, Encoder INT8, Encoder NF4, Both FP16, Both INT8, Both NF4 |
| Decoder FP16 | 115.3 [113.3, 117.4] | 3.230 ± 0.166 |  | Encoder FP16, Encoder INT8, Encoder NF4, Both FP16, Both INT8, Both NF4 |
| FP32 greedy | 111.4 [109.5, 113.2] | 3.357 ± 0.103 |  | Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both INT8, Both NF4 |
| FP32 | 115.2 [113.2, 117.3] | 4.092 ± 0.189 |  | Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both INT8, Both NF4 |
| FP32 beam 5 | 114.4 [112.4, 116.5] | 5.638 ± 0.261 |  | FP32, Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both INT8, Both NF4 |

## SPICE vs energy (captions)

Frontier: Both INT8, Both NF4, Both FP16

| Configuration | SPICE [95 % CI] | energy (J) | On frontier | Dominated by |
|---|---|---|---|---|
| Both INT8 | 20.8 [20.6, 21.1] | 1.328 ± 0.259 | yes |  |
| Both NF4 | 20.7 [20.5, 21.0] | 1.400 ± 0.159 | yes |  |
| Both FP16 | 20.7 [20.5, 21.0] | 1.458 ± 0.160 | yes |  |
| Encoder INT8 | 20.7 [20.5, 21.0] | 2.264 ± 0.127 |  | Both FP16, Both INT8, Both NF4 |
| Encoder NF4 | 20.8 [20.6, 21.1] | 2.379 ± 0.264 |  | Both FP16, Both INT8, Both NF4 |
| Encoder FP16 | 20.7 [20.5, 21.0] | 2.380 ± 0.021 |  | Encoder INT8, Both FP16, Both INT8, Both NF4 |
| Decoder INT8 | 20.6 [20.3, 20.9] | 2.996 ± 0.313 |  | Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Both FP16, Both INT8, Both NF4 |
| Decoder NF4 | 20.8 [20.5, 21.1] | 3.192 ± 0.256 |  | Encoder FP16, Encoder INT8, Encoder NF4, Both FP16, Both INT8, Both NF4 |
| Decoder FP16 | 20.8 [20.5, 21.0] | 3.230 ± 0.166 |  | Encoder FP16, Encoder INT8, Encoder NF4, Both FP16, Both INT8, Both NF4 |
| FP32 greedy | 20.2 [20.0, 20.5] | 3.357 ± 0.103 |  | Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both INT8, Both NF4 |
| FP32 | 20.7 [20.5, 21.0] | 4.092 ± 0.189 |  | Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder NF4, Both FP16, Both INT8, Both NF4 |
| FP32 beam 5 | 20.5 [20.2, 20.8] | 5.638 ± 0.261 |  | FP32, Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both INT8, Both NF4 |

## CHAIR_i vs energy (captions)

Frontier: Both INT8, Both NF4, Both FP16

| Configuration | CHAIR_i [95 % CI] | energy (J) | On frontier | Dominated by |
|---|---|---|---|---|
| Both INT8 | 5.6 [5.1, 6.1] | 1.328 ± 0.259 | yes |  |
| Both NF4 | 5.7 [5.3, 6.3] | 1.400 ± 0.159 | yes |  |
| Both FP16 | 5.7 [5.2, 6.2] | 1.458 ± 0.160 | yes |  |
| Encoder INT8 | 5.8 [5.3, 6.3] | 2.264 ± 0.127 |  | Both FP16, Both INT8, Both NF4 |
| Encoder NF4 | 5.7 [5.2, 6.2] | 2.379 ± 0.264 |  | Both FP16, Both INT8, Both NF4 |
| Encoder FP16 | 5.8 [5.3, 6.3] | 2.380 ± 0.021 |  | Encoder INT8, Both FP16, Both INT8, Both NF4 |
| Decoder INT8 | 5.9 [5.3, 6.4] | 2.996 ± 0.313 |  | Encoder FP16, Encoder INT8, Encoder NF4, Both FP16, Both INT8, Both NF4 |
| Decoder NF4 | 5.9 [5.4, 6.5] | 3.192 ± 0.256 |  | Encoder FP16, Encoder INT8, Encoder NF4, Both FP16, Both INT8, Both NF4 |
| Decoder FP16 | 5.8 [5.3, 6.3] | 3.230 ± 0.166 |  | Encoder FP16, Encoder INT8, Encoder NF4, Both FP16, Both INT8, Both NF4 |
| FP32 greedy | 6.9 [6.3, 7.5] | 3.357 ± 0.103 |  | Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both INT8, Both NF4 |
| FP32 | 5.7 [5.2, 6.2] | 4.092 ± 0.189 |  | Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both INT8, Both NF4 |
| FP32 beam 5 | 5.4 [4.9, 5.9] | 5.638 ± 0.261 |  | Encoder NF4, Both INT8, Both NF4 |

## CIDEr vs latency (captions)

Frontier: Encoder FP16

| Configuration | CIDEr [95 % CI] | latency (ms) | On frontier | Dominated by |
|---|---|---|---|---|
| Encoder FP16 | 115.2 [113.2, 117.3] | 204 ± 4.7 | yes |  |
| Both FP16 | 115.3 [113.3, 117.4] | 210 ± 5.5 |  | Encoder FP16 |
| FP32 greedy | 111.4 [109.5, 113.2] | 219 ± 1.2 |  | Encoder FP16, Both FP16 |
| Encoder NF4 | 115.5 [113.6, 117.6] | 230 ± 5.6 |  | Encoder FP16, Both FP16 |
| FP32 | 115.2 [113.2, 117.3] | 251 ± 3.6 |  | Encoder FP16, Encoder NF4, Both FP16 |
| FP32 beam 5 | 114.4 [112.4, 116.5] | 253 ± 2.4 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Both FP16 |
| Decoder FP16 | 115.3 [113.3, 117.4] | 254 ± 3.3 |  | FP32, Encoder FP16, Encoder NF4, Both FP16 |
| Both NF4 | 114.9 [112.9, 117.0] | 293 ± 3.0 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Both FP16, FP32 beam 5 |
| Encoder INT8 | 115.6 [113.7, 117.6] | 303 ± 9.1 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Both FP16, Both NF4 |
| Decoder NF4 | 114.7 [112.8, 116.8] | 313 ± 8.4 |  | FP32, Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Both FP16, Both NF4, FP32 beam 5 |
| Decoder INT8 | 115.0 [113.0, 117.2] | 523 ± 4.4 |  | FP32, Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder NF4, Both FP16, Both NF4, FP32 beam 5 |
| Both INT8 | 115.6 [113.7, 117.7] | 569 ± 15.2 |  | FP32, Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both NF4 |

## CIDEr vs size (captions)

Frontier: Both NF4

| Configuration | CIDEr [95 % CI] | size (MiB) | On frontier | Dominated by |
|---|---|---|---|---|
| Both NF4 | 114.9 [112.9, 117.0] | 286 | yes |  |
| Both INT8 | 115.6 [113.7, 117.7] | 481 |  | Both NF4 |
| Encoder NF4 | 115.5 [113.6, 117.6] | 753 |  | Both INT8, Both NF4 |
| Both FP16 | 115.3 [113.3, 117.4] | 881 |  | Encoder NF4, Both INT8, Both NF4 |
| Encoder INT8 | 115.6 [113.7, 117.6] | 894 |  | Encoder NF4, Both FP16, Both INT8, Both NF4 |
| Encoder FP16 | 115.2 [113.2, 117.3] | 1182 |  | Encoder INT8, Encoder NF4, Both FP16, Both INT8, Both NF4 |
| Decoder NF4 | 114.7 [112.8, 116.8] | 1294 |  | Encoder FP16, Encoder INT8, Encoder NF4, Both FP16, Both INT8, Both NF4 |
| Decoder INT8 | 115.0 [113.0, 117.2] | 1349 |  | Encoder FP16, Encoder INT8, Encoder NF4, Decoder NF4, Both FP16, Both INT8, Both NF4 |
| Decoder FP16 | 115.3 [113.3, 117.4] | 1460 |  | Encoder FP16, Encoder INT8, Encoder NF4, Decoder INT8, Decoder NF4, Both FP16, Both INT8, Both NF4 |
| FP32 | 115.2 [113.2, 117.3] | 1761 |  | Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both INT8, Both NF4 |
| FP32 greedy | 111.4 [109.5, 113.2] | 1761 |  | FP32, Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both INT8, Both NF4, FP32 beam 5 |
| FP32 beam 5 | 114.4 [112.4, 116.5] | 1761 |  | FP32, Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both INT8, Both NF4 |

## CIDEr vs memory (captions)

Frontier: Both NF4

| Configuration | CIDEr [95 % CI] | memory (MB) | On frontier | Dominated by |
|---|---|---|---|---|
| Both NF4 | 114.9 [112.9, 117.0] | 297 | yes |  |
| Both INT8 | 115.6 [113.7, 117.7] | 491 |  | Both NF4 |
| Encoder NF4 | 115.5 [113.6, 117.6] | 765 |  | Both INT8, Both NF4 |
| Both FP16 | 115.3 [113.3, 117.4] | 896 |  | Encoder NF4, Both INT8, Both NF4 |
| Encoder INT8 | 115.6 [113.7, 117.6] | 904 |  | Encoder NF4, Both INT8, Both NF4 |
| Encoder FP16 | 115.2 [113.2, 117.3] | 1193 |  | Encoder INT8, Encoder NF4, Both FP16, Both INT8, Both NF4 |
| Decoder NF4 | 114.7 [112.8, 116.8] | 1305 |  | Encoder FP16, Encoder INT8, Encoder NF4, Both FP16, Both INT8, Both NF4 |
| Decoder INT8 | 115.0 [113.0, 117.2] | 1359 |  | Encoder FP16, Encoder INT8, Encoder NF4, Decoder NF4, Both FP16, Both INT8, Both NF4 |
| Decoder FP16 | 115.3 [113.3, 117.4] | 1476 |  | Encoder FP16, Encoder INT8, Encoder NF4, Decoder INT8, Decoder NF4, Both FP16, Both INT8, Both NF4 |
| FP32 | 115.2 [113.2, 117.3] | 1771 |  | Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both INT8, Both NF4 |

## VQA vs energy (answers)

Frontier: Both INT8, Both FP16

| Configuration | VQA [95 % CI] | energy (J) | On frontier | Dominated by |
|---|---|---|---|---|
| Both INT8 | 60.9 [60.2, 61.6] | 0.710 ± 0.127 | yes |  |
| Encoder INT8 | 61.0 [60.4, 61.7] | 0.833 ± 0.099 |  | Both INT8 |
| Both FP16 | 61.1 [60.5, 61.8] | 0.861 ± 0.036 | yes |  |
| Encoder FP16 | 61.1 [60.4, 61.7] | 0.948 ± 0.029 |  | Encoder INT8, Both FP16, Both INT8 |
| Both NF4 | 60.7 [60.1, 61.3] | 0.954 ± 0.111 |  | Encoder FP16, Encoder INT8, Both FP16, Both INT8 |
| Encoder NF4 | 60.9 [60.2, 61.5] | 1.046 ± 0.078 |  | Encoder FP16, Encoder INT8, Both FP16, Both INT8 |
| Decoder NF4 | 61.0 [60.3, 61.6] | 2.566 ± 0.063 |  | Encoder FP16, Encoder INT8, Encoder NF4, Both FP16, Both INT8 |
| Decoder INT8 | 61.0 [60.3, 61.6] | 2.586 ± 0.072 |  | Encoder FP16, Encoder INT8, Encoder NF4, Both FP16, Both INT8 |
| Decoder FP16 | 61.1 [60.4, 61.7] | 2.617 ± 0.052 |  | Encoder FP16, Encoder INT8, Both FP16, Both INT8 |
| FP32 | 61.1 [60.4, 61.7] | 2.690 ± 0.044 |  | Encoder FP16, Encoder INT8, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16 |

## VQA vs latency (answers)

Frontier: Encoder FP16, Both FP16

| Configuration | VQA [95 % CI] | latency (ms) | On frontier | Dominated by |
|---|---|---|---|---|
| Encoder FP16 | 61.1 [60.4, 61.7] | 51 ± 4.4 | yes |  |
| Both FP16 | 61.1 [60.5, 61.8] | 51 ± 3.5 | yes |  |
| Encoder NF4 | 60.9 [60.2, 61.5] | 76 ± 2.9 |  | Encoder FP16, Both FP16 |
| Both NF4 | 60.7 [60.1, 61.3] | 86 ± 3.6 |  | Encoder FP16, Encoder NF4, Both FP16 |
| Decoder FP16 | 61.1 [60.4, 61.7] | 99 ± 1.7 |  | Encoder FP16, Both FP16 |
| FP32 | 61.1 [60.4, 61.7] | 100 ± 0.9 |  | Encoder FP16, Both FP16 |
| Decoder NF4 | 61.0 [60.3, 61.6] | 109 ± 2.0 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Both FP16 |
| Decoder INT8 | 61.0 [60.3, 61.6] | 142 ± 3.3 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Decoder NF4, Both FP16 |
| Encoder INT8 | 61.0 [60.4, 61.7] | 147 ± 4.1 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16 |
| Both INT8 | 60.9 [60.2, 61.6] | 193 ± 3.1 |  | FP32, Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both NF4 |

## VQA vs size (answers)

Frontier: Both NF4, Both FP16

| Configuration | VQA [95 % CI] | size (MiB) | On frontier | Dominated by |
|---|---|---|---|---|
| Both NF4 | 60.7 [60.1, 61.3] | 286 | yes |  |
| Both INT8 | 60.9 [60.2, 61.6] | 481 |  | Both NF4 |
| Encoder NF4 | 60.9 [60.2, 61.5] | 753 |  | Both INT8, Both NF4 |
| Both FP16 | 61.1 [60.5, 61.8] | 881 | yes |  |
| Encoder INT8 | 61.0 [60.4, 61.7] | 894 |  | Encoder NF4, Both FP16, Both INT8 |
| Encoder FP16 | 61.1 [60.4, 61.7] | 1182 |  | Encoder INT8, Both FP16, Both INT8 |
| Decoder NF4 | 61.0 [60.3, 61.6] | 1294 |  | Encoder FP16, Encoder INT8, Encoder NF4, Both FP16, Both INT8 |
| Decoder INT8 | 61.0 [60.3, 61.6] | 1349 |  | Encoder FP16, Encoder INT8, Encoder NF4, Decoder NF4, Both FP16, Both INT8 |
| Decoder FP16 | 61.1 [60.4, 61.7] | 1460 |  | Encoder FP16, Encoder INT8, Decoder INT8, Decoder NF4, Both FP16, Both INT8 |
| FP32 | 61.1 [60.4, 61.7] | 1761 |  | Encoder FP16, Encoder INT8, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16 |

## Accuracy per joule (above idle)

| Configuration | CIDEr per J | VQA accuracy per J |
|---|---|---|
| FP32 | 28.2 | 22.7 |
| Encoder FP16 | 48.4 | 64.4 |
| Encoder INT8 | 51.0 | 73.2 |
| Encoder NF4 | 48.6 | 58.2 |
| Decoder FP16 | 35.7 | 23.3 |
| Decoder INT8 | 38.4 | 23.6 |
| Decoder NF4 | 36.0 | 23.8 |
| Both FP16 | 79.1 | 71.0 |
| Both INT8 | 87.1 | 85.8 |
| Both NF4 | 82.0 | 63.6 |
| FP32 greedy | 33.2 | - |
| FP32 beam 5 | 20.3 | - |
| Show and Tell | - | - |
