# RQ1: accuracy-cost frontiers, MacBook Pro M4 Pro (coco_ViT-L-14_lora8_lr1e-3_s0_cooldown5 epoch_04.pt, Karpathy test)

Dominance: a configuration dominates another if it is not worse on either axis and better on at least one. Accuracy differences count when the paired 95 % bootstrap interval of the difference excludes zero (1,000 resamples of the test images, shared by all configurations); cost differences when they exceed the pooled sd over the repetitions (energy, latency) or 1 % (size, memory). Energy including idle (the device's idle draw during each item counts; methodology §8 uses above idle, frontiers_<platform>.md). Accuracy in points (x 100).

Show and Tell (CNN-LSTM baseline, 13_baseline.py) was measured in another session next to the FP32 reference; its energy and latency are its ratio to that FP32 (per repetition) times the FP32 values here. Captions only.


## CIDEr vs energy (captions)

Frontier: Show and Tell, Both FP16

| Configuration | CIDEr [95 % CI] | energy (J) | On frontier | Dominated by |
|---|---|---|---|---|
| Show and Tell | 93.1 [91.2, 94.9] | 0.169 ± 0.002 | yes |  |
| Both FP16 | 115.3 [113.3, 117.4] | 1.391 ± 0.004 | yes |  |
| Encoder FP16 | 115.2 [113.2, 117.3] | 1.527 ± 0.016 |  | Both FP16 |
| FP32 greedy | 111.4 [109.5, 113.2] | 1.576 ± 0.014 |  | Encoder FP16, Both FP16 |
| Decoder FP16 | 115.3 [113.3, 117.4] | 1.629 ± 0.015 |  | Encoder FP16, Both FP16 |
| Encoder NF4 | 115.5 [113.6, 117.6] | 1.743 ± 0.025 |  | Encoder FP16, Decoder FP16, Both FP16 |
| FP32 | 115.2 [113.2, 117.3] | 1.764 ± 0.025 |  | Encoder FP16, Decoder FP16, Both FP16 |
| FP32 beam 5 | 114.4 [112.4, 116.5] | 1.937 ± 0.025 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Both FP16 |
| Both NF4 | 114.9 [112.9, 117.0] | 2.506 ± 0.029 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Both FP16, FP32 beam 5 |
| Decoder NF4 | 114.7 [112.8, 116.8] | 2.538 ± 0.025 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Both FP16, Both NF4, FP32 beam 5 |
| Encoder INT8 | 115.6 [113.7, 117.6] | 3.226 ± 0.044 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Decoder NF4, Both FP16, Both NF4 |
| Decoder INT8 | 115.0 [113.0, 117.2] | 3.266 ± 0.069 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Decoder NF4, Both FP16, Both NF4, FP32 beam 5 |
| Both INT8 | 115.6 [113.7, 117.7] | 4.751 ± 0.052 |  | FP32, Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both NF4 |

## SPICE vs energy (captions)

Frontier: Show and Tell, Both FP16

| Configuration | SPICE [95 % CI] | energy (J) | On frontier | Dominated by |
|---|---|---|---|---|
| Show and Tell | 17.9 [17.6, 18.2] | 0.169 ± 0.002 | yes |  |
| Both FP16 | 20.7 [20.5, 21.0] | 1.391 ± 0.004 | yes |  |
| Encoder FP16 | 20.7 [20.5, 21.0] | 1.527 ± 0.016 |  | Both FP16 |
| FP32 greedy | 20.2 [20.0, 20.5] | 1.576 ± 0.014 |  | Encoder FP16, Both FP16 |
| Decoder FP16 | 20.8 [20.5, 21.0] | 1.629 ± 0.015 |  | Encoder FP16, Both FP16 |
| Encoder NF4 | 20.8 [20.6, 21.1] | 1.743 ± 0.025 |  | Encoder FP16, Decoder FP16, Both FP16 |
| FP32 | 20.7 [20.5, 21.0] | 1.764 ± 0.025 |  | Encoder FP16, Decoder FP16, Both FP16 |
| FP32 beam 5 | 20.5 [20.2, 20.8] | 1.937 ± 0.025 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Both FP16 |
| Both NF4 | 20.7 [20.5, 21.0] | 2.506 ± 0.029 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Both FP16 |
| Decoder NF4 | 20.8 [20.5, 21.1] | 2.538 ± 0.025 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Both FP16, Both NF4 |
| Encoder INT8 | 20.7 [20.5, 21.0] | 3.226 ± 0.044 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Decoder NF4, Both FP16, Both NF4 |
| Decoder INT8 | 20.6 [20.3, 20.9] | 3.266 ± 0.069 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Decoder NF4, Both FP16, Both NF4, FP32 beam 5 |
| Both INT8 | 20.8 [20.6, 21.1] | 4.751 ± 0.052 |  | FP32, Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder NF4, Both FP16, Both NF4 |

## CHAIR_i vs energy (captions)

Frontier: Show and Tell, Both FP16

| Configuration | CHAIR_i [95 % CI] | energy (J) | On frontier | Dominated by |
|---|---|---|---|---|
| Show and Tell | 13.2 [12.5, 14.0] | 0.169 ± 0.002 | yes |  |
| Both FP16 | 5.7 [5.2, 6.2] | 1.391 ± 0.004 | yes |  |
| Encoder FP16 | 5.8 [5.3, 6.3] | 1.527 ± 0.016 |  | Both FP16 |
| FP32 greedy | 6.9 [6.3, 7.5] | 1.576 ± 0.014 |  | Encoder FP16, Both FP16 |
| Decoder FP16 | 5.8 [5.3, 6.3] | 1.629 ± 0.015 |  | Encoder FP16, Both FP16 |
| Encoder NF4 | 5.7 [5.2, 6.2] | 1.743 ± 0.025 |  | Encoder FP16, Decoder FP16, Both FP16 |
| FP32 | 5.7 [5.2, 6.2] | 1.764 ± 0.025 |  | Decoder FP16, Both FP16 |
| FP32 beam 5 | 5.4 [4.9, 5.9] | 1.937 ± 0.025 |  | Encoder NF4 |
| Both NF4 | 5.7 [5.3, 6.3] | 2.506 ± 0.029 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Both FP16, FP32 beam 5 |
| Decoder NF4 | 5.9 [5.4, 6.5] | 2.538 ± 0.025 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Both FP16, Both NF4, FP32 beam 5 |
| Encoder INT8 | 5.8 [5.3, 6.3] | 3.226 ± 0.044 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Decoder NF4, Both FP16, Both NF4, FP32 beam 5 |
| Decoder INT8 | 5.9 [5.3, 6.4] | 3.266 ± 0.069 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Decoder NF4, Both FP16, Both NF4, FP32 beam 5 |
| Both INT8 | 5.6 [5.1, 6.1] | 4.751 ± 0.052 |  | FP32, Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both NF4, FP32 beam 5 |

## CIDEr vs latency (captions)

Frontier: Show and Tell, FP32 greedy, Both FP16

| Configuration | CIDEr [95 % CI] | latency (ms) | On frontier | Dominated by |
|---|---|---|---|---|
| Show and Tell | 93.1 [91.2, 94.9] | 28 ± 0.2 | yes |  |
| FP32 greedy | 111.4 [109.5, 113.2] | 130 ± 0.3 | yes |  |
| Both FP16 | 115.3 [113.3, 117.4] | 148 ± 2.8 | yes |  |
| Decoder FP16 | 115.3 [113.3, 117.4] | 154 ± 2.2 |  | Both FP16 |
| Decoder NF4 | 114.7 [112.8, 116.8] | 161 ± 5.5 |  | Decoder FP16, Both FP16 |
| Encoder FP16 | 115.2 [113.2, 117.3] | 162 ± 1.4 |  | Decoder FP16, Both FP16 |
| Both NF4 | 114.9 [112.9, 117.0] | 166 ± 3.8 |  | Encoder FP16, Decoder FP16, Both FP16 |
| FP32 | 115.2 [113.2, 117.3] | 166 ± 2.3 |  | Encoder FP16, Decoder FP16, Decoder NF4, Both FP16 |
| Encoder NF4 | 115.5 [113.6, 117.6] | 172 ± 2.0 |  | FP32, Encoder FP16, Decoder FP16, Decoder NF4, Both FP16, Both NF4 |
| FP32 beam 5 | 114.4 [112.4, 116.5] | 177 ± 2.4 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Decoder NF4, Both FP16, Both NF4 |
| Encoder INT8 | 115.6 [113.7, 117.6] | 342 ± 1.8 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Decoder NF4, Both FP16, Both NF4 |
| Decoder INT8 | 115.0 [113.0, 117.2] | 372 ± 6.7 |  | FP32, Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder NF4, Both FP16, Both NF4, FP32 beam 5 |
| Both INT8 | 115.6 [113.7, 117.7] | 545 ± 8.2 |  | FP32, Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both NF4 |

## CIDEr vs size (captions)

Frontier: Show and Tell, Both NF4

| Configuration | CIDEr [95 % CI] | size (MiB) | On frontier | Dominated by |
|---|---|---|---|---|
| Show and Tell | 93.1 [91.2, 94.9] | 141 | yes |  |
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

Frontier: Show and Tell, Both NF4

| Configuration | CIDEr [95 % CI] | memory (MB) | On frontier | Dominated by |
|---|---|---|---|---|
| Show and Tell | 93.1 [91.2, 94.9] | 142 | yes |  |
| Both NF4 | 114.9 [112.9, 117.0] | 288 | yes |  |
| Both INT8 | 115.6 [113.7, 117.7] | 490 |  | Both NF4 |
| Encoder NF4 | 115.5 [113.6, 117.6] | 756 |  | Both INT8, Both NF4 |
| Both FP16 | 115.3 [113.3, 117.4] | 882 |  | Encoder NF4, Both INT8, Both NF4 |
| Encoder INT8 | 115.6 [113.7, 117.6] | 896 |  | Encoder NF4, Both FP16, Both INT8, Both NF4 |
| Encoder FP16 | 115.2 [113.2, 117.3] | 1185 |  | Encoder INT8, Encoder NF4, Both FP16, Both INT8, Both NF4 |
| Decoder NF4 | 114.7 [112.8, 116.8] | 1297 |  | Encoder FP16, Encoder INT8, Encoder NF4, Both FP16, Both INT8, Both NF4 |
| Decoder INT8 | 115.0 [113.0, 117.2] | 1359 |  | Encoder FP16, Encoder INT8, Encoder NF4, Decoder NF4, Both FP16, Both INT8, Both NF4 |
| Decoder FP16 | 115.3 [113.3, 117.4] | 1462 |  | Encoder FP16, Encoder INT8, Encoder NF4, Decoder INT8, Decoder NF4, Both FP16, Both INT8, Both NF4 |
| FP32 | 115.2 [113.2, 117.3] | 1764 |  | Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both INT8, Both NF4 |

## VQA vs energy (answers)

Frontier: Both FP16

| Configuration | VQA [95 % CI] | energy (J) | On frontier | Dominated by |
|---|---|---|---|---|
| Both FP16 | 61.1 [60.5, 61.8] | 0.892 ± 0.011 | yes |  |
| Encoder FP16 | 61.1 [60.4, 61.7] | 0.939 ± 0.008 |  | Both FP16 |
| Decoder FP16 | 61.1 [60.4, 61.7] | 1.132 ± 0.008 |  | Encoder FP16, Both FP16 |
| Encoder NF4 | 60.9 [60.2, 61.5] | 1.155 ± 0.008 |  | Encoder FP16, Decoder FP16, Both FP16 |
| FP32 | 61.1 [60.4, 61.7] | 1.176 ± 0.010 |  | Encoder FP16, Decoder FP16, Both FP16 |
| Both NF4 | 60.7 [60.1, 61.3] | 1.235 ± 0.007 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Both FP16 |
| Decoder NF4 | 61.0 [60.3, 61.6] | 1.257 ± 0.006 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Both FP16 |
| Decoder INT8 | 61.0 [60.3, 61.6] | 1.541 ± 0.011 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Decoder NF4, Both FP16 |
| Encoder INT8 | 61.0 [60.4, 61.7] | 2.627 ± 0.020 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16 |
| Both INT8 | 60.9 [60.2, 61.6] | 3.002 ± 0.014 |  | FP32, Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both NF4 |

## VQA vs latency (answers)

Frontier: Both FP16

| Configuration | VQA [95 % CI] | latency (ms) | On frontier | Dominated by |
|---|---|---|---|---|
| Both FP16 | 61.1 [60.5, 61.8] | 68 ± 0.8 | yes |  |
| Encoder FP16 | 61.1 [60.4, 61.7] | 71 ± 1.0 |  | Both FP16 |
| Decoder FP16 | 61.1 [60.4, 61.7] | 74 ± 0.5 |  | Encoder FP16, Both FP16 |
| FP32 | 61.1 [60.4, 61.7] | 76 ± 0.8 |  | Encoder FP16, Decoder FP16, Both FP16 |
| Decoder NF4 | 61.0 [60.3, 61.6] | 76 ± 0.6 |  | Encoder FP16, Decoder FP16, Both FP16 |
| Both NF4 | 60.7 [60.1, 61.3] | 82 ± 0.2 |  | FP32, Encoder FP16, Decoder FP16, Decoder NF4, Both FP16 |
| Encoder NF4 | 60.9 [60.2, 61.5] | 82 ± 0.3 |  | FP32, Encoder FP16, Decoder FP16, Decoder NF4, Both FP16 |
| Decoder INT8 | 61.0 [60.3, 61.6] | 134 ± 0.3 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Decoder NF4, Both FP16 |
| Encoder INT8 | 61.0 [60.4, 61.7] | 252 ± 1.3 |  | FP32, Encoder FP16, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16 |
| Both INT8 | 60.9 [60.2, 61.6] | 309 ± 0.7 |  | FP32, Encoder FP16, Encoder INT8, Encoder NF4, Decoder FP16, Decoder INT8, Decoder NF4, Both FP16, Both NF4 |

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

## Accuracy per joule (incl. idle)

| Configuration | CIDEr per J | VQA accuracy per J |
|---|---|---|
| FP32 | 65.3 | 52.0 |
| Encoder FP16 | 75.5 | 65.1 |
| Encoder INT8 | 35.8 | 23.2 |
| Encoder NF4 | 66.3 | 52.7 |
| Decoder FP16 | 70.8 | 54.0 |
| Decoder INT8 | 35.2 | 39.6 |
| Decoder NF4 | 45.2 | 48.5 |
| Both FP16 | 82.9 | 68.6 |
| Both INT8 | 24.3 | 20.3 |
| Both NF4 | 45.8 | 49.2 |
| FP32 greedy | 70.7 | - |
| FP32 beam 5 | 59.0 | - |
| Show and Tell | 551.8 | - |
