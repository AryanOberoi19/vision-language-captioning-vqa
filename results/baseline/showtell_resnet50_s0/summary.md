# CNN-LSTM baseline (showtell_resnet50_s0) vs the FP32 reference model (coco_ViT-L-14_lora8_lr1e-3_s0_cooldown5 epoch_04.pt)

Karpathy test, beam3. Baseline: frozen ResNet-50, 13,504,886 trained parameters (LSTM decoder), best epoch 18 of 20 by validation CIDEr (91.4). Reference: CLIP ViT-L/14 + mapping network + GPT-2 with LoRA, 33,336,576 trained parameters.

## Accuracy

| Model | CIDEr [CI] | BLEU-4 | SPICE | CLIPScore | CHAIR_i | CHAIR_s | Words |
|---|---|---|---|---|---|---|---|
| Show and Tell (ResNet-50 + LSTM) | 93.1 [91.2, 94.9] | 28.9 [28.2, 29.5] | 17.9 [17.6, 18.2] | 67.9 [67.5, 68.2] | 13.2 [12.5, 14.0] | 18.9 [17.9, 20.1] | 9.9 |
| FP32 reference | 115.2 [113.2, 117.3] | 34.4 [33.7, 35.1] | 20.7 [20.5, 21.0] | 73.0 [72.7, 73.3] | 5.7 [5.2, 6.2] | 8.5 [7.7, 9.3] | 9.7 |

## Inference cost (batch 1, J per caption, mean ± sd over repetitions, this session)

| Model | J above idle | J incl. idle | vs FP32 (incl. idle) | encoder J | decoding J | Latency median ms | p95 ms | Size MiB | Memory MB |
|---|---|---|---|---|---|---|---|---|---|
| Show and Tell | 0.1628 ± 0.0017 | 0.1643 ± 0.0015 | 0.096 ± 0.001 | 0.0791 ± 0.0007 | 0.0837 ± 0.0010 | 27 | 30 | 141 | 142 |
| FP32 reference | 1.7102 ± 0.0098 | 1.7190 ± 0.0093 | 1 | 0.9478 ± 0.0012 | 0.7624 ± 0.0086 | 161 | 178 | 1761 | 1764 |

Check against step 10 (other session): FP32 reference 1.7506 ± 0.0236 J above idle there, 1.7102 ± 0.0098 J here; 1.7644 ± 0.0253 vs 1.7190 ± 0.0093 J incl. idle.

## Training cost

| Model | Feature extraction Wh (above idle) | Training Wh (above idle) | Training h | Epochs | Wh per epoch |
|---|---|---|---|---|---|
| Show and Tell | 3.7 (3.5) | 25.4 (23.2) | 1.27 | 20 | 1.3 |
| FP32 reference | 32.0 (31.6) | 233.7 (230.9) | 10.99 | 5 | 46.7 |

FP32 reference: coco_ViT-L-14_lora8_lr1e-3_s0_cooldown5 continued coco_ViT-L-14_lora8_lr1e-3_s0 (03_train.py --branch-from), so its training counts the epochs of both runs.

Incl. idle: everything the counters recorded; above idle: minus the session's idle power over the same time, which also removes a constant background load such as macOS indexing.

## Baseline epochs

| Epoch | lr | Train loss | Val CIDEr | Train min | Wh |
|---|---|---|---|---|---|
| 0 | 5.00e-04 | 3.265 | 75.2 | 3.8 | 1.30 |
| 1 | 5.00e-04 | 2.767 | 82.5 | 4.0 | 1.14 |
| 2 | 5.00e-04 | 2.664 | 84.4 | 3.8 | 1.24 |
| 3 | 4.00e-04 | 2.598 | 84.9 | 3.8 | 1.28 |
| 4 | 4.00e-04 | 2.560 | 87.7 | 3.8 | 1.33 |
| 5 | 4.00e-04 | 2.533 | 86.9 | 3.8 | 1.27 |
| 6 | 3.20e-04 | 2.503 | 87.8 | 3.8 | 1.27 |
| 7 | 3.20e-04 | 2.485 | 88.9 | 3.8 | 1.27 |
| 8 | 3.20e-04 | 2.469 | 88.9 | 3.8 | 1.28 |
| 9 | 2.56e-04 | 2.450 | 89.7 | 3.8 | 1.27 |
| 10 | 2.56e-04 | 2.438 | 89.6 | 3.8 | 1.28 |
| 11 | 2.56e-04 | 2.428 | 89.9 | 3.8 | 1.26 |
| 12 | 2.05e-04 | 2.414 | 90.0 | 3.8 | 1.28 |
| 13 | 2.05e-04 | 2.405 | 89.7 | 3.8 | 1.26 |
| 14 | 2.05e-04 | 2.398 | 89.8 | 3.8 | 1.27 |
| 15 | 1.64e-04 | 2.387 | 91.0 | 3.8 | 1.28 |
| 16 | 1.64e-04 | 2.381 | 91.0 | 3.8 | 1.27 |
| 17 | 1.64e-04 | 2.375 | 91.4 | 3.8 | 1.29 |
| 18 | 1.31e-04 | 2.367 | 91.4 | 3.8 | 1.29 |
| 19 | 1.31e-04 | 2.362 | 91.1 | 3.8 | 1.29 |

Energy covers the SoC (CPU, GPU) and DRAM. CO2e at 727 g/kWh: multiply Wh by 0.727 g. Training Wh: the training steps only (validation decoding excluded), as for the reference model; the reference's feature extraction covers its COCO train, val and test features at FP32.
