# coco_ViT-L-14_lora8_lr1e-3_s0_cooldown5 (Karpathy val, beam 3)

Learning rate 1e-3 up to epoch 3 (coco_ViT-L-14_lora8_lr1e-3_s0), then falling linearly to 0 at epoch 5 (rows marked c). 2 of 2 cooldown epochs done.

| Epochs | CIDEr | VQA | BLEU-4 | SPICE | CHAIR_i | CHAIR_s | Words | Val loss cap / VQA | Train h | Train Wh |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 106.1 | 54.7 | 32.4 | 19.1 | 7.9 | 11.8 | 9.2 | 2.1398 / 1.1261 | 2.25 | 44.2 |
| 2 | 109.2 | 57.4 | 32.6 | 19.9 | 6.7 | 9.9 | 9.8 | 2.0811 / 1.0753 | 2.20 | 46.2 |
| 3 | 110.5 | 57.7 | 33.4 | 19.9 | 6.5 | 10.0 | 9.5 | 2.0649 / 1.0703 | 2.18 | 46.9 |
| 4 c | 113.6 | 60.5 | 34.5 | 20.6 | 6.1 | 9.1 | 9.6 | 2.0287 / 1.0338 | 2.18 | 48.1 |
| 5 c | 115.6 | 61.2 | 34.9 | 20.9 | 5.8 | 8.8 | 9.7 | 2.0057 / 1.0232 | 2.18 | 48.3 |

Epoch 4 vs epoch 3 (constant rate): CIDEr +3.1, VQA +2.8; at or above a threshold (+1.0 CIDEr, +0.5 VQA). Validation losses and scores all moved the right way.
Epoch 5 vs epoch 3 (constant rate): CIDEr +5.1, VQA +3.5; at or above a threshold (+1.0 CIDEr, +0.5 VQA). Validation losses and scores all moved the right way.
