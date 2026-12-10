# RQ2: hallucination (coco_ViT-L-14_lora8_lr1e-3_s0_cooldown5 epoch_04.pt, Karpathy test, 5,000 images)

## CHAIR by caption length

Captions binned by length so that shorter, more generic captions cannot pass for less hallucination (methodology §9). n = captions in the bin.

| Configuration | Words (mean) | <= 8 words: n / CHAIR_s / CHAIR_i | 9-10 words: n / CHAIR_s / CHAIR_i | >= 11 words: n / CHAIR_s / CHAIR_i |
|---|---|---|---|---|
| FP32 | 9.66 | 981 / 6.2 / 4.6 | 2798 / 7.9 / 5.4 | 1221 / 11.6 / 7.2 |
| Encoder FP16 | 9.66 | 980 / 6.2 / 4.6 | 2795 / 8.1 / 5.5 | 1225 / 11.5 / 7.2 |
| Encoder INT8 | 9.68 | 955 / 6.1 / 4.5 | 2808 / 8.3 / 5.7 | 1237 / 11.3 / 7.0 |
| Encoder NF4 | 9.64 | 987 / 6.5 / 4.8 | 2808 / 8.0 / 5.4 | 1205 / 11.0 / 6.9 |
| Decoder FP16 | 9.66 | 976 / 6.1 / 4.5 | 2807 / 8.1 / 5.5 | 1217 / 11.8 / 7.3 |
| Decoder INT8 | 9.66 | 959 / 6.4 / 4.7 | 2806 / 8.2 / 5.5 | 1235 / 11.6 / 7.3 |
| Decoder NF4 | 9.67 | 983 / 5.7 / 4.2 | 2778 / 8.1 / 5.4 | 1239 / 13.1 / 8.1 |
| Both FP16 | 9.66 | 974 / 6.0 / 4.4 | 2808 / 8.2 / 5.5 | 1218 / 11.4 / 7.1 |
| Both INT8 | 9.68 | 954 / 6.9 / 5.1 | 2797 / 7.6 / 5.2 | 1249 / 11.1 / 6.9 |
| Both NF4 | 9.68 | 987 / 6.2 / 4.5 | 2757 / 7.7 / 5.1 | 1256 / 12.7 / 7.8 |
| FP32 greedy | 9.61 | 1153 / 6.8 / 4.7 | 2713 / 10.8 / 6.9 | 1134 / 14.6 / 8.8 |
| FP32 beam 5 | 9.74 | 802 / 6.1 / 4.7 | 2918 / 7.0 / 4.9 | 1280 / 10.8 / 6.8 |

## Visual-grounding score of object words

g = log p(word | caption so far, image) - log p(word | caption so far, mean image); natural log, summed over the word's tokens. Each configuration scores its own captions at its own precision. Intervals: 95 % bootstrap over images. A hallucinated-word score closer to zero than the correct-word score means hallucinated objects lean on the language prior rather than the image (H2).

| Configuration | Mentions (hallucinated) | g correct [CI] | g hallucinated [CI] | Difference [CI] | Share g <= 0: correct / hallucinated | g hallucinated vs FP32 [CI] |
|---|---|---|---|---|---|---|
| FP32 | 7,723 (441) | 4.43 [4.35, 4.52] | 3.49 [3.25, 3.71] | -0.94 [-1.19, -0.70] | 6 % / 6 % | - |
| Encoder FP16 | 7,727 (447) | 4.43 [4.35, 4.52] | 3.50 [3.27, 3.72] | -0.93 [-1.17, -0.69] | 6 % / 6 % | +0.02 [-0.01, +0.05] |
| Encoder INT8 | 7,752 (451) | 4.43 [4.35, 4.52] | 3.33 [3.10, 3.57] | -1.10 [-1.35, -0.86] | 6 % / 5 % | -0.16 [-0.30, -0.02] |
| Encoder NF4 | 7,720 (440) | 4.41 [4.33, 4.50] | 3.52 [3.28, 3.75] | -0.89 [-1.13, -0.64] | 6 % / 4 % | +0.03 [-0.16, +0.22] |
| Decoder FP16 | 7,724 (445) | 4.43 [4.35, 4.52] | 3.46 [3.22, 3.68] | -0.98 [-1.21, -0.74] | 6 % / 7 % | -0.03 [-0.08, +0.02] |
| Decoder INT8 | 7,746 (454) | 4.41 [4.34, 4.50] | 3.42 [3.19, 3.64] | -0.99 [-1.24, -0.74] | 6 % / 5 % | -0.06 [-0.18, +0.05] |
| Decoder NF4 | 7,720 (458) | 4.46 [4.38, 4.54] | 3.46 [3.23, 3.70] | -0.99 [-1.24, -0.74] | 6 % / 5 % | -0.02 [-0.20, +0.16] |
| Both FP16 | 7,726 (443) | 4.43 [4.35, 4.52] | 3.44 [3.20, 3.68] | -1.00 [-1.25, -0.75] | 6 % / 7 % | -0.05 [-0.11, +0.00] |
| Both INT8 | 7,790 (438) | 4.42 [4.34, 4.50] | 3.41 [3.18, 3.64] | -1.01 [-1.26, -0.75] | 6 % / 5 % | -0.08 [-0.24, +0.07] |
| Both NF4 | 7,720 (443) | 4.43 [4.35, 4.51] | 3.35 [3.11, 3.59] | -1.08 [-1.33, -0.83] | 5 % / 6 % | -0.13 [-0.36, +0.09] |
| FP32 greedy | 8,272 (570) | 4.55 [4.47, 4.63] | 3.46 [3.26, 3.67] | -1.09 [-1.31, -0.88] | 5 % / 5 % | -0.03 [-0.23, +0.18] |
| FP32 beam 5 | 7,568 (409) | 4.42 [4.34, 4.50] | 3.43 [3.19, 3.68] | -0.99 [-1.25, -0.73] | 7 % / 5 % | -0.05 [-0.22, +0.11] |
