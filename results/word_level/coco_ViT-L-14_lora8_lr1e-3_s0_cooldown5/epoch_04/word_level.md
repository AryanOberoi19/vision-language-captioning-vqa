# Word-level test (coco_ViT-L-14_lora8_lr1e-3_s0_cooldown5 epoch_04.pt, Karpathy test, 5,000 images)

FP32 names 7,452 objects, 439 of them wrong (an object counts once per caption). Intervals: 95 %, images resampled, unless stated.

## Checks

- Image contribution of FP32's object words, right / wrong: 4.43 / 3.49; step 10 saved 4.43 / 3.49: agree.
- Identical captions, FP32 at batch 1 and at batch 64: 100.0 %.
- Identical captions, NF4 weights in FP16 arithmetic and the real NF4 run: 92.0 %.

## What changes against FP32

Leaving and entering: objects that FP32 names and the setting does not, and the reverse. Last column: 90 % interval.

| Setting | Captions changed % | Wrong objects dropped % | Right objects dropped % | Leaving (wrong %) | Entering (wrong %) | Entering minus leaving, points |
|---|---|---|---|---|---|---|
| Encoder FP16 | 1.4 | 0.2 [0.0, 0.7] | 0.1 [0.0, 0.2] | 9 (11) | 15 (40) | 28.9 |
| Encoder INT8 | 30.1 | 17.3 [13.7, 21.2] | 2.7 [2.3, 3.1] | 266 (29) | 284 (30) | 1.7 [-4.6, 7.6] |
| Encoder NF4 | 45.5 | 28.5 [24.1, 32.6] | 4.6 [4.1, 5.2] | 450 (28) | 440 (28) | 0.6 [-4.3, 5.5] |
| Decoder FP16 | 4.1 | 1.1 [0.2, 2.2] | 0.3 [0.2, 0.5] | 27 (19) | 31 (29) | 10.5 [-5.9, 28.9] |
| Decoder INT8 | 22.2 | 10.7 [7.9, 13.7] | 1.5 [1.2, 1.8] | 152 (31) | 177 (32) | 1.3 [-6.8, 9.3] |
| Decoder NF4 | 48.3 | 25.5 [21.5, 29.6] | 4.5 [4.0, 5.0] | 431 (26) | 411 (31) | 5.4 [0.7, 10.3] |
| Both FP16 | 4.1 | 1.4 [0.4, 2.4] | 0.4 [0.2, 0.5] | 31 (19) | 36 (22) | 2.9 [-12.1, 19.2] |
| Both INT8 | 35.1 | 22.3 [18.2, 26.5] | 2.8 [2.4, 3.2] | 296 (33) | 336 (29) | -4.2 [-10.5, 1.6] |
| Both NF4 | 58.8 | 39.4 [34.7, 44.1] | 5.9 [5.4, 6.5] | 590 (29) | 573 (31) | 1.6 [-2.5, 5.9] |
| FP32 greedy | 73.0 | 33.9 [29.5, 38.6] | 6.3 [5.7, 6.9] | 589 (25) | 917 (30) | 4.4 [0.3, 8.2] |
| FP32 beam 5 | 36.3 | 22.6 [18.7, 25.9] | 3.6 [3.1, 4.0] | 352 (28) | 256 (27) | -1.6 [-7.8, 4.4] |
| NF4 weights in FP16 arithmetic | 58.8 | 39.9 [35.4, 44.6] | 6.1 [5.5, 6.6] | 601 (29) | 559 (31) | 2.4 [-1.9, 6.7] |
| Noise per block, size 1, seed 0 | 61.0 | 34.4 [30.1, 38.8] | 5.5 [5.0, 6.0] | 538 (28) | 635 (30) | 1.5 [-2.7, 5.9] |
| Noise per block, size 1, seed 1 | 59.5 | 35.1 [30.2, 39.5] | 6.5 [5.9, 7.2] | 613 (25) | 537 (32) | 6.5 [2.5, 10.8] |
| Noise per block, size 1, seed 2 | 59.2 | 34.6 [30.0, 38.9] | 5.4 [4.9, 6.0] | 534 (28) | 609 (29) | 0.4 [-4.0, 5.0] |
| Noise per block, size 0.5, seed 0 | 39.7 | 20.7 [16.7, 24.5] | 3.2 [2.7, 3.6] | 312 (29) | 372 (31) | 1.7 [-4.3, 7.6] |
| Noise per block, size 2, seed 0 | 87.4 | 53.3 [48.7, 57.7] | 10.5 [9.8, 11.3] | 973 (24) | 1043 (30) | 6.2 [2.9, 9.2] |
| Noise per layer, size 1, seed 0 | 66.6 | 37.8 [33.3, 42.3] | 5.4 [4.9, 6.0] | 548 (30) | 738 (27) | -3.2 [-7.5, 1.3] |
| Both NF4, batch 1 | 58.7 | 39.4 [34.6, 44.1] | 6.0 [5.4, 6.6] | 593 (29) | 568 (31) | 1.8 [-2.4, 6.2] |
| FP32, batch 1 | 0.0 | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 (-) | 0 (-) | - |
| Both FP16, batch 1 | 4.1 | 1.1 [0.2, 2.3] | 0.4 [0.2, 0.5] | 30 (17) | 33 (27) | 10.6 [-4.6, 27.3] |
| Both INT8, batch 1 | 34.8 | 21.0 [17.2, 24.9] | 2.9 [2.5, 3.3] | 293 (31) | 328 (29) | -2.4 [-8.3, 3.7] |

## 1. Numerical noise: the same setting, batch 64 against batch 1

| Setting | Objects dropped by batch size alone | Objects dropped by precision, batch 1 | Ratio [95 %] |
|---|---|---|---|
| Both NF4 | 37 | 593 | 0.06 [0.04, 0.08] |
| Both FP16 | 32 | 30 | 1.07 [0.71, 1.62] |
| Both INT8 | 247 | 293 | 0.84 [0.74, 0.97] |

## 2. Does confidence explain why wrong objects are dropped more often?

Odds of being dropped, wrong against right objects (1 = no difference). Place: word position, caption length, order among the objects, how common the object is. Confidence: margin and log-probability of the word, share of sampled captions that name the object. Image: how much the image raised the word's probability, against the mean prefix and against other images.

| Setting | As it is | + place | + confidence | + image | Share explained by confidence % |
|---|---|---|---|---|---|
| Encoder INT8 | 7.5 [5.7, 10.0] | 3.8 [2.7, 5.2] | 1.1 [0.8, 1.6] | 1.1 [0.8, 1.6] | 93 |
| Encoder NF4 | 8.2 [6.5, 10.4] | 4.1 [3.1, 5.4] | 1.0 [0.7, 1.4] | 1.0 [0.7, 1.3] | 99 |
| Decoder INT8 | 7.9 [5.5, 11.2] | 4.0 [2.6, 5.9] | 1.2 [0.8, 1.8] | 1.2 [0.8, 1.8] | 87 |
| Decoder NF4 | 7.2 [5.6, 9.2] | 3.5 [2.6, 4.6] | 1.0 [0.8, 1.4] | 1.0 [0.8, 1.4] | 97 |
| Both INT8 | 9.9 [7.6, 12.9] | 5.1 [3.8, 6.9] | 1.5 [1.1, 2.1] | 1.5 [1.1, 2.1] | 76 [60, 96] |
| Both NF4 | 10.3 [8.3, 12.8] | 5.2 [4.1, 6.8] | 1.4 [1.1, 1.8] | 1.4 [1.0, 1.8] | 80 [69, 96] |
| FP32 greedy | 7.7 [6.1, 9.6] | 3.7 [2.8, 4.8] | 1.1 [0.8, 1.4] | 1.1 [0.8, 1.4] | 96 [78, 124] |
| FP32 beam 5 | 7.8 [6.0, 10.1] | 4.0 [3.0, 5.4] | 1.2 [0.9, 1.6] | 1.2 [0.9, 1.6] | 86 |
| NF4 weights in FP16 arithmetic | 10.2 [8.2, 12.8] | 5.2 [4.0, 6.7] | 1.4 [1.1, 1.9] | 1.4 [1.1, 1.8] | 78 |
| Noise per block, size 1, seed 0 | 9.0 [7.2, 11.2] | 4.6 [3.6, 6.0] | 1.3 [1.0, 1.7] | 1.3 [1.0, 1.7] | 83 [72, 101] |
| Noise per block, size 1, seed 1 | 7.7 [6.2, 9.6] | 3.8 [2.9, 4.9] | 1.2 [0.9, 1.5] | 1.2 [0.9, 1.5] | 89 [74, 113] |
| Noise per block, size 1, seed 2 | 9.2 [7.4, 11.5] | 4.4 [3.3, 5.7] | 1.2 [0.9, 1.6] | 1.2 [0.9, 1.6] | 88 [71, 112] |
| Noise per block, size 0.5, seed 0 | 8.0 [6.1, 10.5] | 3.9 [2.9, 5.3] | 1.3 [1.0, 1.9] | 1.3 [1.0, 1.9] | 78 |
| Noise per block, size 2, seed 0 | 9.7 [7.9, 11.9] | 5.0 [4.0, 6.4] | 1.4 [1.1, 1.9] | 1.5 [1.1, 1.9] | 77 |
| Noise per layer, size 1, seed 0 | 10.6 [8.5, 13.2] | 5.4 [4.2, 7.0] | 1.6 [1.2, 2.1] | 1.6 [1.2, 2.1] | 73 |
| Both NF4, batch 1 | 10.2 [8.2, 12.7] | 5.2 [4.1, 6.8] | 1.4 [1.1, 1.8] | 1.4 [1.0, 1.8] | 80 |
| Both INT8, batch 1 | 9.0 [6.9, 11.7] | 4.6 [3.3, 6.2] | 1.2 [0.9, 1.7] | 1.2 [0.9, 1.7] | 88 |

How well the dropped objects can be told in advance (AUROC, 0.5 = chance; predicted for images not used in the fit):

| Setting | Place | + confidence: gain | + image: gain |
|---|---|---|---|
| Encoder INT8 | 0.77 [0.74, 0.79] | 0.88: +0.118 [+0.094, +0.142] | 0.88: -0.001 [-0.003, +0.001] |
| Encoder NF4 | 0.78 [0.76, 0.80] | 0.91: +0.124 [+0.107, +0.143] | 0.91: -0.000 [-0.001, +0.001] |
| Decoder INT8 | 0.78 [0.74, 0.81] | 0.90: +0.121 [+0.088, +0.155] | 0.90: -0.003 [-0.005, -0.000] |
| Decoder NF4 | 0.80 [0.78, 0.82] | 0.91: +0.109 [+0.090, +0.129] | 0.91: -0.000 [-0.002, +0.002] |
| Both INT8 | 0.77 [0.75, 0.80] | 0.89: +0.119 [+0.095, +0.143] | 0.89: -0.001 [-0.002, +0.001] |
| Both NF4 | 0.79 [0.78, 0.81] | 0.91: +0.119 [+0.103, +0.133] | 0.91: +0.001 [-0.001, +0.002] |
| FP32 greedy | 0.76 [0.74, 0.78] | 0.92: +0.159 [+0.140, +0.178] | 0.92: -0.001 [-0.001, +0.000] |
| FP32 beam 5 | 0.80 [0.78, 0.82] | 0.91: +0.106 [+0.087, +0.125] | 0.90: -0.001 [-0.003, +0.001] |
| NF4 weights in FP16 arithmetic | 0.79 [0.77, 0.81] | 0.91: +0.119 [+0.104, +0.134] | 0.91: +0.001 [-0.000, +0.003] |
| Noise per block, size 1, seed 0 | 0.77 [0.75, 0.79] | 0.90: +0.133 [+0.115, +0.150] | 0.90: -0.001 [-0.001, +0.000] |
| Noise per block, size 1, seed 1 | 0.77 [0.75, 0.79] | 0.90: +0.122 [+0.105, +0.139] | 0.89: -0.001 [-0.003, +0.000] |
| Noise per block, size 1, seed 2 | 0.80 [0.78, 0.82] | 0.91: +0.109 [+0.094, +0.126] | 0.91: +0.001 [-0.001, +0.002] |
| Noise per block, size 0.5, seed 0 | 0.76 [0.74, 0.78] | 0.89: +0.126 [+0.103, +0.149] | 0.89: -0.002 [-0.004, +0.000] |
| Noise per block, size 2, seed 0 | 0.78 [0.76, 0.79] | 0.90: +0.120 [+0.109, +0.133] | 0.89: -0.000 [-0.001, +0.001] |
| Noise per layer, size 1, seed 0 | 0.77 [0.75, 0.79] | 0.90: +0.130 [+0.112, +0.147] | 0.90: -0.001 [-0.002, +0.001] |
| Both NF4, batch 1 | 0.79 [0.77, 0.81] | 0.91: +0.122 [+0.106, +0.138] | 0.91: +0.001 [-0.001, +0.002] |
| Both INT8, batch 1 | 0.77 [0.74, 0.79] | 0.90: +0.130 [+0.107, +0.154] | 0.90: -0.000 [-0.002, +0.001] |

## Telling wrong objects from right ones (AUROC)

| Measure | AUROC [95 %] |
|---|---|
| place | 0.815 [0.797, 0.834] |
| place + confidence | 0.938 [0.928, 0.947] |
| place + confidence + image | 0.938 [0.928, 0.946] |
| word position alone | 0.789 [0.768, 0.810] |
| margin alone | 0.685 [0.659, 0.709] |
| log-probability alone | 0.742 [0.718, 0.768] |
| share of sampled captions alone | 0.935 [0.926, 0.944] |
| image contribution, mean prefix, alone | 0.567 [0.545, 0.588] |
| image contribution, other images, alone | 0.636 [0.611, 0.661] |

## 3. NF4 against random noise of the same size

Wrong/right gap (odds ratio, as it is): NF4 10.3; noise 9.0, 7.7, 9.2. Difference in log odds ratio: 0.18 [-0.03, 0.40].

## Reading, by the rules fixed before the run (top of scripts/16_word_level.py)

1. Both NF4: clearly more than numerical noise (batch size alone drops 6% as many objects); Both INT8: cannot be told apart from numerical noise (batch size alone drops 84% as many objects).
2. Confidence mostly explains the gap under Both NF4 (80%; odds ratio left 1.4 [1.1, 1.8]).
3. Random noise gives the same pattern: the claim is about any small change to the weights.
