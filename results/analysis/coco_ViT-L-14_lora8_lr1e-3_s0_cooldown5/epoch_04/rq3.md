# RQ3: retention of VQA vs captioning (coco_ViT-L-14_lora8_lr1e-3_s0_cooldown5 epoch_04.pt, Karpathy test)

R_cap = CIDEr / CIDEr(FP32), R_vqa = VQA accuracy / VQA accuracy(FP32), ΔR = R_vqa - R_cap. Only the precision configurations change both heads (methodology §9). Intervals: 95 % bootstrap over test images, captions and questions of an image resampled together.

| Configuration | R_cap [CI] | R_vqa [CI] | ΔR [CI] |
|---|---|---|---|
| Encoder FP16 | 1.0000 [0.9990, 1.0009] | 0.9999 [0.9993, 1.0005] | -0.0001 [-0.0013, +0.0010] |
| Encoder INT8 | 1.0030 [0.9968, 1.0089] | 0.9982 [0.9954, 1.0012] | -0.0047 [-0.0114, +0.0015] |
| Encoder NF4 | 1.0026 [0.9942, 1.0105] | 0.9963 [0.9927, 0.9996] | -0.0063 [-0.0154, +0.0032] |
| Decoder FP16 | 1.0009 [0.9990, 1.0027] | 0.9998 [0.9987, 1.0008] | -0.0012 [-0.0032, +0.0010] |
| Decoder INT8 | 0.9980 [0.9926, 1.0033] | 0.9979 [0.9957, 1.0001] | -0.0001 [-0.0059, +0.0055] |
| Decoder NF4 | 0.9957 [0.9874, 1.0040] | 0.9976 [0.9939, 1.0018] | +0.0019 [-0.0075, +0.0113] |
| Both FP16 | 1.0008 [0.9987, 1.0029] | 1.0005 [0.9995, 1.0016] | -0.0003 [-0.0025, +0.0020] |
| Both INT8 | 1.0034 [0.9967, 1.0102] | 0.9969 [0.9936, 1.0000] | -0.0066 [-0.0139, +0.0005] |
| Both NF4 | 0.9966 [0.9870, 1.0062] | 0.9934 [0.9891, 0.9979] | -0.0033 [-0.0138, +0.0077] |

Mean ΔR over the 9 configurations: -0.0023 [-0.0060, +0.0015]. Wilcoxon signed-rank test (two-sided, n = 9): W = 5.0, p = 0.039.

## Visual-grounding score of answers

g(a) = log p(answer | question, image) - log p(answer | question, mean image), summed over the answer's tokens. Correct: VQA accuracy >= 0.9; wrong: 0. A head that loses visual evidence under compression shows a lower g than FP32.

| Configuration | g all [CI] | vs FP32 [CI] | g correct | g wrong | yes/no | number | other |
|---|---|---|---|---|---|---|---|
| FP32 | 1.83 [1.80, 1.87] | - | 1.60 | 2.17 | 0.52 | 1.26 | 2.99 |
| Encoder FP16 | 1.83 [1.80, 1.87] | -0.000 [-0.002, +0.001] | 1.60 | 2.17 | 0.52 | 1.26 | 2.99 |
| Encoder INT8 | 1.83 [1.79, 1.86] | -0.004 [-0.013, +0.003] | 1.60 | 2.16 | 0.52 | 1.26 | 2.98 |
| Encoder NF4 | 1.83 [1.79, 1.86] | -0.003 [-0.014, +0.007] | 1.59 | 2.19 | 0.52 | 1.24 | 2.99 |
| Decoder FP16 | 1.83 [1.80, 1.87] | -0.001 [-0.003, +0.002] | 1.60 | 2.17 | 0.52 | 1.25 | 3.00 |
| Decoder INT8 | 1.82 [1.78, 1.85] | -0.015 [-0.022, -0.009] | 1.59 | 2.15 | 0.52 | 1.23 | 2.97 |
| Decoder NF4 | 1.82 [1.78, 1.85] | -0.012 [-0.023, -0.001] | 1.59 | 2.14 | 0.48 | 1.14 | 3.03 |
| Both FP16 | 1.83 [1.79, 1.87] | -0.002 [-0.004, +0.000] | 1.60 | 2.17 | 0.52 | 1.25 | 2.99 |
| Both INT8 | 1.82 [1.78, 1.85] | -0.016 [-0.026, -0.007] | 1.59 | 2.14 | 0.52 | 1.24 | 2.97 |
| Both NF4 | 1.81 [1.77, 1.84] | -0.022 [-0.034, -0.010] | 1.58 | 2.15 | 0.48 | 1.13 | 3.01 |
