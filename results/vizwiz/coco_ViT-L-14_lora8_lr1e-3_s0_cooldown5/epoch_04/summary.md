# VizWiz-Captions val, zero-shot (coco_ViT-L-14_lora8_lr1e-3_s0_cooldown5 epoch_04.pt; 7,542 images with references)

Trained on COCO + VQA v2 only. Karpathy test values in brackets for comparison. CIDEr vs FP32: paired 95 % bootstrap interval over the VizWiz images (the step-10 rule).

| Configuration | Why it is here | CIDEr [CI] (COCO) | BLEU-4 (COCO) | SPICE (COCO) | CLIPScore (COCO) | Words | CIDEr vs FP32 [CI] |
|---|---|---|---|---|---|---|---|
| fp32 | reference | 33.7 [32.7, 34.6] (115.2) | 14.1 (34.4) | 8.4 (20.7) | 60.9 (73.0) | 10.0 | - |
| both_fp16 | energy / latency frontier | 33.8 [32.9, 34.7] (115.3) | 14.1 (34.4) | 8.4 (20.7) | 60.9 (73.0) | 10.0 | +0.1 [-0.0, +0.3] |
| fp32_greedy | latency frontier | 33.2 [32.3, 34.1] (111.4) | 13.3 (32.9) | 8.3 (20.2) | 61.5 (73.9) | 10.0 | -0.5 [-1.1, +0.0] |
| both_nf4 | size / memory frontier | 34.0 [33.0, 34.9] (114.9) | 14.3 (34.2) | 8.4 (20.7) | 61.0 (73.1) | 10.0 | +0.3 [-0.3, +0.8] |
| both_int8 | on no frontier of this model | 33.5 [32.5, 34.5] (115.6) | 14.1 (34.4) | 8.5 (20.8) | 61.0 (73.1) | 10.0 | -0.2 [-0.6, +0.2] |
