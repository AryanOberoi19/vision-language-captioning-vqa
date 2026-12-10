# Batch 1 (energy runs) vs batch 64 (evaluation, same device), same 500 test images and 500 questions

Accuracy of the first-repetition outputs of 10_measure_variants.py against the evaluation's outputs for the same items. CIDEr's document frequencies come from the 500 images' references, so these values are not comparable with the full-test CIDEr; only the batch-1 vs batch-64 difference is.

| Configuration | Captions identical | CIDEr b64 | CIDEr b1 | Δ | CHAIR_i b64 | CHAIR_i b1 | Answers identical | VQA b64 | VQA b1 | Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| FP32 | 100.0 % | 122.2 | 122.2 | 0.00 | 6.5 | 6.5 | 100.0 % | 60.3 | 60.3 | 0.00 |
| Encoder FP16 | 100.0 % | 121.9 | 121.9 | 0.00 | 6.6 | 6.6 | 100.0 % | 60.3 | 60.3 | 0.00 |
| Encoder INT8 | 83.8 % | 123.0 | 122.0 | -0.96 | 6.0 | 6.3 | 98.4 % | 60.2 | 60.6 | 0.44 |
| Encoder NF4 | 100.0 % | 122.1 | 122.1 | 0.00 | 6.3 | 6.3 | 100.0 % | 59.0 | 59.0 | 0.00 |
| Decoder FP16 | 96.0 % | 122.1 | 121.8 | -0.33 | 6.7 | 6.7 | 99.2 % | 60.3 | 60.6 | 0.28 |
| Decoder INT8 | 79.6 % | 120.5 | 120.3 | -0.17 | 7.1 | 6.4 | 97.4 % | 60.9 | 60.9 | -0.06 |
| Decoder NF4 | 94.8 % | 121.0 | 121.6 | 0.55 | 6.1 | 5.9 | 99.6 % | 59.8 | 59.8 | 0.00 |
| Both FP16 | 95.4 % | 121.6 | 121.6 | 0.03 | 6.6 | 6.7 | 98.8 % | 60.9 | 60.5 | -0.34 |
| Both INT8 | 73.2 % | 120.9 | 121.0 | 0.06 | 6.0 | 6.1 | 95.2 % | 61.0 | 59.7 | -1.28 |
| Both NF4 | 94.8 % | 118.4 | 119.3 | 0.94 | 5.7 | 5.7 | 98.8 % | 58.6 | 58.6 | 0.00 |
| FP32 greedy | 100.0 % | 117.2 | 117.2 | 0.00 | 6.5 | 6.5 | - | - | - | - |
| FP32 beam 5 | 100.0 % | 120.1 | 120.1 | 0.00 | 5.9 | 5.9 | - | - | - | - |
