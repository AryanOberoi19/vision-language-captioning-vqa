# Batch 1 (energy runs, Colab T4) vs batch 64 (evaluation, MacBook Pro M4 Pro), same 500 test images and 500 questions

Accuracy of the first-repetition outputs of 10_measure_variants.py against the evaluation's outputs for the same items. CIDEr's document frequencies come from the 500 images' references, so these values are not comparable with the full-test CIDEr; only the batch-1 vs batch-64 difference is.

| Configuration | Captions identical | CIDEr b64 | CIDEr b1 | Δ | CHAIR_i b64 | CHAIR_i b1 | Answers identical | VQA b64 | VQA b1 | Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| FP32 | 100.0 % | 122.2 | 122.2 | 0.00 | 6.5 | 6.5 | 100.0 % | 60.3 | 60.3 | 0.00 |
| Encoder FP16 | 99.2 % | 121.9 | 122.3 | 0.39 | 6.6 | 6.6 | 100.0 % | 60.3 | 60.3 | 0.00 |
| Encoder INT8 | 85.0 % | 123.0 | 122.0 | -0.93 | 6.0 | 6.6 | 98.0 % | 60.2 | 60.2 | 0.00 |
| Encoder NF4 | 99.4 % | 122.1 | 122.0 | -0.04 | 6.3 | 6.3 | 99.8 % | 59.0 | 59.0 | 0.00 |
| Decoder FP16 | 93.6 % | 122.1 | 122.0 | -0.12 | 6.7 | 6.7 | 99.2 % | 60.3 | 60.7 | 0.34 |
| Decoder INT8 | 77.0 % | 120.5 | 122.8 | 2.33 | 7.1 | 6.8 | 95.2 % | 60.9 | 60.7 | -0.18 |
| Decoder NF4 | 94.0 % | 121.0 | 121.2 | 0.14 | 6.1 | 5.8 | 99.6 % | 59.8 | 59.6 | -0.12 |
| Both FP16 | 93.8 % | 121.6 | 122.0 | 0.41 | 6.6 | 6.6 | 99.6 % | 60.9 | 60.6 | -0.32 |
| Both INT8 | 75.8 % | 120.9 | 122.1 | 1.18 | 6.0 | 6.4 | 94.0 % | 61.0 | 60.4 | -0.56 |
| Both NF4 | 94.0 % | 118.4 | 120.2 | 1.83 | 5.7 | 5.9 | 98.8 % | 58.6 | 58.4 | -0.20 |
| FP32 greedy | 100.0 % | 117.2 | 117.2 | 0.00 | 6.5 | 6.5 | - | - | - | - |
| FP32 beam 5 | 100.0 % | 120.1 | 120.1 | 0.00 | 5.9 | 5.9 | - | - | - | - |
