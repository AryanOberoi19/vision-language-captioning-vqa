# Pilot: Qwen3-VL-2B-Instruct in PyTorch and llama.cpp

Greedy decoding, one picture at a time. Energy: 40 pictures, 3 repetitions, answers forced to 128 tokens. Captions: 200 pictures (one sentence), 100 (detailed). Low precision applies to the language part only.

Software: python 3.11.16; torch 2.14.0; machine macOS-27.3-arm64-arm-64bit; transformers 5.17.0; bitsandbytes 0.50.2; peft 0.21.0; llama.cpp version: 1.2.0 (build 13368, commit 7b923e60a); llama.cpp threads 1; bitsandbytes_kernels df29c19e0a8d; weights hf 89644892e4d8; weights image 52d6c8ffea26; weights 16bit 52d6c8ffea26; weights 4bit 52d6c8ffea26.

## 1. Same answers at 16 bits?

| Compared | Pictures | Same prompt tokens % | Identical sentences % | Words, one sentence | Words, detailed |
|---|---|---|---|---|---|
| PyTorch FP16 and llama.cpp F16 | 200 | 100 | 86.5 | 25.1 / 25.1 | 273 / 276 |
| PyTorch FP16 and PyTorch BF16 (comparison) | 200 | 100 | 58.5 | 25.1 / 25.2 | - |

Detailed descriptions between the runtimes: 28 % identical. Where they differ, the first different word is number 110 (median).

## 2. Energy

Above idle, mean ± standard deviation over the repetitions; in brackets with idle power. Per picture: reading picture and prompt, up to the first token.

| Setting | J per token | J per picture | Tokens per second | Seconds per picture | Power while writing, W |
|---|---|---|---|---|---|
| llama.cpp F16 | 0.333 ± 0.002 (0.335) | 9.38 ± 0.09 (9.42) | 65.4 | 0.38 | 21.9 |
| llama.cpp Q4_K_M | 0.158 ± 0.002 (0.158) | 9.41 ± 0.28 (9.45) | 140.7 | 0.39 | 22.3 |
| PyTorch FP16 | 0.291 ± 0.003 (0.293) | 7.50 ± 0.15 (7.54) | 41.7 | 0.39 | 12.2 |
| PyTorch NF4 | 0.240 ± 0.002 (0.241) | 8.59 ± 0.13 (8.64) | 83.2 | 0.46 | 20.1 |

| Low precision against 16 bits | Ratio per token, by repetition | Mean | Reading | Ratio per picture |
|---|---|---|---|---|
| llama.cpp Q4_K_M | 0.47, 0.48, 0.47 | 0.47 | saves | 1.00 |
| PyTorch NF4 | 0.83, 0.83, 0.82 | 0.83 | saves | 1.15 |

## 3. The captions

CHAIR_i: share of named objects that are not in the picture [95 % interval]. Objects found: share of the picture's objects that the text names. CIDEr is only comparable within this table.

| Setting | Prompt | Words | Tokens | Cut off at the limit | Seconds | J above idle | Objects named | CHAIR_i % | Objects found % | CIDEr |
|---|---|---|---|---|---|---|---|---|---|---|
| PyTorch FP16 | One sentence | 25.1 | 31 | 0 of 200 | 1.15 | 17.1 | 2.2 | 4.7 [2.8, 6.7] | 57 | 12.5 |
| PyTorch FP16 | Detailed | 273.3 | 334 | 1 of 100 | 8.38 | 105.7 | 11.1 | 7.4 [5.5, 9.4] | 76 | - |
| PyTorch NF4 | One sentence | 24.0 | 30 | 0 of 200 | 0.82 | 16.2 | 2.1 | 4.6 [2.7, 6.5] | 56 | 13.8 |
| PyTorch NF4 | Detailed | 262.5 | 314 | 7 of 100 | 4.31 | 83.0 | 11.7 | 5.5 [3.5, 7.7] | 72 | - |
| llama.cpp F16 | One sentence | 25.1 | 31 | 0 of 200 | 0.86 | 19.7 | 2.2 | 4.7 [2.8, 6.7] | 57 | 12.3 |
| llama.cpp F16 | Detailed | 275.9 | 337 | 1 of 100 | 5.55 | 119.2 | 12.0 | 6.8 [4.9, 9.2] | 75 | - |
| llama.cpp Q4_K_M | One sentence | 28.1 | 34 | 0 of 200 | 0.64 | 15.4 | 2.3 | 2.8 [1.6, 4.3] | 58 | 6.7 |
| llama.cpp Q4_K_M | Detailed | 247.2 | 300 | 2 of 100 | 2.66 | 52.8 | 10.3 | 5.4 [3.8, 7.1] | 73 | - |
| PyTorch BF16 (comparison) | One sentence | 25.2 | 31 | 0 of 200 | 1.14 | 16.7 | 2.2 | 4.8 [3.0, 6.7] | 57 | 12.0 |

## 4. Time for larger runs

Hours per setting for both prompts, at the speed measured here.

| Setting | 500 pictures | 2,000 | 5,000 |
|---|---|---|---|
| PyTorch FP16 | 1.3 | 5.3 | 13.2 |
| PyTorch NF4 | 0.7 | 2.8 | 7.1 |
| llama.cpp F16 | 0.9 | 3.6 | 8.9 |
| llama.cpp Q4_K_M | 0.5 | 1.8 | 4.6 |

## 5. Reading, by the rules fixed before the run (top of scripts/17_pilot.py)

1. The runtimes give the same answers at 16 bits: same number of prompt tokens for every picture; identical sentences -28.0 points from PyTorch's own rounding (limit 10); detailed descriptions +1.0 % in length (limit 5).
2. Energy per token at 4 bits: saves in PyTorch, saves in llama.cpp. The runtime does not decide it.
3. Both prompts for 2,000 pictures in all 4 settings: 14 hours.

## 6. To be careful with

- PyTorch FP16, detailed, part 1: 1 odd answers, the first: 'This is a detailed, overhead photograph of a collection of p'
- PyTorch NF4, detailed, part 1: 5 odd answers, the first: 'This is a close-up photograph of a small, fluffy, light-brow'
- PyTorch NF4, detailed, part 2: 2 odd answers, the first: 'This is a photograph of three countertop microwaves arranged'
- llama.cpp F16, detailed, part 1: 1 odd answers, the first: 'This is a vibrant, sunlit photograph of a bustling outdoor m'
- llama.cpp Q4_K_M, detailed, part 1: 1 odd answers, the first: 'This is a detailed, close-up photograph of a small, fluffy, '
- llama.cpp Q4_K_M, detailed, part 2: 1 odd answers, the first: 'This is a detailed, close-up photograph of a white cardboard'
