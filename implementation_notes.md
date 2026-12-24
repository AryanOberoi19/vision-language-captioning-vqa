# Implementation

Code: `Implementation/` in the DL_NLP Project folder on Aryan's MacBook (package `greenvl`, numbered scripts). Started 27 Sep 2026.

## Decisions

- Platform (27 Sep): one MacBook Pro, M4 Pro, PyTorch MPS, for training and all measurement. It is edge-class, not server-class. The edge-vs-server comparison is not required by the course or by RQ1-RQ3 (only H1's last clause depends on it) and cannot answer "offload or run locally" without network and radio energy. Contingency: if NF4/INT8 come out dominated on the Mac, re-measure only the precision configurations on a Colab T4. Code is device-agnostic (`--device`). If the college H100 becomes available, use it for all training.
- Training data (29 Sep): the full dataset as written in the paper: COCO Karpathy train 113,287 images (566,747 caption pairs) and all VQA v2 train2014 questions (443,757). A 20,000-image subset was built on 29 Sep and dropped the same day at Aryan's request; its two files are in Datasets/processed/_to_delete/.
- Learning-rate schedule (29 Sep): constant after a linear warm-up of 0.2 epoch, for every configuration. Runs can then be extended epoch by epoch, and the reference run that sets the epoch budget is itself a valid grid run.
- Learning rates (30 Sep; Aryan left the call to Claude): each adaptation method gets the rate that was best for it under the same fixed selection protocol, instead of one shared rate. LoRA (and the mapping network, trained in every configuration): 1e-3, confirmed by the Stage C COCO pilot; frozen decoder (mapping network only): the LoRA rate; full fine-tuning: 3e-4 (best Flickr8k validation loss 2.304 vs 2.444 at 1e-3, far beyond the 0.02 margin; at 1e-3 it overfit from epoch 3). Reason: a rate tuned for LoRA handicaps full fine-tuning and would bias the adaptation comparison (RQ1) toward LoRA; tuning each method by one protocol is the fair comparison. Stage C tests LoRA only; full fine-tuning's rate comes from Flickr8k.
- Scope (2 Oct, Aryan): only one configuration is trained; the training-side factors (encoder, adaptation, distillation) are dropped as factors. The study's compression levels come from the inference-side factors applied to that one model: precision (FP32, FP16, INT8, NF4 on encoder, decoder, both) and caption decoding (greedy, beam 3, beam 5). RQ1-RQ3 remain answerable from those; lost are the encoder-swap, LoRA-rank / frozen / full fine-tuning and distillation comparisons (3 of the 5 techniques in the literature review), and the training-side cost comparison shrinks to one training-energy figure. The configuration is the one predicted to give the best results at an affordable training cost: GPT-2 small (medium trains 2.6x slower), LoRA rank 8 at 1e-3 (full fine-tuning tied it on Flickr8k, 2.304 vs 2.306, at 1.65x the time, and would merge the two heads), FP32; encoder decided by the encoder check below.
- Encoder (2 Oct): ViT-L/14, by the encoder check (rule fixed before results; Step 6a below). Training cost is unchanged (features cached; 145 samples/s for both encoders); the cost is at inference (encoder 27 vs 414 images/s; ~11x energy per image when caching features).
- Seeds (3 Oct, Aryan): seed 0 only for now; seeds 1 and 2 may be run later. Until then the paper reports one seed as a limitation: training-seed variation is not measured. Consequence for the analysis: inference variants of the one model are compared on the same items (paired bootstrap / Wilcoxon), which needs no seeds; only claims about training (e.g. "3 epochs suffice") rest on one run.
- Reference model (10 Dec, Aryan): the 3-epoch run continued for 2 epochs with the learning rate decaying to zero (Step 6c) replaces the 3-epoch model for every downstream step and the paper; val CIDEr 115.6 vs 110.5, VQA 61.2 vs 57.7. Set in greenvl/paths.py.
- Platforms (24 Dec, Aryan): the Mac, and the Colab T4 where a second platform is needed; no dedicated NVIDIA laptop.
- Training proceeds step by step with Aryan; no training run starts without his go-ahead. Flickr8k runs start 29 Sep.

## Differences from the Methodology in Research_Paper.tex (as of 29 Sep)

Changed, text needs updating:
1. Platforms. Paper: server-class GPU plus edge-class device, one frontier each, batch 32 on the server platform, training energy on one designated platform (§8, H1's last clause, Fig. workflow "2 platforms" and "one frontier per platform", §9 RQ1 "for each platform", §10 platform dependence). Now: one MacBook Pro (M4 Pro GPU) for training and measurement, one frontier; T4 re-measurement of the precision configurations only if needed. Open: whether batch 32 is still measured (on the Mac).
2. Energy source (§8). Paper: power telemetry sampled every 100 ms, CodeCarbon where it reads telemetry directly. Now: Apple's IOReport energy counters (zeus-apple-silicon), read at the start and end of each pass; no CodeCarbon. Apple derives the counters from a power model (the same source as powermetrics). Boundary: SoC + DRAM (display, SSD, fans, adapter losses excluded). Idle 60 s, 5 repetitions, randomised order, batch 1, PUE 1, CI 727 g/kWh are unchanged. See "Energy counters" below: CPU and DRAM counters may need powermetrics running, which would bring powermetrics back into §8.
3. Learning rate (§5). Paper: one learning rate for all configurations, chosen on Flickr8k. Now: chosen per adaptation method by the same fixed protocol (scripts/04_select_lr.py): LoRA and frozen 1e-3 (confirmed on COCO + VQA v2), full fine-tuning 3e-4. Changes one sentence of §5.

13. Experimental design (§6, Table 2, Fig. workflow; 2 Oct). Paper: one-factor-at-a-time sweep over encoder, adaptation, distillation, precision and decoding from a ViT-B/32 reference, then a focused grid. Now: one trained configuration (ViT-L/14, LoRA rank 8, GPT-2 small; seed 0, seeds 1-2 deferred); the sweep is precision x target and decoding applied to it. The encoder, adaptation and distillation rows of Table 2, the distillation paragraph and the focused grid go; the reference encoder becomes ViT-L/14, with the encoder check reported as the reason.

Unchanged but open:
4. Seeds (§5): paper says three; now seed 0 only (3 Oct), seeds 1-2 possibly later. Stated as a limitation.
5. Epoch budget (§5): proposed that Flickr8k fixes the learning rate and checks the pipeline, while the epoch budget comes from the reference run on COCO + VQA v2 (validation CIDEr per epoch) and is then held for all configurations. Flickr8k has no VQA questions, and an epoch count found on 30,000 caption pairs does not carry over to 566,747. Changes one sentence of §5.

Not specified in the paper, fixed in code (additions, no contradiction):
6. Mapping network CLIP dim -> 3840 -> 7680 (10 x 768), tanh; CLIP features L2-normalised before it.
7. LoRA on GPT-2's attn.c_attn (query/key/value) and attn.c_proj (output) projections; alpha = 8 for every rank (Hu et al.).
8. VQA input "[prefix] Question: {q} Answer: {a}<eos>", loss on the answer tokens; target is the most common of the ten human answers.
9. NF4 / INT8 through bitsandbytes quantize linear layers only; GPT-2's tied 38.6 M-parameter embedding / LM head stays unquantized, which the model-size results must state.
10. Learning rate constant after warm-up (consistent with §5's "AdamW with linear warm-up"); training precision (fp32 or bf16 autocast) to be fixed on Flickr8k.
11. CLIPScore scorer (§7, "a CLIP model that is not among the encoders in the grid"): OpenCLIP ViT-B/32 trained on LAION-2B (laion/CLIP-ViT-B-32-laion2B-s34B-b79K). Its weights and training data differ from the grid's three OpenAI encoders; its architecture is the same as ViT-B/32, which the paper can state in one clause. w = 2.5, prompt "A photo depicts " (Hessel et al.).
12. Evaluation details: beam 3 is the reference caption decoding (greedy and beam 5 for the decoding factor), answers greedy; length penalty 1.0; captions up to 40 tokens, answers up to 8. Checkpoint = highest validation CIDEr (beam 3) over epochs. Bootstrap: 1,000 resamples of images, percentile intervals; CHAIR_i and VQA accuracy resample images together with all their object mentions or questions.

## Step 4: training code (29 Sep)

- greenvl/data.py: GPT-2 tokenizer (eos as padding), cached features per dataset family (COCO, Flickr8k and VizWiz ids overlap), caption and VQA datasets, right-padding collate, TaskMixer (one task per batch, equal probability; 1 epoch = 2 x caption batches; seeded per epoch so an interrupted epoch replays identically).
- scripts/03_train.py: AdamW, linear warm-up over 0.2 epoch then constant (or --schedule linear), gradient clipping, fp32 or bf16 autocast, validation loss per task each epoch, trained weights saved per epoch (for selection by validation CIDEr in step 5), resumable last.pt, training energy per epoch, idle window at start. --data flickr8k trains the captioning head only. Re-running with a larger --epochs extends a finished constant-schedule run; the result is identical to a run that asked for that many epochs from the start.
- Defaults until fixed on Flickr8k: lr 1e-4, weight decay 0.01, warm-up 0.2 epoch, constant schedule, clip 1.0, batch 64, fp32.
- Offline tests (tiny random GPT-2, fake features): VQA loss only on answer + eos; caption and VQA batches mix ~50/50; with a trainable decoder, loss falls to the data's floor and shuffled features raise validation loss (0.16 -> 1.05), so the prefix is used; kill-and-resume and 2-then-extend-to-4 epochs both give bit-identical weights to an uninterrupted run; a run with changed settings under the same name is refused; a linear-schedule run refuses extension.
- First run on the Mac (29 Sep, 20-step smoke test, Flickr8k, ViT-B/32): runs on MPS, validation loss 3.88 after 20 steps.
- First Flickr8k run f8k_lr1e-4 (29 Sep): epoch 0 train loss 3.09, validation loss 2.527, 229 s of training (~135 samples/s) + 14 s validation. Metal memory reached 29 GB on the 24 GB Mac (PyTorch's default MPS cap is 1.7x the recommended working set) and the run stalled ~230 steps into epoch 1; epoch 0 was saved. Fixes (29 Sep): vocabulary logits computed only at labelled positions (same loss and gradients as GPT-2's built-in loss, verified to float precision; the full logits tensor was ~0.7 GB per batch); MPS allocator capped at the recommended working set (PYTORCH_MPS_HIGH_WATERMARK_RATIO 1.0, LOW 0.8, set in greenvl/device.py unless already set); cache emptied after validation; memory logged every 50 steps. On an error or Ctrl+C the script saves last.pt at the last completed step and writes the error to log.jsonl (tested: interrupt + resume gives bit-identical weights).
- Resume after those fixes (29 Sep): energy counters live (idle 0.089 W: CPU 0.051, DRAM 0.034, GPU 0.004 W); replayed step 500 gave loss 2.5413, identical to the original run, so resume and the labelled-only loss are exact on MPS too. It then stopped 75 steps into epoch 1 with "MPS backend out of memory (MPS allocated: 7.12 GiB, other allocations: 10.47 GiB, max allowed: 17.76 GiB)". Memory outside PyTorch's allocator grows with every new tensor shape on MPS, and the labelled-only logits made the output-layer shape change every batch. Fix: batches padded to a multiple of 16 tokens (at most three lengths per task), training batches always full (last partial batch dropped), output-layer rows padded to a multiple of 512 with ignored dummy rows, MPS cache emptied every 100 steps. Loss unchanged (verified against GPT-2's built-in loss and per-sequence unpadded loss); resume and extension still bit-identical in the offline tests. Flickr8k epoch = 468 steps from epoch 1 on (469 in epoch 0).
- f8k_lr1e-4 completed 29 Sep (3 epochs, lr 1e-4, constant after warm-up): validation loss 2.527 / 2.439 / 2.393, training loss 3.09 / 2.51 / 2.41; still falling, gains shrinking, no overfitting yet. Memory stable at 5.6-10.8 GB during training (1.3 GB after validation), ~140 samples/s, ~3.5 min training + 14 s validation per epoch. Energy with live counters, epoch 2 (468 steps, 29,952 samples, 213 s): 4,858 J = CPU 75 + GPU 4,056 + DRAM 728 J, ~22.8 W, 0.162 J per sample above idle (idle 0.095 W). Epoch 0 energy is GPU only; epoch 1 covers the resumed part only.
- Learning-rate selection driver, scripts/04_select_lr.py (29 Sep; rules fixed before results). Stage A: Flickr8k LoRA r8 at 3e-5 / 1e-4 / 3e-4 for 3 epochs (one more rate beyond the range if the best is at an end), best two by epoch-3 validation loss extended to 6 epochs, chosen = lower minimum validation loss. Stage B: full fine-tuning at the chosen and next lower rate, 3 epochs; reported only (shared rate as in §5 vs its own rate is Aryan's call). Stage C: caches ViT-B/32 COCO features, then a quarter-epoch (4,428-step) caption + VQA pilot at the chosen and next lower rate; switch to the lower rate only if better by > 0.02 on either task or the chosen rate fails. The kept pilot is the first quarter epoch of reference run seed 0 (continuation tested bit-identical to a straight run). One sudo-started powermetrics serves all child runs (GREENVL_KEEPER_PID). Runs and the driver are locked against a second copy; Ctrl+C stops safely and a re-run continues (tested). Development runs keep only their newest weights file (--save-epochs last). Results: results/lr_selection/summary.md. Estimated ~3 h.
- 03_train.py additions (29 Sep): --max-steps stops inside an epoch save step_NNNNNN.pt and a "partial" log entry with validation, and the run can later continue with a larger or no --max-steps; --save-epochs last; run-directory lock.
- Pause and resume (29 Sep, before step 4b started). Ctrl+C, SIGTERM or closing the window now finishes the current step, saves last.pt and exits (code 130); a second Ctrl+C stops at once without saving over the previous last.pt. The selection driver waits for the run to save instead of killing it (before, Python's subprocess.run killed the child 0.25 s after Ctrl+C, so the stop fell back to the last 1,000-step save). Time, energy and training-loss sums of an unfinished epoch are stored in last.pt at every save and added to by the session that finishes the epoch; epoch entries gain "sessions" and, if the Mac slept inside the epoch, "slept_seconds". Energy windows use a clock that stops during sleep (CLOCK_UPTIME_RAW), so a closed lid never counts as run time or idle power. The replay of an interrupted epoch's already-trained batches happens before the measured window opens. A stop during the last validation of a run (or of a --max-steps pilot) is now completed on resume instead of being skipped. Feature caching saves every 8,192 images and resumes from there; the extraction log is written after each set. Tested offline: stops mid-epoch, at an epoch boundary, during validation, during a pilot's validation, twice in one epoch, a forced double Ctrl+C, and SIGHUP all resume to weights bit-identical to an uninterrupted run, with identical epoch losses and energy/time sums matching a fixed-power fake meter; the driver pauses cleanly on Ctrl+C to the whole process group and on a signal to the child alone; interrupted feature caching reproduces the uninterrupted features and order. Steps redone after a hard kill (power loss) are measured once, in the session that keeps them. scripts/progress.py reports progress and time left from the logs; scripts/lr_selection.command starts or resumes step 4b in a Terminal window.
- f8k_lr1e-4's epoch 1 (resumed mid-epoch on 29 Sep, before this change) logged the time and energy of the resumed part only (181.5 s); its losses are unaffected.
- Learning-rate selection, Stages A and B (30 Sep, 14:07-15:52; validation loss per epoch). LoRA r8: 3e-5 2.654 / 2.548 / 2.491; 1e-4 2.527 / 2.439 / 2.393; 3e-4 2.455 / 2.390 / 2.361 / 2.345 / 2.352 / 2.353; 1e-3 (added because 3e-4 was best at the top of the range) 2.435 / 2.370 / 2.328 / 2.307 / 2.306 / 2.309. Chosen 1e-3 (lower minimum by 0.039); it plateaus after epoch 4-5 on Flickr8k. 1e-3 is the top of the grid, so no higher rate was tried. Full fine-tuning: 1e-3 2.489 / 2.444 / 2.497; 3e-4 2.353 / 2.304 / 2.353 (both overfit by epoch 3; training loss 1.72-1.81). Speed and energy with live counters: LoRA ~140 samples/s, ~3.6 min and ~1.4 Wh (~5.1 kJ, ~24 W) per Flickr8k epoch; full fine-tuning ~85 samples/s, ~5.9 min and ~1.9-2.0 Wh per epoch. Stage C: ViT-B/32 COCO feature caching ran at ~300 images/s (73,728 images in ~4 min; paused at 15:56 and resumed).
- Learning-rate selection, Stage C (30 Sep, finished 20:36): 4,428-step COCO + VQA v2 pilot (a quarter epoch, both heads). 1e-3: validation loss caption 2.3385, VQA 1.2998 (33.0 min, 12.47 Wh); 3e-4: caption 2.3714, VQA 1.3324 (32.7 min, 11.98 Wh). The lower rate is worse on both tasks, so 1e-3 stays; the 1e-3 pilot (results/runs/coco_ViT-B-32_lora8_lr1e-3_s0) is the first quarter epoch of reference run seed 0. Caveat: warm-up is 0.2 epoch = 3,542 steps, so only the last ~886 pilot steps ran at the full rate; stability at 1e-3 over a full COCO epoch is checked by the reference run itself. ~145 samples/s on COCO + VQA (~0.45 s/step). ViT-B/32 COCO features: 123,287 images, coco_train at ~320 images/s (0.083 J/image above idle; two sessions), val/test ~75 images/s (DataLoader start-up dominates small sets). Results: results/lr_selection/summary.md.
- Disk (29 Sep): the Mac had 21 GB free of 461 GB. The selection driver writes ~8.5 GB and refuses to start below 12 GB. The full grid needs far more (about 130 MB per LoRA epoch checkpoint, ~630 MB per full-fine-tuning epoch, plus optimiser state in last.pt), so space must be freed before the grid (the Datasets zips are ~25 GB) and unselected epoch checkpoints pruned after step 5.
- Disk: an epoch checkpoint is ~130 MB (mapping network + adapters, fp32), ~630 MB with full fine-tuning; unselected epochs can be pruned after step 5.

## Step 5: evaluation (30 Sep)

- Code:
  - greenvl/decode.py: Hugging Face generate on GPT-2 with the visual prefix as input embeddings (key-value cache on), so decoding runs as it would in deployment. Captions greedy / beam 3 / beam 5; answers greedy. Question prompts are built token for token as in training and batched by prompt length, so no sequence is padded.
  - greenvl/metrics.py: BLEU-4, CIDEr-D and SPICE through pycocoevalcap after its PTB tokenisation. BLEU-4 is recomputed from per-image n-gram statistics so it can be bootstrapped. Also CLIPScore and the bootstrap.
  - greenvl/chair.py: CHAIR.
  - greenvl/vqa_metrics.py: VQA accuracy, with the official evaluator vendored as greenvl/third_party/vqa_eval.py (from LAVIS 1.0.2, BSD-3).
  - scripts/05_evaluate.py: selection and scoring.
- Checks:
  - Generation equals a manual greedy loop token for token.
  - BLEU-4 from per-image statistics equals pycocoevalcap's corpus BLEU-4.
  - Per-question VQA accuracy equals the official evaluate() on the same answers.
  - CHAIR agreed with the images on spot checks: hot dog vs sandwich, traffic light vs sign, frisbee vs baseball, bed vs couch, a fork that is not there.
- CHAIR is a port of Rohrbach et al.'s utils/chair.py, with the same synonym list, double-word and toilet-seat rules, and ground truth (segmentation labels plus reference-caption objects). It differs in two ways:
  - Tokenisation uses a regular expression instead of nltk.word_tokenize.
  - Plurals are singularised with inflect instead of the unmaintained pattern package; words that are already object names are left alone, so "bus" stays "bus".
- SPICE has two issues on the Mac:
  - Its parse cache (LMDB) has no Apple Silicon library, and its serialiser (FST) fails on Java 16+, so the cache is off. The jar and the scores are unchanged.
  - It scores through the Nashorn JavaScript engine, which left the JDK in Java 15. The Mac has Oracle Java 24, and Homebrew's openjdk@11 does not install on macOS 27. Fix: run SpiceScorer on Java 24 with the standalone nashorn-core 15.4 and ASM 9.7 on the class path. These are Maven Central artifacts, SHA-1 checked against Maven Central and pinned by SHA-256 in metrics.py, downloaded once into ~/.greenvl/nashorn.
  - The parse cache matters only for speed: 5,000 images take ~55 s on 12 threads.
- The CLIPScore scorer's image embeddings are cached by 02_extract_features.py under features/CLIPScore-LAION-B-32/ (~75 images/s for a 5,000-image split).
- Time per 5,000-image split on the M4 Pro, batch 64: captions (beam 3) 70 s, 26,729 answers 77 s, SPICE 55 s, CLIPScore and CHAIR a few seconds. These are wall-clock times for evaluation, not the paper's batch-1 latency or energy (step 7).
- First scores, from the quarter-epoch pilot (coco_ViT-B-32_lora8_lr1e-3_s0/step_004428.pt, beam 3, 95 % intervals). Karpathy val:
  - Captions: BLEU-4 26.0 [25.3, 26.6], CIDEr 87.0 [85.2, 88.8], SPICE 16.8 [16.5, 17.1], CLIPScore 68.5 [68.2, 68.9], CHAIR_i 12.3 [11.6, 13.0], CHAIR_s 17.7 [16.7, 18.8], 9.7 words.
  - VQA: 48.1 [47.4, 48.8]; yes/no 67.8, number 32.3, other 37.1.
- Karpathy test, same checkpoint:
  - Captions: BLEU-4 26.7 [26.0, 27.3], CIDEr 88.4 [86.5, 90.1], SPICE 16.9 [16.6, 17.2], CLIPScore 68.5 [68.2, 68.8], CHAIR_i 12.6 [11.9, 13.3], CHAIR_s 18.2 [17.1, 19.2], 9.6 words.
  - VQA (26,280 questions): 47.9 [47.3, 48.6]; yes/no 68.2, number 32.9, other 36.2.
  - VQA-CE (7,801 counterexamples): 16.4 [15.5, 17.2]. It is far below overall accuracy, as expected for questions where the answer priors mislead.
  - The whole test evaluation took 5 min, including the one-off scorer embeddings and CHAIR ground truth.
  - The test split is used here only to exercise the code. Grid results use the checkpoint selected on validation.
  - For scale, ClipCap reports on Karpathy test:
    - MLP mapping network + fine-tuned GPT-2: BLEU-4 32.2, CIDEr 108.4, SPICE 20.1.
    - Frozen GPT-2 behind a transformer mapping network: CIDEr 113.1.
    - A quarter epoch, most of it in warm-up, already reaches 87.
- Grid time re-estimated (30 Sep) with the measured COCO + VQA speed (~145 samples/s, ~0.45 s/step, 17,710 steps per epoch; step 1 assumed 169): ~680 h (~28 days) at 10 epochs × 3 seeds for every configuration, ~14 days at 5 epochs, ~12.8 days at 10 epochs with seeds for the reference only. The epoch budget from the reference run decides which applies. The ~3 h step 4b was the learning-rate selection only.

## Step 6a: encoder check (2 Oct)

- scripts/06_encoder_check.py + encoder_check.command (one password, one powermetrics for every step, Ctrl+C pauses, reopening resumes). Rule written in the script before any ViT-L/14 result: ViT-L/14 if validation CIDEr is higher by >= 5.0 points or VQA accuracy by >= 2.0, and neither is lower by more than 1.0 CIDEr / 0.5 VQA; else ViT-B/32. Thresholds set against L/14's ~3x (captions) to ~7x (answers) inference cost at batch 64 and the val intervals (about +/-1.8 CIDEr, +/-0.7 VQA).
- ViT-L/14 features, COCO Karpathy (11:54-13:23): train 113,287 images in 4,765 s (23.8 img/s, 0.912 J/image above idle), val and test 5,000 each (20.0 img/s, ~1.03 J/image). ViT-B/32 COCO train for comparison: ~320 img/s, 0.083 J/image above idle, so ~11x the energy per image. Feature files 349 MB (train) + 15 MB each (val, test).
- ViT-L/14 pilot coco_ViT-L-14_lora8_lr1e-3_s0: the B/32 pilot's configuration (LoRA r8, lr 1e-3, seed 0, batch 64, fp32, same data order), 4,428 steps; trainable 33.3 M (mapper 32.5 M). 145 samples/s as for B/32; 2,083 s, 37.6 kJ (10.46 Wh) vs B/32's 1,980 s, 44.9 kJ (12.47 Wh). The 16 % lower energy is not an encoder effect (the training computation is the same apart from the mapper's input width): average power was 18.1 vs 22.7 W, so the chip ran in a different power state than on 30 Sep. Run-to-run variation of this size in training energy has to be reported, and training-energy figures compared only within repeated, interleaved measurements.
- Result (Karpathy val, beam 3, 95 % intervals), B/32 -> L/14:
  - CIDEr 87.0 [85.2, 88.8] -> 93.2 [91.3, 94.9] (+6.2)
  - VQA 48.1 [47.4, 48.8] -> 49.5 [48.9, 50.2] (+1.4); yes/no 67.8 -> 68.9, number 32.3 -> 34.7, other 37.1 -> 38.5
  - BLEU-4 26.0 -> 27.2, SPICE 16.8 -> 17.6, CLIPScore 68.5 -> 68.7
  - CHAIR_i 12.3 -> 9.2 [8.6, 9.8], CHAIR_s 17.7 -> 14.0 [13.1, 15.0], at the same mean length (9.7 words): the stronger encoder hallucinates a quarter fewer objects without shorter captions.
  - Validation loss caption 2.3385 -> 2.3062, VQA 1.2998 -> 1.2720.
- Rule outcome: CIDEr +6.2 >= 5.0 and VQA not lower, so ViT-L/14. The reference run continues coco_ViT-L-14_lora8_lr1e-3_s0 (its first quarter epoch). Not started; waiting for Aryan's go-ahead and the stopping rule.
- Still needed for ViT-L/14: VizWiz features (7,750 images, ~6-7 min) before the zero-shot check.

## Step 6b: reference run, seed 0 (2 Oct)

- scripts/07_reference_run.py + reference_run.command: each start trains one more epoch through 03_train.py (or finishes a paused one), then scores the new epoch_NN.pt on Karpathy val with every metric; results/reference/<run>.md tabulates all epochs. One epoch at a time gives the same weights as one long run (constant learning rate after a warm-up counted in steps; optimiser, scheduler, random state and data order restored; tested bit-identical offline and on the pilot continuation).
- Epoch budget (2 Oct, Aryan): 3 epochs, fixed in advance, replacing the proposed stopping rule; the checkpoint is the epoch with the highest validation CIDEr.
- coco_ViT-L-14_lora8_lr1e-3_s0 (continues the encoder-check pilot), Karpathy val, beam 3:

| Epochs | CIDEr | VQA | BLEU-4 | SPICE | CLIPScore | CHAIR_i | CHAIR_s | Words | Val loss cap / VQA | Train h | Train Wh |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 93.2 | 49.5 | 27.2 | 17.6 | 68.7 | 9.2 | 14.0 | 9.7 | 2.306 / 1.272 | 0.58 | 10.5 |
| 1 | 106.1 | 54.7 | 32.4 | 19.1 | 70.9 | 7.9 | 11.8 | 9.2 | 2.140 / 1.126 | 2.25 | 44.2 |
| 2 | 109.2 | 57.4 | 32.6 | 19.9 | 72.1 | 6.7 | 9.9 | 9.8 | 2.081 / 1.075 | 2.20 | 46.2 |
| 3 | 110.5 | 57.7 | 33.4 | 19.9 | 72.4 | 6.5 | 10.0 | 9.5 | 2.065 / 1.070 | 2.18 | 46.9 |

  (Epoch 1's time and energy include the pilot's 4,428 steps, two sessions; train h and Wh are per epoch.)
- Selected: epoch_02.pt (epoch 3). Gains were levelling off (+1.3 CIDEr, +0.3 VQA in epoch 3 vs +3.1 / +2.7 in epoch 2), and VQA training loss (1.041) fell below validation loss (1.070) in epoch 3, the first sign of overfitting on that head.
- Seed 0 training: 6.63 h, 137.3 Wh (CPU + GPU + DRAM, incl. idle; ~100 g CO2e at 727 g/kWh). Speed 134-145 samples/s; dips to ~90 when the Mac was in other use.
- Karpathy test, epoch_02.pt, beam 3 (95 % intervals):
  - Captions: BLEU-4 33.5 [32.8, 34.2], CIDEr 111.8 [109.8, 113.7], SPICE 20.0 [19.8, 20.3], CLIPScore 72.4 [72.1, 72.7], CHAIR_i 6.5 [5.9, 7.0], CHAIR_s 9.8 [8.9, 10.6], 9.5 words.
  - VQA (26,280 questions): 57.9 [57.2, 58.6]; yes/no 76.5, number 40.6, other 48.0. VQA-CE (7,801): 28.2 [27.2, 29.2].
  - ClipCap on the same test split (Mokady et al.): MLP + fine-tuned GPT-2 BLEU-4 32.2, CIDEr 108.4, SPICE 20.1; frozen GPT-2 + transformer mapper BLEU-4 33.5, CIDEr 113.1, SPICE 21.1. Not like for like: ClipCap uses ViT-B/32 and trains captioning only.
- Seeds 1 and 2: not run for now (Aryan, 3 Oct); see Decisions.

## Step 6c: learning-rate cooldown, new reference model (9-10 Dec)

- Why (agreed with Aryan, 9 Dec): after 3 epochs both validation losses were still falling and no score had dropped, but the gains were small at the constant rate of 1e-3. Plan: continue the run for 2 epochs with the learning rate decaying linearly from 1e-3 to 0, as a separate run, judged on Karpathy val only (test untouched). Stop rule per epoch: a validation loss rises or a val score drops -> keep the 3-epoch model.
- Code: 03_train.py `--schedule cooldown --decay-from-epoch K` (constant up to epoch K, then linear to 0 at --epochs), `--branch-from RUN` (start from RUN's last.pt, which must be a finished constant-rate run of exactly K epochs with the same settings; RUN is only read), `--stop-after-epoch N` (one epoch per start), `--dry-run`. 07_reference_run.py `--cooldown-to N` and scripts/cooldown.command; results/reference/<run>_cooldown5.md compares each epoch with epoch 3. Checks before training: the cooldown factor equals the constant one up to step 53,130, 0.5 at 70,840 and 0 at 88,550; a dry run branched at step 53,130 with lr 1e-3; branching with another learning rate or from the wrong epoch is refused; the reference summary regenerates byte for byte. Commit 6e4212f.
- Runs (Aryan): epoch 4 on 9 Dec 16:49-19:04, epoch 5 on 10 Dec 02:20-04:33; one session each, counters live, AC power, ~145 samples/s. Run coco_ViT-L-14_lora8_lr1e-3_s0_cooldown5 (epoch_03.pt, epoch_04.pt). Karpathy val, beam 3:

| Epochs | lr | CIDEr | VQA | BLEU-4 | SPICE | CHAIR_i | CHAIR_s | Words | Val loss cap / VQA | Train loss cap / VQA | Train h | Train Wh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 1e-3 | 110.5 | 57.7 | 33.4 | 19.9 | 6.5 | 10.0 | 9.5 | 2.0649 / 1.0703 | 2.1348 / 1.0412 | 2.18 | 46.9 |
| 4 | 1e-3 -> 5e-4 | 113.6 | 60.5 | 34.5 | 20.6 | 6.1 | 9.1 | 9.6 | 2.0287 / 1.0338 | 2.1010 / 0.9761 | 2.18 | 48.1 |
| 5 | 5e-4 -> 0 | 115.6 | 61.2 | 34.9 | 20.9 | 5.8 | 8.8 | 9.7 | 2.0057 / 1.0232 | 2.0566 / 0.8827 | 2.18 | 48.3 |

  - Epoch 5: CIDEr 115.6 [113.6, 117.5], VQA 61.2 [60.6, 61.9], CLIPScore 73.0; +5.1 CIDEr and +3.5 VQA over epoch 3. Every validation loss fell and every score rose in both epochs, so the stop rule never applied.
  - The VQA train-validation gap widened (0.029, 0.058, 0.140 nats at epochs 3, 4, 5): no overfitting by the rule, but more VQA epochs would likely start it. The learning rate has reached 0, so the run is complete.
  - With a constant rate, epoch 3 had added +1.3 CIDEr; the two decaying epochs added +5.1. The schedule, not the number of epochs, held the 3-epoch model back.
  - Training of the 5-epoch model: 10.99 h, 233.7 Wh incl. idle (230.9 above idle), against 6.63 h and 137.3 Wh for the 3-epoch model.
- Decision (Aryan, 10 Dec): the 5-epoch model (cooldown5/epoch_04.pt, selected on val) replaces the 3-epoch model as the reference model for steps 7-11, VizWiz, the T4 measurement and the paper. Its Karpathy test evaluation happens once, in step 8's accuracy run.
- Reference switch (10 Dec): greenvl/paths.py REFERENCE_RUN / REFERENCE_CHECKPOINT; scripts 08-14 and colab/make_bundle.py take their defaults from it (--run / --checkpoint still override). The 3-epoch model's results stay under results/*/coco_ViT-L-14_lora8_lr1e-3_s0/epoch_02. 13_baseline.py: the reference's training cost follows a branched run back to its first epochs; cost windows measured next to another reference model are moved to energy_ref_<run>_<checkpoint>.jsonl (with a copy of their summary) before measuring again; summary.json names its reference. Checked on a copy: archive, re-run detection, and the summary's 5-epoch reference training (233.7 Wh, 10.99 h); the four decoder precisions of the new checkpoint load.
- Downstream re-run, unattended (Aryan, 10 Dec: overnight, Colab excluded): scripts/15_downstream.py + downstream.command run 09 (accuracy, ~40 min), 08 (FP32 cost, ~25 min), 10 (configuration cost, ~1 h 50 min), 13 (baseline cost next to the new FP32, ~20 min), 11 (analysis, ~55 min; then frontiers incl. idle), 12 (VizWiz, ~25 min) with one password and one powermetrics keeper. A failed step skips the steps that need its output; the others continue. The analysis leaves the CNN-LSTM baseline out unless its summary names the current reference. Status in results/downstream/. Simulated with stand-in steps: order, arguments, failure, pause. 12_vizwiz.py's configurations are the 3-epoch model's frontier configurations; check against the new frontiers afterwards.

## Steps 7-10, VizWiz and T4 for the 5-epoch model (10 Dec)

- Run (Aryan, 15_downstream.py, 10 Dec 05:22-09:20 IST, one session): all 7 steps done (accuracy 43 min, FP32 cost 21, configuration cost 110, baseline cost 12, analysis 32, frontiers incl. idle 0.1, VizWiz 19). The Mac was offline: Hugging Face Hub lookups were retried and fell back to the local cache, outside the measured windows. Idle 0.05-0.10 W in every repetition; no window flagged or retried. Results under results/*/coco_ViT-L-14_lora8_lr1e-3_s0_cooldown5/epoch_04*.
- Karpathy test (this model's one test evaluation), beam 3; 3-epoch model in brackets: CIDEr 115.2 [113.2, 117.3] (111.8), BLEU-4 34.4 (33.5), SPICE 20.7 (20.0), CLIPScore 73.0 (72.4), CHAIR_i 5.7 [5.2, 6.2] (6.5), CHAIR_s 8.5 (9.8), 9.7 words (9.5); VQA 61.1 [60.4, 61.7] (57.9), yes/no 80.0, number 43.5, other 51.1; VQA-CE 32.1 (28.2).
- Configurations (accuracy.md): every precision configuration within 0.5 CIDEr and 0.4 VQA of FP32 (3-epoch model: NF4 decoder -1.6 CIDEr). Greedy 111.4 (-3.8; CHAIR_i 6.9), beam 5 114.4 (CHAIR_i 5.4).
- FP32 cost (step 7, batch 1, 5 repetitions): 1.701 ± 0.010 J per caption above idle (1.711 incl.), 1.137 ± 0.003 per answer; encoder 0.955 J; caption decoding 0.746 J (3-epoch model 0.710: 9.7 vs 9.5 words, 15.09 vs 13.6 GFLOPs); outputs 100 % identical to the batch-64 evaluation.
- Configuration cost (step 8, 3 repetitions): FP32 1.751 / 1.169 J above idle (+3 % vs step 7, another session). Ratio to FP32 per caption / answer, incl. idle: Both FP16 0.79 / 0.76, Encoder FP16 0.87 / 0.80, Decoder FP16 0.92 / 0.96, Encoder NF4 0.99 / 0.98, Decoder NF4 1.44 / 1.07, Both NF4 1.42 / 1.05, Encoder INT8 1.83 / 2.23, Decoder INT8 1.85 / 1.31, Both INT8 2.69 / 2.55; greedy 0.89, beam 5 1.10. Same ranking as for the 3-epoch model.
- Baseline cost next to the new FP32 (13_baseline.py, 3 repetitions; the windows next to the 3-epoch model are kept as energy_ref_coco_ViT-L-14_lora8_lr1e-3_s0_epoch_02.jsonl): Show and Tell 0.163 ± 0.002 J per caption above idle against FP32's 1.710 in the same session, 0.095x (3-epoch cross-check 0.0949); 27 vs 161 ms.
- Mac frontiers (above idle; incl. idle the same): CIDEr, SPICE and CHAIR_i vs energy: Show and Tell + Both FP16; latency: Show and Tell, FP32 greedy, Both FP16; size and memory: Show and Tell + Both NF4. Both INT8 left the size and memory frontiers: its +0.7 CIDEr over Both NF4 is not significant. VQA: energy and latency Both FP16; size Both NF4 + Both FP16.
- RQ2: grounding of hallucinated vs correctly mentioned object words -0.94 [-1.19, -0.70] nats (3-epoch -0.81). Against FP32, hallucinated-word grounding changes only for Encoder INT8, -0.16 [-0.30, -0.02] (1 of 11 comparisons).
- RQ3: ΔR negative for 8 of the 9 precision configurations; mean -0.0023 [-0.0060, +0.0015]; Wilcoxon W = 5, p = 0.039 (3-epoch model: +0.0007, p = 0.50). No configuration's interval excludes zero; largest |ΔR| 0.007. The direction agrees with H3, the size is negligible, and the 9 configurations share components, so the test's independence assumption holds only approximately. Answer grounding is lower than FP32's for Decoder INT8 / NF4 and Both INT8 / NF4 (-0.012 to -0.022).
- Batch check (Mac): batch 1 vs batch 64 within ±1.0 CIDEr and ±1.3 VQA (Both INT8 answers -1.28) on the 500-item subset.
- VizWiz (7,542 images): FP32 CIDEr 33.7 [32.7, 34.6] (3-epoch 31.1); vs FP32: Both FP16 +0.1, FP32 greedy -0.5 [-1.1, +0.0], Both NF4 +0.3, Both INT8 -0.2, every interval includes zero. 12_vizwiz.py now labels each configuration by this model's Mac frontiers (Both FP16: energy / latency; Both INT8: on no frontier, kept as the 3-epoch model's size-frontier configuration); summary regenerated, numbers unchanged.
- Colab T4 (Aryan, 10 Dec 13:01-15:10 IST). colab/make_bundle.py writes DL_NLP Project/colab/<run>_<checkpoint>/ (bundle 279 MiB, notebook); the notebook takes the model and the results label (epoch_04_t4) from the bundle and uses the Drive folder greenvl_t4_5epoch, so the October results in greenvl_t4 are untouched. Bundle checked unpacked: 950 images, 22 batch-64 output files, the checkpoint loads. Tesla T4, driver 580.82, torch 2.14.1+cu130, transformers 5.17.0, bitsandbytes 0.50.2, peft 0.21.0. 78 windows, none suspect; idle 28.2-29.4 W (October 33 W). FP32 4.09 J per caption above idle (11.62 incl.), 2.69 / 5.65 per answer. Ratio to FP32 incl. idle, caption / answer: Both FP16 0.67 / 0.43, Encoder FP16 0.73 / 0.45, Both NF4 0.87 / 0.63, Both INT8 1.58 / 1.14, Decoder INT8 1.60 / 1.23 (October 0.66, 0.71, 0.88, 1.65, 1.65 for captions). Frontiers incl. idle: energy Both FP16; latency Encoder FP16 (captions), Encoder FP16 + Both FP16 (answers); size and memory Both NF4. Above idle, the caption energy frontier is Both INT8, Both NF4 and Both FP16, which cannot be separated (INT8 / NF4 above-idle sd 0.13-0.16 J). Batch check, T4 batch 1 vs Mac batch 64 on the 500-item subset: +2.3 to -0.9 CIDEr (Decoder INT8 +2.33, Both NF4 +1.83) and within ±0.6 VQA (October ±1 / ±0.4); the T4's outputs score higher, so the Mac's accuracy axis understates the T4 slightly if at all. Files: results/variants/<run>/epoch_04_t4/, results/analysis/<run>/epoch_04/frontiers_t4*.md and batch_check_t4.md; Aryan's Drive download is kept in DL_NLP Project/colab/<run>_epoch_04/results with the run's notebook (output_colab_t4.ipynb).
- Demo (14_demo.py through its API, 10 Dec; no password, so live energy GPU only): loads the 5-epoch model. FP32 and Both FP16 both caption "A giraffe eating grass in a field." and answer "giraffe"; the averages column shows the new step-8 values (1.75 J, CIDEr 115.2, VQA 61.1).

## Step 7: inference cost of the reference model (3 Oct)

- Code:
  - greenvl/inference.py: the deployed pipeline at batch 1. Image file -> CLIPImageProcessor -> CLIPVisionModelWithProjection (ViT-L/14) -> mapping network -> GPT-2 generate, with decoding exactly as in 05_evaluate. It also gives model size per component (parameters + buffers as stored; tied weights once) and FLOPs (torch FlopCounterMode on the CPU, fp32, 3 images).
  - scripts/08_measure_inference.py + inference.command (password once; Ctrl+C pauses; reopening skips finished passes). `--summary-only` rebuilds summary.md from measurements.jsonl.
- Protocol (methodology §8):
  - Items: 500 Karpathy test images for captions; 500 test questions on 500 distinct images for answers. Both are drawn with seed 0 (results/inference/subset_test_500.json). The file cache is warmed first, so disk reads stay out of the measurement.
  - Each pass: load the model, run 10 unmeasured items, measure 60 s idle, then two measured phases. The first encodes all 500 images; the second generates all 500 captions or answers. The encoder/decoding split is therefore measured, not estimated.
  - Repetitions: 5, with the task order shuffled per repetition.
  - Energy: CPU + GPU + DRAM from IOReport, with sudo powermetrics running. Above idle = total - idle W x phase time.
  - Agreement: the first repetition's outputs are compared with 05_evaluate's batched outputs.
- Disturbed idle window: in VQA repetition 2 (index 1), the idle window read 2.2 W (CPU 122 J in 60 s; macOS background jobs). That is ~10x the other windows, and it pulled the pass's above-idle figure down to 0.99 J.
  - The record was moved to excluded.jsonl with its reason, and the pass was re-run (3 Oct 15:28: idle 0.10 W, 1.124 J).
  - Since then, an idle window is re-measured (up to 3 attempts, lowest kept) if it reads above 1 W before any clean window exists, or later above max(3 x the session's median clean idle, median + 0.5 W).
  - The top CPU processes are recorded during idle and after each pass.
- Results: Karpathy test, FP32, batch 1, captions beam 3, answers greedy; mean ± sd over 5 repetitions (results/inference/coco_ViT-L-14_lora8_lr1e-3_s0/epoch_02/summary.md):

| | Caption | Answer |
|---|---|---|
| J per item above idle | 1.667 ± 0.018 | 1.134 ± 0.006 |
| J per item incl. idle | 1.702 ± 0.011 | 1.149 ± 0.014 |
| Encoder / decoding, J above idle | 0.957 (57 %) / 0.710 | 0.955 (84 %) / 0.179 |
| CPU / GPU / DRAM, J incl. idle | 0.269 / 1.134 / 0.299 (16 / 67 / 18 %) | 0.104 / 0.913 / 0.132 (9 / 79 / 11 %) |
| Latency median / p95, ms | 162 / 181 | 74 / 84 |
| Encode / decode median, ms | 53 / 110 | 53 / 22 |
| GFLOPs encoder / decoding | 155.5 / 13.6 | 155.5 / 4.14 |
| g CO2e per 1,000 items (727 g/kWh, incl. idle) | 0.34 | 0.23 |
| Agreement with 05_evaluate | 100 % | 100 % |

- Fixed across tasks: size 1,761 MiB (encoder 1,160, mapping network 124, decoder 478 incl. both adapter sets). Peak Metal memory 2.09 GB; peak process RSS 1.18 GB. Idle 0.06-0.47 W.
- Conditions: AC power, High Power mode (pmset powermode 2), macOS 27.0.1, torch 2.14.0.
- Repeatability: the sd is 1.1 % of the mean for captions and 0.5 % for answers.
- Findings:
  - The encoder dominates: 57 % of the energy per caption and 84 % per answer. Step 8's encoder precision variants are the larger lever. Step 1 found INT8 and NF4 layers slower than fp16 on MPS, so the low-bit variants may save memory and size without saving energy.
  - FLOPs mispredict energy. The encoder is 92 % of a caption's FLOPs but 57 % of its energy. Decoding costs 52 mJ per GFLOP (captions) and 43 mJ per GFLOP (answers), against 6.2 for the encoder: batch-1 autoregressive decoding is bound by kernel launches and memory, not arithmetic. CPU + DRAM are 61 % of decoding energy but 13 % of encoding energy. This supports measuring energy rather than reporting FLOPs (methodology §8).
  - Batch 1 vs batch 64: the batch-1 encoder (0.957 J, ~19 images/s) costs about the same per image as feature caching at batch 64 (0.912 J, 23.8 images/s, incl. JPEG decoding). ViT-L/14 already fills the M4 Pro's GPU at batch 1, which bears on whether a batch-32 measurement adds anything (Differences item 1).
  - The energy boundary is SoC + DRAM. Display, SSD, fans and adapter losses are excluded, so wall-plug energy is higher.

## Step 8: inference configurations (3 Oct)

- Design (agreed with Aryan, 3 Oct):
  - 11 configurations of the trained model, one factor at a time, nothing crossed: FP16, INT8 or NF4 on the encoder, the decoder or both (9, captions at beam 3), and FP32 captions with greedy and beam 5 (2). FP32 with beam 3 is the reference.
  - The mapping network goes with the decoder: it exists only to feed GPT-2 and is a fifth of the decoder side (124 of 602 MiB). The LoRA adapters stay unmerged in FP16, so one decoder serves both tasks.
  - Accuracy: every configuration on the full Karpathy test split, as in step 6b (scripts/09_evaluate_variants.py).
  - Energy (scripts/10_measure_variants.py), per repetition: one 60 s idle window (re-measured if disturbed), then 26 windows in a shuffled order. There are 4 encoder windows, one per encoder precision, on the 1,000 step-7 subset images, and 22 decoding windows, one per configuration and task, each fed by the embeddings of its own encoder precision. A 20 s rest precedes each window.
  - A configuration's J per caption (answer) = its encoder window's J per image + its decoding window's J per item. Step 7 summed the same two phases, measured as separate windows. Latency is summed per item the same way.
  - Repetitions: 3 (Aryan, 3 Oct). Each repetition contains FP32, so every configuration is also given relative to the FP32 of its own repetition. Repetitions 4-5 can be added later, on another day, with `--repeats 5`.
  - Why not one step-7 pass per configuration and task (22 passes)? That would measure the FP32 encoder in 10 of the 22 passes and spend 22 min per repetition on idle windows, which change the result by ~2 %. The component design measures the same quantities in ~30 instead of ~55 min per repetition.
  - Deviation from methodology §8: idle is measured once per repetition instead of before each run, and the cool-down between windows is 20 s.
- Code:
  - greenvl/precision.py: configurations, conversion (FP16 cast; INT8 / NF4 through bitsandbytes on linear layers, the rest FP16, GPT-2's tied output layer FP16), loading of the encoder and decoder at a precision, and quantization scales for the size count.
  - greenvl/measure.py: helpers shared by the step-7 and step-8 harnesses (moved out of 08_measure_inference.py; 08's summary is identical after the move).
  - greenvl/model.py: the mapping network's input is cast to the decoder's compute dtype (no change at FP32).
  - 02_extract_features.py --precision writes features/<encoder>_<precision>/.
  - 05_evaluate.py --precision writes <checkpoint>_<configuration>_<split>_...; FP32 names are unchanged.
  - 09_evaluate_variants.py + variants_accuracy.command, 10_measure_variants.py + variants_energy.command.
- Probe on the Mac (3 Oct, 8 test images, MPS, batch 1):

| Precision | Decoder side MiB (mapper + GPT-2 + adapters) | ms per caption (beam 3) | Encoder MiB | ms per image | Cosine to FP32 features |
|---|---|---|---|---|---|
| FP32 | 602 | 104 | 1,160 | 53 | 1.000 |
| FP16 | 301 | 92 | 580 | 48 | 1.000 |
| INT8 | 189 | 298 | 291 | 230 | 0.995 (mean) |
| NF4 | 135 | 102 | 151 | 60 | 0.986 (mean) |

  - Quantized layers: 50 on the decoder side (GPT-2's 48 + the mapper's 2), 145 in the encoder (ViT-L/14's 144 + the projection).
  - Captions identical to FP32 on those 8 images: FP16 7, INT8 5, NF4 3. Answers to 8 questions: identical at every precision.
  - GPU memory held by tensors, encoder and decoder loaded together: FP32 1,764 MB, dec_fp16 1,462, dec_nf4 1,297, enc_fp16 1,185, both_nf4 288 (each within 3 MB of the model size).
- Observations for the analysis:
  - INT8 runs 3-4x slower than FP32 here. bitsandbytes has no Metal kernel for LLM.int8, so it runs as PyTorch operations. NF4 uses a Metal kernel that bitsandbytes downloads from the Hugging Face Hub on first use (kernels-community/bitsandbytes-mps, through the `kernels` package; cached afterwards), so it runs at about FP32 speed. INT8 will likely cost more energy than FP32, as step 1's layer timings suggested.
  - LLM.int8 chooses its outlier columns per batch. INT8 outputs at batch 64 (the accuracy evaluation) and at batch 1 (the cost measurement) can therefore differ: the probe's batch-1 and batch-8 INT8 captions differed. The energy summary reports how often batch-1 outputs match the evaluation's.
  - Memory: the Metal driver allocates in large chunks (both_nf4: 288 MB in tensors, 1,096 MB driver total), and converting on the CPU leaves freed heap inside the process. The tables therefore report GPU memory held by tensors; the driver total and resident memory are in memory.json.
  - Counter glitch: one 10 s NF4 extraction window in a smoke test read 0 J on every counter, while two re-runs read 46 J. 10_measure_variants.py now measures a window again (up to 3 attempts, recorded) when its GPU counter reads 0 J, or CPU / DRAM read 0 J while powermetrics is running.
- Smoke tests (3 Oct; outputs deleted afterwards):
  - 02 --precision nf4 / int8 on 64 images.
  - 05 --precision dec_int8 on 20 images. For both_nf4 it stops with the right missing-features message.
  - 10 with 8 items, 1 repetition, GPU-only energy: all 26 windows, the summary and the agreement column work; a second run added only repetition 2.
  - 08 --summary-only gives an identical summary after the refactor.
- Runs (Aryan, 3 Oct): accuracy 17:35-18:33 (variants_accuracy.command), energy 18:41-20:31 (variants_energy.command, 3 repetitions). Code committed as c97a964.
- Results (results/variants/coco_ViT-L-14_lora8_lr1e-3_s0/epoch_02/: accuracy.md, energy.md, summary.md). Accuracy on Karpathy test (95 % intervals in accuracy.md); cost at batch 1, J per item incl. idle, mean of 3 repetitions; "x FP32" = ratio to the FP32 of the same repetition:

| Configuration | CIDEr | CHAIR_i | VQA | J/caption | x FP32 | J/answer | x FP32 | ms/caption | Size MiB |
|---|---|---|---|---|---|---|---|---|---|
| fp32 | 111.8 | 6.5 | 57.9 | 1.813 | 1.00 | 1.191 | 1.00 | 168 | 1,761 |
| enc_fp16 | 111.7 | 6.5 | 57.9 | 1.535 | 0.85 | 0.938 | 0.79 | 162 | 1,182 |
| enc_int8 | 111.7 | 6.3 | 57.8 | 3.271 | 1.80 | 2.679 | 2.25 | 340 | 894 |
| enc_nf4 | 111.4 | 6.4 | 57.7 | 1.771 | 0.98 | 1.157 | 0.97 | 172 | 753 |
| dec_fp16 | 111.8 | 6.4 | 57.9 | 1.622 | 0.89 | 1.147 | 0.96 | 152 | 1,460 |
| dec_int8 | 111.6 | 6.4 | 57.8 | 3.297 | 1.82 | 1.577 | 1.32 | 368 | 1,349 |
| dec_nf4 | 110.2 | 6.8 | 57.5 | 2.535 | 1.40 | 1.274 | 1.07 | 162 | 1,294 |
| both_fp16 | 111.7 | 6.5 | 57.9 | 1.374 | 0.76 | 0.896 | 0.75 | 148 | 881 |
| both_int8 | 112.1 | 6.5 | 57.8 | 4.782 | 2.64 | 3.068 | 2.58 | 540 | 481 |
| both_nf4 | 110.3 | 6.6 | 57.2 | 2.485 | 1.37 | 1.241 | 1.04 | 166 | 286 |
| fp32, greedy | 106.1 | 7.5 | - | 1.585 | 0.87 | - | - | 130 | 1,761 |
| fp32, beam 5 | 110.8 | 6.0 | - | 1.937 | 1.07 | - | - | 180 | 1,761 |

- Accuracy:
  - FP16 and INT8, on either part or both, leave every metric within 0.4 points of FP32. NF4 on the decoder is the only precision change with a visible drop: CIDEr -1.6 (dec_nf4) and -1.5 (both_nf4), VQA -0.4 and -0.7, CHAIR_i +0.3 and +0.1. These are still inside FP32's own intervals; paired tests come in the analysis step.
  - Decoding matters more than precision. Greedy: CIDEr -5.7, CHAIR_i 7.5 vs 6.5, CHAIR_s 11.6 vs 9.8, at the same caption length (9.5 words), so greedy hallucinates more without writing shorter captions. Beam 5: CIDEr -1.0, CHAIR_i 6.0.
  - Retention: delta R between -0.004 and +0.008 for all 9 precision configurations. VQA and captioning keep their accuracy in the same proportion, mainly because precision barely changes either. RQ3's test will therefore mostly report no differential effect.
- Cost:
  - FP16 is the only precision that saves energy on the M4 Pro. On both parts it uses 0.76x the energy per caption and 0.75x per answer, is 12 % faster per caption, and is half the size, with no accuracy change. On CIDEr vs energy it dominates every other configuration; FP32's 0.1 CIDEr edge is within noise.
  - INT8 costs 1.3-2.6x FP32's energy (1.8-2.6x per caption) and is 2-3x slower per caption: encoder 2.47x, decoding 2.84x per caption. It has no Metal kernel and runs as PyTorch operations.
  - NF4 costs the same as FP32 in the encoder (0.97x) but 1.9x in decoding (1.524 vs 0.801 J per caption) at the same speed. The GPU draws more power per token, dequantizing the weights at every step.
  - Low-bit precision saves size and memory, not energy: both_nf4 286 MiB (16 % of FP32), both_int8 481 MiB. On a size (memory) axis INT8 and NF4 are on the frontier; on the energy axis they are dominated by FP16. This matches Table 2's "energy, conditionally".
  - Batch size: at batch 64 (test feature extraction, step 8a, incl. JPEG decoding) the NF4 encoder used 0.79 J per image against FP32's 1.04 (-23 %) and FP16's 0.87; at batch 1 NF4 saved 3 % and FP16 25 %. The energy effect of low-bit quantization depends on batch size (methodology §8 cites this). The figures come from different sessions, so they are indicative only.
  - The CPU + DRAM share of energy rises with INT8 and NF4 decoding (INT8 captions: CPU 25 %).
- Agreement of batch-1 outputs with the batch-64 evaluation: FP32, enc_fp16 and enc_nf4 100 %; FP16 decoder 94-95 % (captions) / 99 % (answers); NF4 decoder 92-95 % / 99 %; INT8 72-85 % / 96-98 %. Numerics differ slightly with batch size (and LLM.int8 outliers per batch), so the batch-64 accuracy describes the batch-1 deployment only approximately for decoder variants. The analysis step can score the 500 batch-1 captions against the batch-64 ones on the same images to bound this.
- Measurement quality: 78 windows, no suspect counter readings, idle 0.039 / 0.065 / 0.076 W, AC power, High Power mode. Spotlight indexing ran after 3 windows; those differed from the same window in the other repetitions by -0.2 % to +2.3 %. The largest repetition-to-repetition deviation of any window is 8 % (short decoding windows); configuration totals vary by ≤2 % (sd).
- Between sessions: FP32 used 1.813 J per caption and 1.191 per answer here, against 1.702 and 1.149 in step 7 (+6.5 %, +3.7%; encoder +4.7 %, caption decoding +13 %) at the same speed, so the chip drew more power on this run. This is the reason the configurations are compared with the FP32 of their own repetition; absolute joules carry a session uncertainty of several percent.
- Open (Aryan's call): the platform contingency in Decisions (re-measure the precision configurations on a Colab T4 if INT8 / NF4 come out dominated on the Mac) is now triggered on the energy axis.

## Step 10: analysis (3 Oct)

- Plan agreed with Aryan (3 Oct): frontiers (RQ1), hallucination (RQ2), retention (RQ3), attribution maps, and a batch-1 vs batch-64 check; the T4 measurement is deferred and can be added as a second platform (`--platform`).
- Dominance rule (Aryan, 3 Oct), replacing §9's seed-based rule (one seed only): a dominates b if it is not worse on either axis and better on at least one. An accuracy difference counts when the paired 95 % bootstrap interval of the difference excludes zero: both configurations are scored on the same 1,000 resamples of the test images. A cost difference counts when it exceeds the pooled sd over the repetitions (energy, latency), or 1 % (size, memory). Energy is per item above idle (§8's E_out).
- Per-image scores: CIDEr recomputed from the saved captions (checked against the evaluation's values), CHAIR per image with the same object rules (checked against CHAIR's own extraction), SPICE rerun once per configuration, VQA per image from the saved per-question accuracy.
- Grounding score: Ī = mean visual prefix of 10,000 training images (seed 0). These are FP32 features, passed through each configuration's own mapping network, so Ī is the same "average image" for every encoder precision. Each configuration scores its own captions and answers at its own precision. Object words that span several tokens are summed over their tokens; answers are summed over their tokens, without the end token.
- Summary ratios: accuracy per joule. §9 also lists VQA accuracy per GFLOP, but FLOP counts do not change with precision, so that ratio cannot separate the precision configurations; it is not reported.
- Attribution maps, a deviation from §9: §9 cites gradient-based maps (Grad-CAM). On 3 Oct, Grad-CAM at the last, 4th-last and 8th-last block, gradient x activation, and Chefer et al.'s gradient-weighted attention relevance were tried; all concentrate on 3-4 isolated background patches. These are high-norm tokens (~10x the median norm, e.g. the wall above a microwave) that CLIP ViT-L/14 uses to store global information (Darcet et al., "Vision Transformers Need Registers", ICLR 2024); gradients follow them, not the objects. Occlusion (grey out a 28 x 28 px window at every 14 px step; drop in the word's log-probability) highlights the objects: for example, "yellow" points at the liquid in a cup and "oven" at the microwave. Occlusion is used for the figure; attribution_methods.png shows Grad-CAM vs occlusion with the high-norm tokens marked. Each map is printed with its scale, because confident words barely change when a region is hidden ("oranges": 0.02 nats).
- Code: greenvl/analysis.py (object mentions with spans, teacher-forced log-probabilities, mean prefix, paired bootstrap), scripts/11_analysis.py + analysis.command. VARIANTS moved to greenvl/precision.py (shared with 09). Figures use the dataviz reference palette: FP32 in ink, then FP16 / INT8 / NF4 in blue / orange / aqua (validated all-pairs on white). Marker shape shows the target (encoder ▲, decoder ▼, both ●; greedy ◆, beam 5 ✚); hollow = dominated.
- Smoke test (200 images, no SPICE): every part runs, 1.6 min.
- Full run: 3 Oct 21:10-21:42 (32 min), no warnings. CIDEr recomputed per image matched the evaluation for all 12 configurations; CHAIR object extraction matched for every caption. Rerunning the frontier part reproduced its report byte for byte.
- Results (results/analysis/coco_ViT-L-14_lora8_lr1e-3_s0/epoch_02/; figures/ has PDF + PNG):
  - RQ1 frontiers (frontiers_m4pro.md):
    - Against energy, FP16 on both parts is the only non-dominated configuration for CIDEr, SPICE, CHAIR_i and VQA accuracy. FP32 is dominated by Encoder FP16, Encoder NF4, Decoder FP16 and Both FP16 (cheaper, accuracy not significantly worse).
    - Against latency: FP32 greedy (130 ms, CIDEr 106.1) and Both FP16 (148 ms).
    - Against size and memory: Both NF4 (286 MiB, CIDEr 110.3) and Both INT8 (481 MiB, 112.1); the same two for VQA.
    - Accuracy per joule: Both FP16 81.8 CIDEr/J and 64.9 VQA points/J, against FP32's 62.0 and 48.8 (+32 %, +33 %).
    - The rule is not transitive: beam 5 has the lowest CHAIR_i (6.0) but is dominated by Encoder NF4 on CHAIR_i vs energy, because their paired difference (−0.4) is not significant while Encoder NF4 is cheaper.
  - RQ2 hallucination (rq2.md):
    - Hallucinated object words are less grounded than correctly mentioned ones in every configuration. FP32: g 3.53 vs 4.34 nats, difference −0.81 [−1.05, −0.57]. The difference ranges from −0.69 (beam 5) to −1.05 (greedy), and all 12 intervals exclude zero, which supports the language-prior mechanism in H2.
    - Hallucinated words still have g well above zero (≈3.5 nats; only 6-8 % at or below 0), so most hallucinations are image-driven confusions rather than pure prior. Example: "bench" for the rock a woman sits on, whose occlusion map points at the rock.
    - Reduced precision does not change grounding: the hallucinated-word g differs from FP32 by −0.08 to +0.10, all intervals including zero. H2's prediction, that compression increases prior-driven hallucination, is not borne out here, because precision changes neither CHAIR nor grounding.
    - Decoding does change hallucination. Greedy has CHAIR_i 7.5 and the largest grounding gap (−1.05); in the 9-10-word bin its CHAIR_s is 11.5 % vs 8.3 % for beam 3, so this is not a length effect. Beam 5 is lowest (CHAIR_i 6.0).
    - Hallucination rises with caption length in every configuration: CHAIR_i 5.4-7.3 below 11 words, 8.2-10.0 at 11 or more.
  - RQ3 retention (rq3.md):
    - ΔR runs from −0.004 to +0.008, every interval includes zero. Mean ΔR +0.0007 [−0.0034, +0.0047]; Wilcoxon signed-rank W = 16, p = 0.50 (n = 9). No differential effect.
    - Only the NF4 decoder lowers either head significantly: Decoder NF4 R_cap 0.986 [0.977, 0.994], R_vqa 0.994 [0.990, 0.998]; Both NF4 R_cap 0.987, R_vqa 0.989.
    - Answer grounding falls slightly with the low-bit decoders (Both NF4 −0.031 [−0.043, −0.020] nats on a mean of 1.57; Decoder NF4 −0.023; INT8 decoders −0.011 to −0.013): significant but small.
    - Yes/no answers are barely grounded (g 0.34 nats) against 2.66 for "other" answers. Wrong answers average a higher g than correct ones (1.80 vs 1.39) because correct answers are mostly yes/no, a composition effect.
  - Batch check (batch_check.md): FP32, Encoder FP16 and Encoder NF4 give identical outputs at batch 1 and 64. For the decoder variants, CIDEr on the 500-image subset differs between batch 1 and 64 by −2.7 (Both INT8, 72 % identical captions) to +0.4, and VQA by −0.2 to +0.7. These differences are within the subset's noise (its CIDEr interval is about ±4), but Both INT8 should carry the caveat.
  - Attribution (attribution_1/2, attribution_methods):
    - Occlusion highlights the subject for well-grounded words: the baby's face, the boy for "boy" and "baseball bat", the woman's face, the rock for the hallucinated "bench".
    - The hallucinated "table" and "fork" on a close-up plate depend on no region (max drop ≤ 0.05 nats), consistent with RQ2.
    - "tie" draws on the face and glasses rather than the barely visible tie (1.01 nats), suggesting context-driven object words.
    - Words the model is certain of ("people", "man": ≤ 0.01 nats) have flat maps.
    - All 8 images have 2-3 tokens at 8-11x the median norm in the last block's input.

## Step 10b: VizWiz zero-shot (4-5 Oct)

- Plan agreed with Aryan (4 Oct): captions only, nothing trained, for FP32 (reference) and the step-10 frontier configurations: Both FP16 (energy frontier), FP32 greedy (latency frontier), Both NF4 and Both INT8 (size and memory frontiers). The methodology's "reference configuration and the configurations that reach the frontier".
- Code: scripts/12_vizwiz.py + vizwiz.command (no password: extraction energy is not part of the study). 05_evaluate.py gained `--data vizwiz` (VizWiz val only, `--split val`; captions only; file stems `<checkpoint>_<config>_vizwiz_val_<decoding>`). 12 extracts the VizWiz val features at each encoder precision needed, scores each configuration with 05 (BLEU-4, CIDEr, SPICE, CLIPScore; no CHAIR), and writes summary.md/json with the Karpathy test values beside each configuration and the CIDEr difference to FP32 on VizWiz as a paired bootstrap interval (PTB-tokenised per-image CIDEr, 1,000 shared resamples), plus a figure of six images (seed 0) with the FP32 caption and two references.
- Images: 7,542 of the 7,750 val images keep at least one reference after the precanned and rejected captions are removed (step 2).
- Smoke test (4 Oct, FP32, first 100 images): CIDEr 25.8 [20.9, 31.7]; summary and figure code checked on that output. The FP32 VizWiz features (7,750 images, 351 s, 22.1 img/s, 1.07 J/image above idle) and the CLIPScore scorer's VizWiz embeddings were extracted in full and reused.
- Run (Aryan, 5 Oct 19:30-20:13 IST, 43 min; features at FP16, NF4, INT8, then the five configurations). Results (results/vizwiz/coco_ViT-L-14_lora8_lr1e-3_s0/epoch_02/summary.md), 7,542 images, beam 3 unless named; Karpathy test in brackets:

| Configuration | Why | CIDEr [95 % CI] | BLEU-4 | SPICE | CLIPScore | Words | CIDEr vs FP32 (paired) |
|---|---|---|---|---|---|---|---|
| FP32 | reference | 31.1 [30.1, 32.0] (111.8) | 13.4 (33.5) | 7.9 (20.0) | 59.1 (72.4) | 9.7 | - |
| Both FP16 | energy frontier | 31.1 [30.2, 32.1] (111.7) | 13.4 (33.4) | 7.9 (20.0) | 59.1 (72.4) | 9.7 | +0.0 [-0.1, +0.2] |
| FP32 greedy | latency frontier | 30.8 [29.9, 31.7] (106.1) | 12.9 (31.1) | 7.9 (19.4) | 59.8 (72.9) | 9.6 | -0.3 [-0.8, +0.3] |
| Both NF4 | size / memory frontier | 31.1 [30.1, 31.9] (110.3) | 13.4 (33.0) | 7.9 (19.9) | 59.2 (72.3) | 9.7 | -0.0 [-0.5, +0.5] |
| Both INT8 | size / memory frontier | 31.0 [30.0, 31.9] (112.1) | 13.4 (33.5) | 7.9 (20.1) | 59.0 (72.3) | 9.7 | -0.1 [-0.5, +0.3] |

- Findings:
  - Zero-shot on photos taken by blind users, CIDEr falls from 111.8 to 31.1 (BLEU-4 33.5 -> 13.4, SPICE 20.0 -> 7.9, CLIPScore 72.4 -> 59.1) at the same caption length. The COCO benchmark overstates usefulness for the assistive case by a wide margin, as the methodology anticipated.
  - No frontier configuration differs from FP32 on VizWiz: every paired CIDEr interval includes zero. The precision results carry over to the harder images unchanged. Greedy's COCO loss (-5.7 CIDEr) does not appear on VizWiz (-0.3 [-0.8, +0.3]), and greedy again has the higher CLIPScore (59.8 vs 59.1; 72.9 vs 72.4 on COCO).
  - The six example images (figures/vizwiz_examples, seed 0) show the typical failures: text on objects is not read (a can of chicken and mushrooms becomes "a piece of food"), close-ups of hands become "a person wearing a blue shirt", and colours and objects are guessed ("orange juice" for a white container). Blur is sometimes named ("a blurry picture of a computer screen").

## Step 10c: word-level test (24 Dec)

- Question: Both NF4 leaves CHAIR_i unchanged but changes 59 % of the captions. Which objects change, why, and is it specific to quantization? An object counts once per caption (first mention); FP32 names 7,452, of which 439 are wrong.
- Code: greenvl/wordlevel.py, scripts/16_word_level.py, word_level.command (a check on 32 images, then the full run; no password). The rules for reading the result stand at the top of the script and were fixed before the run; their thresholds are a choice.
- Parts:
  - scores: every token of the 12 settings' saved captions under the FP32 model: margin over the best other token, and log-probability with the image, with the mean prefix (step 10) and with 4 other test images that hold none of the same objects.
  - samples: 50 captions per image from the FP32 model at temperature 1. Confidence in an object = the share that names it.
  - noise: captions (beam 3, batch 64) of the FP16 model with the NF4-rounded weights, and with Gaussian noise of the NF4 error's size, in the 195 layers NF4 quantizes (145 encoder, 50 decoder side).
  - repeats: all 5,000 test images at batch 1, image file to caption, for FP32, Both FP16, Both INT8 and Both NF4.
- Run (Aryan, 24 Dec 13:28-16:03 IST, 155 min). Checks: FP32 at batch 1 and batch 64 gives the same 5,000 captions; the image contribution of FP32's object words agrees with step 10 (4.43 correct, 3.49 hallucinated); the NF4-rounded weights in FP16 arithmetic give 92.0 % of Both NF4's captions word for word. Objects and changes recounted with separate code (identical); the regressions repeated in statsmodels (confidence explains 82 % instead of 80 %).
- What changes: Both NF4 drops 39.4 [34.7, 44.1] % of the wrong objects FP32 names and 5.9 [5.4, 6.5] % of the right ones. 590 objects leave (29 % wrong) and 573 come in (31 % wrong), so the rate stays the same.
- Numerical noise: objects dropped by changing only the batch size (64 to 1), against those dropped by the precision at batch 1: Both NF4 37 against 593, Both INT8 247 against 293, Both FP16 32 against 30. Only NF4's changes are clearly more than numerical noise (LLM.int8 picks its outlier columns per batch, step 8). CHAIR_i at batch 1: FP32 5.71, Both FP16 5.76, Both INT8 5.70, Both NF4 5.74 (batch 64: 5.71, 5.73, 5.62, 5.74).
- Confidence: under Both NF4 the odds of being dropped are 10.3 times as high for wrong objects as for right ones; 5.2 times once word position, caption length, order and object frequency are allowed for; 1.4 [1.1, 1.8] times once confidence is added. Confidence explains 80 [69, 96] % of the gap (log odds). The explained share still grows with the number of samples used (58 % with 5, 74 % with 20, 82 % with 50; statsmodels version), so part of the rest is probably error in the measure. The image contribution adds nothing after that (AUROC for the dropped objects +0.001 [-0.001, +0.002]).
- Random noise: the 3 seeds at the NF4 error's size drop 34.7 % of the wrong and 5.8 % of the right objects on average. Log odds ratio, NF4 minus noise: 0.18 [-0.03, 0.40], just inside the +/- 0.41 set beforehand. No evidence that the pattern is specific to quantization; a small NF4-specific part is not excluded.
- Telling wrong objects from right ones (AUROC, 0.5 = chance): share of the 50 sampled captions 0.935 [0.926, 0.944] (0.91 with 10), word position 0.789, log-probability 0.742, margin 0.685, image contribution 0.567 [0.545, 0.588] against the mean prefix and 0.636 [0.611, 0.661] against other images. The grounding score of step 10 differs between the two groups on average but hardly tells a single wrong object from a right one.
- Limits: one model, one training seed, 3 noise seeds.
- Not in git: tokens_*.npz (21 MB, rebuilt by `--parts scores`) and the 32-image check folder.

## Second platform: Colab T4 (prepared 6 Oct)

- Aryan (6 Oct): run the T4 measurement now, alongside the baseline run on the Mac. Scope: inference cost only, the same 12 configurations and design as step 8 (10_measure_variants.py, 3 repetitions, 500 + 500 items, batch 1), on a free-tier Colab T4. Accuracy is not re-evaluated: the T4 frontier uses the Mac's full-test accuracy, and the batch check scores the T4's batch-1 outputs on the 500-item subset against it.
- Energy: NVML board energy counter, GPU only (Colab exposes no CPU or DRAM counters), so the T4 frontier stands alone and is not put on an axis with the Mac's SoC + DRAM figures. The energy summary now names the boundary per platform.
- Code changes for CUDA: memory per configuration from torch.cuda (allocated; reserved as the allocator total) where the Mac uses Metal's figures; the first idle window's "disturbed" threshold is per platform (Mac 1 W, T4 40 W: the board idles at ~10 W); the session record adds the GPU, driver, power limit and clocks (nvidia-smi) and the host CPU; 11_analysis.py keeps the Mac-only CNN-LSTM point off other platforms' frontiers and writes batch_check_<platform>.md. The Mac's step-10 energy.md is byte-identical after the changes.
- colab/make_bundle.py packs the code, the run's config and epoch_02.pt, the 500- and 8-item subsets, their 950 distinct images and the Mac's batch-64 test outputs (for the agreement column): 279 MiB. Unpacked and checked on the Mac (every image present, all 20 reference-output files found, checkpoint loads). colab/colab_t4.ipynb: GPU check, Drive mount, unpack, libraries (the Mac's versions except PyTorch), energy-counter and INT8/NF4 layer checks, an 8-item smoke test (deleted afterwards), the measurement, the results. Results go to Drive after every window, so a disconnect loses at most one window.
- Not tested on a CUDA GPU before the run (none available to Claude); the notebook's checks and smoke test are the first CUDA run.
- Run (Aryan, 6 Oct ~11:20-13:46 UTC, free-tier T4, Python 3.13; torchao removed): smoke test then 3 repetitions, complete. Results in My Drive/greenvl_t4/results/variants/coco_ViT-L-14_lora8_lr1e-3_s0/epoch_02_t4/ (energy.md, energy.json, energy.jsonl, memory.json); to be copied to the Mac.
- T4 results (batch 1, J per item, GPU board only; vs FP32 = incl. idle, same repetition):

| Configuration | Caption J above idle | Caption J incl. idle | vs FP32 | Answer J above idle | vs FP32 | ms/caption | Same as Mac b64 (caption) |
|---|---|---|---|---|---|---|---|
| FP32 | 4.301 | 12.937 | 1.00 | 2.702 | 1.00 | 254 | 100 % |
| Encoder FP16 | 2.414 | 9.227 | 0.71 | 0.871 | 0.43 | 197 | 99.2 % |
| Encoder INT8 | 2.541 | 12.781 | 0.99 | 0.944 | 0.99 | 304 | 85.4 % |
| Encoder NF4 | 2.640 | 10.351 | 0.80 | 1.099 | 0.60 | 226 | 99.4 % |
| Decoder FP16 | 3.367 | 12.078 | 0.93 | 2.615 | 0.99 | 257 | 91.8 % |
| Decoder INT8 | 3.204 | 21.279 | 1.65 | 2.637 | 1.27 | 534 | 76.8 % |
| Decoder NF4 | 3.401 | 14.063 | 1.09 | 2.587 | 1.03 | 316 | 90.4 % |
| Both FP16 | 1.508 | 8.510 | 0.66 | 0.796 | 0.42 | 204 | 92.4 % |
| Both INT8 | 1.543 +/- 0.477 | 21.388 | 1.65 | 0.847 | 1.24 | 588 | 71.6 % |
| Both NF4 | 1.767 | 11.376 | 0.88 | 0.985 | 0.63 | 283 | 90.0 % |
| FP32 greedy | 3.376 | 11.007 | 0.85 | - | - | 226 | 100 % |
| FP32 beam 5 | 6.187 | 14.866 | 1.15 | - | - | 256 | 100 % |

  - Idle with the models loaded is ~33 W (inferred from incl. minus above idle and the latencies; the GPU stays in its performance state while a CUDA context is open), so at batch 1 about two thirds of the T4's energy per item is idle draw. The two bases rank configurations differently: above idle, INT8 and NF4 save energy against FP32 (both INT8 1.54 J and both NF4 1.77 J vs 4.30 J); incl. idle, INT8 costs 1.65x because it is 2-2.3x slower. Both FP16 is the cheapest on either basis (0.35x above idle, 0.66x incl. idle) and the fastest after the FP16 encoder.
  - Against the Mac: the sign of the low-bit effect differs by platform. On the M4 Pro, NF4 on both parts costs 1.37x FP32 and INT8 2.64x (incl. idle, SoC + DRAM); on the T4, NF4 costs 0.88x and INT8 1.65x incl. idle, and both are cheaper than FP32 above idle. This is the platform dependence the original H1 predicted.
  - Absolute level: the T4 uses 12.9 J per FP32 caption incl. idle (4.3 above idle) against the M4 Pro's 1.8, with a different boundary (T4: GPU board only, no host CPU or DRAM; Mac: SoC + DRAM).
  - Memory (torch.cuda, encoder + decoder loaded): within 10 MB of the model size, as on the Mac (FP32 1,772 MB, both NF4 298 MB).
  - Batch-1 outputs vs the Mac's batch-64: FP32 and encoder-only FP16/NF4 99-100 %, FP16/NF4 decoders 90-92 %, INT8 72-85 % (captions); answers 96-100 %.
- Session record: Tesla T4, driver 580.82, 70 W limit, PyTorch 2.11 (CUDA 13.0), bitsandbytes 0.50.2, transformers 5.17; host 2-vCPU Xeon 2.0 GHz. One session, no disconnect; 78 windows, none suspect or retried; idle 33.2 / 32.7 / 32.9 W (never disturbed).
- Copied from Drive to results/variants/<run>/epoch_02_t4/ (6 Oct). Analysis (11_analysis.py, new `--energy-basis incl`; frontiers_t4.md, frontiers_t4_inclidle.md, batch_check_t4.md, figures *_t4*):
  - Above idle: energy frontier = Both FP16 + Both INT8 for CIDEr, SPICE, CHAIR_i and VQA (Both INT8 1.54 +/- 0.48 J is not separable from Both FP16's 1.51 within the sd); FP32 is dominated by seven configurations. Incl. idle: Both FP16 alone; Both INT8 and Decoder INT8 are the most expensive (21.3-21.4 J).
  - INT8 decoding windows on the T4 draw ~34 W against 33 W idle: the GPU is nearly idle while LLM.int8 runs at batch 1, so above-idle INT8 energy is the small difference of two large numbers (a 0.5 W error in idle moves it by ~0.24 J per caption) and its sd is large (Both INT8 decoding 0.50 / 0.67 / 1.29 J per caption over the three repetitions). Incl. idle is the robust basis for the slow configurations.
  - Latency frontier: Encoder FP16 (197 ms) for captions; Encoder FP16 + Both FP16 for answers. Size and memory frontiers as on the Mac (Both NF4, Both INT8).
  - Batch check: the T4's batch-1 outputs score within +/-1 CIDEr and +/-0.4 VQA of the Mac's batch-64 outputs on the 500-item subset for every configuration, so the Mac's full-test accuracy is a fair accuracy axis for the T4 frontier.
  - Mac, incl. idle (frontiers_m4pro_inclidle.md): same conclusions as above idle (energy frontier Both FP16; latency FP32 greedy + Both FP16; size/memory Both NF4 + Both INT8).
- First smoke test on Colab (6 Oct, Python 3.13): the memory check failed while peft built the adapters: Colab ships torchao 0.10, and peft 0.21 raises ImportError for torchao < 0.16 even though torchao is not used. Fix: `pip uninstall -y torchao` in the install cell (notebook updated).

- Report text (10 Oct): for an NVML run, energy.md no longer prints the CPU/GPU/DRAM split (the board is the only counter) or a CO2e at the Indian grid factor (the data centre's grid and PUE are unknown), and it names the CUDA allocator instead of the Metal driver. `10_measure_variants.py --label epoch_02_t4 --summary-only` rewrote energy.md and energy.json from energy.jsonl; no measurement, the numbers are unchanged, and the Mac's energy.md regenerates byte for byte.

## Step 9: CNN-LSTM baseline (code 5 Oct)

- Design (proposed 4 Oct, Aryan: "work on the pending tasks"; settings fixed in advance, learning-rate check only if the result is clearly below published re-implementations):
  - Encoder: torchvision ResNet-50, IMAGENET1K_V2 weights, frozen, classifier removed: one 2,048-d average-pooled vector per image. Preprocessing: torchvision's for these weights (resize 232, centre crop 224, ImageNet normalisation). FP32 only.
  - Decoder: Show and Tell. Image vector -> linear 512 -> first LSTM input; then <bos> and the words. One-layer LSTM, 512 units, embeddings 512, dropout 0.5 on inputs and outputs.
  - Words: the evaluation's PTB tokenisation of the training captions (pycocoevalcap), so generated words are in the form the references are scored in; words seen >= 5 times in the training captions; captions cut at 16 words; <unk> is never generated.
  - Training: all 5 captions per training image (566,747 pairs) per epoch, shuffled (seed 0 x 1000 + epoch), batch 128, teacher forcing, cross-entropy, Adam 5e-4 x 0.8 every 3 epochs, gradient norm clipped at 1.0 (as for the main model), 20 epochs. Validation CIDEr after every epoch on the 5,000 Karpathy val images with beam 3 (the main model's selection rule); best epoch kept (best.pt), last.pt for resume at epoch boundaries (a stopped epoch is repeated and counted once).
  - Beam search: written for the LSTM to mirror the Hugging Face beam search used for GPT-2 (2k candidates per step, an end token among the first k ends a hypothesis, score = summed log-probability / length, early stopping when k hypotheses have ended); k = 1 is greedy.
  - Evaluation: Karpathy test, beam 3, scored by the same code as 05_evaluate.py (caption_scores, CLIPScore with the disjoint scorer, CHAIR with the cached ground truth). No VQA.
  - Cost: per repetition 4 windows in random order (ResNet-50 encoding, LSTM decoding, and the FP32 reference's encoder and decoder windows), the 500 step-7 caption images, batch 1, 5 warm-up items, 20 s pause, idle once per repetition, suspect-reading retry (step 10's functions); 3 repetitions. The FP32 windows give a same-session reference and a check against step 10's FP32. Memory (ResNet-50 + LSTM loaded, 20 captions) in a fresh process; size as stored.
  - Training energy per epoch over the training steps (idle once per session); feature extraction energy through 02_extract_features.py's log, as for CLIP.
- Code: greenvl/showtell.py (encoder wrapper with the CLIP interface, so 02_extract_features.py, encode_image and the energy windows use it unchanged; vocabulary; model; beam search), greenvl/precision.py (load_encoder("ResNet-50")), greenvl/model.py (IMAGE_MODELS entry), scripts/13_baseline.py + baseline.command (one password; the steps reuse one powermetrics keeper), 11_analysis.py (the baseline as an extra point on the caption frontiers when its results exist: energy and latency as its ratio to the same-session FP32 per repetition times the step-10 FP32 value; size and memory absolute; `--no-baseline`).
- Offline tests (cloud, synthetic features and captions; ResNet weights unavailable there, so untrained weights for the encoder check): training learns (validation CIDEr rises), resume continues at the next epoch, test evaluation writes 05-format files, the summary runs against the real reference files (reference training 137.3 Wh in 6.63 h, ViT-L/14 COCO extraction 32.0 Wh, read from their logs); beam search at batch 1 equals batch 50, and k = 1 equals a hand-written greedy loop; the encoder wrapper returns 2,048-d embeddings and its preprocessing pickles for DataLoader workers; 11_analysis.py's frontier part ran on the real step-8 outputs plus a stand-in baseline.
- Smoke test (Aryan's go-ahead, 5 Oct 20:17-20:29 IST; no password, so GPU-only energy; 20,000 pairs, 2 epochs, 200 val and test images, 8 energy items, 1 repetition): every step ran. ResNet-50 features of COCO train at 276 images/s (411 s; val and test ~70 s each, start-up bound). Training ~46 steps/s on MPS with the smoke run's 2,070-word vocabulary. Batch-1 latency: ResNet-50 19 ms per image and LSTM beam 3 26 ms per caption, against 54 + 106 ms for the FP32 reference. The summary now warns when a part ran without live CPU and DRAM counters. Smoke outputs and the ResNet-50 features were deleted afterwards: the real run re-extracts the features with the password, so their energy includes CPU and DRAM like the CLIP extraction's. The PTB tokenisation of the training captions (results/baseline/coco_train_ptb.json) is kept.
- Real run (Aryan, 6 Oct 16:57-18:46 IST, password, 1 h 49 min): features 9 min (276 images/s; 0.101 J/image above idle with CPU + DRAM, against 0.058 GPU-only in the smoke test), training 20 epochs x 3.8 min, test evaluation 2 min, inference cost 3 repetitions. Vocabulary 10,102 words; 2.3 % of training captions cut at 16 words; <unk> 0.44 % of target words; 13.5 M trained parameters.
- Results (results/baseline/showtell_resnet50_s0/summary.md):
  - Validation CIDEr by epoch: 75.2, 82.5, 84.4, 84.9, 87.7, ... 91.4 at epochs 17 and 18 (best: epoch 18), 91.1 at epoch 19; gains under 1 point over the last 5 epochs.
  - Karpathy test, beam 3: CIDEr 93.1 [91.2, 94.9], BLEU-4 28.9, SPICE 17.9, CLIPScore 67.9, CHAIR_i 13.2 [12.5, 14.0], CHAIR_s 18.9, 9.9 words. Inside the 85-95 range agreed as the trigger, so no learning-rate check. Against the FP32 reference: CIDEr -18.7, and twice the object hallucination (CHAIR_i 13.2 vs 6.5, CHAIR_s 18.9 vs 9.8) at a similar length.
  - Inference cost (batch 1, 500 step-7 caption images, 3 repetitions, same session): 0.191 +/- 0.004 J per caption above idle (encoder 0.088, LSTM decoding 0.102) against FP32's 1.979 +/- 0.043: 0.096x above idle, 0.104x incl. idle. Latency 26 ms median (p95 29) against 160 ms. Size 141 MiB (ResNet-50 90 + LSTM decoder 52) against 1,761; GPU memory 142 MB against 1,764.
  - Training cost (incl. idle): 25.4 Wh in 1.27 h for 20 epochs (1.27-1.30 Wh per epoch) + 3.7 Wh feature extraction, against the reference's 137.3 Wh in 6.63 h + 32.0 Wh (17 % of the total).
- Measurement caveat: spotlightknowledged (macOS) ran at ~96 % of a core through the whole run, with WindowServer ~50 % and a Chrome renderer ~25-40 % (the Colab tab). Idle read 1.52-1.54 W in every repetition (step 10: 0.04-0.08 W) and was flagged "disturbed" three times per repetition (lowest kept); the training session's idle was 1.78 W, the extraction's 0.77 W. Effects: (1) this session's FP32 reference used 1.979 J above idle and 2.223 J incl. idle, against step 10's 1.803 and 1.813: the cross-session check fails beyond the sd (+10 % above idle), so absolute baseline joules from this session are not comparable with step 10's; (2) the frontier therefore uses the baseline's ratio to the same-session FP32 (0.0964 above idle) times step 10's FP32 (1.803 J), i.e. ~0.17 J, which is what 11_analysis.py was written to do; (3) ~2.3 Wh of the 25.4 Wh training figure is the background load (1.78 W x 1.27 h). The baseline is an order of magnitude cheaper than any configuration, so these effects cannot change its frontier position. Cross-check (Aryan, 6 Oct, finished 20:25 IST, quiet Mac: idle 0.146 / 0.087 / 0.052 W, no disturbed windows; mediaanalysisd ran briefly after two windows of repetition 2): Show and Tell 0.163 +/- 0.005 J per caption above idle (encoder 0.078, decoding 0.086), FP32 reference 1.722 +/- 0.048 J; ratio 0.095 above idle (0.0949), against 0.096 in the noisy session, so the ratio held to within 2 % under the background load while the absolute values moved by 15 %. FP32 here vs step 10: 1.722 vs 1.803 J above idle (-4.5 %), 1.737 vs 1.813 incl. idle; step 7 measured 1.667 / 1.702. Between-session drift of a few percent, as before, so the frontier keeps the ratio. Latency 27 ms vs 159 ms. results: energy.jsonl + summary.md (this session); energy_session1_background.jsonl + summary_session1_background.md kept.
- Mac frontiers with the baseline (11_analysis.py, frontiers_m4pro.md, frontiers_m4pro_inclidle.md; 3 Oct version in commit 564aa98; the 12 configurations' rows are unchanged): Show and Tell joins every caption frontier at the low-cost end: 93.1 CIDEr at 0.171 J (ratio x step-10 FP32) against Both FP16's 111.7 CIDEr at 1.365 J, so buying the last 18.6 CIDEr costs 8x the energy; also on the SPICE and CHAIR_i energy frontiers (its CHAIR_i is twice the others', but nothing cheaper exists), and on the latency (28 ms), size (141 MiB) and memory (142 MB) frontiers. CIDEr per joule 544 against Both FP16's 82. Incl. idle: same frontiers. Figure labels near the left edge now sit to the right of the point.
- Earlier plan: keep this session's data (renamed energy_session1_background.jsonl, summary_session1_background.md) and re-run the inference-cost step on a quiet Mac (Spotlight finished; Chrome closed) as the cross-check; training energy is reported both incl. and above idle (the summary now shows both, also for feature extraction), which removes the constant background without re-training.

## Step 11: demo (code 5 Oct)

- scripts/14_demo.py + demo.command (installs gradio once; password optional: without it, GPU energy only). Local Gradio page: image upload or six Karpathy test examples; configuration (all 10 precision configurations), caption decoding (greedy, beam 3, beam 5), optional question, optional CNN-LSTM caption when the baseline is trained.
- Per request: latency and energy (one counter window around the encoder, the caption and the answer each; incl. idle and above the idle power measured for 10 s at start-up), next to the step-10 averages (latency median, J above idle, g CO2e per 1,000) and the step-8 test accuracy of that configuration. One request at a time (the energy windows must not overlap). Parts are loaded on first use and warmed up on a blank image, so the measured request excludes loading.
- Interface tested in the cloud with a stand-in model (Gradio 6.29): layout, the API endpoint and the cost table.
- Tested on the Mac (6 Oct, Gradio 6.29.1 installed into the env; no core package changed; no password, so live energy GPU only), through the API with a Karpathy test image (COCO_val2014_000000001448, giraffe): FP32 beam 3 "A giraffe is eating grass in a field." / answer "giraffe" / CNN-LSTM "a giraffe is standing in a field of grass"; Both FP16 loaded on first use (5 s) and gave the same caption; Both NF4 greedy "A giraffe is standing in the grass eating grass.". Live figures per request (GPU only) e.g. FP32 caption 235 ms, 1.08 J above idle; CNN-LSTM 27 ms, 0.10 J. The averages column is now labelled "Measured average" (step 10, and the baseline's own run).

## Paper (5-10 Oct)

- Research_Paper.tex: Methodology rewritten to the study as run (previous version kept as Research Paper/previous/Research_Paper_21Sep.tex; project doc claude/research-paper.tex updated): RQ1 and H1 without the platform clause; ViT-L/14 and the encoder rule; LoRA r8 / alpha 8, trained parameters; learning-rate protocol, 3-epoch budget, one seed; CNN-LSTM baseline settings; experimental design = precision x target and decoding on the one trained model (Table 5, workflow figure); metrics with the CLIPScore scorer and CHAIR ground truth named; measurement on the M4 Pro with the counters, the component windows and Eq. for E_out; dominance by paired bootstrap; occlusion instead of Grad-CAM; batch check; threats to validity; new subsection "Departures from the planned design" (one platform, one trained configuration, one seed and fixed epochs, energy measurement, dominance criterion, attribution). Introduction contribution (iii) updated. New references: AdamW, Adam, LLM.int8(), Zeiler & Fergus, Darcet et al. Compiles without warnings (17 pages).
- 6-7 Oct, Methodology additions: the T4 as an exploratory second platform (NVML, GPU board only; no CO2e; accuracy not re-evaluated), energy including idle as a sensitivity analysis added after the T4's idle draw was seen, departures (a) and (g).
- 6-7 Oct, new sections: Results (4.1 reference and baseline, with the published ClipCap and BUTD figures; 4.2 RQ1; 4.3 RQ2 with an occlusion figure; 4.4 RQ3; 4.5 VizWiz; 4.6 T4 and batch size), Discussion, Conclusion, Abstract. Verdicts: H1 supported in part (on the M4 Pro low-bit raises energy, but FP16 on both parts alone forms the energy frontier); H2 and H3 not supported. Figures are copied to Research Paper/figures/; their built-in titles are cut off in LaTeX (trim), the captions carry the text.
- Numbers computed for the paper from saved results, read-only, nothing re-run: paired CIDEr, CHAIR_i and CHAIR_s differences for every configuration (cache/per_image_n5000.npz, the analysis's 1,000 resamples); paired VQA-CE differences (saved per-question answers); T4 ratios and mean board power per window (energy.jsonl); GFLOPs from step 7.
- 7 Oct read-through: Introduction states the findings; occlusion maps, FLOPs and the published SCST results added where the Methodology promised them; cross-section numbers made consistent. 31 pages, compiles without warnings. Earlier versions in Research Paper/previous/ (21Sep, 5Oct, 7Oct_pre_readthrough).
- Project docs: claude/research-paper.tex synced; claude/methodology.md replaced by the final Methodology (10 Oct).
- Open: author lines on the title page (commented out); the course's format requirements (page or word limits) are not known.

## Step 1 results

Hardware: Apple M4 Pro, 8P + 4E CPU cores, 16-core GPU, 24 GB unified memory, macOS 27.0, on AC power. Python 3.11.16.

- MPS: fp32, fp16, bf16 and bf16 autocast all run.
- bitsandbytes 0.50.2 NF4 and INT8 run on MPS and CPU, as raw layers and through transformers' BitsAndBytesConfig for GPT-2. On MPS a single 768x3072 layer at batch 64: fp16 0.33 ms, NF4 0.43 ms, INT8 0.84 ms (low-bit is slower than fp16 here).
- GPT-2 footprint through transformers: NF4 191 MB, INT8 232 MB (embedding / LM head unquantized, fp32 here). Load non-quantized parts in fp16 for the precision factor and report size per component.
- Training throughput (batch 64, 24 text tokens + 10 prefix), fp32 / bf16 autocast, samples/s: GPT-2 LoRA r8 169 / 171; frozen 180 / 180; full fine-tuning 127 / 129; GPT-2 medium LoRA r8 65 / 67; GPT-2 medium forward only 154 / 160. Energy per sample from that run (0.116 J fp32, 0.101 J bf16 for LoRA r8) is probably GPU only; see "Energy counters".
- Encoder throughput, fp32 / fp16, images/s: ViT-B/32 414 / 534; ViT-B/16 117 / 144; ViT-L/14 27 / 33. Real extraction of Flickr8k with ViT-B/32 including JPEG decoding: 107 images/s.
- Grid estimate, full data (1 epoch = 566,747 caption pairs + as many VQA samples, 10 epochs as a planning figure): ~564 h (~23.5 days) with 3 seeds for every configuration, ~256 h (~10.7 days) with 3 seeds for the reference only; roughly halves at 5 epochs. Excludes the focused grid, Flickr8k development runs and the CNN-LSTM.

## Energy counters

- 27 Sep check (00b_energy_check.py with sudo powermetrics running alongside): all components reported (CPU, GPU, GPU SRAM, ANE, DRAM); within ~3-4 % of powermetrics under CPU load (6.00 vs 5.75 W) and GPU load (26.06 vs 25.29 W); IOReport's CPU channel ~0.2 W higher in every window; idle ~0.28-0.32 W incl. DRAM; DRAM 2.9 W under GPU load (powermetrics' combined figure excludes DRAM). The first window read 38.8 W where powermetrics read 0.07 W.
- 29 Sep, first real runs (no powermetrics): CPU, DRAM, GPU SRAM and ANE read exactly 0 J over 60-75 s windows; only the GPU counter advanced (15 W training, 6.5 W feature extraction, idle 0.002 W). Most likely the CPU and DRAM counters only advance while powermetrics (or another privileged sampler) is running, and the 38.8 W first window was stale energy released when powermetrics started. The 29 Sep warm-up-window fix addressed the wrong cause.
- Confirmed 29 Sep (00b_energy_check.py without powermetrics): CPU and DRAM 0 J in every window, including a 10 s CPU load; GPU 25.7 W under GPU load, as before.
- Fix (29 Sep): EnergyMeter starts `sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 500` in the background (output discarded) and discards one settling window. A root shell wrapper stops powermetrics when the Python process exits, even if Python is killed (tested). Needs cached sudo credentials: run `sudo -v` shortly before any script that measures energy; without them the meter warns and records GPU only. Windows where CPU or DRAM does not advance are flagged ("stale_counters"). powermetrics' own CPU use is inside the measured SoC energy; it is present at idle as well, so idle subtraction removes it.
- Energy logged so far (ViT-B/32 Flickr8k extraction, smoke run, f8k_lr1e-4 epoch 0) is GPU only.

## Step status

| Step | Status |
|---|---|
| 1 Environment + benchmark | done 27 Sep |
| 1b Energy counter check | CPU/DRAM counters need powermetrics running (confirmed 29 Sep); EnergyMeter keeps it running; working in the resumed run |
| 2 Splits and eval subsets | done; rerun 29 Sep after dropping the subset; all counts match datasets.md |
| 3 CLIP feature caching (02_extract_features.py) | ViT-B/32 Flickr8k and COCO done (30 Sep); ViT-L/14 COCO done (2 Oct); ViT-L/14 VizWiz val at FP32/FP16/INT8/NF4 done (4-5 Oct); ViT-B/16 no longer needed |
| 4 Data pipeline + training script | f8k_lr1e-4 finished 3 epochs 29 Sep (val loss 2.393); memory stable after fixed-shape batches |
| 4b Learning-rate selection (04_select_lr.py) | done 30 Sep: LoRA and frozen 1e-3, full fine-tuning 3e-4 (results/lr_selection/summary.md) |
| 5 Decoding + evaluation (BLEU-4, CIDEr, SPICE, CLIPScore, CHAIR, VQA acc, VQA-CE) | done 30 Sep; each metric checked against its reference implementation; pilot scored on val and test (results/eval/) |
| 6 Reference configuration | encoder check 2 Oct: ViT-L/14; seed 0 done 2 Oct (3 epochs, selected epoch 3: test CIDEr 111.8, VQA 57.9, CHAIR_i 6.5); seeds 1-2 deferred (3 Oct) |
| 6c Learning-rate cooldown | done 10 Dec: 2 more epochs, lr 1e-3 -> 0; val CIDEr 115.6, VQA 61.2 (epoch 3: 110.5, 57.7); this 5-epoch model is the reference from 10 Dec (greenvl/paths.py) |
| 7-10, VizWiz, T4, demo for the 5-epoch model | done 10 Dec (15_downstream.py overnight; Colab T4): test CIDEr 115.2, VQA 61.1, CHAIR_i 5.7; energy frontier Both FP16 on both platforms; RQ3 now Wilcoxon p = 0.039 with negligible ΔR; paper to follow |
| 7 Energy measurement harness | done 3 Oct: reference model FP32, 1.70 J per caption, 1.15 J per answer incl. idle; encoder 57 % / 84 % of it (results/inference/) |
| 8 Inference-side sweep (precision x target, decoding) on the trained model | done 3 Oct: 11 configurations, accuracy on Karpathy test, cost in 3 repetitions; FP16 on both parts saves 24-25 % energy at unchanged accuracy, INT8 and NF4 cost more energy than FP32 on the M4 Pro (results/variants/) |
| 8b Second platform (Colab T4) | done 6 Oct: inference cost of the 12 configurations on a free-tier T4, GPU board energy (NVML); exploratory (results/variants/<run>/epoch_02_t4/, frontiers_t4*.md) |
| 9 CNN-LSTM baseline | done 6 Oct: test CIDEr 93.1, CHAIR_i 13.2; 0.095x FP32's energy per caption (quiet-Mac cross-check); 29 Wh training incl. extraction; on every caption frontier at the low-cost end (results/baseline/, frontiers_m4pro.md) |
| 10 Analysis (frontiers, grounding score, retention ratios, attribution maps) | done 3 Oct (results/analysis/): energy frontier = FP16 on both parts; hallucinated words less grounded (−0.81 nats) but unaffected by precision; ΔR ≈ 0 (Wilcoxon p = 0.50) |
| 10b VizWiz zero-shot | done 5 Oct (results/vizwiz/) |
| 10c Word-level test | done 24 Dec (results/word_level/): NF4 swaps low-confidence objects at an unchanged hallucination rate; confidence explains 80 % of why wrong objects are dropped more often than right ones; random weight noise of the same size does nearly the same; INT8's changes are hardly larger than those of the batch size alone |
| 11 Gradio demo | done 6 Oct: tested on the Mac through its API (scripts/demo.command) |
| 12 Paper | Results, Discussion, Conclusion and Abstract drafted 6-7 Oct, read-through 7 Oct; 31 pages (Research Paper/Research_Paper.tex, outside this repo) |

## Step 2 outputs (Datasets/processed/)

COCO Karpathy 113,287 / 5,000 / 5,000 images, 566,747 training caption pairs, 25,010 reference captions each for val and test. Flickr8k 6,000 / 1,000 / 1,000 (30,000 pairs). VQA v2 train 443,757 questions on 82,783 images, 22,531 distinct answers; eval 26,280 (Karpathy test) and 26,729 (Karpathy val). VQA-CE 7,801 on test. VizWiz val 7,750 images; 5,167 precanned and 964 rejected captions removed; 208 images left without references. Images to encode per encoder: 139,037.

## Libraries

torch 2.14.0, torchvision 0.29.0, transformers 5.17.0, peft 0.21.0, accelerate 1.15.0, bitsandbytes 0.50.2, kernels 0.17.1, zeus-apple-silicon 1.1.0, pycocoevalcap 1.2, pycocotools 2.0.11 (Implementation/requirements.lock.txt).
