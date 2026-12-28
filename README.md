# An AI-Based Vision-Language System for Image Captioning and Visual Question Answering

Code for a unified captioning + VQA model (frozen CLIP encoder, ClipCap mapping network, GPT-2 with one LoRA adapter set per task) and its accuracy-energy trade-offs (Green AI). The Python package is `greenvl` (Green AI, vision-language). Data is read from `../Datasets`; set `GREENVL_DATA` to use another location.

## Layout

```
greenvl/        package: paths, device selection, energy counters, model
scripts/        numbered steps, run in order
results/        reports and measurements (created on first run)
../Datasets/processed/   splits and evaluation subsets built by step 2
../Datasets/features/    cached CLIP features (step 3)
```

## Platform

Training and measurement run on one MacBook Pro (M4 Pro), on its GPU through PyTorch's MPS backend. Code selects the device through `greenvl/device.py`, so the same scripts run on a CUDA GPU (for example a Colab T4) or CPU with `--device`. Energy comes from the platform's counters (`greenvl/energy.py`): IOReport on Apple Silicon, NVML on NVIDIA.

## Steps

| Step | Script | Status |
|---|---|---|
| 1 | `setup_env.sh`, `scripts/00_check_env.py`: environment, capability checks, throughput and grid-cost estimate | done 27 Sep (`results/env/`) |
| 1b | `scripts/00b_energy_check.py`: energy counters per component, idle vs CPU vs GPU load, optional powermetrics cross-check | done 27 Sep; counters agree with powermetrics within ~3-4 % under load; first window after start-up discarded |
| 2 | `scripts/01_build_splits.py`: Karpathy splits, reference files, VQA / VQA-CE / VizWiz subsets | done 29 Sep; all counts checked |
| 3 | `scripts/02_extract_features.py`: CLIP embeddings for the three encoders (139,037 images each), with time and energy | ViT-B/32 Flickr8k and COCO done 30 Sep; ViT-L/14 COCO done 2 Oct; ViT-L/14 VizWiz val at FP32, FP16, INT8 and NF4 done 4-5 Oct; ResNet-50 COCO (baseline) done 6 Oct |
| 4 | `greenvl/data.py`, `scripts/03_train.py`: tokenisation, one-task-per-batch mixing, training with resumable checkpoints, validation loss and energy per epoch | f8k_lr1e-4 done 29 Sep (3 epochs) |
| 4b | `scripts/04_select_lr.py`: learning-rate selection (Flickr8k LoRA sweep, full fine-tuning check, COCO + VQA pilot), rules fixed in advance | done 30 Sep: LoRA and frozen 1e-3, full fine-tuning 3e-4 (`results/lr_selection/summary.md`) |
| 5 | `greenvl/decode.py`, `greenvl/metrics.py`, `greenvl/chair.py`, `greenvl/vqa_metrics.py`, `scripts/05_evaluate.py`: decoding (greedy, beam 3, beam 5) and evaluation: BLEU-4, CIDEr, SPICE, CLIPScore, CHAIR, VQA accuracy, VQA-CE, each with a 95 % bootstrap interval | done 30 Sep; checked on the 1e-3 pilot (`results/eval/`) |
| 6 | `scripts/06_encoder_check.py`, `scripts/07_reference_run.py`: encoder check (ViT-L/14 vs ViT-B/32, quarter-epoch pilots, rule fixed in advance), then the reference run on COCO + VQA v2 | encoder check done 2 Oct: ViT-L/14 (`results/encoder_check/summary.md`); seed 0 done 2 Oct, 3 epochs (`results/reference/`); seeds 1-2 deferred |
| 6c | `scripts/07_reference_run.py --cooldown-to 5`: two more epochs with the learning rate falling to zero | done 10 Dec: val CIDEr 115.6 and VQA accuracy 61.2, against 110.5 and 57.7 after 3 epochs. This 5-epoch model (run `..._cooldown5`, checkpoint `epoch_04`) is the reference from then on (`greenvl/paths.py`) |
| 7 | `greenvl/inference.py`, `scripts/08_measure_inference.py`: energy, latency, memory, size and FLOPs per caption and per answer at batch 1 (idle subtraction, 5 repetitions, randomised order) | done 3 Oct for the reference model, FP32 (`results/inference/`) |
| 8 | `greenvl/precision.py`, `scripts/09_evaluate_variants.py`, `scripts/10_measure_variants.py`: inference-side sweep on the trained model, precision (FP16, INT8, NF4 on encoder, decoder, both) and caption decoding (greedy, beam 3, beam 5); accuracy on Karpathy test, cost measured component by component. Training-side factors dropped on 2 Oct (one trained configuration) | done 3 Oct (`results/variants/<run>/epoch_02/summary.md`) |
| 9 | `greenvl/showtell.py`, `scripts/13_baseline.py`: CNN-LSTM baseline (Show and Tell over frozen ResNet-50 features): features, training with validation CIDEr per epoch, Karpathy test evaluation, inference cost next to the FP32 reference | done 6 Oct: test CIDEr 93.1, 0.095x FP32's energy per caption (`results/baseline/showtell_resnet50_s0/summary.md`) |
| 10 | `greenvl/analysis.py`, `scripts/11_analysis.py`: frontiers with paired-bootstrap dominance (RQ1), CHAIR by length and grounding score (RQ2), retention ratios and Wilcoxon test (RQ3), occlusion maps, batch-1 vs batch-64 check | done 3 Oct (`results/analysis/<run>/epoch_02/`) |
| 10b | `scripts/12_vizwiz.py`: VizWiz-Captions val zero-shot, FP32 and the step-10 frontier configurations | run 5 Oct (`results/vizwiz/<run>/epoch_02/`) |
| 10c | `greenvl/wordlevel.py`, `scripts/16_word_level.py`: word-level test: which objects a setting stops naming, how sure the model was of them, and whether random noise in the weights does the same | done 24 Dec (`results/word_level/<run>/epoch_04/word_level.md`) |
| 15 | `scripts/15_downstream.py`: steps 7, 8, 10 and 10b and the baseline's cost again for the 5-epoch model, in one session | done 10 Dec: test CIDEr 115.2, VQA accuracy 61.1 (`results/*/<run>_cooldown5/epoch_04/`); the 3-epoch results stay under `epoch_02` |
| 8b | `colab/make_bundle.py`, `colab/colab_t4.ipynb`: step-8 inference cost on a Colab T4 (GPU energy only) | done 6 Oct for the 3-epoch model (`results/variants/<run>/epoch_02_t4/`) and 10 Dec for the 5-epoch model (`epoch_04_t4/`); `frontiers_t4*.md` |
| 11 | `scripts/14_demo.py`: local Gradio demo, captions and answers at any configuration with the latency and energy of each request next to the measured averages | done 6 Oct, tested on the Mac |
| 12 | `greenvl/vlm.py`, `scripts/17_pilot.py`: pilot on an outside model, Qwen3-VL-2B, at 16 and 4 bits in PyTorch and llama.cpp | done 28 Dec in two sessions: `results/pilot/qwen3-vl-2b/one_thread/pilot.md` (llama.cpp with one processor thread; use this one) and `results/pilot/qwen3-vl-2b/pilot.md` (its default of 8 threads) |

## Running steps 1 and 2 (Mac Terminal)

```bash
cd path/to/this/repository
bash setup_env.sh
conda activate greenvl

python scripts/01_build_splits.py        # ~20 s, ends with "All checks passed."
python scripts/00_check_env.py           # ~10-15 min; downloads GPT-2, GPT-2 medium and three CLIP models (~5 GB)
sudo -v && python scripts/00b_energy_check.py --powermetrics   # ~1.5 min; checks the energy counters
```

Run measurements on AC power with Low Power Mode off and other apps closed. `python scripts/00_check_env.py --quick` is a one-minute smoke test.

## Running step 3 (Mac Terminal)

```bash
python scripts/02_extract_features.py --encoder ViT-B/32 --limit 64   # smoke test, ~1 min, writes to features/_smoke
python scripts/02_extract_features.py --encoder all                   # ~2-2.5 h; 60 s idle measurement first
```

Features go to `../Datasets/features/<encoder>/<set>.pt`; time and energy per set to `results/features/`.

## Step 4: training (Mac Terminal)

```bash
python scripts/02_extract_features.py --encoder ViT-B/32 --sets flickr8k                            # ~1-2 min
python scripts/03_train.py --data flickr8k --run-name smoke --max-steps 20 --idle-seconds 0 --val-batches 5   # ~1 min code check
```

Runs write to `results/runs/<run-name>/` (config, log.jsonl, one `epoch_NN.pt` per epoch, `last.pt`). Re-running an interrupted command resumes where it stopped; a run with different settings under the same name is refused.

To add epochs to a run, re-run it with a larger `--epochs` under the same `--run-name`: it continues from its last epoch, and the result is identical to having asked for that many epochs from the start. This holds for the default constant learning rate after warm-up; a `--schedule linear` run cannot be extended.

Training defaults: AdamW, learning rate 1e-4, weight decay 0.01, linear warm-up over 0.2 of an epoch then constant, gradient clipping 1.0, batch 64, fp32. Step 4b replaced the learning rate: 1e-3 for LoRA and the frozen decoder, 3e-4 for full fine-tuning.

## Step 4b: learning-rate selection (Mac Terminal)

```bash
open scripts/lr_selection.command              # new Terminal window: asks for your password, then runs (~3 h)
python scripts/progress.py                     # what is running, done and left, and the time to finish
python scripts/04_select_lr.py --plan          # the next runs the rules call for
```

`lr_selection.command` runs `sudo -v && python scripts/04_select_lr.py`, keeps the Mac awake while it runs, and copies the output to `results/lr_selection/console.log`. It needs your password once per start (one background powermetrics serves every run) and at least 12 GB free disk. Results in `results/lr_selection/summary.md`. Only one copy of a run, or of this script, can run at a time.

Pausing and resuming: press Ctrl+C in that window (or close it). The run in progress finishes its current step, saves, and everything stops within a few seconds; then the lid can be closed. Open `lr_selection.command` again to continue from the same step. The finished runs are identical to uninterrupted ones (weights, optimiser, learning rate, random state and data order are restored), and an epoch that spans a pause has its time and energy added up over the sessions (its log entry records how many). Feature caching resumes from its last saved block of 8,192 images. Closing the lid without pausing only suspends the run; it continues when the Mac wakes, and the sleep is excluded from the measured time and energy.

## Step 5: evaluation (Mac Terminal)

```bash
python scripts/05_evaluate.py --run coco_ViT-B-32_lora8_lr1e-3_s0 --select      # validation CIDEr of every epoch_NN.pt; keeps the best
python scripts/05_evaluate.py --run coco_ViT-B-32_lora8_lr1e-3_s0               # selected checkpoint, test split, beam 3, all metrics
python scripts/05_evaluate.py --run NAME --checkpoint step_004428.pt --split val --limit 500 --no-spice   # quick look
```

Results go to `results/eval/<run>/`: `<checkpoint>_<split>_<decoding>.json` holds every metric with its 95 % interval, `..._captions.json` each caption with its hallucinated objects, `<checkpoint>_<split>_answers.json` each answer with its accuracy. Scoring the same checkpoint and split again reuses the generated text (`--redecode` decodes afresh). `--decoding greedy | beam3 | beam5` applies to captions; answers are always greedy. VQA-CE is scored on the test split.

On the M4 Pro a 5,000-image split takes about 5 minutes: captions ~70 s (beam 3), 26,000 VQA answers ~80 s, SPICE ~1 min, the rest seconds. The first evaluation on a split also caches the CLIPScore image embeddings and CHAIR's object lists (a few minutes, once).

Needs Java 8 or newer (PTB tokenisation and SPICE are Java). SPICE uses the Nashorn JavaScript engine, which left the JDK in Java 15; on a newer Java it is downloaded once from Maven Central into `~/.greenvl/nashorn` (six jars, 2.5 MB, checked by SHA-256). SPICE's parse cache is off because its database library has no Apple Silicon build, so each SPICE run parses the references again (~20 s).

## Step 6a: encoder check (Mac Terminal)

```bash
open scripts/encoder_check.command     # new Terminal window: asks for your password, then ~2 h; Ctrl+C pauses, reopen to resume
```

Caches ViT-L/14 features for the COCO Karpathy sets, trains the ViT-B/32 pilot's exact configuration on them for the same 4,428 steps, scores both on Karpathy val and applies the rule written in `scripts/06_encoder_check.py`. Result in `results/encoder_check/summary.md`. Run on 2 Oct: ViT-L/14 chosen.

## Step 6b: reference run (Mac Terminal)

```bash
open scripts/reference_run.command     # one more epoch (~2.3 h incl. scoring); password once; Ctrl+C pauses, reopen to resume
```

Each start trains `coco_ViT-L-14_lora8_lr1e-3_s0` to one more full epoch, scores the new checkpoint on Karpathy val and updates `results/reference/<run>.md`. Stopping between epochs gives the same model as one long run. Budget: 3 epochs; the selected checkpoint is the epoch with the highest validation CIDEr. Other seeds: `python scripts/07_reference_run.py --seed 1` (after `sudo -v`).

## Step 7: inference cost (Mac Terminal)

```bash
open scripts/inference.command     # reference model, FP32: password once, ~25 min; Ctrl+C pauses, reopen to resume
python scripts/08_measure_inference.py --summary-only    # rebuild summary.md from the measurements
```

Runs the deployed pipeline one image or question at a time (image file -> CLIP preprocessing -> ViT-L/14 -> mapping network -> GPT-2 generate) on 500 Karpathy test images and 500 test questions. Each pass loads the model, runs 10 unmeasured items, measures 60 s of idle power, then measures encoding and decoding as two separate windows. Five repetitions in a shuffled order. An idle window that reads well above the session's others (macOS background jobs) is measured again, up to three times. Results go to `results/inference/<run>/<checkpoint>/`: `measurements.jsonl` (one record per pass), `flops.json`, `summary.md`. Options: `--precision`, `--decoding greedy beam3 beam5`, `--tasks`, `--n`, `--repeats`, `--label` (a separate results folder, e.g. for a smoke test: `--n 8 --repeats 1 --idle-seconds 5 --label _smoke`).

Close other apps, keep the Mac on AC power, and leave it alone while it runs: other work shows up in the measurement.

## Step 8: inference configurations (Mac Terminal)

```bash
open scripts/variants_accuracy.command   # accuracy of every configuration on Karpathy test: password once, ~1.5-2 h
open scripts/variants_energy.command     # energy, latency, memory: password once, ~2 h for 3 repetitions
python scripts/10_measure_variants.py --summary-only     # rebuild energy.md and summary.md
```

Configurations (`greenvl/precision.py`), all of the trained reference model: FP32 (reference); the encoder, the decoder (mapping network + GPT-2 + both adapter sets) or both at FP16, INT8 or NF4, captions at beam 3; and FP32 captions with greedy and beam 5 decoding.

`variants_accuracy.command` runs `09_evaluate_variants.py`: it caches Karpathy test features with the encoder at FP16, INT8 and NF4 (`02_extract_features.py --precision`), then scores every configuration on the full test split with `05_evaluate.py --precision` (all caption metrics, CHAIR, VQA, VQA-CE). `variants_energy.command` runs `10_measure_variants.py`: each repetition measures one idle window, then 26 windows in a shuffled order, 4 encoder windows (one per encoder precision, on the 1,000 step-7 subset images) and 22 decoding windows (each configuration's decoder, from its own encoder's embeddings), with a 20 s rest before each. A configuration's energy per caption or answer is its encoder window plus its decoding window. Every repetition includes FP32, so each configuration is also given relative to the FP32 of its own repetition. `--repeats 5` later adds two more repetitions without repeating the first three.

Results: `results/variants/<run>/<checkpoint>/`: `accuracy.md`, `energy.md`, `summary.md` (accuracy and cost side by side), with `.json` versions, `energy.jsonl` (every window), `memory.json` (memory per configuration, encoder and decoder loaded together). Ctrl+C pauses either script; reopening resumes. Code check: `python scripts/10_measure_variants.py --n 8 --repeats 1 --pause 1 --idle-seconds 5 --warmup 2 --label _smoke --allow-gpu-only-energy`.

## Step 10: analysis (Mac Terminal)

```bash
open scripts/analysis.command                               # every part, ~45-60 min, no password
python scripts/11_analysis.py --parts frontier rq3 batch    # selected parts; cached per-image scores are reused
python scripts/11_analysis.py --platform t4 --platform-name "Colab T4" --energy <path>/energy.json --parts frontier
```

Reads the step-8 outputs and writes `results/analysis/<run>/<checkpoint>/`: `frontiers_<platform>.md`, `rq2.md`, `rq3.md`, `batch_check.md` (each with a `.json`), `attribution.json` and `figures/` (PDF and PNG). Parts:

- `frontier` (RQ1): accuracy against cost for every configuration (CIDEr, SPICE, CHAIR_i, VQA against energy above idle, latency, size, memory). A configuration dominates another if it is not worse on either axis and better on at least one; accuracy differences count when their paired 95 % bootstrap interval (same resampled test images for both) excludes zero, cost differences when they exceed the pooled sd over repetitions (1 % for size and memory). Reruns SPICE once per configuration to get per-image scores (~1 min each).
- `rq2`: CHAIR by caption length; grounding score of every object word (log-probability with the image minus with the mean visual prefix of 10,000 training images), hallucinated vs correct, each configuration at its own precision.
- `rq3`: retention ratios and ΔR for the 9 precision configurations, Wilcoxon signed-rank test, bootstrap intervals; grounding score of every answer.
- `attribution`: occlusion maps (28 px window, 14 px steps) for two object words and one answer on 8 fixed test images, and a comparison with Grad-CAM (`attribution_methods`).
- `batch`: batch-1 outputs of the energy run against the batch-64 evaluation on the same 500 captions and answers.

## Step 10b: VizWiz zero-shot (Mac Terminal)

```bash
open scripts/vizwiz.command                         # ~1-1.5 h, no password
python scripts/12_vizwiz.py --summary-only
```

Captions only, for FP32 and the step-10 frontier configurations (Both FP16: energy; FP32 greedy: latency; Both NF4 and Both INT8: size and memory). Extracts the VizWiz val features at each encoder precision (`02_extract_features.py --precision --sets vizwiz_val`), then scores each configuration with `05_evaluate.py --data vizwiz --split val` on the 7,542 images with at least one usable reference: BLEU-4, CIDEr, SPICE, CLIPScore (no CHAIR: no object annotations). `results/vizwiz/<run>/epoch_02/summary.md` puts each configuration's VizWiz scores next to its Karpathy test scores, with the CIDEr difference to FP32 on VizWiz as a paired bootstrap interval, and `figures/vizwiz_examples` shows six images with the FP32 caption and two references.

## Step 10c: word-level test (Mac Terminal)

```bash
open scripts/word_level.command                    # a check on 32 images, then ~2.5 h, no password; Ctrl+C pauses, reopen to resume
python scripts/16_word_level.py --parts report     # tables only; needs the files of the parts below, some of which are not in git
```

Follows single objects from FP32's captions to each other setting's: which are dropped, which come in, and how many of each are wrong (CHAIR's ground truth; an object counts once per caption). Results: `results/word_level/<run>/<checkpoint>/`: `word_level.md` and `.json`, `objects.csv` (one row per object FP32 names, with every measure and whether each setting dropped it), and the captions behind them. The rules for reading the result are at the top of the script and were fixed before the run. Parts:

- `scores`: every token of the saved captions scored by the FP32 model, with the image, with the mean prefix, and with four other images that hold none of the same objects (`tokens_*.npz`, not in git).
- `samples`: 50 captions per image sampled from the FP32 model at temperature 1; the share that names an object measures how sure the model is of it (`samples.json.gz`, not in git; the shares are in `objects.csv`).
- `noise`: captions from the FP16 model with the NF4-rounded weights, and with Gaussian noise as large as the NF4 rounding error, in exactly the layers NF4 quantizes.
- `repeats`: captions of all 5,000 test images at batch 1 for FP32, Both FP16, Both INT8 and Both NF4; compared with batch 64, they show how much changes through numerical noise alone. FP32's are the same 5,000 captions as at batch 64, so they are not in git.

## Step 12: pilot on an outside model (Mac Terminal)

```bash
brew install llama.cpp                             # once
open scripts/pilot.command                         # 9.6 GB of weights (once), password, a check on 4 pictures, then ~1.5 h; Ctrl+C pauses, reopen to resume
open scripts/pilot_threads.command                 # second session, one processor thread in llama.cpp: password, check, ~1.5 h
python scripts/17_pilot.py --parts report          # tables only, from the saved files
```

Qwen3-VL-2B-Instruct in PyTorch (FP16, and NF4 from bitsandbytes) and in llama.cpp (its F16 and Q4_K_M files), greedy decoding, one picture at a time; only the language part changes precision. It asks whether both programs give the same answers at 16 bits, whether 4 bits save energy per token in each, and how long one setting takes. The rules for reading the result are at the top of the script and were fixed before the run. Results: `results/pilot/qwen3-vl-2b/`: `pilot.md` and `.json`, `energy.jsonl` (every window), `captions.jsonl` (every answer), `sessions.jsonl` (software and weight versions).

llama.cpp's energy per picture is too high in the first session (14.8 J at 16 bits). It ran with its default of 8 processor threads, which work for 1.4 processor-seconds while one picture is read; with one thread it is 0.03. The second session (`one_thread/`) repeats everything with one thread: 9.4 J per picture, at the same speed, and all 1,400 answers are the same as in the first. The energy per token is not affected.

Second session, above idle:

| Setting | J per picture | J per token | One sentence, J | Detailed description, J |
|---|---|---|---|---|
| PyTorch FP16 | 7.5 | 0.291 | 17.1 | 105.7 |
| PyTorch NF4 | 8.6 | 0.240 | 16.2 | 83.0 |
| llama.cpp F16 | 9.4 | 0.333 | 19.7 | 119.2 |
| llama.cpp Q4_K_M | 9.4 | 0.158 | 15.4 | 52.8 |

4 bits save 17 to 18 % per token in PyTorch and 52 to 53 % in llama.cpp, in every repetition.

## Second platform: Colab T4 (inference cost)

```bash
python colab/make_bundle.py     # on the Mac: ../colab/<run>_<checkpoint>/greenvl_t4_bundle.zip (~280 MB) + colab_t4.ipynb
```

Upload both files to `My Drive/greenvl_t4_5epoch/` in Google Drive, open `colab_t4.ipynb` in Colab with a T4 runtime and run its cells: GPU check, Drive mount, unpack (code and images on Colab's disk, results on Drive), libraries (Mac versions except PyTorch), energy-counter and INT8/NF4 checks, an 8-item smoke test, then `10_measure_variants.py --label epoch_04_t4` (3 repetitions; roughly 2-4 h). Energy is NVML's board counter, GPU only, so the T4 has its own frontier. A disconnect loses at most one window: re-run cells 1-4 and the measurement cell. Afterwards copy `results/variants/<run>/epoch_04_t4/` from Drive to the Mac and run `11_analysis.py --platform t4 --platform-name "Colab T4" --parts frontier batch --energy results/variants/<run>/epoch_04_t4/energy.json` (the T4 frontier uses the Mac's full-test accuracy; `batch_check_t4.md` scores the T4's batch-1 outputs against it).

## Step 9: CNN-LSTM baseline (Mac Terminal)

```bash
open scripts/baseline.command                       # password once, ~1.5-2 h
python scripts/13_baseline.py --summary-only
python scripts/13_baseline.py --label _smoke --train-limit 20000 --epochs 2 --val-limit 200 --test-limit 200 \
    --n 8 --repeats 1 --pause 1 --idle-seconds 5 --warmup 2      # code check
```

Show and Tell (Vinyals et al. 2015): a frozen ImageNet ResNet-50 (torchvision IMAGENET1K_V2) gives one 2,048-d vector per image, projected to 512 and fed to a one-layer LSTM (512 units) as its first input. Words: the evaluation's PTB tokenisation of the training captions, words seen at least 5 times, captions cut at 16 words. Training: all 566,747 caption pairs per epoch, teacher forcing, Adam 5e-4 x 0.8 every 3 epochs, batch 128, dropout 0.5, gradient norm 1.0, seed 0, 20 epochs, best epoch by validation CIDEr (beam 3); settings fixed in advance, not tuned. Steps, each skipped when done: ResNet-50 features of COCO train/val/test (`02_extract_features.py --encoder ResNet-50`, energy logged as for CLIP); training (`--part train`, energy per epoch); test evaluation with the same metrics as `05_evaluate.py` (`--part test`); inference cost (`--part energy`): 4 windows per repetition (ResNet-50 encoding, LSTM beam-3 decoding, and the FP32 reference's encoder and decoder windows), 500 step-7 caption images, batch 1, 3 repetitions, plus a memory check. Results: `results/baseline/showtell_resnet50_s0/` (`summary.md`: accuracy, inference cost, training cost next to the FP32 reference). `11_analysis.py` adds it to the caption frontiers when its results exist (energy and latency as its ratio to the same-session FP32 times the step-10 FP32; `--no-baseline` leaves it out).

## Step 11: demo (Mac Terminal)

```bash
open scripts/demo.command                           # opens http://127.0.0.1:7860; installs gradio once
```

Upload an image (or pick one of six Karpathy test images), choose a precision configuration and caption decoding, optionally ask a question. Shows the caption, the answer and, if the baseline is trained, the CNN-LSTM caption; and for each request its latency and energy (one counter reading around the request, incl. and above the idle power measured at start-up; CPU + GPU + DRAM with the password, GPU only without) next to the step-10 averages and the step-8 test accuracy. Parts load on first use of a configuration and are warmed up on a blank image, so the measured request excludes loading. One request at a time; local only.

## Fixed implementation choices

- Encoder: CLIP ViT-L/14 (chosen 2 Oct by the encoder check), frozen, features cached.
- Mapping network: ClipCap MLP (CLIP dim -> GPT-2 dim x 10 / 2 -> GPT-2 dim x 10, tanh), 31.5 M parameters for GPT-2 small with ViT-B/32, 32.5 M with ViT-L/14. CLIP features are L2-normalised before the MLP.
- LoRA on `attn.c_attn` and `attn.c_proj` of every GPT-2 block; alpha fixed at 8 (the reference rank) for all ranks, following Hu et al. One adapter set per task (`caption`, `vqa`); only the active task's adapter receives gradients.
- Input formats: captioning `[prefix] caption<eos>`; VQA `[prefix] Question: {q} Answer: {a}<eos>`, loss on answer tokens only.
- VQA training target: the most common of the ten human answers (`multiple_choice_answer`).
- Decoding: Hugging Face `generate` with the visual prefix as input embeddings (key-value cache on), length penalty 1.0, stop at end of text; captions up to 40 tokens, answers up to 8. Beam 3 is the reference caption decoding; question prompts are built exactly as in training and batched by length, so nothing is padded.
- Checkpoint selection: the `epoch_NN.pt` with the highest validation CIDEr (beam 3).
- CLIPScore: 2.5 x max(cos, 0) with the prompt "A photo depicts " (Hessel et al.), scored by OpenCLIP ViT-B/32 trained on LAION-2B (`laion/CLIP-ViT-B-32-laion2B-s34B-b79K`), whose weights and training data differ from the grid's three OpenAI encoders.
- CHAIR: Rohrbach et al.'s synonym list and rules; an image's objects are its COCO segmentation labels plus the objects its reference captions mention.
- VQA accuracy: the official evaluator's normalisation and ten leave-one-out subsets (`greenvl/third_party/vqa_eval.py`).
- Intervals: 1,000 bootstrap resamples of images, percentile 95 %; CHAIR_i and VQA accuracy resample each image with all its object mentions or questions.
- Reduced precision (step 8): FP16 casts every weight; INT8 (LLM.int8, outlier threshold 6.0) and NF4 (bitsandbytes defaults) quantize the linear layers and keep everything else in FP16, computing in FP16. GPT-2's output layer shares its weights with the token embedding and stays FP16. The LoRA adapters stay unmerged in FP16, so one decoder serves both tasks. The mapping network goes with the decoder. Model size counts quantization scales.
