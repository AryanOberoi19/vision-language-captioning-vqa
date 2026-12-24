#!/usr/bin/env python3
"""Word-level test of the captions (journal paper, step 1).

    open scripts/word_level.command                      # Terminal window: quick check, then the full run; no password
    python scripts/16_word_level.py --check              # 32 images, separate folder: does everything run here?
    python scripts/16_word_level.py                      # full run; finished work is skipped, so it also resumes
    python scripts/16_word_level.py --parts report       # tables only, from whatever has been saved so far

Known before this run (saved captions, 5,000 Karpathy test images): going from FP32 to NF4 on both parts drops 39 % of
the wrong objects FP32 named and 6 % of the right ones, and brings in about as many new wrong ones. On the 500 images
of the energy runs, changing only the batch size dropped 3 objects under NF4, against 53 for the precision, and 14
against 22 under INT8. Three questions:

  1. Is that more than numerical noise? The same setting is run again with only the batch size changed (1 instead of
     64), and its changes are compared with those of the precision.
  2. Does the model's confidence explain it? Every object word is scored by the FP32 model.
  3. Is it specific to quantization? Random noise as large as the NF4 rounding error is added to the same weights.

Parts (results/word_level/<run>/<checkpoint>/):
  scores   Every token of every saved caption (12 settings), scored by the FP32 model: log-probability, best other
           token, entropy, and the log-probability when the image is replaced by the mean prefix (as in step 10) and by
           4 other test images that hold none of the same objects. tokens_<setting>.npz
  samples  50 captions per image sampled from the FP32 model at temperature 1; the share that names an object is a
           second measure of confidence, one that does not depend on a single token. samples.json.gz
  noise    Captions (beam 3, batch 64) from the FP16 model with changed weights in exactly the layers NF4 quantizes, in
           the encoder and the decoder: the NF4-rounded weights themselves (nf4; shows that this route reproduces the
           real NF4 run), Gaussian noise of the size of the NF4 error in each block of 64 weights (block; 3 seeds, and
           half and double size), and the same with one size per layer (tensor). noise_<kind>_x<scale>_s<seed>.json
  repeats  Captions at batch 1, image file to text, as in the energy runs, for both parts at NF4, FP32, FP16 and INT8,
           all 5,000 images. The paper needs these captions in any case. repeats_<setting>.json
  report   word_level.md, word_level.json, objects.csv (one row per object named by FP32, with every measure and
           whether each setting dropped it).

How the result will be read, fixed on 24 Dec 2026, before the run (thresholds are a choice, not a standard):
  1. Batch size alone drops less than 25 % as many objects as the precision does: clearly more than numerical noise.
     Over 50 %: the two cannot be told apart. Judged at batch 1, for NF4 and INT8 on both parts.
  2. The wrong/right gap is the odds ratio of being dropped. Confidence explains the share by which its logarithm falls
     when the confidence measures are added to word position, caption length, object order and object frequency.
     At least two thirds: mostly explained. At most one third: mostly not. For NF4 on both parts. Both measures of
     confidence carry error of their own, so the share is more likely too low than too high.
  3. The gap under NF4 minus the gap under noise (log odds ratio, mean of the 3 block seeds). 95 % interval within
     +/- log 1.5: the same pattern, so the claim is about any small change to the weights. Interval that leaves out 0:
     specific to NF4 at least in part. Otherwise: not decided by these data.

Time on the M4 Pro, estimated from the December runs: scores ~10 min, samples ~15 min, noise ~35 min, repeats ~85 min
(INT8 is 45 of them), report ~2 min. Pause with Ctrl+C; opening the launcher again continues.
"""
import argparse
import csv
import gzip
import json
import os
import random
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from greenvl.device import empty_cache, get_device  # noqa: E402  (first: sets MPS memory limits)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from greenvl import paths  # noqa: E402
from greenvl.analysis import bootstrap_weights, caption_tokens, mean_prefix, object_mentions, token_logprobs  # noqa: E402
from greenvl.chair import Chair  # noqa: E402
from greenvl.data import FeatureStore, load_tokenizer  # noqa: E402
from greenvl.decode import generate_captions  # noqa: E402
from greenvl.lock import RunLock  # noqa: E402
from greenvl.precision import REFERENCE, VARIANTS, config_tag, load_decoder, load_encoder, variant_name  # noqa: E402
from greenvl.wordlevel import (CHANGE_COLUMNS, auroc, changes, encode_images, explain_gap, held_out_scores,  # noqa: E402
                               named_objects, objects_in, perturb_linears, pick_other_images, sample_captions,
                               support_counts, terms, token_stats)

RUN, CHECKPOINT = paths.REFERENCE_RUN, paths.REFERENCE_CHECKPOINT  # greenvl/paths.py
SPLIT, PAUSED = "test", 130
PARTS = ("scores", "samples", "noise", "repeats", "report")
OTHER_IMAGES, SAMPLES, SAMPLE_CHUNK, REPEAT_CHUNK, PREFIX_SAMPLE = 4, 50, 500, 250, 10_000
NOISE = [("nf4", 1.0, 0), ("block", 1.0, 0), ("block", 1.0, 1), ("block", 1.0, 2), ("block", 0.5, 0), ("block", 2.0, 0),
         ("tensor", 1.0, 0)]
CHECK_NOISE = [("none", 0.0, 0), ("nf4", 1.0, 0), ("block", 1.0, 0)]  # none: the FP16 model through the same route
REPEATS = ["both_nf4", "fp32", "both_fp16", "both_int8"]
RESAMPLES, GAP_RESAMPLES, MIN_WRONG = 1000, 200, 20  # MIN_WRONG: dropped wrong objects needed for a regression
MAIN, NOISE_MAIN = "both_nf4", ["noise_block_x1_s0", "noise_block_x1_s1", "noise_block_x1_s2"]


def noise_name(kind: str, scale: float, seed: int) -> str:
    return f"noise_{kind}_x{scale:g}_s{seed}"


def display_name(name: str) -> str:
    if name.startswith("noise_"):
        _, kind, scale, seed = name.split("_")
        if kind in ("nf4", "none"):
            return {"nf4": "NF4 weights in FP16 arithmetic", "none": "FP16, unchanged"}[kind]
        return f"Noise per {'block' if kind == 'block' else 'layer'}, size {scale[1:]}, seed {seed[1:]}"
    if name.startswith("batch1_"):
        return f"{display_name(name[7:])}, batch 1"
    if name == REFERENCE:
        return "FP32"
    if name.startswith(REFERENCE):
        return "FP32 " + {"greedy": "greedy", "beam5": "beam 5"}[name.split("_")[1]]
    part, prec = name.split("_")
    return f"{ {'enc': 'Encoder', 'dec': 'Decoder', 'both': 'Both'}[part]} {prec.upper()}"


def write_json(path: Path, obj) -> None:
    tmp, data = path.with_suffix(".tmp"), json.dumps(obj).encode()
    tmp.write_bytes(gzip.compress(data) if path.suffix == ".gz" else data)
    tmp.replace(path)


def read_json(path: Path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


class Inputs:
    """The saved captions of the 12 settings, the images, and CHAIR's ground truth (Karpathy test)."""

    def __init__(self, run: str, checkpoint: str, limit: int | None):
        self.run, self.checkpoint, self.stem = run, checkpoint, Path(checkpoint).stem
        cfg = json.loads((paths.RESULTS / "runs" / run / "config.json").read_text())
        self.encoder, self.decoder = cfg["encoder"], cfg["decoder"]
        rows = json.loads((paths.PROCESSED / "coco_karpathy.json").read_text())[SPLIT]
        files = {r["image_id"]: r["file"] for r in rows}
        self.all_ids = sorted(files)
        self.ids = self.all_ids[:limit] if limit else self.all_ids
        self.files = [files[i] for i in self.ids]
        self.full = len(self.ids) == len(self.all_ids)
        self.captions = {}
        for c, d in VARIANTS:
            f = paths.RESULTS / "eval" / run / f"{config_tag(self.stem, c)}_{SPLIT}_{d}_captions.json"
            if f.exists():
                self.captions[variant_name(c, d)] = {x["image_id"]: x["caption"]
                                                     for x in json.loads(f.read_text())["captions"]}
        if REFERENCE not in self.captions:
            sys.exit(f"no FP32 captions for {run} {checkpoint}: run scripts/09_evaluate_variants.py first")
        self.chair = Chair(paths.DATA_ROOT / "chair" / "synonyms.txt")
        gt = json.loads((paths.RESULTS / "eval" / f"_chair_gt_coco_{SPLIT}.json").read_text())
        self.gt = {int(k): set(v) for k, v in gt.items()}
        self._feats = None

    def features(self) -> torch.Tensor:
        """FP32 CLIP embeddings of all test images, in the order of all_ids (the first len(ids) are the run's)."""
        if self._feats is None:
            store = FeatureStore(self.encoder, "coco", [f"coco_{SPLIT}"])
            self._feats = torch.stack([store.get(i) for i in self.all_ids])
        return self._feats

    def texts(self, name: str) -> list[str]:
        return [self.captions[name][i] for i in self.ids]


# ---------------------------------------------------------------- scores and samples (FP32 model)

def mean_visual_prefix(I: Inputs, model) -> torch.Tensor:
    """Step 10's mean prefix over 10,000 training images: its cached file, or computed the same way."""
    f = paths.RESULTS / "analysis" / I.run / I.stem / "cache" / f"mean_prefix_fp32_n{PREFIX_SAMPLE}.pt"
    if f.exists():
        return torch.load(f)
    store = FeatureStore(I.encoder, "coco", ["coco_train"])
    idx = sorted(random.Random(0).sample(range(len(store.feats)), PREFIX_SAMPLE))
    return mean_prefix(model, store.feats[idx]).cpu()


def part_scores(I: Inputs, out: Path, args, dev):
    todo = [v for v in I.captions if not (out / f"tokens_{v}.npz").exists()]
    if not todo:
        return print("  done before")
    tok = load_tokenizer(I.decoder)
    model, _, _, _ = load_decoder(I.run, I.checkpoint, "fp32", dev)
    model.set_task("caption")
    ibar, F = mean_visual_prefix(I, model).to(dev), I.features()
    named = [set().union(*(objects_in(I.chair, I.captions[v][i]) for v in I.captions)) for i in I.all_ids]
    others = pick_other_images([I.gt[i] for i in I.all_ids], named, OTHER_IMAGES)[: len(I.ids)]
    np.save(out / "other_images.npy", np.array(I.all_ids)[others])
    own, eos = F[: len(I.ids)], tok.eos_token_id
    for v in todo:
        t0 = time.perf_counter()
        seqs = [caption_tokens(tok, c)[0] for c in I.texts(v)]
        starts = [0] * len(seqs)
        stats = token_stats(model, seqs, eos, feats=own)
        lp_mean = token_logprobs(model, seqs, starts, eos, prefix=ibar)
        lp_other = [token_logprobs(model, seqs, starts, eos, feats=F[others[:, d]]) for d in range(OTHER_IMAGES)]
        arrays = {"length": np.array([len(s) for s in seqs], np.int32), "token": np.concatenate(seqs).astype(np.int32),
                  **{k: np.concatenate([s[k] for s in stats]).astype(np.float32) for k in stats[0]},
                  "lp_mean": np.concatenate(lp_mean).astype(np.float32),
                  "lp_other": np.stack([np.concatenate(x) for x in lp_other], 1).astype(np.float32)}
        tmp = out / f"tokens_{v}.tmp.npz"
        np.savez_compressed(tmp, **arrays)
        tmp.replace(out / f"tokens_{v}.npz")
        print(f"  {display_name(v)}: {len(arrays['token']):,} tokens ({time.perf_counter() - t0:.0f} s)", flush=True)
    empty_cache(dev)


def part_samples(I: Inputs, out: Path, args, dev):
    path, n = out / "samples.json.gz", 4 if args.check else SAMPLES
    saved = read_json(path)["captions"] if path.exists() else []
    if len(saved) >= len(I.ids):
        return print("  done before")
    tok = load_tokenizer(I.decoder)
    model, _, _, _ = load_decoder(I.run, I.checkpoint, "fp32", dev)
    F, t0, first = I.features(), time.perf_counter(), len(saved)
    for start in range(first, len(I.ids), SAMPLE_CHUNK):
        chunk = F[start: min(start + SAMPLE_CHUNK, len(I.ids))]
        saved += sample_captions(model, chunk, n, seed=start, tokenizer=tok, images_per_batch=max(1, 640 // n))
        write_json(path, {"per_image": n, "temperature": 1.0, "image_ids": I.ids[: len(saved)], "captions": saved})
        progress(len(saved), len(I.ids), first, t0)
    empty_cache(dev)


def progress(done: int, total: int, first: int, t0: float) -> None:
    left = (time.perf_counter() - t0) / max(done - first, 1) * (total - done)
    print(f"  {done:,} of {total:,} images, about {left / 60:.0f} min left", flush=True)


# ---------------------------------------------------------------- noise and repeats

def part_noise(I: Inputs, out: Path, args, dev):
    cpu, tok = torch.device("cpu"), load_tokenizer(I.decoder)
    for kind, scale, seed in CHECK_NOISE if args.check else NOISE:
        name = noise_name(kind, scale, seed)
        path, t0, size = out / f"{name}.json", time.perf_counter(), {}
        if path.exists():
            print(f"  {display_name(name)}: done before")
            continue
        encoder, processor, _ = load_encoder(I.encoder, "fp16", cpu)
        if kind != "none":
            size["encoder"] = perturb_linears(encoder, kind, scale, seed=2 * seed + 1)
        feats = encode_images(encoder.to(dev), processor, paths.COCO_IMAGES, I.files, dev, torch.float16,
                              workers=args.workers)
        del encoder
        empty_cache(dev)
        model, _, _, _ = load_decoder(I.run, I.checkpoint, "fp16", cpu)
        if kind != "none":
            size["decoder"] = perturb_linears(model, kind, scale, seed=2 * seed)
        caps = generate_captions(model.to(dev), feats, "beam3", 64, tok)
        del model
        empty_cache(dev)
        write_json(path, {"kind": kind, "scale": scale, "seed": seed, "layers": {k: len(v) for k, v in size.items()},
                          "nf4_error_relative_to_weights": {k: float(np.median(list(v.values()))) for k, v in size.items()},
                          "captions": [{"image_id": i, "caption": c} for i, c in zip(I.ids, caps)]})
        print(f"  {display_name(name)}: {len(caps):,} captions ({time.perf_counter() - t0:.0f} s)", flush=True)


def part_repeats(I: Inputs, out: Path, args, dev):
    from greenvl.inference import load_pipeline

    for config in REPEATS:
        path = out / f"repeats_{config}.json"
        saved = json.loads(path.read_text())["captions"] if path.exists() else []
        if len(saved) >= len(I.ids):
            print(f"  {display_name(config)}: done before")
            continue
        print(f"  {display_name(config)} at batch 1 ({datetime.now():%H:%M})", flush=True)
        pipe, first, t0 = load_pipeline(I.run, I.checkpoint, dev, config), len(saved), time.perf_counter()
        for k in range(first, len(I.ids)):
            text = pipe.caption(pipe.encode(paths.COCO_IMAGES / I.files[k]), "beam3")
            saved.append({"image_id": I.ids[k], "caption": text})
            if len(saved) % REPEAT_CHUNK == 0 or len(saved) == len(I.ids):
                write_json(path, {"config": config, "decoding": "beam3", "batch": 1, "captions": saved})
                progress(len(saved), len(I.ids), first, t0)
        del pipe
        empty_cache(dev)


# ---------------------------------------------------------------- report

def load_runs(I: Inputs, out: Path) -> dict[str, dict]:
    """{name: {image_id: caption}} of the noise and batch-1 runs that cover every image of this run."""
    runs = {}
    for f in [out / f"{noise_name(*n)}.json" for n in [*NOISE, *CHECK_NOISE[:1]]] + [out / f"repeats_{c}.json" for c in REPEATS]:
        if f.exists():
            caps = {x["image_id"]: x["caption"] for x in json.loads(f.read_text())["captions"]}
            if set(I.ids) <= set(caps):
                runs[f.stem.replace("repeats_", "batch1_")] = caps
    return runs


def object_table(I: Inputs, out: Path, runs: dict) -> dict[str, np.ndarray]:
    """One entry per object named in FP32's captions: where it stands, how sure the FP32 model was, how much the image
    added, and whether each other setting or run still names it."""
    tok = load_tokenizer(I.decoder)
    z = np.load(out / f"tokens_{REFERENCE}.npz")
    begin = np.r_[0, np.cumsum(z["length"])]
    f = out / "samples.json.gz"
    samples = read_json(f) if f.exists() else {"captions": [], "per_image": 0}
    support = support_counts(I.chair, samples["captions"]) if len(samples["captions"]) >= len(I.ids) else None
    rows = []
    for k, (i, cap) in enumerate(zip(I.ids, I.texts(REFERENCE))):
        for r in named_objects(I.chair, tok, cap, I.gt[i]):
            t = begin[k] + np.array(r.pop("tokens"))
            lp = z["lp"][t]
            rows.append({"img": k, "image_id": i, **r, "logprob": lp.sum(), "margin": lp[0] - z["best_other"][t[0]],
                         "entropy": z["entropy"][t[0]], "image_vs_mean": (lp - z["lp_mean"][t]).sum(),
                         "image_vs_other": (lp[:, None] - z["lp_other"][t]).sum(0).mean(),
                         **({"support": support[k][r["object"]] / samples["per_image"]} if support else {})})
    freq = Counter(r["object"] for r in rows)
    T = {c: np.array([r[c] for r in rows]) for c in rows[0]} if rows else {}
    T["log_frequency"] = np.log([freq[r["object"]] for r in rows])
    for name, caps in {**{v: c for v, c in I.captions.items() if v != REFERENCE}, **runs}.items():
        still = [objects_in(I.chair, caps[i]) for i in I.ids]
        T[f"dropped:{name}"] = np.array([r["object"] not in still[r["img"]] for r in rows])
    return T


def interval(values: np.ndarray, level: float = 95) -> list[float]:
    return [float(x) for x in np.percentile(values, [50 - level / 2, 50 + level / 2])]


def change_summary(c: dict, W: np.ndarray) -> dict:
    """Shares of wrong and right objects dropped, and the wrong share among leaving and entering objects."""
    col = {n: j for j, n in enumerate(CHANGE_COLUMNS)}

    def stats(t):
        t = {n: t[..., j] for n, j in col.items()}
        with np.errstate(divide="ignore", invalid="ignore"):
            wrong, right = t["out_wrong"] / t["wrong"], (t["out"] - t["out_wrong"]) / (t["named"] - t["wrong"])
            out_w, in_w = t["out_wrong"] / t["out"], t["in_wrong"] / t["in"]
            return {"wrong_dropped": wrong, "right_dropped": right, "out_wrong_share": out_w, "in_wrong_share": in_w,
                    "in_minus_out": in_w - out_w, "log_or": np.log(wrong / (1 - wrong)) - np.log(right / (1 - right))}
    point, boot = stats(c["per_image"].sum(0)), stats(W @ c["per_image"])
    out = {k: c[k] for k in CHANGE_COLUMNS} | {"boot_log_or": boot["log_or"]}
    for k, v in point.items():
        out[k] = float(v)
        out[f"{k}_ci"] = interval(boot[k], 90 if k == "in_minus_out" else 95) if np.isfinite(boot[k]).all() else None
    return out


BLOCKS = [("place", ["word_index", "words", "order", "log_frequency"]), ("confidence", ["margin", "logprob", "support"]),
          ("image", ["image_vs_mean", "image_vs_other"])]


def gap_steps(T: dict, y: np.ndarray, rows=slice(None), img=None) -> list[dict]:
    blocks = [(n, [T[c][rows] for c in cols if c in T]) for n, cols in BLOCKS]
    return explain_gap(y[rows], T["wrong"][rows], T["img"][rows] if img is None else img, blocks)


def explained(steps: list[dict]) -> float:
    """Share of the gap (log odds ratio after place) that disappears once the confidence measures are added."""
    return 1 - steps[2]["log_or"] / steps[1]["log_or"]


def explained_interval(T: dict, y: np.ndarray, n_images: int) -> list[float] | None:
    """95 % interval of the explained share, resampling images."""
    rng, by_image, vals = np.random.default_rng(0), [[] for _ in range(n_images)], []
    for r, k in enumerate(T["img"]):
        by_image[k].append(r)
    for _ in range(GAP_RESAMPLES):
        draw = rng.integers(0, n_images, n_images)
        rows = np.array([r for k in draw for r in by_image[k]])
        img = np.concatenate([np.full(len(by_image[k]), j) for j, k in enumerate(draw)])
        try:
            vals.append(explained(gap_steps(T, y, rows, img)))
        except (np.linalg.LinAlgError, RuntimeError):
            continue
    return interval(np.array(vals)) if len(vals) > 0.9 * GAP_RESAMPLES else None


def design(T: dict, blocks: list[str]) -> np.ndarray:
    cols = [np.ones((len(T["img"]), 1))] + [terms(T[c]) for n, names in BLOCKS if n in blocks for c in names if c in T]
    return np.column_stack(cols)


def ranking(T: dict, label: np.ndarray, W: np.ndarray, single: bool) -> dict:
    """AUROC for picking out `label` (dropped, or wrong): from place alone, plus confidence, plus the image measures,
    each predicted for images the model was not fitted on; and from single measures."""
    w = np.vstack([np.ones(W.shape[1]), W])[:, T["img"]]
    y, res, base = label.astype(float), {}, None
    for blocks in (["place"], ["place", "confidence"], ["place", "confidence", "image"]):
        a = auroc(held_out_scores(design(T, blocks), y, T["img"]), label, w)
        res[" + ".join(blocks)] = {"auroc": float(a[0]), "ci95": interval(a[1:]),
                                   "gain": None if base is None else [float(a[0] - base[0]), *interval(a[1:] - base[1:])]}
        base = a
    if single:
        for c, sign in [("word_index", 1), ("margin", -1), ("logprob", -1), ("support", -1), ("image_vs_mean", -1),
                        ("image_vs_other", -1)]:
            if c in T:
                a = auroc(sign * T[c], label, w)
                res[c] = {"auroc": float(a[0]), "ci95": interval(a[1:])}
    return res


def step10_check(I: Inputs, out: Path) -> dict | None:
    """The image contribution computed here against step 10's saved averages (rq2.json), over all object mentions."""
    f = paths.RESULTS / "analysis" / I.run / I.stem / "rq2.json"
    if not (I.full and f.exists()):
        return None
    ref, tok = json.loads(f.read_text())["grounding"][REFERENCE], load_tokenizer(I.decoder)
    z = np.load(out / f"tokens_{REFERENCE}.npz")
    begin, g = np.r_[0, np.cumsum(z["length"])], {True: [], False: []}
    for k, (i, cap) in enumerate(zip(I.ids, I.texts(REFERENCE))):
        offsets = caption_tokens(tok, cap)[1]
        for _, node, s, e in object_mentions(I.chair, cap):
            t = begin[k] + np.array([j for j, (a, b) in enumerate(offsets) if a < e and b > s], int)
            if len(t):
                g[node not in I.gt[i]].append((z["lp"][t] - z["lp_mean"][t]).sum())
    here = [float(np.mean(g[False])), float(np.mean(g[True]))]
    saved = [ref["g_correct"], ref["g_hallucinated"]]
    return {"here": here, "saved": saved, "ok": bool(np.abs(np.subtract(here, saved)).max() < 0.02)}


def pct(x, ci=None, d=1):
    return "-" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}" + (f" [{100 * ci[0]:.{d}f}, {100 * ci[1]:.{d}f}]" if ci else "")


def num(x, ci=None, d=2):
    return "-" if x is None or not np.isfinite(x) else f"{x:.{d}f}" + (f" [{ci[0]:.{d}f}, {ci[1]:.{d}f}]" if ci else "")


def part_report(I: Inputs, out: Path, args, dev):
    if not (out / f"tokens_{REFERENCE}.npz").exists():
        return print("  nothing to report yet: run the scores part first")
    runs, W = load_runs(I, out), bootstrap_weights(len(I.ids), RESAMPLES)
    T, ref = object_table(I, out, runs), I.captions[REFERENCE]
    settings = [v for v in I.captions if v != REFERENCE]
    S = {v: change_summary(changes(I.chair, I.gt, ref, {**I.captions, **runs}[v], I.ids), W) for v in [*settings, *runs]}
    R = {"run": I.run, "checkpoint": I.checkpoint, "images": len(I.ids), "time": datetime.now().isoformat(timespec="seconds"),
         "objects": int(len(T["wrong"])), "wrong": int(T["wrong"].sum()), "changes": S}

    L = [f"# Word-level test ({I.run} {I.checkpoint}, Karpathy {SPLIT}, {len(I.ids):,} images)\n",
         f"FP32 names {R['objects']:,} objects, {R['wrong']:,} of them wrong (an object counts once per caption). "
         "Intervals: 95 %, images resampled, unless stated.\n", "## Checks\n"]
    chk = step10_check(I, out)
    if chk:
        L.append(f"- Image contribution of FP32's object words, right / wrong: {chk['here'][0]:.2f} / {chk['here'][1]:.2f}; "
                 f"step 10 saved {chk['saved'][0]:.2f} / {chk['saved'][1]:.2f}: {'agree' if chk['ok'] else 'DO NOT AGREE, stop and look'}.")
    same = lambda a, b: float(np.mean([a[i] == b[i] for i in I.ids]))  # noqa: E731
    pairs = [("batch1_fp32", REFERENCE, "FP32 at batch 1 and at batch 64"),
             ("noise_nf4_x1_s0", MAIN, "NF4 weights in FP16 arithmetic and the real NF4 run"),
             ("noise_none_x0_s0", "both_fp16", "FP16 through the noise route and the saved FP16 run")]
    R["checks"] = {"step10": chk, **{a: same(runs[a], I.captions[b]) for a, b, _ in pairs if a in runs and b in I.captions}}
    L += [f"- Identical captions, {what}: {pct(R['checks'][a])} %." for a, _, what in pairs if a in R["checks"]]

    L += ["\n## What changes against FP32\n",
          "Leaving and entering: objects that FP32 names and the setting does not, and the reverse. Last column: 90 % interval.\n",
          "| Setting | Captions changed % | Wrong objects dropped % | Right objects dropped % | Leaving (wrong %) | "
          "Entering (wrong %) | Entering minus leaving, points |", "|---|---|---|---|---|---|---|"]
    for v, s in S.items():
        L.append(f"| {display_name(v)} | {100 * s['captions'] / len(I.ids):.1f} | {pct(s['wrong_dropped'], s['wrong_dropped_ci'])} | "
                 f"{pct(s['right_dropped'], s['right_dropped_ci'])} | {s['out']} ({pct(s['out_wrong_share'], d=0)}) | "
                 f"{s['in']} ({pct(s['in_wrong_share'], d=0)}) | {pct(s['in_minus_out'], s['in_minus_out_ci'])} |")

    L += ["\n## 1. Numerical noise: the same setting, batch 64 against batch 1\n",
          "| Setting | Objects dropped by batch size alone | Objects dropped by precision, batch 1 | Ratio [95 %] |", "|---|---|---|---|"]
    R["floor"] = {}
    for c in REPEATS:
        a, b = f"batch1_{c}", "batch1_fp32"
        if c == REFERENCE or a not in runs or b not in runs:
            continue
        batch = changes(I.chair, I.gt, I.captions[c], runs[a], I.ids)["per_image"][:, 3]
        prec = changes(I.chair, I.gt, runs[b], runs[a], I.ids)["per_image"][:, 3]
        boot = (W @ batch) / np.maximum(W @ prec, 1)
        R["floor"][c] = {"batch": int(batch.sum()), "precision": int(prec.sum()), "ratio": float(batch.sum() / max(prec.sum(), 1)),
                         "ci95": interval(boot)}
        f = R["floor"][c]
        L.append(f"| {display_name(c)} | {f['batch']} | {f['precision']} | {num(f['ratio'], f['ci95'])} |")

    L += ["\n## 2. Does confidence explain why wrong objects are dropped more often?\n",
          "Odds of being dropped, wrong against right objects (1 = no difference). Place: word position, caption length, order among the "
          "objects, how common the object is. Confidence: margin and log-probability of the word, share of sampled captions "
          "that name the object. Image: how much the image raised the word's probability, against the mean prefix and "
          "against other images.\n",
          "| Setting | As it is | + place | + confidence | + image | Share explained by confidence % |", "|---|---|---|---|---|---|"]
    R["gap"], R["predict_dropped"] = {}, {}
    for v in S:
        y = T[f"dropped:{v}"]
        if (y & T["wrong"]).sum() < MIN_WRONG:
            continue
        try:
            steps = gap_steps(T, y)
        except (np.linalg.LinAlgError, RuntimeError) as e:
            print(f"  {display_name(v)}: regression not possible ({e})")
            continue
        ci = explained_interval(T, y, len(I.ids)) if v in (MAIN, "both_int8", "fp32_greedy", *NOISE_MAIN) else None
        R["gap"][v] = {"steps": steps, "explained": explained(steps), "explained_ci95": ci}
        L.append(f"| {display_name(v)} | " + " | ".join(num(s["odds_ratio"], s["ci95"], 1) for s in steps)
                 + f" | {pct(explained(steps), ci, 0)} |")
        R["predict_dropped"][v] = ranking(T, y, W, single=False)
    L += ["\nHow well the dropped objects can be told in advance (AUROC, 0.5 = chance; predicted for images not used in the fit):\n",
          "| Setting | Place | + confidence: gain | + image: gain |", "|---|---|---|---|"]
    for v, r in R["predict_dropped"].items():
        a, b, c = r.values()
        L.append(f"| {display_name(v)} | {num(a['auroc'], a['ci95'])} | {num(b['auroc'])}: {b['gain'][0]:+.3f} [{b['gain'][1]:+.3f}, "
                 f"{b['gain'][2]:+.3f}] | {num(c['auroc'])}: {c['gain'][0]:+.3f} [{c['gain'][1]:+.3f}, {c['gain'][2]:+.3f}] |")

    if MIN_WRONG <= T["wrong"].sum() <= len(T["wrong"]) - MIN_WRONG:
        R["predict_wrong"] = ranking(T, T["wrong"], W, single=True)
        L += ["\n## Telling wrong objects from right ones (AUROC)\n", "| Measure | AUROC [95 %] |", "|---|---|"]
        label = {"word_index": "word position alone", "margin": "margin alone", "logprob": "log-probability alone",
                 "support": "share of sampled captions alone", "image_vs_mean": "image contribution, mean prefix, alone",
                 "image_vs_other": "image contribution, other images, alone"}
        L += [f"| {label.get(k, k)} | {num(r['auroc'], r['ci95'], 3)} |" for k, r in R["predict_wrong"].items()]

    L.append("\n## 3. NF4 against random noise of the same size\n")
    have = [n for n in NOISE_MAIN if n in S]
    if have and MAIN in S and np.isfinite(S[MAIN]["log_or"]):
        d = S[MAIN]["log_or"] - np.mean([S[n]["log_or"] for n in have])
        boot = S[MAIN]["boot_log_or"] - np.mean([S[n]["boot_log_or"] for n in have], axis=0)
        R["nf4_minus_noise"] = {"log_or": float(d), "ci95": interval(boot), "seeds": len(have)}
        L.append(f"Wrong/right gap (odds ratio, as it is): NF4 {np.exp(S[MAIN]['log_or']):.1f}; noise "
                 + ", ".join(f"{np.exp(S[n]['log_or']):.1f}" for n in have)
                 + f". Difference in log odds ratio: {num(d, R['nf4_minus_noise']['ci95'])}.")
    else:
        L.append("Not available yet.")

    R["reading"] = reading(R)
    L += ["\n## Reading, by the rules fixed before the run (top of scripts/16_word_level.py)\n", *[f"{k}. {t}" for k, t in enumerate(R["reading"], 1)]]
    for s in S.values():
        s.pop("boot_log_or")
    write_json(out / "word_level.json", R)
    (out / "word_level.md").write_text("\n".join(L) + "\n")
    with open(out / "objects.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([c for c in T if c != "img"])
        w.writerows(zip(*[[f"{x:.4f}" for x in T[c]] if T[c].dtype.kind == "f" else
                          (T[c].astype(int) if T[c].dtype.kind == "b" else T[c]) for c in T if c != "img"]))
    print("\n".join(L))
    print(f"\n-> {out}/word_level.md")


def reading(R: dict) -> list[str]:
    out = []
    parts = []
    for c in (MAIN, "both_int8"):
        f = R["floor"].get(c)
        if f:
            how = ("clearly more than numerical noise" if f["ratio"] < 0.25 else
                   "cannot be told apart from numerical noise" if f["ratio"] > 0.5 else "only partly above numerical noise")
            parts.append(f"{display_name(c)}: {how} (batch size alone drops {f['ratio']:.0%} as many objects)")
    out.append("; ".join(parts) + "." if parts else "Numerical noise: not available yet.")
    g = R["gap"].get(MAIN)
    if g:
        e, last = g["explained"], g["steps"][2]
        how = "mostly explains" if e >= 2 / 3 else "does not explain most of" if e <= 1 / 3 else "partly explains"
        out.append(f"Confidence {how} the gap under {display_name(MAIN)} ({e:.0%}; odds ratio left {num(last['odds_ratio'], last['ci95'], 1)}).")
    else:
        out.append("Confidence: not available yet.")
    n = R.get("nf4_minus_noise")
    if n:
        lo, hi = n["ci95"]
        if -np.log(1.5) < lo and hi < np.log(1.5):
            out.append("Random noise gives the same pattern: the claim is about any small change to the weights.")
        elif lo > 0 or hi < 0:
            out.append(f"NF4 {'widens' if lo > 0 else 'narrows'} the gap compared with random noise of the same size: specific to NF4 at least in part.")
        else:
            out.append("NF4 against random noise: not decided by these data.")
    else:
        out.append("Random noise: not available yet.")
    return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--parts", nargs="+", default=list(PARTS), choices=PARTS)
    ap.add_argument("--check", action="store_true", help="first 32 images, small settings, results in <checkpoint>_check")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="processes that read images")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    out = paths.RESULTS / "word_level" / args.run / (Path(args.checkpoint).stem + ("_check" if args.check else ""))
    out.mkdir(parents=True, exist_ok=True)
    RunLock(out / ".lock")
    if args.check:  # a check always starts from nothing
        for f in out.glob("[!.]*"):
            f.unlink()
    dev, t0 = get_device(args.device), time.perf_counter()
    I = Inputs(args.run, args.checkpoint, 32 if args.check else None)
    print(f"{len(I.captions)} settings, {len(I.ids):,} images, device {dev} -> {out}", flush=True)
    for part in PARTS:
        if part in args.parts:
            print(f"\n>>> {part} ({datetime.now():%d %b %H:%M})", flush=True)
            globals()[f"part_{part}"](I, out, args, dev)
    print(f"\ndone in {(time.perf_counter() - t0) / 60:.1f} min")
    if args.check:
        c = json.loads((out / "word_level.json").read_text())["checks"]
        bad = [k for k, least in (("batch1_fp32", 0.95), ("noise_none_x0_s0", 0.8)) if c.get(k, 0) < least]
        if bad:
            sys.exit(f"CHECK FAILED: {', '.join(bad)} differ from the saved captions more than expected: {c}")
        print("CHECK PASSED")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPaused: finished work is saved. Open scripts/word_level.command to continue.", flush=True)
        sys.exit(PAUSED)
