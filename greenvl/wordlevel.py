"""Building blocks of the word-level test (scripts/16_word_level.py): which objects a caption stops naming when the
inference setting changes, how sure the model was of them, and whether random noise in the weights does the same.

Units: an object is one MSCOCO category named in a caption, counted once per caption at its first mention, and wrong if
CHAIR's ground truth for the image does not hold it. (CHAIR_i counts every mention, so its totals are slightly larger.)
"""
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .analysis import PAD_MULTIPLE, caption_tokens, object_mentions
from .data import MAX_CAPTION_TOKENS
from .precision import _conv1d

NF4_BLOCK = 64  # bitsandbytes' block size, as in precision.py
NF4_CODE = torch.tensor([  # the 16 NormalFloat values of bitsandbytes (Dettmers et al. 2023)
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334,
    -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0])


# ---------------------------------------------------------------- scoring captions word by word

@torch.no_grad()
def token_stats(model, seqs: list[list[int]], pad_id: int, feats: torch.Tensor, batch_size: int = 64) -> list[dict]:
    """For every token of every sequence, given the image and the tokens before it: lp, its log-probability (equal to
    analysis.token_logprobs); best_other, the log-probability of the most likely other token; entropy of the
    distribution. lp - best_other is the margin: how far the model was from choosing something else."""
    dev = next(model.parameters()).device
    base, k = model.base_lm(), model.prefix_len
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out = [None] * len(seqs)
    for b in range(0, len(order), batch_size):
        idx = order[b: b + batch_size]
        width = -(-max(len(seqs[i]) for i in idx) // PAD_MULTIPLE) * PAD_MULTIPLE
        ids = torch.full((len(idx), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(idx), width), dtype=torch.long)
        for r, i in enumerate(idx):
            ids[r, : len(seqs[i])] = torch.tensor(seqs[i])
            mask[r, : len(seqs[i])] = 1
        embeds, full_mask = model.embed(feats[idx].to(dev), ids.to(dev), mask.to(dev))
        hidden = base.transformer(inputs_embeds=embeds, attention_mask=full_mask).last_hidden_state
        rows = torch.tensor([r * (k + width) + k + j - 1 for r, i in enumerate(idx) for j in range(len(seqs[i]))])
        target = torch.tensor([t for i in idx for t in seqs[i]], device=dev)[:, None]
        lp = torch.log_softmax(base.lm_head(hidden.reshape(-1, hidden.shape[-1])[rows.to(dev)]).float(), dim=-1)
        entropy = -(lp.exp() * lp).sum(-1)
        chosen = lp.gather(1, target)[:, 0]
        best_other = lp.scatter(1, target, -torch.inf).max(-1).values
        vals = {"lp": chosen, "best_other": best_other, "entropy": entropy}
        vals = {n: v.cpu().numpy() for n, v in vals.items()}
        pos = 0
        for i in idx:
            out[i] = {n: v[pos: pos + len(seqs[i])] for n, v in vals.items()}
            pos += len(seqs[i])
    return out


@torch.no_grad()
def sample_captions(model, feats: torch.Tensor, n: int, seed: int, tokenizer, images_per_batch: int = 32) -> list[list[str]]:
    """n captions per image drawn from the model's own distribution (temperature 1, nothing cut off)."""
    from .decode import _text

    dev, eos = next(model.parameters()).device, tokenizer.eos_token_id
    model.set_task("caption")
    torch.manual_seed(seed)
    out = []
    for i in range(0, len(feats), images_per_batch):
        embeds = model.prefix(feats[i: i + images_per_batch].to(dev))
        seqs = model.base_lm().generate(
            inputs_embeds=embeds, attention_mask=torch.ones(embeds.shape[:2], dtype=torch.long, device=dev),
            max_new_tokens=MAX_CAPTION_TOKENS + 1, do_sample=True, num_beams=1, temperature=1.0, top_k=0, top_p=1.0,
            num_return_sequences=n, eos_token_id=eos, pad_token_id=eos)
        texts = [_text(tokenizer, s, eos) for s in seqs]
        out += [texts[j: j + n] for j in range(0, len(texts), n)]
    return out


# ---------------------------------------------------------------- objects

def objects_in(chair, caption: str) -> set[str]:
    return set(chair.caption_objects(caption)[1])


def named_objects(chair, tokenizer, caption: str, truth: set[str]) -> list[dict]:
    """One row per distinct object the caption names, at its first mention: object, word as written, wrong?, tokens
    (indices into the caption's tokens), word_index (1 = first word), words in the caption, order among its objects."""
    offsets = caption_tokens(tokenizer, caption)[1]
    starts = [m.start() for m in re.finditer(r"[a-z0-9]+", caption.lower())]
    rows, seen = [], set()
    for word, node, s, e in object_mentions(chair, caption):
        tokens = [t for t, (a, b) in enumerate(offsets) if a < e and b > s]
        if node in seen or not tokens:
            continue
        seen.add(node)
        rows.append({"object": node, "word": caption[s:e], "wrong": node not in truth, "tokens": tokens,
                     "word_index": sum(x <= s for x in starts), "words": len(starts), "order": len(rows) + 1})
    return rows


def support_counts(chair, sampled: list[list[str]]) -> list[Counter]:
    """Per image, in how many of its sampled captions each object is named."""
    return [Counter(o for c in caps for o in objects_in(chair, c)) for caps in sampled]


def pick_other_images(gt: list[set], named: list[set], draws: int, seed: int = 0) -> np.ndarray:
    """[images, draws] row numbers of other images that hold none of the objects that image i holds (gt[i]) or that
    any of its captions names (named[i])."""
    names = sorted(set().union(*gt, *named))
    col = {o: c for c, o in enumerate(names)}
    holds = np.zeros((len(gt), len(names)), bool)
    for i, objs in enumerate(gt):
        holds[i, [col[o] for o in objs]] = True
    rng = np.random.default_rng(seed)
    out = np.empty((len(gt), draws), dtype=np.int64)
    for i in range(len(gt)):
        ok = ~holds[:, [col[o] for o in gt[i] | named[i]]].any(1)
        ok[i] = False
        out[i] = rng.choice(np.flatnonzero(ok), draws, replace=False)
    return out


CHANGE_COLUMNS = ("captions", "named", "wrong", "out", "out_wrong", "in", "in_wrong")


def changes(chair, gt: dict, ref: dict, new: dict, ids: list) -> dict:
    """Objects that leave (out) and enter (in) when the captions change from ref to new, and how many of them are
    wrong. captions: how many texts differ; named / wrong: objects in ref. per_image: the same, one row per image."""
    rows = np.zeros((len(ids), len(CHANGE_COLUMNS)))
    for k, i in enumerate(ids):
        a, b = objects_in(chair, ref[i]), objects_in(chair, new[i])
        rows[k] = [ref[i] != new[i], len(a), len(a - gt[i]), len(a - b), len(a - b - gt[i]), len(b - a),
                   len(b - a - gt[i])]
    return {**{c: int(t) for c, t in zip(CHANGE_COLUMNS, rows.sum(0))}, "per_image": rows}


# ---------------------------------------------------------------- the NF4 rounding error, and noise of the same size

def nf4_round(w: torch.Tensor) -> torch.Tensor:
    """w after NF4 rounding as bitsandbytes does it (blocks of 64 in memory order, scaled by the block's largest
    value, no double quantization), as plain numbers."""
    flat = w.reshape(-1).float()
    x = nn.functional.pad(flat, (0, -len(flat) % NF4_BLOCK)).view(-1, NF4_BLOCK)
    peak = x.abs().amax(1, keepdim=True)
    code = torch.bucketize(x / peak.clamp_min(1e-30), (NF4_CODE[1:] + NF4_CODE[:-1]) / 2)
    return (NF4_CODE[code] * peak).view(-1)[: len(flat)].view(w.shape)


@torch.no_grad()
def perturb_linears(module: nn.Module, kind: str, scale: float, seed: int, skip: tuple = ("lm_head",)) -> dict:
    """Change, in place and on the CPU, the weights of the layers that precision.quantize_linears would quantize:
      nf4     the NF4-rounded weights (scale 1), kept in the layer's own type, so the FP16 arithmetic runs on them
      block   weights + scale x Gaussian noise with the size of the NF4 error in each block of 64
      tensor  weights + scale x Gaussian noise with the size of the NF4 error over the whole layer
    Returns {layer: size of the NF4 error relative to the weights (root mean square)}."""
    gen = torch.Generator().manual_seed(seed)
    report = {}
    for name, m in module.named_modules():
        if not isinstance(m, (nn.Linear, _conv1d())) or "lora_" in name or set(name.split(".")) & set(skip):
            continue
        turned = not isinstance(m, nn.Linear)  # GPT-2's Conv1D stores (in, out); bitsandbytes gets (out, in)
        w = (m.weight.data.t() if turned else m.weight.data).float().contiguous()
        err = nf4_round(w) - w
        report[name] = (err.pow(2).mean().sqrt() / w.pow(2).mean().sqrt()).item()
        if kind == "nf4":
            delta = err
        else:
            if kind == "block":
                e = nn.functional.pad(err.view(-1), (0, -err.numel() % NF4_BLOCK)).view(-1, NF4_BLOCK)
                size = e.pow(2).mean(1, keepdim=True).sqrt().expand(-1, NF4_BLOCK).reshape(-1)[: err.numel()].view(w.shape)
            elif kind == "tensor":
                size = err.pow(2).mean().sqrt()
            else:
                raise ValueError(kind)
            delta = scale * size * torch.randn(w.shape, generator=gen)
        new = w + delta
        m.weight.data = (new.t() if turned else new).contiguous().to(m.weight.dtype)
    return report


# ---------------------------------------------------------------- encoding images

class ImageSet(Dataset):
    """Decodes and preprocesses in DataLoader workers (module level, so macOS can start them)."""

    def __init__(self, root: Path, files: list[str], processor):
        self.root, self.files, self.processor = Path(root), files, processor

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        from PIL import Image

        with Image.open(self.root / self.files[i]) as im:
            return self.processor(images=im.convert("RGB"), return_tensors="pt")["pixel_values"][0]


@torch.inference_mode()
def encode_images(encoder, processor, root: Path, files: list[str], device, dtype, batch_size: int = 64,
                  workers: int = 8) -> torch.Tensor:
    """Projected CLIP embeddings in float32, in the order of files, at batch 64 like 02_extract_features.py."""
    loader = DataLoader(ImageSet(root, files, processor), batch_size=batch_size, num_workers=workers)
    return torch.cat([encoder(pixel_values=x.to(device, dtype)).image_embeds.float().cpu() for x in loader])


# ---------------------------------------------------------------- statistics

def logit(X: np.ndarray, y: np.ndarray, groups: np.ndarray, ridge: float = 0.0):
    """Logistic regression by Newton's method. (coefficients, covariance that allows for objects of one image being
    alike: cluster-robust, with the usual small-sample factor)."""
    n, k = X.shape
    beta, penalty = np.zeros(k), ridge * np.eye(k)
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -35, 35)))
        hess = (X * (p * (1 - p))[:, None]).T @ X + penalty
        step = np.linalg.solve(hess, X.T @ (y - p) - penalty @ beta)
        beta = beta + step
        if np.abs(step).max() < 1e-10:
            break
    else:
        raise RuntimeError("logistic regression did not converge")
    p = 1 / (1 + np.exp(-np.clip(X @ beta, -35, 35)))
    bread = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X + penalty)
    _, g = np.unique(groups, return_inverse=True)
    G = g.max() + 1
    scores = np.zeros((G, k))
    np.add.at(scores, g, X * (y - p)[:, None])
    return beta, bread @ (scores.T @ scores) @ bread * (G / (G - 1)) * ((n - 1) / (n - k))


def spline(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Restricted cubic spline (Harrell): the value itself plus len(knots) - 2 curved terms, straight beyond the outer
    knots."""
    x, t = np.asarray(x, float), np.asarray(knots, float)
    cube = lambda v: np.maximum(v, 0) ** 3  # noqa: E731
    cols = [x]
    for j in range(len(t) - 2):
        cols.append((cube(x - t[j]) - cube(x - t[-2]) * (t[-1] - t[j]) / (t[-1] - t[-2])
                     + cube(x - t[-1]) * (t[-2] - t[j]) / (t[-1] - t[-2])) / (t[-1] - t[0]) ** 2)
    return np.column_stack(cols)


def terms(x: np.ndarray) -> np.ndarray:
    """A measure as regression columns: a spline with knots at its 5th, 35th, 65th and 95th percentiles, or the plain
    value when it has too few distinct values for that. Columns are standardised."""
    knots = np.quantile(x, [0.05, 0.35, 0.65, 0.95])
    B = spline(x, knots) if len(np.unique(knots)) == 4 else np.asarray(x, float)[:, None]
    sd = B.std(0)
    return (B - B.mean(0))[:, sd > 0] / sd[sd > 0]


def explain_gap(dropped, wrong, img, blocks: list[tuple[str, list[np.ndarray]]]) -> list[dict]:
    """How much likelier wrong objects are than right ones to be dropped (odds ratio), first as they are and then
    after adding each block of measures in turn. If a block accounts for the gap, the ratio falls towards 1."""
    y, wrong = np.asarray(dropped, float), np.asarray(wrong, float)
    X, out, names = [np.ones(len(y)), wrong], [], []
    for name, cols in [(None, []), *blocks]:
        X += [terms(c) for c in cols]
        names += [name] if name else []
        beta, cov = logit(np.column_stack(X), y, img)
        b, se = beta[1], cov[1, 1] ** 0.5
        out.append({"adjusted_for": list(names), "log_or": float(b), "se": float(se), "odds_ratio": float(np.exp(b)),
                    "ci95": [float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))]})
    return out


def held_out_scores(X: np.ndarray, y: np.ndarray, img: np.ndarray, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Predicted log-odds for every object from a model fitted on other images only (images split into folds)."""
    images, g = np.unique(img, return_inverse=True)
    fold = np.random.default_rng(seed).permutation(len(images))[g] % folds
    out = np.empty(len(y))
    for f in range(folds):
        beta, _ = logit(X[fold != f], y[fold != f], img[fold != f], ridge=1e-3)
        out[fold == f] = X[fold == f] @ beta
    return out


def auroc(score: np.ndarray, label: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Area under the ROC curve for each row of weights in W (ties count half)."""
    order = np.argsort(score, kind="stable")
    s = np.asarray(score)[order]
    first = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    y = np.asarray(label, float)[order]
    pos = np.add.reduceat(W[:, order] * y, first, axis=1)
    neg = np.add.reduceat(W[:, order] * (1 - y), first, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    return (pos * (below + neg / 2)).sum(1) / (pos.sum(1) * neg.sum(1))
