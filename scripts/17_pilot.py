#!/usr/bin/env python3
"""Step 12: pilot on one outside model, Qwen3-VL-2B, in PyTorch and in llama.cpp.

    open scripts/pilot.command                       # Terminal window: download (9.6 GB, once), password, check, run
    python scripts/17_pilot.py --download            # fetch the weights only
    sudo -v && python scripts/17_pilot.py --check    # 4 pictures, separate folder: does it all run, and for how long?
    sudo -v && python scripts/17_pilot.py            # full run; finished work is skipped, so it also resumes
                                                     # (--check-first: the check, then the full run if it passes)
    python scripts/17_pilot.py --parts report        # tables only
    open scripts/pilot_threads.command               # second session: llama.cpp with one processor thread, own folder

Three questions, to be settled before any larger run:
  1. Do the two runtimes give the same answers at 16 bits? If not, their inputs differ and must be fixed first.
  2. Does 4-bit save energy per token, and does that depend on the runtime?
  3. How long does one setting take?

Settings (greenvl/vlm.py): PyTorch with FP16 and NF4 (bitsandbytes), llama.cpp with its F16 and Q4_K_M files. Only the
language part changes precision. Greedy decoding, one picture at a time, both prompts below. Both runtimes get the same
PNG, already at the size the model uses, and the same chat format. llama.cpp's prompt caches are off.

Parts (results/pilot/<model>/):
  energy    3 repetitions, settings in random order. Each setting: load, warm up, then two windows over the same 40
            pictures with the detailed prompt, 20 s of rest before each: one that stops after the first token and one
            that is forced to exactly 128 tokens. The difference is the cost of 127 tokens, the first window the cost
            of reading picture and prompt. Reading and resizing the photo files is left out. A 60 s idle window opens
            each repetition. energy.jsonl
  captions  The answers as the model ends them (limit 1,024 tokens): one sentence for 200 pictures, a detailed
            description for the first 100 of them. Time and energy are recorded too. For comparison, PyTorch also
            writes the 200 sentences in its other 16-bit format: that shows how many answers change through rounding
            alone. captions.jsonl
  report    pilot.md, pilot.json

How the result will be read, fixed on 24 Dec 2026, before the run (thresholds are a choice, not a standard):
  1. Same answers: (a) every picture gives the same number of prompt tokens in both runtimes; (b) the share of
     identical sentences between the runtimes is at most 10 points below the share between PyTorch's own two 16-bit
     formats; (c) detailed descriptions differ by at most 5 % in mean length. If (a) fails, the inputs differ.
  2. Energy per token, 4-bit against 16-bit, above idle: saves or costs more only if all 3 repetitions point the same
     way and the mean ratio is at least 5 % away from 1. If llama.cpp saves and PyTorch does not, the runtime decides
     whether low precision pays.
  3. Hallucination is reported, not judged: 100 to 200 pictures cannot settle it (about +/- 2 points of CHAIR_i).

If FP16 overflows in PyTorch (infinite scores), the 16-bit setting becomes BF16 there, and FP32 the comparison; the
choice is tested once and kept in setup.json. INT8 is available with --precisions 8bit 4bit (1.8 GB more).

Second session (--label one_thread --threads 1), added on 28 Dec 2026 after the first. The first session ran llama.cpp
with its default of 8 processor threads. They work for 1.4 processor-seconds while one picture is read, against 0.03 with
one thread, at the same speed and with the same answers; that raised llama.cpp's energy per picture. The second session
repeats everything with one thread, and waits up to 3 minutes before an energy window while other programs are busy
(macOS ran its malware scan during the first session). The rules above stay as they are.
"""
import argparse
import io
import json
import random
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from greenvl.device import get_device  # noqa: E402  (first: sets MPS memory limits)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from greenvl import paths, vlm  # noqa: E402
from greenvl.chair import Chair  # noqa: E402
from greenvl.energy import EnergyMeter  # noqa: E402
from greenvl.lock import RunLock  # noqa: E402
from greenvl.measure import mean_sd, measure_idle_checked, subset, system_state, top_processes  # noqa: E402
from greenvl.metrics import cider, ptb_tokenize, ratio_ci  # noqa: E402

PROMPTS = {"short": "Describe this image in one sentence.", "long": "Please describe this image in detail."}
PROMPT_NAMES = {"short": "One sentence", "long": "Detailed"}
FULL = {"energy_images": 40, "length": 128, "repeats": 3, "short": 200, "long": 100, "limit": 1024, "chunk": 50,
        "idle": 60.0, "pause": 20.0}
CHECK = {"energy_images": 4, "length": 32, "repeats": 1, "short": 4, "long": 2, "limit": 1024, "chunk": 50, "idle": 5.0,
         "pause": 1.0}
CONTROL = "torch:control"
PARTS = ("energy", "captions", "report")
WINDOW_ATTEMPTS = 3
PAUSED = 130


def label(setting: str, setup: dict) -> str:
    runtime, precision = setting.split(":")
    if precision == "control":
        return f"PyTorch {setup['control'].upper()} (comparison)"
    own = (runtime, precision) == ("torch", "16bit")
    return f"{vlm.RUNTIMES[runtime]} {setup['torch_16bit'].upper() if own else vlm.FORMATS[runtime][precision]}"


def read_jsonl(path: Path) -> list[dict]:
    """Every complete line; a line cut short by a crash is dropped."""
    rows = []
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"  {path.name}: an unfinished line was dropped", flush=True)
    return rows


def append(path: Path, row: dict) -> None:
    if path.exists() and not path.read_bytes().endswith(b"\n"):  # finish a line that a crash cut short
        with open(path, "a") as f:
            f.write("\n")
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")


def odd(text: str) -> bool:
    """An answer that is no description: next to no words, or the same few words over and over."""
    words = re.findall(r"[a-z]+", text.lower())
    return len(words) < 4 or len(set(words)) < 0.2 * len(words)


def background_cpu(names: list[str] | None = None) -> float:
    """CPU use of the busiest other processes, in % of one core. Their names go to the screen, not into the results."""
    names = [n for n in (top_processes(4) if names is None else names) if not n.startswith("llama-server")]
    total = sum(float(n.rsplit(" ", 1)[1].rstrip("%")) for n in names)
    if total >= 25:
        print(f"    busy in the background: {', '.join(names)}", flush=True)
    return total


def folder(args, check: bool) -> Path:
    """results/pilot/<model>/[<label>/][check/]"""
    return paths.RESULTS / "pilot" / args.model / args.label / ("check" if check else "")


def needs_check(args) -> bool:
    """--check always; --check-first only until the session has its first measurement."""
    f = folder(args, False) / "energy.jsonl"
    return args.check or (args.check_first and not (f.exists() and f.stat().st_size))


class Pilot:
    def __init__(self, args, out: Path, check: bool, meter=None):
        self.args, self.out, self.spec, self.meter = args, out, vlm.MODELS[args.model], meter
        self.n = CHECK if check else FULL
        self.settings = [f"{r}:{p}" for r in vlm.RUNTIMES for p in args.precisions]
        self.pictures = subset("test", 500)["caption"][: max(self.n["short"], self.n["energy_images"])]
        self.session = datetime.now().isoformat(timespec="seconds")
        self.history, self._png, self.loads = [], {}, {}
        self.setup_file = paths.RESULTS / "pilot" / args.model / "setup.json"
        self.setup = json.loads(self.setup_file.read_text()) if self.setup_file.exists() else {}

    # ------------------------------------------------ start of a measuring session

    def start(self):
        files = {what: vlm.locate(self.spec, what) for what in ("hf", "image", *self.args.precisions)}
        self.server = vlm.find_server()
        self.dev = get_device(self.args.device)
        self.meter = self.meter or EnergyMeter(self.dev.type)
        if not self.meter.counters_live and not self.args.allow_gpu_only_energy:
            sys.exit("CPU and memory energy cannot be read without the password. Run `sudo -v` in this window and "
                     "start again, or add --allow-gpu-only-energy.")
        self.live = self.meter.counters_live
        state = system_state()
        state.pop("power", None)
        state["llama.cpp"] = vlm.server_version(self.server)
        state["llama.cpp threads"] = self.args.threads or "default"
        if self.dev.type == "mps" and "4bit" in self.args.precisions:
            state["bitsandbytes_kernels"] = vlm.metal_kernels()
        if state.get("on_ac_power") is False:
            print("  WARNING: the Mac is not on AC power; energy readings will not be comparable.")
        append(self.out / "sessions.jsonl", {"start": self.session, "state": state, "background_cpu": background_cpu(),
                                             "weights": {k: vlm.version_of(v) for k, v in files.items()}})
        if "torch_16bit" not in self.setup:
            self.choose_16bit()

    def choose_16bit(self):
        r = vlm.TorchRunner(self.spec, "16bit", self.dev, "fp16")
        ok = all(r.finite(self.png(it), p) for it in self.pictures[:4] for p in PROMPTS.values())
        r.close()
        main, control = ("fp16", "bf16") if ok else ("bf16", "fp32")
        self.setup = {"torch_16bit": main, "control": control, "fp16_scores_finite": ok}
        self.setup_file.write_text(json.dumps(self.setup, indent=1))
        print(f"  PyTorch FP16 {'works' if ok else 'overflows'}: the 16-bit setting is {main.upper()}, the comparison "
              f"{control.upper()}", flush=True)

    def png(self, item: dict) -> bytes:
        if item["image_id"] not in self._png:
            self._png[item["image_id"]] = vlm.prepare_image(paths.COCO_IMAGES / item["file"], self.spec)
        return self._png[item["image_id"]]

    def open(self, setting: str):
        runtime, precision = setting.split(":")
        t0 = time.perf_counter()
        if runtime == "llama":
            r = vlm.LlamaRunner(self.spec, precision, self.out / "console_server.log", self.args.threads)
            if self.dev.type != "cpu" and not r.on_gpu:
                r.close()
                sys.exit("llama.cpp does not use the GPU here, so its energy could not be compared. Stopped.")
        elif precision == "control":
            r = vlm.TorchRunner(self.spec, "16bit", self.dev, self.setup["control"])
        else:
            r = vlm.TorchRunner(self.spec, precision, self.dev, self.setup["torch_16bit"])
        self.warm_up(r)
        self.loads[setting] = time.perf_counter() - t0
        return r

    def warm_up(self, r):
        """Not measured: one token for every picture size of the energy part, because GPU code for a new size is prepared
        at its first use, then one long answer."""
        pngs = [self.png(it) for it in self.pictures[: self.n["energy_images"]]]
        for p in {Image.open(io.BytesIO(p)).size: p for p in pngs}.values():
            r.generate(p, PROMPTS["long"], 1, forced=True)
        r.generate(pngs[0], PROMPTS["long"], self.n["length"], forced=True)

    def idle(self) -> dict:
        r = measure_idle_checked(self.meter, self.n["idle"], self.history)
        if r is None:
            return {"watts": 0.0, "missing": True}
        return {**{k: v for k, v in r.items() if k != "background"}, "background_cpu": background_cpu(r.get("background", []))}

    def measured(self, work):
        """work() inside one energy window; measured again if the counters cannot be right."""
        for attempt in range(1, WINDOW_ATTEMPTS + 1):
            self.meter.begin("window")
            rows = work()
            e = self.meter.end("window")
            if self.live and not self.meter.counters_live:
                sys.exit("The energy meter's helper process has stopped, so CPU and memory energy are no longer measured. "
                         "Finished work is saved: open scripts/pilot.command again.")
            bad = self.meter.available and e["seconds"] > 5 and (
                e.get("gpu_j") == 0 or (self.meter.counters_live and 0 in (e.get("cpu_j"), e.get("dram_j"))))
            if not bad:
                break
            print(f"    impossible counter reading, attempt {attempt}", flush=True)
        return rows, {**e, "attempts": attempt, "suspect": bad}

    def rest(self):
        """The pause before an energy window, longer (by up to 3 minutes) while other programs keep the processor busy."""
        time.sleep(self.n["pause"])
        for _ in range(18):
            if background_cpu() < 50:
                break
            time.sleep(10)

    @staticmethod
    def verify(rows: list[dict], what: str, length: int | None = None):
        if any(r["cached"] or r["processed"] != r["prompt_tokens"] for r in rows):
            sys.exit(f"{what}: part of a prompt came from a cache, so the measurement would be wrong. Stopped.")
        if length and any(r["new_tokens"] != length for r in rows):
            sys.exit(f"{what}: an answer did not have the forced length of {length} tokens. Stopped.")

    # ------------------------------------------------ energy

    def part_energy(self):
        f, items = self.out / "energy.jsonl", self.pictures[: self.n["energy_images"]]
        pngs = [self.png(it) for it in items]
        for rep in range(self.n["repeats"]):
            done = {s for s, k in pairs(read_jsonl(f)) if k == rep}  # both windows of a setting belong together
            todo = [s for s in random.Random(1000 + rep).sample(self.settings, len(self.settings)) if s not in done]
            if not todo:
                continue
            idle = self.idle()
            append(f, {"kind": "idle", "rep": rep, "session": self.session, **idle})
            print(f"  repetition {rep + 1} of {self.n['repeats']}, idle {idle['watts']:.3f} W", flush=True)
            for setting in todo:
                r = self.open(setting)
                try:
                    kinds = [("first", 1), ("long", self.n["length"])]
                    random.Random(f"{rep}{setting}").shuffle(kinds)
                    for kind, length in kinds:
                        self.rest()
                        rows, e = self.measured(
                            lambda: [r.generate(p, PROMPTS["long"], length, forced=True) for p in pngs])
                        self.verify(rows, f"{label(setting, self.setup)}, {kind}", length)
                        append(f, {"kind": kind, "setting": setting, "rep": rep, "session": self.session,
                                   "n": len(rows), "length": length, "idle_w": idle["watts"], "energy": e,
                                   "background_cpu": background_cpu(), "prompt_tokens": [x["prompt_tokens"] for x in rows],
                                   "seconds": [x["seconds"] for x in rows]})
                        print(f"    {label(setting, self.setup):<20} {kind:<5} {e['seconds']:6.1f} s  "
                              f"{e['total_j'] or 0:7.1f} J", flush=True)
                finally:
                    r.close()

    # ------------------------------------------------ captions

    def part_captions(self):
        f = self.out / "captions.jsonl"
        done, idle = {(r["setting"], r["prompt"], r["chunk"]) for r in read_jsonl(f)}, None
        for setting in [*self.settings, CONTROL]:
            jobs = [(p, c) for p in (("short",) if setting == CONTROL else PROMPTS)
                    for c in range(-(-self.n[p] // self.n["chunk"])) if (setting, p, c) not in done]
            if not jobs:
                continue
            idle = idle or self.idle()
            r = self.open(setting)
            try:
                for prompt, c in jobs:
                    items = self.pictures[: self.n[prompt]][c * self.n["chunk"]: (c + 1) * self.n["chunk"]]
                    pngs = [self.png(it) for it in items]
                    rows, e = self.measured(lambda: [r.generate(p, PROMPTS[prompt], self.n["limit"]) for p in pngs])
                    self.verify(rows, f"{label(setting, self.setup)}, {prompt}")
                    append(f, {"setting": setting, "prompt": prompt, "chunk": c, "session": self.session,
                               "idle_w": idle["watts"], "energy": e,
                               "rows": [{"image_id": it["image_id"], **{k: x[k] for k in (
                                   "text", "prompt_tokens", "new_tokens", "stopped", "seconds")}}
                                        for it, x in zip(items, rows)]})
                    tokens = sum(x["new_tokens"] for x in rows)
                    print(f"  {label(setting, self.setup):<28} {PROMPT_NAMES[prompt]:<12} {c + 1:>2}: {len(rows)} "
                          f"pictures, {tokens / len(rows):5.0f} tokens each, {e['seconds'] / 60:4.1f} min", flush=True)
            finally:
                r.close()

    # ------------------------------------------------ report

    def part_report(self):
        windows, chunks = read_jsonl(self.out / "energy.jsonl"), read_jsonl(self.out / "captions.jsonl")
        E, C = energy_table(windows), caption_table(chunks)
        if not C or not E:
            return print("  nothing to report yet: run the energy and captions parts first")
        name = {s: label(s, self.setup) for s in [*self.settings, *E["settings"], *C, CONTROL]}
        versions = software(read_jsonl(self.out / "sessions.jsonl"))
        R = {"model": self.spec["name"], "settings": name, "setup": self.setup, "numbers": self.n, "software": versions,
             "time": datetime.now().isoformat(timespec="seconds"), "energy": E,
             "doubts": doubts(windows, chunks, name) + changed(versions)}
        R["scores"] = {s: {p: self.scores(rows, p == "short") for p, rows in by.items()} for s, by in C.items()}
        R["same_answers"] = same_answers(C)
        R["hours"] = {s: hours(by) for s, by in C.items() if s != CONTROL}
        (self.out / "pilot.json").write_text(json.dumps(R, indent=1))
        (self.out / "pilot.md").write_text(self.markdown(R))
        print(f"  {self.out.name}/pilot.md")
        return R

    def scores(self, rows: list[dict], with_cider: bool) -> dict:
        if not hasattr(self, "chair"):
            self.chair = Chair(paths.DATA_ROOT / "chair" / "synonyms.txt")
            gt = json.loads((paths.RESULTS / "eval" / "_chair_gt_coco_test.json").read_text())
            self.gt = {int(k): set(v) for k, v in gt.items()}
            karpathy = json.loads((paths.PROCESSED / "coco_karpathy.json").read_text())["test"]
            self.refs = {r["image_id"]: r["captions"] for r in karpathy}
        texts = {r["image_id"]: r["text"] for r in rows}
        c = self.chair.score(texts, self.gt)
        wrong, named = (np.array([c["per_caption"][i][k] for i in texts], float) for k in ("hallucinated", "mentions"))
        found = [set(self.chair.caption_objects(t)[1]) & self.gt[i] for i, t in texts.items()]
        joules = [r["j"] for r in rows if r["j"] is not None]
        out = {"n": len(rows), "words": float(np.mean([len(t.split()) for t in texts.values()])),
               "tokens": float(np.mean([r["new_tokens"] for r in rows])), "limit": sum(not r["stopped"] for r in rows),
               "seconds": float(np.mean([r["seconds"] for r in rows])), "j": float(np.mean(joules)) if joules else None,
               "named": float(named.mean()), "CHAIR_i": c["CHAIR_i"], "CHAIR_i_ci": ratio_ci(wrong, named),
               "found": sum(map(len, found)) / max(sum(len(self.gt[i]) for i in texts), 1)}
        if with_cider and all(self.refs.get(i) for i in texts):  # the references are single sentences
            try:
                gts = ptb_tokenize({i: self.refs[i] for i in texts})
                out["CIDEr"] = 100 * cider(gts, ptb_tokenize({i: [t] for i, t in texts.items()}))[0]
            except (OSError, subprocess.SubprocessError):
                pass  # no Java here: the other scores do not need it
        return out

    def markdown(self, R: dict) -> str:
        name, E, S, A = R["settings"], R["energy"], R["scores"], R["same_answers"]
        n = R["numbers"]
        L = [f"# Pilot: {R['model']} in PyTorch and llama.cpp\n",
             f"Greedy decoding, one picture at a time. Energy: {n['energy_images']} pictures, {n['repeats']} repetitions, "
             f"answers forced to {n['length']} tokens. Captions: {n['short']} pictures (one sentence), {n['long']} "
             "(detailed). Low precision applies to the language part only.\n",
             "Software: " + "; ".join(f"{k} {', '.join(v)}" for k, v in R["software"].items()) + ".\n",
             "## 1. Same answers at 16 bits?\n",
             "| Compared | Pictures | Same prompt tokens % | Identical sentences % | Words, one sentence | Words, detailed |",
             "|---|---|---|---|---|---|"]
        for k, a in A.items():
            L.append(f"| {name[a['a']]} and {name[a['b']]} | {a['short']['n']} | {100 * a['same_prompt_tokens']:.0f} | "
                     f"{100 * a['short']['identical']:.1f} | {a['short']['words'][0]:.1f} / {a['short']['words'][1]:.1f} | "
                     + (f"{a['long']['words'][0]:.0f} / {a['long']['words'][1]:.0f} |" if "long" in a else "- |"))
        if "runtimes" in A and "long" in A["runtimes"]:
            d = A["runtimes"]["long"]
            L.append(f"\nDetailed descriptions between the runtimes: {100 * d['identical']:.0f} % identical." + (
                f" Where they differ, the first different word is number {d['first_difference']:.0f} (median)."
                if d["identical"] < 1 else ""))
        L += ["\n## 2. Energy\n", "Above idle, mean ± standard deviation over the repetitions; in brackets with idle "
              "power. Per picture: reading picture and prompt, up to the first token.\n",
              "| Setting | J per token | J per picture | Tokens per second | Seconds per picture | Power while writing, W |",
              "|---|---|---|---|---|---|"]
        for s, e in E["settings"].items():
            m = e["mean"]
            L.append(f"| {name[s]} | {pm(m['token_j'], 3)} ({m['token_j_incl'][0]:.3f}) | {pm(m['image_j'], 2)} "
                     f"({m['image_j_incl'][0]:.2f}) | {m['tokens_per_s'][0]:.1f} | {m['image_s'][0]:.2f} | "
                     f"{m['watts'][0]:.1f} |")
        L += ["\n| Low precision against 16 bits | Ratio per token, by repetition | Mean | Reading | Ratio per picture |",
              "|---|---|---|---|---|"]
        for s, r in E["ratios"].items():
            L.append(f"| {name[s]} | {', '.join(f'{x:.2f}' for x in r['token'])} | {statistics.mean(r['token']):.2f} | "
                     f"{r['reading']} | {statistics.mean(r['image']):.2f} |")
        L += ["\n## 3. The captions\n", "CHAIR_i: share of named objects that are not in the picture [95 % interval]. "
              "Objects found: share of the picture's objects that the text names. CIDEr is only comparable within this "
              "table.\n", "| Setting | Prompt | Words | Tokens | Cut off at the limit | Seconds | J above idle | "
              "Objects named | CHAIR_i % | Objects found % | CIDEr |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for s, by in S.items():
            for p, x in by.items():
                ci = x["CHAIR_i_ci"]
                L.append(f"| {name[s]} | {PROMPT_NAMES[p]} | {x['words']:.1f} | {x['tokens']:.0f} | {x['limit']} of "
                         f"{x['n']} | {x['seconds']:.2f} | {'-' if x['j'] is None else format(x['j'], '.1f')} | "
                         f"{x['named']:.1f} | "
                         f"{100 * x['CHAIR_i']:.1f} [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}] | {100 * x['found']:.0f} | "
                         f"{format(x['CIDEr'], '.1f') if 'CIDEr' in x else '-'} |")
        L += ["\n## 4. Time for larger runs\n", "Hours per setting for both prompts, at the speed measured here.\n",
              "| Setting | 500 pictures | 2,000 | 5,000 |", "|---|---|---|---|"]
        L += [f"| {name[s]} | " + " | ".join(f"{h * k:.1f}" for k in (500, 2000, 5000)) + " |"
              for s, h in R["hours"].items()]
        L += ["\n## 5. Reading, by the rules fixed before the run (top of scripts/17_pilot.py)\n", *reading(R),
              "\n## 6. To be careful with\n", *([f"- {d}" for d in R["doubts"]] or [
                  "Nothing: no disturbed idle window, no impossible counter reading, no sleep, no odd answers."])]
        return "\n".join(L) + "\n"


def pm(ms: tuple, d: int) -> str:
    return f"{ms[0]:.{d}f}" + (f" ± {ms[1]:.{d}f}" if ms[1] is not None else "")


# ---------------------------------------------------------------- arithmetic of the report

def pairs(rows: list[dict]) -> dict:
    """{(setting, repetition): {"first": window, "long": window}}, both from one session; the latest if there are several."""
    by = {}
    for r in rows:
        if r["kind"] != "idle":
            by.setdefault((r["setting"], r["rep"], r["session"]), {})[r["kind"]] = r
    return {(s, rep): w for (s, rep, _), w in sorted(by.items(), key=lambda x: x[0]) if len(w) == 2}


def energy_table(rows: list[dict]) -> dict:
    """Per setting: cost per token and per picture in each repetition; and low-precision / 16-bit ratios within the same
    runtime and repetition."""
    S = {}
    for (s, rep), w in pairs(rows).items():
        if w["first"]["energy"]["total_j"] is not None:
            first, long = ({"seconds": x["energy"]["seconds"], "joules": x["energy"]["total_j"], "n": x["n"],
                            "length": x["length"]} for x in (w["first"], w["long"]))
            S.setdefault(s, {})[rep] = vlm.split_cost(first, long, w["first"]["idle_w"])
    if not S:
        return {}
    out = {"settings": {}, "ratios": {}}
    for s, r in S.items():
        keys = next(iter(r.values()))
        out["settings"][s] = {"repetitions": r, "mean": {k: mean_sd([x[k] for x in r.values()]) for k in keys}}
    for s, r in S.items():
        ref = S.get(s.split(":")[0] + ":16bit", {})
        reps = sorted(set(r) & set(ref))
        if s.endswith(":16bit") or not reps:
            continue
        t = [r[k]["token_j"] / ref[k]["token_j"] for k in reps]
        out["ratios"][s] = {"token": t, "image": [r[k]["image_j"] / ref[k]["image_j"] for k in reps],
                            "reading": vlm.read_ratio(t)}
    return out


def caption_table(chunks: list[dict]) -> dict:
    """{setting: {prompt: rows}}; a window's energy above idle is shared among its captions by their time."""
    out = {}
    for c in sorted(chunks, key=lambda c: c["chunk"]):
        e = c["energy"]
        j = None if e["total_j"] is None else e["total_j"] - c["idle_w"] * e["seconds"]
        total = sum(r["seconds"] for r in c["rows"])
        out.setdefault(c["setting"], {}).setdefault(c["prompt"], []).extend(
            {**r, "j": None if j is None else j * r["seconds"] / total} for r in c["rows"])
    return out


def doubts(windows: list[dict], chunks: list[dict], name: dict) -> list[str]:
    """Windows and answers to be careful with. They stay in the tables."""
    L, gpu_only = [], 0
    for r in windows + chunks:
        if r.get("kind") == "idle":
            e, where = r, f"idle window of repetition {r['rep'] + 1}"
        elif "kind" in r:
            e, where = r["energy"], f"{name[r['setting']]}, {r['kind']} window of repetition {r['rep'] + 1}"
        else:
            e, where = r["energy"], f"{name[r['setting']]}, {PROMPT_NAMES[r['prompt']].lower()}, part {r['chunk'] + 1}"
        if e.get("disturbed"):
            L.append(f"{where}: disturbed by other programs ({e['watts']:.2f} W)")
        if e.get("suspect"):
            L.append(f"{where}: impossible counter reading")
        gpu_only += e.get("counters_live") is False
        if e.get("slept_seconds"):
            L.append(f"{where}: the Mac slept for {e['slept_seconds']:.0f} s")
        strange = [x["text"] for x in r.get("rows", []) if odd(x["text"])]
        if strange:
            L.append(f"{where}: {len(strange)} odd answers, the first: {strange[0][:60]!r}")
    if gpu_only:
        L.append(f"CPU and memory energy missing in {gpu_only} of {len(windows + chunks)} windows")
    return L


def software(sessions: list[dict]) -> dict:
    """{program or weights: every version used}, over all sessions of the run."""
    out = {}
    for s in sessions:
        used = {**{k: v for k, v in s["state"].items() if k not in ("energy_mode", "on_ac_power")},
                **{f"weights {k}": v for k, v in s["weights"].items()}}
        for k, v in used.items():
            if v is not None and str(v) not in out.setdefault(k, []):
                out[k].append(str(v))
    return {k: v for k, v in out.items() if v}


def changed(versions: dict) -> list[str]:
    return [f"{k} changed between sessions: {', '.join(v)}" for k, v in versions.items() if len(v) > 1]


def compare(a: list[dict], b: list[dict]) -> dict:
    B, first = {r["image_id"]: r for r in b}, []
    both = [(x, B[x["image_id"]]) for x in a if x["image_id"] in B]
    for x, y in both:
        u, v = x["text"].split(), y["text"].split()
        if u != v:
            first.append(next((k for k, (p, q) in enumerate(zip(u, v)) if p != q), min(len(u), len(v))) + 1)
    return {"n": len(both), "identical": 1 - len(first) / len(both),
            "first_difference": statistics.median(first) if first else 0,
            "words": [statistics.mean(len(p[i]["text"].split()) for p in both) for i in (0, 1)],
            "same_prompt_tokens": sum(x["prompt_tokens"] == y["prompt_tokens"] for x, y in both) / len(both)}


def same_answers(C: dict) -> dict:
    out = {}
    for key, a, b in (("runtimes", "torch:16bit", "llama:16bit"), ("rounding", "torch:16bit", CONTROL)):
        both = [p for p in PROMPTS if p in C.get(a, {}) and p in C.get(b, {})]
        if both:
            out[key] = {"a": a, "b": b, **{p: compare(C[a][p], C[b][p]) for p in both}}
            out[key]["same_prompt_tokens"] = min(out[key][p]["same_prompt_tokens"] for p in both)
    return out


def hours(by: dict) -> float:
    """Hours per picture for both prompts."""
    return sum(statistics.mean(r["seconds"] for r in rows) for rows in by.values()) / 3600


def reading(R: dict) -> list[str]:
    A, L = R["same_answers"], []
    if {"runtimes", "rounding"} <= set(A) and "long" in A["runtimes"]:
        r, c = A["runtimes"], A["rounding"]
        gap = 100 * (c["short"]["identical"] - r["short"]["identical"])
        w = r["long"]["words"]
        tests = [(r["same_prompt_tokens"] == 1, "same number of prompt tokens for every picture",
                  f"prompt tokens differ for {100 * (1 - r['same_prompt_tokens']):.0f} % of the pictures: the inputs are "
                  "not the same"),
                 (gap <= 10, f"identical sentences {gap:+.1f} points from PyTorch's own rounding (limit 10)",
                  f"identical sentences {gap:.1f} points fewer than from PyTorch's own rounding (limit 10)"),
                 (abs(w[1] / w[0] - 1) <= 0.05, f"detailed descriptions {100 * (w[1] / w[0] - 1):+.1f} % in length (limit 5)",
                  f"detailed descriptions {100 * (w[1] / w[0] - 1):+.1f} % in length (limit 5)")]
        ok = all(t[0] for t in tests)
        L.append(("1. The runtimes give the same answers at 16 bits: " if ok else
                  "1. The runtimes do NOT agree at 16 bits; fix this first: ")
                 + "; ".join(t[1] if t[0] else t[2] for t in tests) + ".")
    ratios = {s.split(":")[0]: r["reading"] for s, r in R["energy"]["ratios"].items() if s.endswith(":4bit")}
    if {"torch", "llama"} <= set(ratios):
        t, m = ratios["torch"], ratios["llama"]
        L.append(f"2. Energy per token at 4 bits: {t} in PyTorch, {m} in llama.cpp. " + (
            "The runtime decides whether low precision pays." if m == "saves" and t != "saves" else
            "The runtime does not decide it." if m == t else "The runtimes differ, but not in the expected way."))
    if R["hours"]:
        L.append(f"3. Both prompts for 2,000 pictures in all {len(R['hours'])} settings: "
                 f"{2000 * sum(R['hours'].values()):.0f} hours.")
    return L


# ---------------------------------------------------------------- check run

def estimate(P: Pilot, R: dict) -> float:
    """Minutes the full run should take, from the check's speeds."""
    n, s = FULL, 0.0
    for setting in P.settings:
        m = R["energy"]["settings"][setting]["mean"]
        image, tps = m["image_s"][0], m["tokens_per_s"][0]
        load = P.loads.get(setting, 30) + 10 * image + n["length"] / tps  # the full run's warm-up is longer
        s += n["repeats"] * (load + 2 * n["pause"] + n["energy_images"] * (2 * image + (n["length"] - 1) / tps))
        s += load + sum(n[p] * (image + R["scores"][setting][p]["tokens"] / tps) for p in PROMPTS)
        if setting == "torch:16bit":
            s += load + n["short"] * (image + R["scores"][setting]["short"]["tokens"] / tps)  # the comparison run
    return (s + (n["repeats"] + 1) * n["idle"]) / 60


def check_result(P: Pilot, R: dict) -> list[str]:
    bad = []
    a = R["same_answers"].get("runtimes")
    if not a or a["same_prompt_tokens"] < 1:
        bad.append("the runtimes count different prompt tokens, so their inputs differ")
    C = caption_table(read_jsonl(P.out / "captions.jsonl"))
    # Only the first 60 words count here. A broken setup writes nonsense from the start; an answer that starts normally and
    # then repeats itself is the model's own behaviour, which the report names.
    bad += [f"{R['settings'][s]} wrote something odd: {r['text'][:80]!r}"
            for s, by in C.items() for rows in by.values() for r in rows if odd(" ".join(r["text"].split()[:60]))]
    words = [[set(r["text"].lower().split()) for r in C[s]["short"]] for s in ("torch:16bit", "llama:16bit")]
    similar = [len(x & y) / max(len(x), 1) for x, y in zip(*words)]
    if statistics.mean(similar) < 0.5:
        bad.append(f"the runtimes describe the same pictures differently (shared words {100 * statistics.mean(similar):.0f} %)")
    return bad


def download(spec: dict, precisions: list[str]):
    what = ["hf", "image", *precisions]
    missing = []
    for w in what:
        try:
            vlm.locate(spec, w)
        except SystemExit:
            missing.append(w)
    if not missing:
        return print("weights: all here")
    gb = sum(spec["gb"][w] for w in missing)
    free = shutil.disk_usage(Path.home()).free / 1e9
    print(f"weights: {gb:.1f} GB to download from Hugging Face ({spec['hf']}, {spec['gguf']}); {free:.0f} GB free",
          flush=True)
    if free < gb + 5:
        sys.exit(f"Not enough disk space: {gb + 5:.0f} GB needed.")
    for w in missing:
        vlm.locate(spec, w, download=True)
    print("weights: download complete")


def session(args, check: bool, meter=None) -> tuple[Pilot, dict | None]:
    out = folder(args, check)
    out.mkdir(parents=True, exist_ok=True)
    RunLock(out / ".lock")
    if check:  # a check always starts from nothing
        for f in out.glob("[!.]*"):
            f.unlink()
    P, t0, R = Pilot(args, out, check, meter), time.perf_counter(), None
    if set(args.parts) - {"report"}:
        P.start()
        print(f"{P.spec['name']}, {len(P.settings)} settings, device {P.dev}, llama.cpp "
              f"{vlm.server_version(P.server)}", flush=True)
    for part in PARTS:
        if part in args.parts:
            print(f"\n>>> {part} ({datetime.now():%d %b %H:%M})", flush=True)
            R = getattr(P, f"part_{part}")()
    print(f"\ndone in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    return P, R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="qwen3-vl-2b", choices=list(vlm.MODELS))
    ap.add_argument("--precisions", nargs="+", default=["4bit"], choices=["16bit", "8bit", "4bit"],
                    help="16bit always runs, as the reference")
    ap.add_argument("--parts", nargs="+", default=list(PARTS), choices=PARTS)
    ap.add_argument("--check", action="store_true", help="4 pictures, short answers forced, results in check/")
    ap.add_argument("--check-first", action="store_true", help="the check, then the full run if it passes")
    ap.add_argument("--download", action="store_true", help="fetch the weights and stop")
    ap.add_argument("--allow-gpu-only-energy", action="store_true", help="run without the password (GPU energy only)")
    ap.add_argument("--label", default="", help="own results folder for another session, for example one_thread")
    ap.add_argument("--threads", type=int, default=None, help="llama.cpp's processor threads (default: its own choice)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    args.precisions = [p for p in ("16bit", "8bit", "4bit") if p == "16bit" or p in args.precisions]
    if args.download:
        return download(vlm.MODELS[args.model], args.precisions)
    for sig in (signal.SIGTERM, signal.SIGHUP):  # closing the window pauses like Ctrl+C
        signal.signal(sig, signal.default_int_handler)
    meter = None
    if needs_check(args):
        P, R = session(args, True)
        bad = check_result(P, R)
        if bad:
            sys.exit("CHECK FAILED, so the full run was not started:\n  " + "\n  ".join(dict.fromkeys(bad)))
        m, meter = estimate(P, R), P.meter
        end = datetime.fromtimestamp(time.time() + 60 * m)
        print(f"CHECK PASSED. The full run should take about {m / 60:.1f} hours (from now: until {end:%H:%M}).\n", flush=True)
    if not args.check:
        session(args, False, meter)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPaused: finished work is saved. Open scripts/pilot.command to continue.", flush=True)
        sys.exit(PAUSED)
