"""Outside vision-language models, run in two runtimes behind one interface: PyTorch (transformers, with bitsandbytes
for low precision) and llama.cpp (its own server, on this machine only).

Both runners take the same PNG and the same prompt, decode greedily one image at a time, and report the text with the
number of prompt tokens and of generated tokens (the end token included). Precision refers to the language part; the
image part stays at 16 bits in both runtimes, as in the ready-made llama.cpp files. The low-bit formats differ (NF4
and LLM.int8 in bitsandbytes, Q4_K_M and Q8_0 in llama.cpp), so a result belongs to a runtime and its format
together, not to a number of bits.
"""
import atexit
import base64
import gc
import http.client
import io
import json
import math
import os
import shutil
import socket
import statistics
import subprocess
import time
from pathlib import Path

from .device import empty_cache, get_device  # first: sets MPS memory limits

# transformers loads weights with four threads. On the Mac's GPU, PyTorch 2.14 crashes or hangs when several threads
# convert number formats at once (its cache of GPU kernels has no lock), so weights are loaded by one thread.
os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"

import torch  # noqa: E402
from PIL import Image  # noqa: E402

MODELS = {
    "qwen3-vl-2b": {
        "name": "Qwen3-VL-2B-Instruct", "licence": "Apache 2.0",
        "hf": "Qwen/Qwen3-VL-2B-Instruct", "gguf": "Qwen/Qwen3-VL-2B-Instruct-GGUF",
        "files": {"16bit": "Qwen3VL-2B-Instruct-F16.gguf", "8bit": "Qwen3VL-2B-Instruct-Q8_0.gguf",
                  "4bit": "Qwen3VL-2B-Instruct-Q4_K_M.gguf", "image": "mmproj-Qwen3VL-2B-Instruct-F16.gguf"},
        "gb": {"hf": 4.3, "16bit": 3.4, "8bit": 1.8, "4bit": 1.1, "image": 0.8},
        "image_modules": ["visual", "model.visual"],  # kept at 16 bits
        "factor": 32, "min_pixels": 65536, "max_pixels": 16777216,  # preprocessor_config.json
    },
}
FORMATS = {"torch": {"16bit": "FP16", "8bit": "INT8", "4bit": "NF4"},
           "llama": {"16bit": "F16", "8bit": "Q8_0", "4bit": "Q4_K_M"}}
RUNTIMES = {"torch": "PyTorch", "llama": "llama.cpp"}
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
SERVER_PLACES = ["/opt/homebrew/bin/llama-server", "/usr/local/bin/llama-server"]
CONTEXT = 4096  # tokens: image and prompt (~330 for a COCO photo) plus the answer
SMALLEST_EFFECT = 0.05  # energy ratios closer to 1 than this are read as no difference


# ---------------------------------------------------------------- images

def model_size(width: int, height: int, spec: dict) -> tuple[int, int]:
    """The size at which the model sees a picture: sides rounded to multiples of `factor`, area kept within limits
    (transformers' smart_resize)."""
    f, lo, hi = spec["factor"], spec["min_pixels"], spec["max_pixels"]
    w, h = round(width / f) * f, round(height / f) * f
    if w * h > hi:
        s = math.sqrt(width * height / hi)
        w, h = max(f, math.floor(width / s / f) * f), max(f, math.floor(height / s / f) * f)
    elif w * h < lo:
        s = math.sqrt(lo / (width * height))
        w, h = math.ceil(width * s / f) * f, math.ceil(height * s / f) * f
    return w, h


def prepare_image(path: Path, spec: dict) -> bytes:
    """The picture as a PNG that already has the model's size. Neither runtime has anything left to resize, so both see
    the same pixels."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        im = im.resize(model_size(*im.size, spec), Image.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, "PNG", compress_level=1)
    return buf.getvalue()


# ---------------------------------------------------------------- weights

def locate(spec: dict, what: str, download: bool = False) -> Path:
    """Local path of the transformers model ("hf") or of one llama.cpp file; downloads it if asked to."""
    if "local" in spec:
        return Path(spec["local"][what])
    from huggingface_hub import hf_hub_download, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        if what != "hf":
            return Path(hf_hub_download(spec["gguf"], spec["files"][what], local_files_only=not download))
        path = Path(snapshot_download(spec["hf"], allow_patterns=["*.json", "*.txt", "*.jinja", "*.safetensors"],
                                      local_files_only=not download))
        if any(path.glob("*.safetensors")):  # an interrupted download leaves the folder without them
            return path
    except LocalEntryNotFoundError:
        pass
    raise SystemExit(f"{spec['name']}: weights missing ({what}). Run: python scripts/17_pilot.py --download")


def version_of(path: Path) -> str | None:
    """The Hub commit a cached file belongs to."""
    parts = Path(path).parts
    return parts[parts.index("snapshots") + 1][:12] if "snapshots" in parts else None


# ---------------------------------------------------------------- PyTorch

def metal_kernels() -> str:
    """Version of the GPU code that bitsandbytes uses for 4 bits on a Mac. bitsandbytes fetches it from the Hugging Face
    Hub when a program first needs it, so it can change over time. Without internet it silently uses slower code instead,
    and the energy of the 4-bit setting would then say little about the format."""
    from bitsandbytes.backends.mps import ops

    kernels = ops._get_kernel()
    if kernels is None:
        raise SystemExit("bitsandbytes could not load its GPU code for 4 bits from the Hugging Face Hub. Check the "
                         "internet connection, then start again.")
    return version_of(kernels.__file__)


class TorchRunner:
    def __init__(self, spec: dict, precision: str, device=None, dtype: str = "fp16"):
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

        self.dev, self.dtype = device if isinstance(device, torch.device) else get_device(device), DTYPES[dtype]
        path, kw = locate(spec, "hf"), {}
        keep = [*spec["image_modules"], "lm_head"]
        if precision == "4bit":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=self.dtype, llm_int8_skip_modules=keep)
        elif precision == "8bit":
            kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=keep)
        elif precision != "16bit":
            raise ValueError(precision)
        self.processor = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForImageTextToText.from_pretrained(path, dtype=self.dtype, device_map={"": self.dev}, **kw)
        self.model.eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])

    def inputs(self, png: bytes, prompt: str):
        chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
        x = self.processor(text=[text], images=[Image.open(io.BytesIO(png))], return_tensors="pt").to(self.dev)
        x["pixel_values"] = x["pixel_values"].to(self.dtype)
        return x

    def _generate(self, x, limit: int, forced: bool, **kw):
        with torch.inference_mode():
            return self.model.generate(**x, max_new_tokens=limit, min_new_tokens=limit if forced else None, do_sample=False,
                                       temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                       pad_token_id=self.processor.tokenizer.pad_token_id, **kw)

    def generate(self, png: bytes, prompt: str, limit: int, forced: bool = False) -> dict:
        """Greedy answer of up to `limit` tokens; `forced`: exactly `limit` tokens, the end token is never chosen."""
        t0 = time.perf_counter()
        x = self.inputs(png, prompt)
        n = x["input_ids"].shape[1]
        new = self._generate(x, limit, forced)[0, n:].tolist()
        text = self.processor.tokenizer.decode(new, skip_special_tokens=True)
        return {"text": text, "prompt_tokens": n, "new_tokens": len(new), "stopped": new[-1] in self.eos, "cached": 0,
                "processed": n, "seconds": round(time.perf_counter() - t0, 4)}

    def finite(self, png: bytes, prompt: str, tokens: int = 8) -> bool:
        """False if the first answers' scores hold infinities or NaN (16-bit floats can overflow in some models)."""
        out = self._generate(self.inputs(png, prompt), tokens, True, output_logits=True, return_dict_in_generate=True)
        return all(bool(torch.isfinite(s).all()) for s in out.logits)

    def close(self):
        self.model = self.processor = None
        gc.collect()
        empty_cache(self.dev)


# ---------------------------------------------------------------- llama.cpp

def find_server() -> str:
    path = os.environ.get("LLAMA_SERVER") or shutil.which("llama-server") or next(
        (p for p in SERVER_PLACES if Path(p).exists()), None)
    if not path:
        raise SystemExit("llama.cpp is not installed. Run this in Terminal, then start again: brew install llama.cpp")
    return path


def server_command(server: str, model: str, image_part: str, port: int, threads: int | None = None) -> list[str]:
    """One request at a time, everything on the GPU, reachable from this machine only, and every prompt cache off: with
    a cache, a repeated picture would skip the work that is to be measured. `threads`: processor threads; None leaves
    llama.cpp's default (8 on the M4 Pro)."""
    command = [server, "-m", str(model), "--mmproj", str(image_part), "-c", str(CONTEXT), "-np", "1", "-ngl", "999",
            "--no-cache-prompt", "--cache-ram", "0", "--ctx-checkpoints", "0", "--no-webui", "--host", "127.0.0.1",
            "--port", str(port)]
    return command + (["-t", str(threads), "-tb", str(threads)] if threads else [])


def server_version(server: str) -> str:
    r = subprocess.run([server, "--version"], capture_output=True, text=True, timeout=60)
    return next((ln.strip() for ln in (r.stdout + r.stderr).splitlines() if ln.startswith("version")), "unknown")


class LlamaRunner:
    def __init__(self, spec: dict, precision: str, log: Path, threads: int | None = None, start_seconds: float = 300):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log = Path(log)
        self._out = open(self.log, "w")
        command = server_command(find_server(), locate(spec, precision), locate(spec, "image"), self.port, threads)
        self.proc = subprocess.Popen(command, stdout=self._out, stderr=subprocess.STDOUT, start_new_session=True)
        atexit.register(self.close)
        t0 = time.monotonic()
        while not self._healthy():
            if self.proc.poll() is not None or time.monotonic() - t0 > start_seconds:
                self.close()
                raise SystemExit("llama-server did not start. Last lines of its log:\n" +
                                 "\n".join(self.log.read_text(errors="replace").splitlines()[-15:]))
            time.sleep(0.25)
        self.on_gpu = "no usable GPU" not in self.log.read_text(errors="replace")

    def _healthy(self) -> bool:
        try:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
            c.request("GET", "/health")
            return c.getresponse().status == 200
        except OSError:
            return False

    def generate(self, png: bytes, prompt: str, limit: int, forced: bool = False) -> dict:
        """Greedy answer of up to `limit` tokens; `forced`: exactly `limit` tokens, the end token is never chosen."""
        t0 = time.perf_counter()
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        body = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                          {"type": "text", "text": prompt}]}],
                "max_tokens": limit, "ignore_eos": forced, "cache_prompt": False, "stream": False, "seed": 0,
                "temperature": 0, "repeat_penalty": 1.0, "presence_penalty": 0, "frequency_penalty": 0}
        # a new connection each time: the server drops one that has been idle for a few seconds
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1800)
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        data = json.loads(r.read())
        conn.close()
        if r.status != 200:
            raise RuntimeError(f"llama-server answered {r.status}: {str(data)[:300]}")
        c, u, t = data["choices"][0], data["usage"], data["timings"]
        return {"text": c["message"]["content"], "prompt_tokens": u["prompt_tokens"],
                "new_tokens": u["completion_tokens"], "stopped": c["finish_reason"] == "stop",
                "cached": t.get("cache_n", 0), "processed": t["prompt_n"], "seconds": round(time.perf_counter() - t0, 4)}

    def close(self):
        if getattr(self, "proc", None) is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if not self._out.closed:
            self._out.close()


# ---------------------------------------------------------------- energy arithmetic

def split_cost(first: dict, long: dict, idle_w: float) -> dict:
    """What a picture costs and what a token costs, from two windows over the same pictures: one that stops after the first
    token and one that is forced to `length` tokens. The difference is the cost of the other length - 1 tokens.
    `*_incl`: idle power included; the others have it subtracted."""
    n, extra = first["n"], first["n"] * (long["length"] - 1)
    dj, ds = long["joules"] - first["joules"], long["seconds"] - first["seconds"]
    return {"token_j_incl": dj / extra, "token_j": (dj - idle_w * ds) / extra,
            "image_j_incl": first["joules"] / n, "image_j": (first["joules"] - idle_w * first["seconds"]) / n,
            "tokens_per_s": extra / ds, "image_s": first["seconds"] / n, "watts": dj / ds}


def read_ratio(ratios: list[float]) -> str | None:
    """How a low-precision / 16-bit energy ratio is read, one value per repetition: a difference counts only if every
    repetition points the same way and the mean is at least 5 % away from 1."""
    if not ratios:
        return None
    m = statistics.mean(ratios)
    if m <= 1 - SMALLEST_EFFECT and max(ratios) < 1:
        return "saves"
    if m >= 1 + SMALLEST_EFFECT and min(ratios) > 1:
        return "costs more"
    return "no clear difference"
