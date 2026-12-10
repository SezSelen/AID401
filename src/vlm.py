"""
Owner: C · VLM wrapper for Qwen3-VL-4B (deterministic, disk-cached).

Contract:  ask(images: list[PIL.Image], prompt: str) -> str
Helpers:   parse_letter(text, letters, options=None) -> "A".."E" or ""
           parse_yes_no(text) -> True / False / None

- Greedy decoding (do_sample=False) == temperature 0, so outputs are deterministic.
- Every response is cached on disk (one small JSON per call). On Colab the cache goes to
  Drive (<AID401>/vlm_cache), so a disconnect loses nothing; override with $VLM_CACHE_DIR.
- Images are downscaled to at most MAX_PIXELS before inference (speed; VisA images are large).
- FAKE=1 returns a fixed answer without loading the model (develop without a GPU).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Iterable, Optional

from PIL import Image

from src.common import ROOT, fake_mode, load_config

DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_SEED = 42
DEFAULT_MAX_NEW_TOKENS = 64
MAX_PIXELS = 768 * 768          # ~576 visual tokens per image for Qwen3-VL
FAKE_RESPONSE = "A. YES"


# --------------------------------------------------------------------------- setup helpers
def set_seed(seed: int = DEFAULT_SEED) -> None:
    import torch
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cfg() -> dict:
    try:
        return load_config()
    except Exception:            # config missing / unreadable -> use defaults
        return {}


def default_cache_dir() -> Path:
    """$VLM_CACHE_DIR > Drive folder next to data/ (Colab) > repo outputs/vlm_cache."""
    if os.getenv("VLM_CACHE_DIR"):
        return Path(os.environ["VLM_CACHE_DIR"])
    data_root = os.getenv("DATA_ROOT") or _cfg().get("paths", {}).get("data_root", "")
    candidates = [os.path.dirname(str(data_root).rstrip("/")), "/content/drive/MyDrive/AID401"]
    for aid_root in candidates:
        if aid_root and os.path.isdir(aid_root):
            return Path(aid_root) / "vlm_cache"
    if os.path.isdir("/content"):      # on Colab but Drive not found: cache dies with the runtime
        import warnings
        warnings.warn(f"VLM cache is NOT on Drive (checked {candidates}); answers are lost when the "
                      "runtime ends. Mount Drive or set $VLM_CACHE_DIR.")
    return Path(ROOT) / "outputs" / "vlm_cache"


def _downscale(img: Image.Image, max_pixels: int = MAX_PIXELS) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    if w * h <= max_pixels:
        return img
    s = (max_pixels / (w * h)) ** 0.5
    return img.resize((max(int(w * s), 1), max(int(h * s), 1)), Image.BICUBIC)


def _image_digest(img: Image.Image) -> str:
    """Fast deterministic hash of raw pixels (no PNG re-encoding)."""
    h = hashlib.sha256(f"{img.mode}{img.size}".encode())
    h.update(img.tobytes())
    return h.hexdigest()


def _cache_key(model_id, prompt, images, seed, max_new_tokens, max_pixels, dtype="") -> str:
    payload = {
        "model_id": model_id, "prompt": prompt, "dtype": dtype,
        "image_digests": [_image_digest(im) for im in images],
        "decoding": "greedy", "seed": seed,
        "max_new_tokens": max_new_tokens, "max_pixels": max_pixels,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- client
class VLMClient:
    """Deterministic Qwen3-VL wrapper exposing `ask(images, prompt) -> str`."""

    def __init__(self, model_id: Optional[str] = None, cache_dir=None, seed: int = DEFAULT_SEED,
                 max_new_tokens: Optional[int] = None, max_pixels: int = MAX_PIXELS,
                 use_cache: bool = True, dtype=None) -> None:
        vcfg = _cfg().get("vlm", {})
        self.model_id = model_id or vcfg.get("name", DEFAULT_MODEL_ID)
        self.max_new_tokens = max_new_tokens or vcfg.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS)
        self.max_pixels = max_pixels
        self.seed = seed
        self.use_cache = use_cache
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache_dir()
        self.n_generated = 0      # real model calls (cache misses), for logging
        self._mem: dict[str, str] = {}   # in-process copy: Drive can lag before a new file is visible
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.fake = fake_mode()
        self.dtype_name = "fake"
        if self.fake:
            self.model = self.processor = None
            return

        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        set_seed(seed)
        if dtype is None:
            if torch.cuda.is_available():
                # Native bf16 needs compute capability >= 8 (A100, L4, ...). On a T4 (7.5)
                # torch.cuda.is_bf16_supported() is True via slow emulation -> use fp16 there.
                major, _ = torch.cuda.get_device_capability()
                dtype = torch.bfloat16 if major >= 8 else torch.float16
            else:
                dtype = torch.float32
        self.dtype_name = str(dtype).replace("torch.", "")   # fp16 vs bf16 answers can differ
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_id, torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        ).eval()

    # -- cache
    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def _read_cache(self, key: str) -> Optional[str]:
        if key in self._mem:
            return self._mem[key]
        p = self._cache_path(key)
        if not (self.use_cache and p.exists()):
            return None
        try:
            resp = json.loads(p.read_text(encoding="utf-8")).get("response")
            if resp is not None:
                self._mem[key] = resp
            return resp
        except (OSError, json.JSONDecodeError):
            return None

    def _write_cache(self, key: str, prompt: str, response: str) -> None:
        if not self.use_cache:
            return
        self._mem[key] = response
        p = self._cache_path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"model_id": self.model_id, "prompt": prompt, "response": response},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, p)        # atomic: a disconnect never leaves a half-written file

    # -- inference
    def ask(self, images: list[Image.Image], prompt: str) -> str:
        if self.fake:
            return FAKE_RESPONSE
        imgs = [_downscale(im, self.max_pixels) for im in images]
        key = _cache_key(self.model_id, prompt, imgs, self.seed, self.max_new_tokens, self.max_pixels,
                         self.dtype_name)
        cached = self._read_cache(key)
        if cached is not None:
            return cached

        import torch
        set_seed(self.seed)
        content = [{"type": "image", "image": im} for im in imgs] + [{"type": "text", "text": prompt}]
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=imgs or None, padding=True, return_tensors="pt")
        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        response = self.processor.decode(new_tokens, skip_special_tokens=True).strip()

        self.n_generated += 1
        self._write_cache(key, prompt, response)
        return response


_CLIENT: Optional[VLMClient] = None


def get_vlm_client(**kwargs) -> VLMClient:
    """Shared client: the model is loaded once per process (kwargs only apply on first call)."""
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = VLMClient(**kwargs)
    return _CLIENT


def ask(images: list[Image.Image], prompt: str) -> str:
    """Contract function: ask(images: list[PIL.Image], prompt: str) -> str."""
    return get_vlm_client().ask(images, prompt)


# --------------------------------------------------------------------------- parsing
def parse_letter(text: str, letters: Iterable[str] = ("A", "B", "C", "D", "E"),
                 options: Optional[dict] = None) -> str:
    """Extract the chosen option letter, or '' if none is found.

    Letters are matched case-sensitively, so the English article "a" is never read as option A.
    Order: (1) letter at the very start ("B", "(B)", "B. Yes", "B: ..."),
           (2) explicit "Answer: B" / "answer is (B)",
           (3) a letter alone on a line or written as "(B)" / "B)",
           (4) the response starts with an option's text (e.g. "Yes, ..." -> letter of "Yes").
    """
    if not text:
        return ""
    allowed = [str(l).strip().upper() for l in letters if str(l).strip()]
    if not allowed:
        return ""
    L = "|".join(re.escape(l) for l in allowed)
    t = text.strip()

    m = re.match(rf"^[\(\[\*]*({L})(?:[\)\]\.\:,\*]|\s*$|\s*\n)", t)
    if m:
        return m.group(1)
    m = re.findall(rf"(?i:answer)(?:\s+is)?\s*[:\-]?\s*[\(\[\*]*({L})(?![A-Za-z])", t)
    if m:
        return m[-1]
    m = re.findall(rf"(?m)^\s*\**({L})\**\s*$|[\(\[]({L})[\)\]]", t)
    if m:
        a, b = m[0]
        return a or b
    if options:
        low = t.lower()
        for letter, opt in options.items():
            opt = str(opt).strip().lower().rstrip(".")
            if letter in allowed and opt and low.startswith(opt):
                return letter
    return ""


def parse_answer_letter(text: str, valid_letters: Iterable[str] = ("A", "B", "C", "D", "E")) -> str:
    """Backwards-compatible name used in notebook 03."""
    return parse_letter(text, valid_letters)


def parse_yes_no(text: str) -> Optional[bool]:
    """First YES/NO word in the response -> True/False; None if neither appears."""
    m = re.search(r"\b(yes|no)\b", text or "", flags=re.IGNORECASE)
    return None if m is None else m.group(1).lower() == "yes"
