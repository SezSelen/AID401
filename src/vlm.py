"""
VLM wrapper for Qwen3-VL-4B with deterministic settings and disk caching.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from pathlib import Path
from typing import Iterable, Optional

import torch
from PIL import Image # Python Imaging Library (PIL)
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

DEFAULT_MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_CACHE_DIR = "outputs/vlm_cache"
DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Set random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _image_digest(image: Image.Image) -> str:
    """Compute a deterministic SHA-256 digest of a PIL image's pixels and size."""
    rgb_img = image.convert("RGB")
    buf = io.BytesIO()
    rgb_img.save(buf, format="PNG")
    return hashlib.sha256(buf.getvalue()).hexdigest()


def _cache_key(
    model_id: str,
    prompt: str,
    images: list[Image.Image],
    seed: int,
    max_new_tokens: int,
) -> str:
    """Build a unique cache key from model, prompt, image contents, and generation params."""
    payload = {
        "model_id": model_id,
        "prompt": prompt,
        "image_digests": [_image_digest(img) for img in images],
        "temperature": 0.0,
        "do_sample": False,
        "seed": seed,
        "max_new_tokens": max_new_tokens,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class VLMClient:
    """Deterministic Qwen3-VL wrapper exposing `ask(images, prompt) -> str`."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        seed: int = DEFAULT_SEED,
        max_new_tokens: int = 256,
        use_cache: bool = True,
        dtype: Optional[torch.dtype] = None,
    ) -> None:
        self.model_id = model_id
        self.cache_dir = Path(cache_dir)
        self.seed = seed
        self.max_new_tokens = max_new_tokens
        self.use_cache = use_cache

        set_seed(self.seed)
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        if dtype is None:
            dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if not torch.cuda.is_available():
            self.model.to("cpu")
        self.model.eval()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _read_cache(self, key: str) -> Optional[str]:
        if not self.use_cache:
            return None
        path = self._cache_path(key)
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data.get("response")
        except (OSError, json.JSONDecodeError):
            return None

    def _write_cache(self, key: str, response: str) -> None:
        if not self.use_cache:
            return
        path = self._cache_path(key)
        tmp_path = path.with_suffix(".json.tmp")
        payload = {"key": key, "response": response}
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)

    def ask(self, images: list[Image.Image], prompt: str) -> str:
        """Run deterministic VLM inference (`temperature=0`) with disk caching."""
        pil_images = [img.convert("RGB") for img in images]
        key = _cache_key(
            model_id=self.model_id,
            prompt=prompt,
            images=pil_images,
            seed=self.seed,
            max_new_tokens=self.max_new_tokens,
        )
        cached = self._read_cache(key)
        if cached is not None:
            return cached

        set_seed(self.seed)
        content: list[dict] = [{"type": "image", "image": img} for img in pil_images]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        text_input = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(
            text=[text_input],
            images=pil_images if pil_images else None,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=0.0,
                top_p=1.0,
            )

        input_ids = inputs["input_ids"]
        trimmed_ids = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            trimmed_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        self._write_cache(key, output_text)
        return output_text


_DEFAULT_CLIENT: Optional[VLMClient] = None


def get_vlm_client(**kwargs) -> VLMClient:
    """Return a singleton `VLMClient` instance configured with default or passed kwargs."""
    global _DEFAULT_CLIENT
    if _DEFAULT_CLIENT is None or kwargs:
        client = VLMClient(**kwargs)
        if _DEFAULT_CLIENT is None and not kwargs:
            _DEFAULT_CLIENT = client
        return client
    return _DEFAULT_CLIENT


def ask(images: list[Image.Image], prompt: str) -> str:
    """Module-level contract function: `ask(images: list[PIL.Image], prompt: str) -> str`."""
    return get_vlm_client().ask(images, prompt)


def parse_answer_letter(
    text: str,
    valid_letters: Iterable[str] = ("A", "B", "C", "D", "E"),
) -> str:
    """Extract a multiple-choice answer letter from model output, or '' if none found."""
    allowed = [letter.upper() for letter in valid_letters]
    if not text or not allowed:
        return ""

    pattern_group = "|".join(re.escape(letter) for letter in allowed)
    cleaned = text.strip()

    # 1. Explicit answer phrasing like "Answer: B" or "Final answer is (C)"
    explicit_matches = re.findall(
        rf"(?:answer|option|choice)\s*(?:is|:)?\s*\(?({pattern_group})\)?\b",
        cleaned,
        flags=re.IGNORECASE,
    )
    if explicit_matches:
        return explicit_matches[-1].upper()

    # 2. Standalone letter at start or end of text / lines (e.g., "A", "(B)", "D.")
    standalone_matches = re.findall(
        rf"(?:^|\n|\s)[\(\[]?({pattern_group})[\)\]\.,:]?(?:$|\n|\s)",
        cleaned,
        flags=re.IGNORECASE,
    )
    if standalone_matches:
        return standalone_matches[-1].upper()

    return ""