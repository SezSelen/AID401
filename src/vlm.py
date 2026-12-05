"""Owner: C · Week 1
Contract: ask(images: list[PIL.Image], prompt: str) -> str   (temperature=0, cached)
"""
import hashlib
import io
import json
import os
import re

from src.common import ROOT, fake_mode, load_config

_MODEL = _PROC = None
_CACHE = None


def _cache_path():
    return os.path.join(ROOT, load_config()["vlm"]["cache"])


def _load_cache():
    global _CACHE
    if _CACHE is None:
        _CACHE = {}
        if os.path.exists(_cache_path()):
            for line in open(_cache_path()):
                r = json.loads(line)
                _CACHE[r["k"]] = r["v"]
    return _CACHE


def _key(images, prompt, model):
    h = hashlib.sha256((model + prompt).encode())
    for im in images:
        b = io.BytesIO()
        im.save(b, format="PNG")
        h.update(b.getvalue())
    return h.hexdigest()


def _load_model(name):
    global _MODEL, _PROC
    if _MODEL is None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        _MODEL = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            name, torch_dtype=torch.float16, device_map="auto")
        _PROC = AutoProcessor.from_pretrained(name)
    return _MODEL, _PROC


def ask(images, prompt):
    if fake_mode():
        return "A"
    cfg = load_config()["vlm"]
    cache = _load_cache()
    k = _key(images, prompt, cfg["name"])
    if k in cache:
        return cache[k]

    model, proc = _load_model(cfg["name"])
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
    text = proc.apply_chat_template([{"role": "user", "content": content}],
                                    tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=images or None, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=cfg["max_new_tokens"], do_sample=False)
    ans = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()

    cache[k] = ans
    with open(_cache_path(), "a") as f:
        f.write(json.dumps({"k": k, "v": ans}) + "\n")
    return ans


def parse_letter(text, options=("A", "B", "C", "D", "E")):
    m = re.search(r"\b([A-E])\b", text.upper())
    return m.group(1) if m and m.group(1) in options else None
