"""Owner: A · Week 1
MMAD JSON → VisA questions. Shared contract:
Item = {id, cls, image, question, options, answer, subtask, ref_path, mask_path}
"""
import json
import os
import random

from src.common import data_path, load_config

_ITEMS = None


def _parse_mmad(cfg):
    """TODO (A): check against the real mmad.json in 01_data_check_A and adjust field names.
    Expected layout (verify!): {image_rel_path: {"image_path", "mask_path", "similar_templates",
    "conversation": [{"Question", "Answer", "Options": {"A": .., ...}, "type"}]}}"""
    raw = json.load(open(data_path(cfg, "mmad_json")))
    img_root = data_path(cfg, "mmad_images")
    items = []
    for key, rec in raw.items():
        if cfg["subset"]["source"] not in key:
            continue
        cls = key.split("/")[1] if "/" in key else "unknown"
        refs = rec.get("similar_templates") or []
        for qi, conv in enumerate(rec.get("conversation", [])):
            items.append({
                "id": f"{key}#{qi}",
                "cls": cls,
                "image": os.path.join(img_root, rec.get("image_path", key)),
                "question": conv["Question"],
                "options": conv["Options"],
                "answer": conv["Answer"],
                "subtask": conv.get("type", "unknown"),
                "ref_path": os.path.join(img_root, refs[0]) if refs else None,
                "mask_path": os.path.join(img_root, rec["mask_path"]) if rec.get("mask_path") else None,
            })
    return items


def _fake_items(n=10):
    from PIL import Image
    import tempfile
    items = []
    for i in range(n):
        p = os.path.join(tempfile.gettempdir(), f"fake_{i}.png")
        Image.new("RGB", (256, 256), "gray").save(p)
        items.append({"id": f"fake#{i}", "cls": "pcb1", "image": p,
                      "question": "Is there any defect in the object?",
                      "options": {"A": "Yes", "B": "No"}, "answer": "A" if i % 2 else "B",
                      "subtask": "Anomaly Detection", "ref_path": None, "mask_path": None})
    return items


def all_items(cfg=None):
    global _ITEMS
    if _ITEMS is None:
        from src.common import fake_mode
        cfg = cfg or load_config()
        _ITEMS = _fake_items() if fake_mode() else _parse_mmad(cfg)
    return _ITEMS


def load_item(item_id):
    return next(it for it in all_items() if it["id"] == item_id)


def get_split(split="test", cfg=None):
    """Fixed subset with seed; 'val' for calibration, 'test' for final numbers."""
    cfg = cfg or load_config()
    items = sorted(all_items(cfg), key=lambda x: x["id"])
    rng = random.Random(cfg["seed"])
    rng.shuffle(items)
    items = items[: cfg["subset"]["size"]]
    n_val = int(len(items) * cfg["subset"]["val_fraction"])
    return items[:n_val] if split == "val" else items[n_val:]
