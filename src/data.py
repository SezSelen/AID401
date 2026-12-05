"""MMAD (VisA subset) loading and test/validation subset construction.

Owner: A (Data + Evaluation).

Item (shared contract):
    {id, cls, image, question, options, answer, subtask, ref_path, mask_path}
    - image, ref_path, mask_path are absolute file paths (strings); mask_path is
      None for normal images. Use load_image() / load_mask() to open them.
    - options is a dict {"A": "...", "B": "..."}; answer is the letter.

Usage:
    cfg = load_config()
    test = get_subset(cfg, "test")        # list[Item], built once, then cached
    img = load_image(test[0]["image"])    # PIL.Image
    FAKE=1 python -m src.data             # no data needed, synthetic items
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

# Keys under cfg["paths"] that live on Drive and are joined to data_root.
# outputs/ and results/ stay relative to the repo.
_DATA_KEYS = ("mmad_json", "mmad_images", "visa_root")


# --------------------------------------------------------------------------- config

def load_config(path: str = "configs/config.yaml") -> dict:
    """Read the YAML config and join Drive-relative paths to data_root."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg["paths"]["data_root"])
    for key in _DATA_KEYS:
        p = Path(cfg["paths"][key])
        cfg["paths"][key] = str(p if p.is_absolute() else root / p)
    return cfg


def is_fake() -> bool:
    return os.environ.get("FAKE", "0") == "1"


# --------------------------------------------------------------------------- MMAD

def _resolve(rel: str | None, img_root: Path, dataset: str, cls: str) -> str | None:
    """MMAD paths are either image-root relative ("VisA/pcb1/...") or
    category relative ("rgb_mask/..."). Return an absolute path or None."""
    if not rel:
        return None
    if rel.startswith(f"{dataset}/"):
        return str(img_root / rel)
    return str(img_root / dataset / cls / rel)


def load_mmad(cfg: dict) -> list[dict]:
    """All questions of the configured dataset, categories and subtasks as Items."""
    sub = cfg["subset"]
    dataset, classes, subtasks = sub["source"], set(sub["categories"]), set(sub["subtasks"])
    img_root = Path(cfg["paths"]["mmad_images"])

    with open(cfg["paths"]["mmad_json"]) as f:
        mmad = json.load(f)

    items = []
    for key, entry in mmad.items():
        parts = key.split("/")
        ds = entry.get("dataset", parts[0])
        cls = entry.get("category", parts[1] if len(parts) > 1 else "")
        if ds != dataset or cls not in classes:
            continue
        templates = entry.get("similar_templates") or entry.get("templates") or []
        ref = _resolve(templates[0], img_root, ds, cls) if templates else None
        mask = _resolve(entry.get("mask_path"), img_root, ds, cls)
        image = _resolve(key, img_root, ds, cls)
        for q_idx, qa in enumerate(entry.get("conversation", [])):
            if qa.get("type") not in subtasks:
                continue
            items.append({
                "id": f"{key}#{q_idx}",
                "cls": cls,
                "image": image,
                "question": qa["Question"],
                "options": qa["Options"],
                "answer": qa["Answer"].strip()[:1],   # letter only
                "subtask": qa["type"],
                "ref_path": ref,
                "mask_path": mask,
            })
    return items


# --------------------------------------------------------------------------- subset

def _image_of(item: dict) -> str:
    return item["id"].rsplit("#", 1)[0]


def _quotas(total: int, strata: list[tuple]) -> dict:
    """Split total evenly over strata; the remainder goes to the first ones."""
    base, rest = divmod(total, len(strata))
    return {s: base + (1 if i < rest else 0) for i, s in enumerate(strata)}


def build_subset(items: list[dict], cfg: dict) -> dict[str, list[dict]]:
    """Stratified, image-disjoint val/test split.

    Images are shuffled with the seed and assigned whole: all questions taken
    from one image land in the same split, so val and test never share an image.
    Validation is filled first (it is small), then test.
    """
    sub = cfg["subset"]
    keys = sub["stratify_by"]
    stratum = lambda it: tuple(it[k] for k in keys)
    strata = sorted({stratum(it) for it in items})
    room = {"val": _quotas(sub["val_size"], strata), "test": _quotas(sub["size"], strata)}

    by_image = defaultdict(list)
    for it in items:
        by_image[_image_of(it)].append(it)
    images = sorted(by_image)
    random.Random(cfg["seed"]).shuffle(images)

    out = {"val": [], "test": []}
    for img in images:
        for split in ("val", "test"):
            take = [it for it in by_image[img] if room[split][stratum(it)] > 0]
            if take:
                for it in take:
                    room[split][stratum(it)] -= 1
                out[split].extend(take)
                break   # image used; its other questions are dropped, never reused
    for split, left in room.items():
        short = {s: n for s, n in left.items() if n > 0}
        if short:
            print(f"[data] warning: {split} is short of questions for {short}")
    return out


def _subset_path(cfg: dict, split: str) -> Path:
    return Path(cfg["paths"]["outputs"]) / f"subset_{split}.json"


def get_subset(cfg: dict, split: str = "test", rebuild: bool = False) -> list[dict]:
    """Load outputs/subset_{split}.json, building both splits on first use."""
    if is_fake():
        return fake_items(cfg, n=10 if split == "test" else 4, split=split)
    path = _subset_path(cfg, split)
    if rebuild or not path.exists():
        splits = build_subset(load_mmad(cfg), cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        for name, rows in splits.items():
            with open(_subset_path(cfg, name), "w") as f:
                json.dump(rows, f, indent=1)
    with open(path) as f:
        return json.load(f)


_INDEX: dict[str, dict] = {}


def load_item(item_id: str, cfg: dict | None = None) -> dict:
    """Item by id from the cached val + test subsets."""
    if not _INDEX:
        cfg = cfg or load_config()
        for split in ("val", "test"):
            _INDEX.update({it["id"]: it for it in get_subset(cfg, split)})
    return _INDEX[item_id]


# --------------------------------------------------------------------------- files

def load_image(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")


def load_mask(path: str | None, size: tuple[int, int] | None = None) -> np.ndarray | None:
    """Binary mask (H, W) bool, resized to `size` (W, H) if given; None for normal."""
    if path is None:
        return None
    m = Image.open(path).convert("L")
    if size is not None and m.size != size:
        m = m.resize(size, Image.NEAREST)
    return np.array(m) > 0


def check_files(items: list[dict]) -> list[str]:
    """Paths referenced by items that do not exist on disk."""
    paths = {p for it in items for p in (it["image"], it["ref_path"], it["mask_path"]) if p}
    return sorted(p for p in paths if not Path(p).exists())


# --------------------------------------------------------------------------- FAKE=1

def fake_items(cfg: dict, n: int = 10, split: str = "test") -> list[dict]:
    """Synthetic items (noise images, square defect) for runs without data/GPU."""
    rng = np.random.default_rng(cfg["seed"] + (split == "val"))
    root = Path(cfg["paths"]["outputs"]) / "fake"
    root.mkdir(parents=True, exist_ok=True)
    ref = root / "ref.png"
    Image.fromarray(rng.integers(100, 140, (128, 128, 3), dtype=np.uint8)).save(ref)
    items = []
    for i in range(n):
        cls = cfg["subset"]["categories"][i % len(cfg["subset"]["categories"])]
        defect = i % 2 == 0
        img = rng.integers(100, 140, (128, 128, 3), dtype=np.uint8)
        mask_path = None
        if defect:
            img[40:70, 40:70] = 230
            mask = np.zeros((128, 128), dtype=np.uint8)
            mask[40:70, 40:70] = 255
            mask_path = str(root / f"{split}_{i}_mask.png")
            Image.fromarray(mask).save(mask_path)
        img_path = root / f"{split}_{i}.png"
        Image.fromarray(img).save(img_path)
        items.append({
            "id": f"fake/{split}/{i}#0", "cls": cls, "image": str(img_path),
            "question": "Is there any defect in the object?",
            "options": {"A": "Yes.", "B": "No."}, "answer": "A" if defect else "B",
            "subtask": "Anomaly Detection", "ref_path": str(ref), "mask_path": mask_path,
        })
    return items


# --------------------------------------------------------------------------- CLI

if __name__ == "__main__":
    cfg = load_config()
    for split in ("val", "test"):
        rows = get_subset(cfg, split, rebuild=(split == "val" and not is_fake()))  # build once
        counts = Counter((r["cls"], r["subtask"]) for r in rows)
        print(f"{split}: {len(rows)} questions, {len({_image_of(r) for r in rows})} images")
        for (cls, task), c in sorted(counts.items()):
            print(f"  {cls:10s} {task:22s} {c}")
        missing = check_files(rows)
        if missing:
            print(f"  missing files: {len(missing)} (e.g. {missing[0]})")
