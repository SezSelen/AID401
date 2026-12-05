"""Evaluation metrics: MCQ accuracy, image-level F1/AUROC, mask hit-rate.

Owner: A (Data + Evaluation).

Input rows follow the shared Prediction contract:
    {id, method, pred, correct, n_vlm_calls, chosen_box, seed}
plus an optional "score" in [0, 1] (probability the part is defective). When a
row has no score, AUROC is computed from the hard Yes/No prediction, which
equals balanced accuracy (TPR + TNR) / 2; the report states this.

Output rows follow the shared CSV contract:
    method | subtask | n | acc | f1 | auroc | mask_hit | avg_vlm_calls | seed
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score

from src.data import load_mask

CSV_COLUMNS = ["method", "subtask", "n", "acc", "f1", "auroc", "mask_hit", "avg_vlm_calls", "seed"]
DISCRIMINATION = "Anomaly Detection"
NAN = float("nan")


# --------------------------------------------------------------------------- accuracy

def mcq_acc(rows: list[dict]) -> float:
    """Fraction of rows with correct == True. A failed parse counts as wrong."""
    return float(np.mean([bool(r["correct"]) for r in rows])) if rows else NAN


def bootstrap_ci(correct: list[bool], n_boot: int = 1000, seed: int = 42,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for accuracy."""
    x = np.asarray(correct, dtype=float)
    if len(x) == 0:
        return NAN, NAN
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


# --------------------------------------------------------------------------- image level

def yes_letter(options: dict) -> str | None:
    """The option letter whose text means "Yes" (A is not guaranteed)."""
    for letter, text in options.items():
        if str(text).strip().lower().startswith("yes"):
            return letter
    return None


def binary_f1_auroc(rows: list[dict], items: dict[str, dict]) -> tuple[float, float]:
    """Image-level F1 and AUROC for anomaly discrimination (defective = positive).

    A prediction that is neither option (parse failure) is counted as the wrong class.
    """
    y_true, y_pred, y_score = [], [], []
    for r in rows:
        it = items[r["id"]]
        yes = yes_letter(it["options"])
        if yes is None:
            continue
        t = int(it["answer"] == yes)
        p = int(r["pred"] == yes) if r["pred"] in it["options"] else 1 - t
        y_true.append(t)
        y_pred.append(p)
        y_score.append(float(r["score"]) if r.get("score") is not None else p)
    if not y_true:
        return NAN, NAN
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    auroc = float(roc_auc_score(y_true, y_score)) if len(set(y_true)) == 2 else NAN
    return f1, auroc


# --------------------------------------------------------------------------- localization

def mask_hit(box: list[float] | None, mask: np.ndarray | None, rule: str = "any_overlap") -> bool:
    """Does the box [x1, y1, x2, y2] (original pixel coords) hit the GT mask?

    any_overlap: the box covers at least one defect pixel. A missing box is a miss.
    """
    if box is None or mask is None:
        return False
    if rule != "any_overlap":
        raise ValueError(f"unknown mask_hit rule: {rule}")
    h, w = mask.shape
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, x2 = sorted((max(0, min(w, x1)), max(0, min(w, x2))))
    y1, y2 = sorted((max(0, min(h, y1)), max(0, min(h, y2))))
    return bool(mask[y1:y2, x1:x2].any())


def mask_hit_rate(rows: list[dict], items: dict[str, dict], rule: str = "any_overlap") -> float:
    """Hit-rate over defective images, for methods that output boxes.

    NaN when no row has a chosen_box (method does not localize) or no item has a mask.
    """
    if not any(r.get("chosen_box") is not None for r in rows):
        return NAN
    hits = []
    for r in rows:
        it = items[r["id"]]
        if it["mask_path"] is None:
            continue
        size = Image.open(it["image"]).size          # header only, cheap
        hits.append(mask_hit(r.get("chosen_box"), load_mask(it["mask_path"], size), rule))
    return float(np.mean(hits)) if hits else NAN


# --------------------------------------------------------------------------- summary + CSV

def summarize(rows: list[dict], items: dict[str, dict], method: str, seed: int,
              rule: str = "any_overlap") -> list[dict]:
    """One CSV row per subtask plus an "all" row."""
    groups = {"all": rows}
    for r in rows:
        groups.setdefault(items[r["id"]]["subtask"], []).append(r)
    out = []
    for subtask, g in groups.items():
        f1, auroc = (binary_f1_auroc(g, items)
                     if subtask == DISCRIMINATION else (NAN, NAN))
        out.append({
            "method": method, "subtask": subtask, "n": len(g),
            "acc": mcq_acc(g), "f1": f1, "auroc": auroc,
            "mask_hit": mask_hit_rate(g, items, rule),
            "avg_vlm_calls": float(np.mean([r["n_vlm_calls"] for r in g])) if g else NAN,
            "seed": seed,
        })
    return out


def _fmt(v):
    return "" if isinstance(v, float) and math.isnan(v) else (round(v, 4) if isinstance(v, float) else v)


def append_results(new_rows: list[dict], path: str | Path) -> None:
    """Write rows to the results CSV, replacing rows with the same (method, subtask, seed)."""
    path = Path(path)
    key = lambda r: (str(r["method"]), str(r["subtask"]), str(r["seed"]))
    kept = []
    if path.exists():
        with open(path, newline="") as f:
            new_keys = {key(r) for r in new_rows}
            kept = [r for r in csv.DictReader(f) if key(r) not in new_keys]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(kept)
        w.writerows({c: _fmt(r[c]) for c in CSV_COLUMNS} for r in new_rows)
