"""Owner: B · Week 2
Per-category PatchCore (anomalib). Fit ONLY on VisA train/normal images. Heatmaps cached to disk.
"""
import os

import numpy as np

from src.common import ROOT, fake_mode, load_config

CACHE = os.path.join(ROOT, "outputs", "heatmaps")


def fit(cls):
    """TODO (B): train PatchCore for `cls` on train/good, save checkpoint to Drive (weights/visa/{cls}.ckpt)."""
    raise NotImplementedError


def get_heatmap(image_path, cls):
    """Returns (heatmap HxW float in [0,1] at original image size, image_score float)."""
    if fake_mode():
        from PIL import Image
        w, h = Image.open(image_path).size
        hm = np.zeros((h, w), dtype=np.float32)
        hm[h // 4: h // 2, w // 4: w // 2] = 0.9
        return hm, 0.9
    cache = os.path.join(CACHE, cls, os.path.basename(image_path) + ".npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["heatmap"], float(d["score"])
    raise NotImplementedError("TODO (B): run PatchCore inference, then np.savez(cache, heatmap=..., score=...)")
