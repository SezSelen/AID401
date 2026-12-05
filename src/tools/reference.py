"""Owner: B
Normal reference images. MMAD gives each test image a list of similar normal templates
(train/good images); we use the first one, otherwise a fixed random train/good image.
"""
import glob
import os
import random

from PIL import Image

from src.common import load_config
from src.tools.regions import crop_zoom


def get_normal_ref(cls, item=None, seed=42):
    if item and item.get("ref_path") and os.path.exists(item["ref_path"]):
        return Image.open(item["ref_path"]).convert("RGB")
    root = load_config()["paths"]["data_root"]
    from src.tools.anomaly import images
    goods = images(os.path.join(root, "mmad", "VisA", cls, "train", "good", "*"))
    if not goods:
        return None
    return Image.open(random.Random(seed).choice(goods)).convert("RGB")


def ref_crop(ref_img, box, target_size, scale=2.0):
    """Same region from the reference after resizing it to the query image size (w, h).
    VisA parts are roughly aligned, so the same coordinates show the same part area."""
    if ref_img is None:
        return None
    return crop_zoom(ref_img.resize(target_size), box, scale)
