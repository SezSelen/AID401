"""Owner: B · Week 2"""
from PIL import Image

from src.tools.regions import crop_zoom


def get_normal_ref(cls, item=None):
    """Prefer the item's MMAD reference (ref_path); otherwise TODO (B): pick a VisA train/good image of `cls`."""
    if item and item.get("ref_path"):
        return Image.open(item["ref_path"]).convert("RGB")
    return None


def ref_crop(ref_img, box, target_size, scale=2.0):
    """Same region from the reference, after resizing the reference to the query image size."""
    if ref_img is None:
        return None
    return crop_zoom(ref_img.resize(target_size), box, scale)
