"""Owner: B
Boxes are pixel [x1, y1, x2, y2] in original image coordinates (x2, y2 exclusive).
"""
import numpy as np
from PIL import Image


def top_k_regions(heatmap, k=3, threshold=0.5, min_area_frac=0.0005):
    """Connected regions of heatmap >= threshold, ranked by their peak value.
    Returns [] when nothing exceeds the threshold (agent treats this as 'normal')."""
    import cv2
    mask = (heatmap >= threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_area = min_area_frac * heatmap.size
    regions = []
    for i in range(1, n):                        # 0 is background
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        peak = float(heatmap[labels == i].max())
        regions.append((peak, [int(x), int(y), int(x + w), int(y + h)]))
    regions.sort(key=lambda r: -r[0])
    return [box for _, box in regions[:k]]


def crop_zoom(img, box, scale=2.0, pad=0.15, min_side=64):
    """img: PIL.Image. Crops box plus context padding and enlarges it by `scale`."""
    x1, y1, x2, y2 = box
    pw = max(int((x2 - x1) * pad), (min_side - (x2 - x1)) // 2, 0)
    ph = max(int((y2 - y1) * pad), (min_side - (y2 - y1)) // 2, 0)
    c = img.crop((max(x1 - pw, 0), max(y1 - ph, 0), min(x2 + pw, img.width), min(y2 + ph, img.height)))
    return c.resize((max(int(c.width * scale), 1), max(int(c.height * scale), 1)), Image.BICUBIC)


def overlay(img, heatmap, alpha=0.45):
    """Heatmap drawn over the image (used by the demo and the 'heatmap always' baseline)."""
    import cv2
    hm = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    base = np.asarray(img.convert("RGB"), dtype=np.float32)
    return Image.fromarray((base * (1 - alpha) + hm * alpha).astype(np.uint8))
