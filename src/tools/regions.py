"""Owner: B · Week 2. Boxes are pixel [x1, y1, x2, y2] in original image coordinates."""
import numpy as np
from PIL import Image


def top_k_regions(heatmap, k=3, threshold=0.5):
    """TODO (B): replace with connected components (cv2.connectedComponentsWithStats) ranked by peak value."""
    ys, xs = np.where(heatmap >= threshold)
    if len(xs) == 0:
        return []
    return [[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]][:k]


def crop_zoom(img, box, scale=2.0, pad=0.15):
    """img: PIL.Image. Returns zoomed PIL crop with some context padding."""
    x1, y1, x2, y2 = box
    pw, ph = int((x2 - x1) * pad), int((y2 - y1) * pad)
    c = img.crop((max(x1 - pw, 0), max(y1 - ph, 0), min(x2 + pw, img.width), min(y2 + ph, img.height)))
    return c.resize((max(int(c.width * scale), 1), max(int(c.height * scale), 1)), Image.BICUBIC)
