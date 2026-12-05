"""Owner: A · Week 1"""
import numpy as np


def mcq_acc(preds):
    return float(np.mean([p["correct"] for p in preds])) if preds else 0.0


def image_f1_auroc(y_true, y_pred, y_score=None):
    from sklearn.metrics import f1_score, roc_auc_score
    out = {"f1": f1_score(y_true, y_pred, zero_division=0), "auroc": None}
    if y_score is not None and len(set(y_true)) > 1:
        out["auroc"] = roc_auc_score(y_true, y_score)
    return out


def mask_hit(box, mask_path):
    """1 if the chosen box overlaps any defect pixel in the GT mask, else 0."""
    if box is None or mask_path is None:
        return None
    from PIL import Image
    m = np.array(Image.open(mask_path).convert("L")) > 0
    x1, y1, x2, y2 = [int(v) for v in box]
    return int(m[max(y1, 0):y2, max(x1, 0):x2].any())
