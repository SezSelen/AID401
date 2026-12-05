"""Owner: B
PatchCore (Roth et al., CVPR 2022), own compact implementation.
- Fit ONLY on mmad/VisA/<cls>/train/good (normal images) -> no test leakage.
- Memory bank of WideResNet50 layer2+layer3 patch features, reduced by greedy coreset.
- Anomaly map = distance of each test patch to its nearest normal patch.
- Maps are normalised per class so that 0.5 ~ the 99th percentile of normal pixels.
- Memory banks and heatmaps are stored on Drive so A and C reuse them.

Public API (shared contract):
    fit(cls)                       -> trains and saves the memory bank
    get_heatmap(image_path, cls)   -> (heatmap HxW float32 in [0,1] at original size, image_score float)
    precompute(cls)                -> caches heatmaps for every test image of cls
"""
import glob
import os
import random

import numpy as np

from src.common import fake_mode, load_config

IMG_SIZE = 320            # images are resized (no crop) so heatmaps cover the whole part
MAX_TRAIN_IMAGES = 300    # enough for PatchCore; keeps fitting to a few minutes on a T4
PATCH_KEEP = 0.25         # random fraction of patches per training image before coreset
CORESET_SIZE = 10000      # memory bank size
BLUR_SIGMA = 4            # in pixels of the original image (scaled with image size)

_MODELS = {}              # cls -> dict(bank, norm)
_EXTRACTOR = None


IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def images(pattern):
    """Sorted image files matching a glob pattern (MMAD folders also contain .txt captions)."""
    return sorted(p for p in glob.glob(pattern) if p.lower().endswith(IMG_EXT))


# ---------------------------------------------------------------- paths
def _aid_root():
    """Drive folder AID401 (parent of data/)."""
    return os.path.dirname(load_config()["paths"]["data_root"].rstrip("/"))


def _cat_dir(cls):
    cfg = load_config()
    return os.path.join(cfg["paths"]["data_root"], "mmad", "VisA", cls)


def _bank_path(cls):
    return os.path.join(_aid_root(), "weights", "visa", f"{cls}.pt")


def _cache_path(image_path, cls):
    # 'mmad/VisA/pcb1/test/bad/000.JPG' -> 'heatmaps/pcb1/test__bad__000.npz'
    rel = image_path.split(f"/{cls}/", 1)[-1].replace("/", "__")
    return os.path.join(_aid_root(), "heatmaps", cls, os.path.splitext(rel)[0] + ".npz")


# ---------------------------------------------------------------- features
def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _extractor():
    global _EXTRACTOR
    if _EXTRACTOR is None:
        import torch
        import torchvision
        net = torchvision.models.wide_resnet50_2(weights="IMAGENET1K_V1").eval().to(_device())
        feats = {}
        net.layer2.register_forward_hook(lambda m, i, o: feats.__setitem__("l2", o))
        net.layer3.register_forward_hook(lambda m, i, o: feats.__setitem__("l3", o))
        _EXTRACTOR = (net, feats)
    return _EXTRACTOR


def _load_tensor(paths):
    import torch
    from PIL import Image
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    xs = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
        xs.append((x - mean) / std)
    return torch.stack(xs).to(_device())


def _patch_features(paths):
    """Returns (B, h*w, 1536) locally aware patch features and the grid size h."""
    import torch
    import torch.nn.functional as F
    net, feats = _extractor()
    with torch.no_grad():
        net(_load_tensor(paths))
        l2 = F.avg_pool2d(feats["l2"], 3, 1, 1)                     # (B,512,40,40)
        l3 = F.avg_pool2d(feats["l3"], 3, 1, 1)                     # (B,1024,20,20)
        l3 = F.interpolate(l3, size=l2.shape[-2:], mode="bilinear", align_corners=False)
        f = torch.cat([l2, l3], dim=1)                              # (B,1536,40,40)
    B, C, h, w = f.shape
    return f.permute(0, 2, 3, 1).reshape(B, h * w, C), h


# ---------------------------------------------------------------- coreset
def _greedy_coreset(x, n, seed=42):
    """Approximate greedy k-center coreset on a random projection (as in PatchCore)."""
    import torch
    if len(x) <= n:
        return x
    g = torch.Generator(device=x.device).manual_seed(seed)
    proj = torch.randn(x.shape[1], 128, generator=g, device=x.device) / 128 ** 0.5
    z = x @ proj
    idx = [int(torch.randint(len(z), (1,), generator=g, device=x.device))]
    dmin = torch.cdist(z, z[idx[-1]:idx[-1] + 1]).squeeze(1)
    for _ in range(n - 1):
        i = int(torch.argmax(dmin))
        idx.append(i)
        dmin = torch.minimum(dmin, torch.cdist(z, z[i:i + 1]).squeeze(1))
    return x[idx]


# ---------------------------------------------------------------- core
def _raw_map(paths, bank):
    """Low-resolution anomaly maps (B, h, h) = nearest-neighbour distance to the bank."""
    import torch
    f, h = _patch_features(paths)
    out = []
    for fi in f:
        d = torch.cdist(fi, bank).min(dim=1).values                 # (h*w,)
        out.append(d.view(h, h))
    return torch.stack(out).cpu().numpy()


def _upsample_blur(low, size):
    import cv2
    w, h = size
    m = cv2.resize(low.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    sigma = BLUR_SIGMA * max(w, h) / IMG_SIZE
    return cv2.GaussianBlur(m, (0, 0), sigma)


def _normalise(m, norm):
    """0.5 == 99th percentile of normal pixels, clipped to [0,1]."""
    return np.clip(m / (2 * norm), 0, 1).astype(np.float32)


def fit(cls, seed=42, batch=16):
    import torch
    train = images(os.path.join(_cat_dir(cls), "train", "good", "*"))
    assert train, f"No training images for {cls} in {_cat_dir(cls)}"
    rng = random.Random(seed)
    rng.shuffle(train)
    calib = train[MAX_TRAIN_IMAGES:MAX_TRAIN_IMAGES + 50]       # held-out normals for normalisation
    train = train[:MAX_TRAIN_IMAGES]

    torch.manual_seed(seed)
    chunks = []
    for i in range(0, len(train), batch):
        f, _ = _patch_features(train[i:i + batch])
        f = f.reshape(-1, f.shape[-1])
        keep = torch.randperm(len(f), device=f.device)[: int(len(f) * PATCH_KEEP)]
        chunks.append(f[keep])
    bank = _greedy_coreset(torch.cat(chunks), CORESET_SIZE, seed)

    # normalisation constant from held-out normal images (never from test images)
    from PIL import Image
    vals = []
    for i in range(0, len(calib), batch):
        lows = _raw_map(calib[i:i + batch], bank)
        for p, low in zip(calib[i:i + batch], lows):
            vals.append(_upsample_blur(low, Image.open(p).size).ravel()[::50])
    norm = float(np.percentile(np.concatenate(vals), 99)) if vals else 1.0

    os.makedirs(os.path.dirname(_bank_path(cls)), exist_ok=True)
    torch.save({"bank": bank.half().cpu(), "norm": norm, "img_size": IMG_SIZE}, _bank_path(cls))
    _MODELS[cls] = {"bank": bank.float(), "norm": norm}
    print(f"[{cls}] bank {tuple(bank.shape)}  norm={norm:.3f}  saved -> {_bank_path(cls)}")


def _model(cls):
    if cls not in _MODELS:
        import torch
        ck = torch.load(_bank_path(cls), map_location=_device())
        _MODELS[cls] = {"bank": ck["bank"].float().to(_device()), "norm": ck["norm"]}
    return _MODELS[cls]


def get_heatmap(image_path, cls):
    """(heatmap HxW float32 in [0,1] at original image size, image_score float in [0,1])."""
    from PIL import Image
    size = Image.open(image_path).size
    if fake_mode():
        w, h = size
        hm = np.zeros((h, w), dtype=np.float32)
        hm[h // 4: h // 2, w // 4: w // 2] = 0.9
        return hm, 0.9

    cp = _cache_path(image_path, cls)
    if os.path.exists(cp):
        d = np.load(cp)
        low, norm = d["low"], float(d["norm"])
    else:
        m = _model(cls)
        low, norm = _raw_map([image_path], m["bank"])[0], m["norm"]
        os.makedirs(os.path.dirname(cp), exist_ok=True)
        np.savez_compressed(cp, low=low.astype(np.float16), norm=norm)
    hm = _normalise(_upsample_blur(low, size), norm)
    return hm, float(hm.max())


def precompute(cls, batch=16, split="test"):
    """Caches heatmaps for all images of a split; skips cached ones, so it can resume after a disconnect."""
    paths = images(os.path.join(_cat_dir(cls), split, "*", "*"))
    todo = [p for p in paths if not os.path.exists(_cache_path(p, cls))]
    m = _model(cls)
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        for p, low in zip(part, _raw_map(part, m["bank"])):
            cp = _cache_path(p, cls)
            os.makedirs(os.path.dirname(cp), exist_ok=True)
            np.savez_compressed(cp, low=low.astype(np.float16), norm=m["norm"])
        if (i // batch) % 4 == 0:
            print(f"[{cls}] {min(i + batch, len(todo))}/{len(todo)} cached")
    print(f"[{cls}] done: {len(paths)} images, {len(todo)} newly cached")
