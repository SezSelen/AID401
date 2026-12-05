"""Shared helpers (config, seeding). Changes need agreement from all three."""
import os
import random

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    cfg = yaml.safe_load(open(path or os.path.join(ROOT, "configs", "config.yaml")))
    if os.getenv("DATA_ROOT"):
        cfg["paths"]["data_root"] = os.environ["DATA_ROOT"]
    return cfg


def data_path(cfg, key):
    return os.path.join(cfg["paths"]["data_root"], cfg["paths"][key])


def set_seed(seed):
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def fake_mode():
    """FAKE=1 → fake tools and fake VLM, for developing without GPU or data."""
    return os.getenv("FAKE", "0") == "1"
