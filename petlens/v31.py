"""Nạp riêng ba tham số mảng trắng V3.1 trên đúng mô hình nền V3."""
import hashlib
import json

import numpy as np

from .paths import MODELS_DIR, ROOT

RUN = ROOT / "runs/v3_1"
BASE = ROOT / "runs/gpu_v3_20261231_171536_c91e31"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_base():
    lock = json.loads((BASE / "lock.json").read_text())
    for name in ("clean.pt", "appearance/heads.npz"):
        if digest(MODELS_DIR / name) != lock["models/" + name]:
            raise ValueError(f"V3.1 cần đúng trọng số c91e31: {name}")
    return lock


def load_patch(folder=RUN):
    lock = check_base()
    selection = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    path = folder / "white_patch.npz"
    if (selection["base"] != lock["models/appearance/heads.npz"]
            or selection["encoder"] != lock["models/clean.pt"]
            or selection["splits"] != lock["splits.csv"]
            or digest(path) != selection["sha256"]):
        raise ValueError("Sai mô hình nền hoặc SHA-256 nhánh mảng trắng V3.1.")
    with np.load(path, allow_pickle=False) as data:
        patch = dict(data)
    shapes = {"white_patch_w": (2048,), "white_patch_b": (), "white_patch_threshold": ()}
    if (patch.keys() != shapes.keys()
            or any(patch[k].shape != shape or not np.isfinite(patch[k]).all() for k, shape in shapes.items())
            or not 0.5 <= selection["threshold"] <= 1
            or float(patch["white_patch_threshold"]) != selection["threshold"]):
        raise ValueError("Tham số mảng trắng V3.1 không hợp lệ.")
    return patch
