"""Phân loại trực tiếp trên Oxford. Dùng cùng quy tắc khi đánh giá và phục vụ Flask."""
import csv
import json

import numpy as np

from .appearance import TRAITS, predict_trait
from .manual import softmax
from .paths import ROOT
from .v31 import BASE, digest

RUN = ROOT / "runs/breed37"
DEMO = RUN / "demo"


def load_head(names, folder=RUN):
    params = folder / "softmax.npz"
    record = json.loads((folder / "selection.json").read_text(encoding="utf8"))
    expected = json.loads((BASE / "lock.json").read_text())
    grid, calibration = folder / "validation.csv", folder / "calibration.csv"
    with grid.open(encoding="utf8") as f:
        selected = [r for r in csv.DictReader(f) if r["selected"] == "True"]
    with calibration.open(encoding="utf8") as f:
        temperatures = list(csv.DictReader(f))
    if (digest(params) != record["sha256"] or record["encoder"] != expected["models/clean.pt"]
            or record["splits"] != expected["splits.csv"] or record["names"] != list(names)
            or digest(grid) != record["validation"] or digest(calibration) != record["calibration"]
            or len(selected) != 1 or len(temperatures) != 2
            or any(selected[0][k] != str(record[k]) for k in ("model", "C", "flip"))
            or float(temperatures[1]["temperature"]) != record["temperature"]
            or len(set(names)) != 37 or type(record["flip"]) is not bool
            or not 0.05 <= record["temperature"] <= 20):
        raise ValueError("Sai mô hình 37 giống, thứ tự nhãn hoặc cấu hình.")
    with np.load(params, allow_pickle=False) as data:
        w, b = data["w"], data["b"]
    if (w.shape != (2048, 37) or b.shape != (37,) or not np.isfinite(w).all()
            or not np.isfinite(b).all()):
        raise ValueError("Tham số Softmax không hợp lệ.")
    return record, w, b


def logits(x, w, b, mirrored=None):
    # Lớp cuối tuyến tính nên lấy trung bình hai vector tương đương trung bình logits.
    if mirrored is not None:
        if x.shape != mirrored.shape:
            raise ValueError("Thiếu vector của ảnh lật.")
        x = (x + mirrored) / 2
    return x @ w + b


def predict(x, head, traits):
    record, w, b = head
    if x.shape != (1 + int(record["flip"]), 2048):
        raise ValueError("Số hướng ảnh không khớp cấu hình.")
    z = logits(x[:1], w, b, x[1:] if record["flip"] else None)
    scores = softmax(z / record["temperature"])[0]
    order = np.argsort(-scores, kind="stable")[:3]
    top = [dict(name=record["names"][k], score=float(scores[k])) for k in order]
    attrs = {k: str(predict_trait(x[:1], traits, k)[0]) for k in TRAITS}
    return dict(status="accepted", top=top, attributes=attrs)
