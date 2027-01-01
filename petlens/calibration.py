"""Đo hiệu chuẩn Softmax trước lọc trên Oxford, không cập nhật demo."""
import hashlib
import json

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure

from . import appearance as ap
from .manual import softmax
from .paths import ROOT

RUN = ROOT / "runs/gpu_v3_20261231_171536_c91e31"
OUT = ROOT / "runs/review_v3"


def nll(logits, labels, temperature):
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    return (np.log(np.exp(z).sum(axis=1)) - z[np.arange(len(z)), labels]).mean()


def fit_temperature(logits, labels):
    if not len(labels) or not np.isfinite(logits).all():
        raise ValueError("Logits validation trống hoặc không hữu hạn.")
    return min(np.geomspace(0.05, 20, 201), key=lambda t: nll(logits, labels, t))


def reliability(probs, labels):
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    bins = np.searchsorted(np.arange(1, 10) / 10, confidence)
    table = pd.DataFrame(dict(bin=bins, confidence=confidence, accuracy=correct))
    grouped = table.groupby("bin")
    stats = grouped.mean()
    stats["n"] = grouped.size()
    ece = np.average(abs(stats.accuracy - stats.confidence), weights=stats.n)
    return stats, ece


def main():
    from .experiments import _extract_resnet_paths

    lock = json.loads((RUN / "lock.json").read_text())
    for key in ("models/clean.pt", "models/appearance/heads.npz", "splits.csv"):
        with (RUN / key).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != lock[key]:
                raise ValueError(f"Sai SHA-256 của {key}")
    torch.set_num_threads(4)
    encoder, names = ap.load_encoder("cpu", RUN / "models")
    with np.load(RUN / "models/appearance/heads.npz") as heads:
        w, b = heads["breed_w"], heads["breed_b"]
        if names != heads["names"].tolist():
            raise ValueError("Sai thứ tự lớp.")
    splits = pd.read_csv(RUN / "splits.csv")
    paths = pd.read_csv(ap.DATA / "images.csv", usecols=["image_id", "raw_path"])
    ox = splits[splits.source == "Oxford-IIIT Pet"].merge(paths, how="left", validate="one_to_one")
    val, test = ox[ox.role == "val_model"], ox[ox.role == "test"]
    if len(val) != 886 or len(test) != 1099 or set(val.component) & set(test.component):
        raise ValueError("Sai phép chia Oxford c91e31.")

    def extract(rows):
        raw = _extract_resnet_paths(encoder, rows.raw_path.tolist(), batch_size=24)
        return ap.unit_vectors(raw) @ w + b, np.array([names.index(x) for x in rows.breed])

    validation = extract(val)
    temperature = fit_temperature(*validation)
    evaluation = extract(test)
    original = pd.read_csv(RUN / "results/predictions.csv").set_index("image_id")
    predictions = np.array(names)[evaluation[0].argmax(axis=1)]
    changes = (predictions != original.loc[test.image_id, "breed_pred_raw"].to_numpy()).sum()
    print(f"Số Top-1 CPU khác bản T4: {changes}/{len(test)}")
    fig = Figure(figsize=(6, 5), layout="constrained")
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Hiệu chuẩn lý tưởng")
    results, bins = [], []
    for role, (logits, y) in [("val_model", validation), ("test", evaluation)]:
        for t in (1., temperature):
            p = softmax(logits / t)
            if not np.isfinite(p).all() or not np.array_equal(p.argmax(1), logits.argmax(1)):
                raise ValueError("Điểm không hữu hạn hoặc thay đổi Top-1.")
            stats, ece = reliability(p, y)
            results.append(dict(role=role, n=len(y), temperature=t, nll=nll(logits, y, t),
                                ece=ece, accuracy=(p.argmax(1) == y).mean()))
            bins.append(stats.assign(role=role, temperature=t))
            if role == "test":
                ax.plot(stats.confidence, stats.accuracy, "o-", label=f"T = {t:.3f} · ECE {ece:.2%}")
    ax.set(xlabel="Điểm Softmax trung bình", ylabel="Tỷ lệ đúng",
           title="Oxford test · 1.099 ảnh trước bộ lọc", xlim=(0, 1.02), ylim=(0, 1.02))
    ax.legend()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "reliability.png", dpi=160)
    pd.concat(bins).to_csv(OUT / "confidence_bins.csv")
    pd.DataFrame(results).to_csv(OUT / "calibration.csv", index=False)
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
