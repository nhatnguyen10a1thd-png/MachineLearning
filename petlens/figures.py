"""Vẽ lại từ CSV để có thể làm báo cáo mà không phải train lại."""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from .paths import RESULTS_DIR as OUT
GREEN = "#116653"
GOLD = "#ce7224"


def read(name):
    with (OUT / f"{name}.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


def eda():
    rows = read("split")
    train = [r for r in rows if r["split"] == "train"]
    names = sorted({r["id"].rsplit("_", 1)[0].replace("_", " ").title() for r in train})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    left.hist([100*float(r["pet_area"]) for r in train], bins=20, color=GREEN, rwidth=.94)
    left.set(xlabel="Tỷ lệ điểm ảnh thú cưng (%)", ylabel="Số ảnh", title="Kích thước vùng thú cưng · Train")
    right.scatter([int(r["width"]) for r in train], [int(r["height"]) for r in train],
                  s=13, alpha=.35, color=GOLD)
    right.set(xlabel="Chiều rộng (px)", ylabel="Chiều cao (px)", title="Độ phân giải ảnh gốc · Train")
    save(fig, "data")
    fig, ax = plt.subplots(figsize=(14, 5))
    base = np.zeros(len(names))
    for part, color in zip(["train", "val", "test"], [GREEN, GOLD, "#8dbab2"]):
        values = [r["id"].rsplit("_", 1)[0].replace("_", " ").title()
                  for r in rows if r["split"] == part]
        counts = np.array([values.count(name) for name in names])
        ax.bar(names, counts, bottom=base, label=part, color=color)
        base += counts
    ax.tick_params(axis="x", labelrotation=90, labelsize=9)
    ax.legend(ncol=3, loc="lower center")
    ax.set(title="Phân bố 37 giống theo tập dữ liệu", ylabel="Số ảnh")
    save(fig, "distribution")


def training():
    chosen = json.loads((OUT / "selected.json").read_text())
    fig, axes = plt.subplots(len(chosen), 3, figsize=(13, 3.6*len(chosen)), squeeze=False)
    for name, panels in zip(chosen, axes):
        rows = read(name)
        for ax, metric in zip(panels, ["loss", "acc", "iou"]):
            for part, color in [("train", GREEN), ("val", GOLD)]:
                ax.plot(range(1, len(rows)+1), [float(r[part+"_"+metric]) for r in rows],
                        ".-", label=part, color=color)
            ax.set(title=f"{name} · {metric}", xlabel="Epoch")
            ax.grid(alpha=.18)
            ax.legend()
    save(fig, "learning")


def compare_learning():
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex="col")
    for (ax, acc), task, title in zip(axes.T, ["logistic", "softmax"],
                                     ["Buổi 7 · Logistic", "Buổi 8 · Softmax"]):
        history = read(f"compare/{task}_history")
        scores = read(f"compare/{task}_fit")
        steps = [int(r["epoch"]) for r in history]
        for part, label, color in [("train", "train", GREEN), ("val", "validation", GOLD)]:
            loss = [float(r[f"{part}_loss"]) for r in history]
            final = next(r for r in scores if r["method"] == "sklearn" and r["split"] == part)
            for panel, values, metric in [(ax, loss, "loss"),
                                          (acc, [float(r[f"{part}_acc"]) for r in history], "accuracy")]:
                panel.plot(steps, values, color=color, label=f"Tự viết · {label}")
                panel.axhline(float(final[metric]), ls="--", color=color, label=f"Sklearn · {label}")
        ax.set(ylabel="Cross-entropy", title=title, xscale="log", ylim=(0, None))
        acc.set(xlabel="Epoch của bản tự viết (thang log)", ylabel="Accuracy", ylim=(0, 1.03))
        for panel in (ax, acc):
            panel.grid(alpha=.16)
        ax.legend(fontsize=8)
    save(fig, "compare/learning")


def errors():
    rows = read("predictions")
    names = sorted({r["actual"] for r in rows})
    matrix = confusion_matrix([r["actual"] for r in rows], [r["predicted"] for r in rows],
                              labels=names)
    fig, ax = plt.subplots(figsize=(12, 11))
    ax.imshow(matrix, cmap="BuGn")
    ax.set_xticks(range(37), names, rotation=90, fontsize=8)
    ax.set_yticks(range(37), names, fontsize=8)
    ax.set(xlabel="Dự đoán", ylabel="Nhãn thật", title="Ma trận nhầm lẫn trên tập test · Số ảnh")
    for i, j in zip(*np.nonzero(matrix)):
        ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=7,
                color="white" if matrix[i, j] > 55 else "#14332c")
    save(fig, "confusion")


if __name__ == "__main__":
    eda()
    training()
    errors()
    if (OUT / "compare/softmax_fit.csv").exists():
        compare_learning()
