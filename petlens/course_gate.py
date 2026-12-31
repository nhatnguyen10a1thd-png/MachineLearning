"""So sánh bộ lọc mèo bằng kiểm tra chéo 5 lượt, tách theo giống."""
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import BernoulliNB
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from . import appearance as ap, cat_gate as cg, clip_gate

# Tất cả mô hình dùng hai điểm ngữ nghĩa. Chỉ nhánh Logistic dùng thêm vector ảnh.
CASES = ("previous", "scores", "tree", "bayes", "pca16", "pca64", "agreement", "lr1", "lr5")


def study_features(features, clip, sig, w):
    x = ap.unit_vectors(features)
    logits = x @ w["breed_w"] + w["breed_b"]
    score = ap.clip_gate_scores(x, clip, w["centers"], w["clip_text"], w["clip_factor"])
    pair, vectors = cg.signals(score, clip, sig, w["cat_text"])
    cats = w["cat_labels"]
    idx = np.flatnonzero(cats[:len(w["names"])])
    probs = np.sort(ap.softmax(logits[:, idx]), axis=1)
    gap = probs[:, -1] - probs[:, -2]

    def standardize(a):
        return (a - a.mean(1, keepdims=True)) / np.maximum(a.std(1, keepdims=True), 1e-7)

    a = standardize(clip @ w["clip_text"][cats].T)
    b = standardize(sig @ w["cat_text"].T)
    best = idx[(a + b)[:, :len(idx)].argmax(1)]
    match = (x * w["centers"][best]).sum(axis=1)
    return pair, vectors, np.column_stack([pair, gap, match])


def validate_rows(rows):
    if (not rows.role.isin(["gate_fit", "val_model", "cat_fit"]).all()
            or not rows.species.eq("cat").all() or not rows.image_id.is_unique
            or not rows.scope.isin(["known", "unknown_breed"]).all()):
        raise ValueError("Chỉ dùng ảnh mèo học bộ lọc, không dùng hiệu chỉnh hoặc test.")
    if rows.groupby("component").breed.nunique().gt(1).any():
        raise ValueError("Nhóm ảnh gần trùng có nhiều giống.")


def sample_weights(known, wiki, previous):
    masks = known & ~wiki, known & wiki, ~known
    if not all(mask.any() for mask in masks):
        raise ValueError("Thiếu một nguồn hoặc một nhãn trong lượt học.")
    ratio = np.sqrt(masks[1].sum() / masks[0].sum())
    share = ratio / (1 + ratio) if previous else .5
    weights = np.zeros(len(known))
    for group, frac in zip(masks, [(1-share)/2, share/2, .5]):
        weights[group] = frac * len(known) / group.sum()
    return weights


def learn(name, arrays, train, known, wiki):
    pair, vectors, more = arrays
    raw = more if name == "agreement" else pair
    scaler = StandardScaler().fit(raw[train])
    inputs = scaler.transform(raw)
    center = vectors[train].mean(0)
    z = ap.unit_vectors(vectors - center)
    if name.startswith("pca"):
        pca = PCA(n_components=int(name[3:]), random_state=42, svd_solver="randomized")
        inputs = np.column_stack([inputs, pca.fit(z[train]).transform(z)])
    elif name in ("previous", "lr1", "lr5", "agreement"):
        inputs = np.column_stack([inputs, .5 * z])
    if name == "tree":
        model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=10, random_state=42)
    elif name == "bayes":
        model = BernoulliNB(binarize=0.)
    else:
        model = LogisticRegression(C=5 if name in ("previous", "lr5") else 1, max_iter=1000)
    weights = sample_weights(known[train], wiki[train], name == "previous")
    model.fit(inputs[train], known[train], sample_weight=weights)
    return model, inputs, scaler, center


def compare(rows, arrays, prior_cut):
    validate_rows(rows)
    known = rows.scope.eq("known").to_numpy()
    wiki = rows.source.eq("Wikimedia Commons").to_numpy()
    parts = list(GroupKFold(n_splits=5).split(rows, groups=rows.breed))
    report = []
    for name in CASES:
        scores = np.full(len(rows), np.nan)
        for train, valid in parts:
            model, x, _, _ = learn(name, arrays, train, known, wiki)
            scores[valid] = model.predict_proba(x[valid])[:, 1]
        if not np.isfinite(scores).all():
            raise ValueError("Thiếu dự đoán ngoài mẫu.")
        cuts = {name: cg.cutoff(scores, known)}
        if name == "previous":
            cuts = {"previous": ap.sigmoid(prior_cut), "previous_oof": cuts[name]}
        for label, threshold in cuts.items():
            yes = scores >= threshold
            report.append(dict(model=label, threshold=threshold, accept=int(yes[known].sum()),
                               reject=int((~yes[~known]).sum()), wiki=int(yes[known & wiki].sum())))
    return pd.DataFrame(report)


def export_scores(threshold, rows, arrays):
    validate_rows(rows)
    if not 0 < threshold < 1:
        raise ValueError("Ngưỡng xác suất phải thuộc (0, 1).")
    known = rows.scope.eq("known").to_numpy()
    wiki = rows.source.eq("Wikimedia Commons").to_numpy()
    model, _, scaler, center = learn("scores", arrays, np.arange(len(rows)), known, wiki)
    # Hệ số 0 giữ nguyên định dạng heads.npz mà Flask đang đọc.
    coef = np.r_[model.coef_[0], np.zeros_like(center)]
    return dict(cat_w=coef, cat_b=model.intercept_[0], cat_mean=scaler.mean_,
                cat_scale=scaler.scale_, cat_center=center,
                cat_threshold=np.log(threshold / (1 - threshold)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rows = cg.training_rows(args.run, args.baseline / "extra.csv")
    rows = rows[rows.role != "gate_calibration"].reset_index(drop=True)
    models = args.baseline / "models"
    with np.load(models / "appearance/heads.npz") as data:
        w = dict(data)
    encoder, names = ap.load_encoder("cpu", models)
    if names != w["names"].tolist():
        raise ValueError("Sai thứ tự giống.")
    features, clip = clip_gate.extract(rows, encoder, *clip_gate.load_clip())
    sig = cg.extract_images(rows, cg.load_siglip())
    arrays = study_features(features, clip, sig, w)
    with threadpool_limits(2):
        report = compare(rows, arrays, w["cat_threshold"])
        threshold = report.set_index("model").loc["scores", "threshold"]
        w.update(export_scores(threshold, rows, arrays))
    args.output.mkdir(exist_ok=False)
    report.to_csv(args.output / "cross_validation.csv", index=False)
    target = args.output / "models"
    (target / "appearance").mkdir(parents=True)
    shutil.copyfile(models / "clean.pt", target / "clean.pt")
    np.savez(target / "appearance/heads.npz", **w)


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
