"""Huấn luyện các đầu tuyến tính trên đặc trưng ResNet-50 cố định."""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .appearance import (DATA, MODELS, RESULTS, TRAITS, gate_inputs, predict_batch,
                         read_csv, unit_vectors)
from .manual import sigmoid, softmax
from .paths import RESULTS_DIR
from .pets import save_csv
from .prepare_appearance import validate_rows


def load_labels(images):
    ids = {row["image_id"] for row in images if row["scope"] == "known"}
    labels = {}
    for row in read_csv(DATA / "attributes.csv"):
        key = row["image_id"]
        if key not in ids or key in labels:
            raise ValueError(f"ID nhãn sai hoặc trùng: {key}")
        for name, options in TRAITS.items():
            if row[name] not in (*options, "unclear"):
                raise ValueError(f"Sai nhãn {name}: {key}")
        labels[key] = row
    return labels


def load_split(images, labels, split):
    rows = [row for row in images if row["split"] == split]
    with np.load(DATA / "features" / f"{split}.npz") as data:
        ids = data["image_id"].tolist()
        features = data["X"]
    if ids != [row["image_id"] for row in rows] or features.shape != (len(rows), 2048):
        raise ValueError(f"Sai ID hoặc kích thước features/{split}.npz. Chạy lại tiền xử lý.")
    if not np.isfinite(features).all():
        raise ValueError(f"Đặc trưng {split} chứa NaN hoặc vô cực")
    columns = {key: np.array([r[key] for r in rows])
               for key in ("image_id", "breed", "scope", "gate_split", "source")}
    for name in TRAITS:
        columns[name] = np.array([labels.get(key, {}).get(name, "") for key in ids])
    return columns, features


def choose_threshold(scores, scope):
    """Ưu tiên loại ít nhất 90% ảnh giống lạ, giữ tối đa ảnh thuộc 37 giống."""
    known = scores[scope == "known"]
    unknown = scores[scope == "unknown_breed"]
    if not len(known) or not len(unknown):
        raise ValueError("Cần cả ảnh trong tập và giống lạ để chọn ngưỡng")
    cutoff = np.sort(unknown)[int(np.ceil(0.9 * len(unknown))) - 1]
    above = scores[scores > cutoff]
    threshold = float((cutoff + above.min()) / 2) if len(above) else float(np.nextafter(cutoff, np.inf))
    return dict(threshold=threshold, known_accept=float((known >= threshold).mean()),
                unknown_reject=float((unknown < threshold).mean()))


def train_heads(train, x_train, val, x_val, names):
    x_train = unit_vectors(x_train)
    x_val = unit_vectors(x_val)
    model_val = val["gate_split"] == ""
    y = np.array([names.index(breed) for breed in train["breed"]])
    y_val = [names.index(breed) for breed in val["breed"][model_val]]
    if set(y) != set(range(37)):
        raise ValueError("Cần đủ 37 giống trong train")
    trials = []
    for c in (10, 100, 1000):
        model = LogisticRegression(C=c, max_iter=500).fit(x_train, y)
        p = model.predict_proba(x_val[model_val])
        trials.append((log_loss(y_val, p, labels=model.classes_), model))
    loss, breed_model = min(trials, key=lambda pair: pair[0])
    centers = unit_vectors(np.stack([x_train[y == i].mean(0) for i in range(len(names))]))
    weights = dict(names=names, breed_w=breed_model.coef_.T, breed_b=breed_model.intercept_,
                   centers=centers)
    selection = dict(selected_on="validation", encoder="clean.pt", pooling="global_average",
                     image_size=256, padding=[124, 116, 104], breed_C=breed_model.C,
                     breed_log_loss=float(loss), traits={})
    for name, options in TRAITS.items():
        labeled = np.isin(train[name], options)
        check = model_val & np.isin(val[name], options)
        truth = train[name][labeled] == options[1]
        target = val[name][check] == options[1]
        if len(np.unique(truth)) < 2 or len(np.unique(target)) < 2:
            raise ValueError(f"Cần đủ hai giá trị {name} trong train và validation")
        model = LogisticRegression(C=10, max_iter=500).fit(x_train[labeled], truth)
        weights[name + "_w"] = model.coef_[0]
        weights[name + "_b"] = model.intercept_[0]
        prob = model.predict_proba(x_val[check])[:, 1]
        # Chọn ngưỡng có Macro-F1 cao nhất khi hiển thị được ít nhất 80% mẫu rõ.
        choices = []
        for threshold in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
            keep = np.maximum(prob, 1 - prob) >= threshold
            if keep.mean() >= 0.80:
                f1 = f1_score(target[keep], prob[keep] >= 0.5, labels=[False, True],
                              average="macro", zero_division=0)
                choices.append((f1, threshold))
        threshold = max(choices, key=lambda pair: pair[0])[1] if choices else 0.5
        weights[name + "_threshold"] = threshold
        selection["traits"][name] = dict(threshold=threshold, train=int(labeled.sum()),
                                          validation=int(check.sum()))
        # Mốc đối chứng chỉ dùng thống kê của train, kể cả khi một giống thiếu nhãn.
        totals = np.bincount(y[labeled], minlength=len(names))
        positives = np.bincount(y[labeled], weights=truth, minlength=len(names))
        by_breed = np.where(totals > 0, positives * 2 > totals, truth.mean() > 0.5)
        weights[name + "_baseline"] = np.array(options)[by_breed.astype(int)]

    scores = softmax(x_val @ weights["breed_w"] + weights["breed_b"])
    inputs = gate_inputs(x_val, scores, centers)
    fit = val["gate_split"] == "fit"
    calibration = val["gate_split"] == "calibration"
    scaler = StandardScaler().fit(inputs[fit])
    model = LogisticRegression(class_weight="balanced")
    model.fit(scaler.transform(inputs[fit]), val["scope"][fit] == "known")
    # Gộp phép chuẩn hóa vào trọng số để Flask dùng cùng công thức.
    weights["gate_w"] = model.coef_[0] / scaler.scale_
    weights["gate_b"] = model.intercept_[0] - scaler.mean_ @ weights["gate_w"]
    scope = val["scope"][calibration]
    gate = sigmoid(inputs[calibration] @ weights["gate_w"] + weights["gate_b"])
    selection["gate"] = choose_threshold(gate, scope)
    selection["softmax"] = choose_threshold(scores[calibration].max(axis=1), scope)
    weights["gate_threshold"] = selection["gate"]["threshold"]
    weights["softmax_threshold"] = selection["softmax"]["threshold"]
    return weights, selection


def evaluate(split, data, features, weights):
    scores, acceptance, accepted, traits = predict_batch(features, weights)
    maximum = scores.max(axis=1)
    path = DATA / "features" / f"{split}.npz"
    with path.with_suffix(".part").open("wb") as stream:
        np.savez(stream, image_id=data["image_id"], X=features, max_breed_score=maximum)
    path.with_suffix(".part").replace(path)
    predicted = scores.argmax(axis=1)
    breed = np.asarray(weights["names"])[predicted]
    records = []
    metrics = []

    def report(group, task, metric, n, value):
        metrics.append(dict(split=split, group=group, task=task, metric=metric,
                            n=int(n), value=round(float(value), 6)))

    for i, key in enumerate(data["image_id"]):
        row = dict(image_id=key, split=split, gate_split=data["gate_split"][i],
                   source=data["source"][i], scope_true=data["scope"][i], breed_true=data["breed"][i],
                   status="accepted" if accepted[i] else "rejected",
                   acceptance_score=round(float(acceptance[i]), 8),
                   breed_pred=breed[i] if accepted[i] else "")
        for name in TRAITS:
            row[name + "_true"] = data[name][i]
            row[name + "_pred"] = traits[name][i] if accepted[i] else ""
        records.append(row)

    check = data["gate_split"] == ("test" if split == "test" else "calibration")
    for scope in np.unique(data["scope"][check]):
        part = check & (data["scope"] == scope)
        for method, decision in [("gate", accepted), ("softmax", maximum >= weights["softmax_threshold"])]:
            if scope == "known":
                report(scope, method, "accept_rate", part.sum(), decision[part].mean())
            else:
                report(scope, method, "reject_rate", part.sum(), 1 - decision[part].mean())
    known = check & (data["scope"] == "known")
    correct = breed == data["breed"]
    for source in np.unique(data["source"][known]):
        part = known & (data["source"] == source)
        report(source, "gate", "accept_rate", part.sum(), accepted[part].mean())
        report(source, "breed", "top1_before_gate", part.sum(), correct[part].mean())
        report(source, "breed", "top1_all", part.sum(), (correct & accepted)[part].mean())
        shown = part & accepted
        if shown.any():
            report(source, "breed", "top1_accepted", shown.sum(), correct[shown].mean())

    x = unit_vectors(features)
    for name, options in TRAITS.items():
        clear = np.isin(data[name], options)
        if not clear.any():
            continue
        for label in (*options, "unclear"):
            count = int((data[name] == label).sum())
            report(label, name, "count", count, count)
        p = sigmoid(x @ weights[name + "_w"] + weights[name + "_b"])
        raw = np.where(p >= 0.5, options[1], options[0])
        shown = traits[name] != "unclear"
        report("known", name, "display_rate", (data["scope"] == "known").sum(),
               (shown & accepted)[data["scope"] == "known"].mean())
        report("clear", name, "uncertain_rate", clear.sum(), 1 - shown[clear].mean())
        mixed = set(data["breed"][data[name] == options[0]]) & set(data["breed"][data[name] == options[1]])
        varying = clear & np.isin(data["breed"], list(mixed))
        baseline = weights[name + "_baseline"][predicted]
        for group, mask, values in [
            ("clear", clear, raw), ("breed_baseline", clear, baseline),
            ("within_breed", varying, raw), ("within_breed_baseline", varying, baseline),
            ("displayed", clear & shown & accepted, raw),
        ]:
            if mask.any():
                value = f1_score(data[name][mask], values[mask], labels=list(options),
                                 average="macro", zero_division=0)
                report(group, name, "macro_f1", mask.sum(), value)
    return records, metrics


def main():
    images = read_csv(DATA / "images.csv")
    validate_rows(images)
    labels = load_labels(images)
    names = json.loads((RESULTS_DIR / "compare/classes.json").read_text(encoding="utf-8"))
    train, x_train = load_split(images, labels, "train")
    val, x_val = load_split(images, labels, "val")
    with threadpool_limits(limits=2):
        weights, selection = train_heads(train, x_train, val, x_val, names)
    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    print(selection, flush=True)
    predictions, metrics = [], []
    for split, columns, features in [("train", train, x_train), ("val", val, x_val),
                                     ("test", *load_split(images, labels, "test"))]:
        rows, summary = evaluate(split, columns, features, weights)
        predictions.extend(rows)
        metrics.extend(summary)
    save_csv(RESULTS / "predictions.csv", predictions)
    save_csv(RESULTS / "metrics.csv", metrics)
    (RESULTS / "selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    with (MODELS / "heads.part").open("wb") as stream:
        np.savez(stream, **weights)
    (MODELS / "heads.part").replace(MODELS / "heads.npz")


if __name__ == "__main__":
    main()
