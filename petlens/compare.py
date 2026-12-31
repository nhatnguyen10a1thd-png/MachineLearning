"""Đối chiếu hai cách học trên cùng đặc trưng ResNet-50 cố định ở Colab."""
import json
import time

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models import resnet50
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

from . import library, manual
from .paths import MODELS_DIR
from .pets import OUT, SEED, normalize, open_test, prepare, save_csv
from .validation import calibrate, confidence, select_rate, validate_epochs

REPORT = OUT / "compare"
WEIGHTS = MODELS_DIR / "compare"
POINTS = 16


@torch.no_grad()
def extract(images):
    """Mỗi ảnh có 1 vector cho giống và 16×16 vector cho phân đoạn."""
    net = resnet50(weights="IMAGENET1K_V2").eval().cuda()
    trunk = torch.nn.Sequential(*list(net.children())[:-3])
    breed = torch.empty(len(images), 2048, device="cuda")
    grid = torch.empty(len(images), 16, 16, 1024, device="cuda", dtype=torch.float16)
    for i in range(0, len(images), 48):
        x3 = trunk(normalize(images[i:i+48]))
        grid[i:i+48] = x3.permute(0, 2, 3, 1)
        breed[i:i+48] = net.layer4(x3).mean((2, 3))
    return breed, grid


def sample_points(grid, masks, indices, train):
    # Tâm ô (r,c) ứng với điểm ảnh (16r + 8, 16c + 8).
    rng = np.random.default_rng(SEED)
    cells = rng.random((len(indices), 256)).argsort(axis=1)[:, :POINTS]
    i = torch.tensor(indices, device="cuda")[:, None]
    r, c = divmod(cells, 16)
    target = masks[i, r * 16 + 8, c * 16 + 8]
    valid = target != 3
    if train:
        valid &= (masks[i[:, 0]] == 1).flatten(1).any(1)[:, None]
    return grid[i, r, c][valid].float(), (target[valid] == 1).long()


def standardize(X, center):
    return F.normalize(X - center, dim=-1)


def features_for(data, centers=None):
    """Chỉ tính trung bình khi học từ train. Các tập khác dùng lại trung bình của train."""
    train = centers is None
    if train:
        centers = {}
    images, masks, labels = data
    breed, grid = extract(images)
    mask_x, mask_y = sample_points(grid, masks, list(range(len(labels))), train)
    sets = {}
    for task, X, y in [("logistic", mask_x, mask_y), ("softmax", breed, labels)]:
        if train:
            centers[task] = X.mean(0)
        sets[task] = (standardize(X, centers[task]), y)
    return sets, centers


def targets(y, task):
    if task == "logistic":
        return y[:, None].float()
    return F.one_hot(y, num_classes=37).float()


def metrics(y, pred, binary):
    average = "binary" if binary else "macro"
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average=average, zero_division=0)
    return dict(accuracy=float((pred == y).mean()), precision=float(p),
                recall=float(r), f1=float(f1))


def compare_probabilities(task, part, X, y, pair):
    """Dùng lại W, b của sklearn để kiểm tra riêng công thức xác suất."""
    W, b, model = pair
    Y = targets(y, task).cpu().numpy()
    X = X.cpu().numpy()
    y = y.cpu().numpy()
    P = manual.predict_proba(X, W, b)
    Q = library.predict_proba(model, X)
    check = manual.predict_proba(X, model.coef_.T, model.intercept_)
    error = float(np.max(np.abs(check - Q)))
    assert error < 1e-7
    rows = []
    for method, prob, pred in [("manual", P, manual.predict(P)),
                               ("sklearn", Q, library.predict(model, X))]:
        rows.append(dict(task=task, split=part, method=method, n=len(y),
                         loss=float(manual.cross_entropy(Y, prob)),
                         **metrics(y, pred, task == "logistic"), max_formula_error=error))
    return rows


def train_candidates(task, X, y, rates=(0.1, 5.0)):
    """Huấn luyện cả hai cách trên cùng ma trận train."""
    import cupy as cp
    REPORT.mkdir(exist_ok=True, parents=True)
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    epochs = 1000 if task == "logistic" else 5000
    X_gpu = cp.from_dlpack(X)
    Y_gpu = cp.from_dlpack(targets(y, task))
    candidates = {}
    for lr in rates:
        trace = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        W, b, history = manual.fit(X_gpu, Y_gpu, lr, epochs, trace)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        candidates[lr] = (W, b, history, trace, seconds)
        save_csv(REPORT / f"{task}_train_{lr}.csv", history)
        print(task, lr, "train cuối", history[-1], flush=True)

    X_cpu, y_cpu = X.cpu().numpy(), y.cpu().numpy()
    with threadpool_limits(limits=2):
        start = time.perf_counter()
        model = library.fit(X_cpu, y_cpu)
        library_seconds = time.perf_counter() - start
    print(task, "sklearn", int(model.n_iter_[0]), "vòng L-BFGS", flush=True)
    return candidates, model, library_seconds


def validate_candidates(task, X_val, y_val, trained, center):
    """So sánh các tốc độ học và chọn epoch có loss validation nhỏ nhất."""
    import cupy as cp
    candidates, model, library_seconds = trained
    xv = cp.from_dlpack(X_val)
    yv = cp.from_dlpack(targets(y_val, task))
    trials, histories = [], {}
    for lr, (W, b, history, trace, seconds) in candidates.items():
        validation = validate_epochs(xv, yv, W, b)
        best = select_rate(validation)
        trials.append(dict(lr=lr, **best))
        histories[lr] = [dict(**step, val_loss=v["val_loss"], val_acc=v["val_acc"])
                         for step, v in zip(history, validation)]
        save_csv(REPORT / f"{task}_validation_{lr}.csv", validation)
    selected = select_rate(trials)
    lr, epoch = selected["lr"], selected["epoch"]
    W, b, history, trace, seconds = candidates[lr]
    W, b = cp.asnumpy(W[epoch-1]), cp.asnumpy(b[epoch-1])
    save_csv(REPORT / f"{task}_search.csv", trials)
    save_csv(REPORT / f"{task}_history.csv", histories[lr])
    save_csv(REPORT / f"{task}_trace.csv", trace)
    for method, w, bias in [("manual", W, b), ("sklearn", model.coef_.T, model.intercept_)]:
        np.savez(WEIGHTS / f"{task}_{method}.npz", W=w, b=bias.reshape(1, -1),
                 center=center.cpu().numpy(), classes=model.classes_)
    config = dict(task=task, seed=SEED, backbone="ResNet50 IMAGENET1K_V2",
                  points_per_image=POINTS if task == "logistic" else None,
                  lr=lr, epochs=len(history), best_epoch=epoch, manual_seconds=seconds,
                  gpu=torch.cuda.get_device_name(), cupy=cp.__version__,
                  train_metrics="before_update", val_metrics="after_update",
                  sklearn_device="CPU", sklearn_seconds=library_seconds,
                  iterations=int(model.n_iter_[0]), sklearn_params=model.get_params())
    (REPORT / f"{task}.json").write_text(json.dumps(config, indent=2))
    return (W, b, model), selected


def freeze(choices, temperature, majority):
    selection = dict(selected_on="validation", criterion="min_val_loss", choices=choices,
                     temperature=temperature, threshold=0.5, majority=int(majority))
    (REPORT / "selection.json").write_text(json.dumps(selection, indent=2))
    return selection


def check_frozen(selection, pairs, centers):
    """Kiểm tra cấu hình và trọng số đang dùng trước khi mở test."""
    saved = json.loads((REPORT / "selection.json").read_text())
    if saved != selection or saved["selected_on"] != "validation":
        raise ValueError("Cấu hình đã thay đổi. Hãy chạy lại validation.")
    for task in ("logistic", "softmax"):
        W, b, model = pairs[task]
        for method, w, bias in [("manual", W, b), ("sklearn", model.coef_.T, model.intercept_)]:
            with np.load(WEIGHTS / f"{task}_{method}.npz") as checkpoint:
                np.testing.assert_array_equal(w, checkpoint["W"])
                np.testing.assert_array_equal(bias.reshape(1, -1), checkpoint["b"])
                np.testing.assert_array_equal(centers[task].cpu().numpy(), checkpoint["center"])
                np.testing.assert_array_equal(model.classes_, checkpoint["classes"])


def test_breeds(X, y, ids, rows, names, pair, majority, temperature):
    """So sánh với giống phổ biến trên train, lưu xác suất 10 ảnh đầu."""
    W, b, model = pair
    z_hand = X @ W + b
    z_lib = model.decision_function(X)
    scores = [dict(method=name, **confidence(z, y, T)) for name, z, T in [
        ("manual", z_hand, 1), ("sklearn", z_lib, 1), ("sklearn_calibrated", z_lib, temperature)]]
    assert scores[1]["wrong"] == scores[2]["wrong"]
    save_csv(REPORT / "confidence_test.csv", scores)
    majority_pred = np.full_like(y, majority)
    save_csv(REPORT / "majority.csv", [dict(breed=names[majority], **metrics(y, majority_pred, False))])
    examples = []
    for method, z in [("manual", z_hand), ("sklearn", z_lib)]:
        for i, p in enumerate(manual.softmax(z[:10])):
            examples.append(dict(method=method, id=rows[ids[i]]["id"], actual=names[y[i]],
                                 predicted=names[p.argmax()], correct=bool(p.argmax() == y[i]),
                                 **dict(zip(names, p))))
    save_csv(REPORT / "first10.csv", examples)


def predict_mask(grid, center, pair, method):
    """Dùng cùng cách nội suy logits của hai phiên bản trước khi lấy sigmoid."""
    import cupy as cp
    W, b, model = pair
    X = standardize(grid.float(), center).reshape(-1, 1024).cpu().numpy()
    if method == "manual":
        z = X @ W + b
    else:
        z = model.decision_function(X)
    z = torch.as_tensor(z, device="cuda", dtype=torch.float32).view(-1, 1, 16, 16)
    z = F.interpolate(z, size=(256, 256), mode="bilinear", align_corners=False)[:, 0]
    if method == "manual":
        return z, torch.from_dlpack(manual.sigmoid(cp.from_dlpack(z)))
    return z, z.sigmoid()


def mask_scores(grid, masks, ids, center, pair, method, threshold):
    """Nội suy điểm số lên ảnh gốc 256×256. Chấm mọi pixel có nhãn rõ."""
    tp = fp = tn = fn = 0
    loss = 0.0
    ious = []
    for start in range(0, len(ids), 48):
        batch = ids[start:start+48]
        z, p = predict_mask(grid[batch], center, pair, method)
        valid = masks[batch] != 3
        true = masks[batch] == 1
        pred = (p >= threshold) & valid
        inter = (pred & true).sum((1, 2))
        union = (pred | true).sum((1, 2))
        ious.extend((inter / union.clamp_min(1)).tolist())
        tp += inter.sum().item()
        fp += (pred & ~true).sum().item()
        fn += (~pred & true).sum().item()
        tn += (~pred & ~true & valid).sum().item()
        bce = F.binary_cross_entropy_with_logits(z, true.float(), reduction="none")
        loss += (bce * valid).sum().item()
    n = tp + tn + fp + fn
    np.savetxt(REPORT / f"logistic_{method}_cm.csv", [[tn, fp], [fn, tp]], fmt="%d", delimiter=",")
    score = dict(task="logistic", split="test", method=method, n=n, loss=loss/n,
                 accuracy=(tp+tn)/n, precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1),
                 f1=2*tp/max(2*tp+fp+fn, 1), iou=np.mean(ious))
    return score, ious


@threadpool_limits.wrap(limits=2)
def evaluate_pairs(data, rows, names, breed, grid, centers, pairs, selection):
    _, masks, labels = data
    ids = list(range(len(rows)))
    X = standardize(breed[ids], centers["softmax"])
    scores = compare_probabilities("softmax", "test", X, labels[ids], pairs["softmax"])
    W, b, model = pairs["softmax"]
    X = X.cpu().numpy()
    y = labels[ids].cpu().numpy()
    test_breeds(X, y, ids, rows, names, pairs["softmax"],
                selection["majority"], selection["temperature"])
    predictions = [dict(id=rows[i]["id"], actual=names[t]) for i, t in zip(ids, y)]
    for score in scores.copy():
        method = score["method"]
        score["iou"] = None
        if method == "manual":
            pred = manual.predict(manual.predict_proba(X, W, b))
        else:
            pred = library.predict(model, X)
        cm = confusion_matrix(y, pred, labels=np.arange(37))
        np.savetxt(REPORT / f"softmax_{method}_cm.csv", cm, fmt="%d", delimiter=",")
        mask, ious = mask_scores(grid, masks, ids, centers["logistic"],
                                 pairs["logistic"], method, selection["threshold"])
        scores.append(mask)
        for item, label, iou in zip(predictions, pred, ious):
            item[f"breed_{method}"] = names[label]
            item[f"iou_{method}"] = iou
    save_csv(REPORT / "predictions.csv", predictions)
    save_csv(REPORT / "test.csv", scores)
    (REPORT / "classes.json").write_text(json.dumps(names, indent=2))
    return scores


def show_examples(data, rows, grid, centers, pairs, keys):
    """Đặt nhãn thật, mặt nạ và dự đoán của hai bản cạnh nhau."""
    import matplotlib.pyplot as plt
    import csv
    with (REPORT / "predictions.csv").open(encoding="utf-8-sig") as f:
        predictions = {r["id"]: r for r in csv.DictReader(f)}
    indices = {r["id"]: i for i, r in enumerate(rows)}
    fig, panels = plt.subplots(len(keys), 4, figsize=(12, len(keys)*3.5), squeeze=False)
    for axes, key in zip(panels, keys):
        i, row = indices[key], predictions[key]
        image = data[0][i].permute(1, 2, 0).cpu().numpy()
        axes[0].imshow(image)
        axes[0].set_title(key)
        trimap = data[1][i].cpu().numpy()
        axes[1].imshow(np.where(trimap == 3, 0.5, trimap == 1), cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Nhãn thật\n" + row["actual"])
        for ax, method, name in zip(axes[2:], ["manual", "sklearn"], ["Tự viết", "Scikit-learn"]):
            _, p = predict_mask(grid[[i]], centers["logistic"], pairs["logistic"], method)
            ax.imshow(image * (p[0].cpu().numpy() >= 0.5)[..., None])
            iou = float(row[f"iou_{method}"])
            ax.set_title(f"{name} · IoU {iou:.2%}\n{row[f'breed_{method}']}")
        for ax in axes:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(REPORT / "examples.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

def main():
    import cupy as cp
    manual.check_by_hand()
    train_data, val_data, train_rows, val_rows, names = prepare()

    # 1. TRAIN
    train_sets, centers = features_for(train_data)
    majority = int(torch.bincount(train_sets["softmax"][1]).argmax())
    trained = {task: train_candidates(task, X, y) for task, (X, y) in train_sets.items()}

    # 2. VALIDATION
    val_sets, _ = features_for(val_data, centers)
    pairs, choices = {}, {}
    for task in trained:
        pairs[task], choices[task] = validate_candidates(
            task, *val_sets[task], trained[task], centers[task])
        scores = compare_probabilities(task, "train", *train_sets[task], pairs[task])
        scores += compare_probabilities(task, "val", *val_sets[task], pairs[task])
        save_csv(REPORT / f"{task}_fit.csv", scores)
    X_val, y_val = val_sets["softmax"]
    T = calibrate(X_val.cpu().numpy(), y_val.cpu().numpy(), pairs["softmax"][2])
    selection = freeze(choices, T, majority)
    del trained
    cp.get_default_memory_pool().free_all_blocks()

    # 3. TEST
    check_frozen(selection, pairs, centers)
    test_data, test_rows = open_test(train_rows, val_rows, selection)
    breed, grid = extract(test_data[0])
    print(evaluate_pairs(test_data, test_rows, names, breed, grid, centers, pairs, selection))


if __name__ == "__main__":
    main()
