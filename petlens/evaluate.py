"""TEST · Đo cấu hình đã chọn. Hàm measure chỉ suy luận trên tập được đưa vào."""
import json
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import classification_report, f1_score

from .model import load_model, predict
from .pets import DATA, OUT, normalize, save_csv
from .train import BATCH, CHECKPOINTS, pet_iou

CANDIDATES = [["joint"], ["guided"], ["tuned"], ["deep"], ["clean"],
              ["tuned", "deep"], ["clean", "deep"]]


@torch.inference_mode()
def measure(group, data):
    models = [load_model(CHECKPOINTS / f"{name}.pt", "cuda")[0] for name in group]
    images, masks, labels = data
    indices = torch.arange(len(labels), device="cuda")
    prob, overlap = [], []
    # Làm nóng GPU trước khi đo. Thời gian tính theo lô, bỏ qua đọc tệp.
    with torch.autocast("cuda", dtype=torch.float16):
        predict(models, normalize(images[indices[:BATCH]]))
        torch.cuda.synchronize()
        start = perf_counter()
        for idx in indices.split(BATCH):
            x = normalize(images[idx]).contiguous(memory_format=torch.channels_last)
            p, mask = predict(models, x)
            if p is not None:
                prob.append(p)
            if mask is not None:
                overlap.append(pet_iou(mask, masks[idx]))
        torch.cuda.synchronize()
    elapsed = (perf_counter()-start) * 1000 / len(indices)
    scores = dict(model="+".join(group), accuracy=None, macro_f1=None,
                  iou=None, iou_annotated=None, ms_per_image=round(elapsed, 3))
    y = labels[indices].cpu().numpy()
    probabilities = ious = None
    if prob:
        probabilities = torch.cat(prob).cpu().numpy()
        pred = probabilities.argmax(1)
        scores["accuracy"] = float(np.mean(y == pred))
        scores["macro_f1"] = float(f1_score(y, pred, average="macro"))
    if overlap:
        ious = torch.cat(overlap).cpu().numpy()
        scores["iou"] = float(ious.mean())
        annotated = (masks[indices] == 1).any((1, 2)).cpu().numpy()
        scores["iou_annotated"] = float(ious[annotated].mean())
    print(scores, flush=True)
    return scores, probabilities, ious


def check_similarity(images, split, rows):
    """Tìm cặp ảnh gần trùng theo sai số RGB trên ảnh thu nhỏ 16×16."""
    features = []
    for batch in images.split(BATCH):
        small = torch.nn.functional.adaptive_avg_pool2d(batch.float(), (16, 16))
        features.append(small.flatten(1))
    x = torch.cat(features)
    reference = split["train"] + split["val"]
    distances = torch.cdist(x[split["test"]], x[reference]) / x.size(1)**0.5
    error, nearest = distances.min(1)
    audit = []
    for idx, value, match in zip(split["test"], error.tolist(), nearest.tolist()):
        audit.append(dict(id=rows[idx]["id"], nearest=rows[reference[match]]["id"],
                          rgb_rmse=value, near_duplicate=value < 5))
    save_csv(OUT / "similarity.csv", audit)


def evaluate(test_data, names, rows, candidates, chosen, X_test, w):
    if chosen != json.loads((OUT / "selected.json").read_text()):
        raise ValueError("Cấu hình khác với quyết định trên validation.")
    ids = range(len(rows))
    x = torch.nn.functional.pad(X_test, (0, 1), value=1)
    truth = [rows[i]["label"] for i in ids]
    pred = (x @ w).argmax(1).cpu().numpy()
    results = [dict(model="softmax", accuracy=float(np.mean(pred == truth)),
                    macro_f1=float(f1_score(truth, pred, average="macro")),
                    iou=None, iou_annotated=None, ms_per_image=None)]
    # Mốc 25% diện tích được đặt trước khi đánh giá test.
    area = np.array([rows[i]["pet_area"] for i in ids])
    small = (area > 0) & (area < 0.25)
    large = area >= 0.25
    groups = []
    for group in [["breed"], ["mask"]] + candidates:
        metrics, prob, ious = measure(group, test_data)
        results.append(metrics)
        save_csv(OUT / "test.csv", results)
        if prob is not None:
            correct = prob.argmax(1) == truth
            groups.append(dict(model=metrics["model"], n_small=int(small.sum()),
                               acc_small=correct[small].mean(), n_large=int(large.sum()),
                               acc_large=correct[large].mean()))
        if group == chosen:
            predictions = []
            for j, i in enumerate(ids):
                predicted = int(prob[j].argmax())
                predictions.append(dict(id=rows[i]["id"], actual=names[truth[j]],
                                        predicted=names[predicted], confidence=prob[j].max(),
                                        iou=ious[j], pet_area=rows[i]["pet_area"]))
            save_csv(OUT / "predictions.csv", predictions)
            save_examples(predictions)
            report = classification_report(truth, prob.argmax(1), target_names=names,
                                           output_dict=True, zero_division=0)
            save_csv(OUT / "breeds.csv", [dict(breed=k, **report[k]) for k in names])
    save_csv(OUT / "by_area.csv", groups)
    return results


def save_examples(predictions):
    """Ảnh minh họa lấy sau khi khóa cấu hình. Ghi cả ca sai để phân tích."""
    folder = OUT / "examples"
    folder.mkdir(exist_ok=True)
    correct = [p for p in predictions if p["actual"] == p["predicted"]]
    wrong = [p for p in predictions if p["actual"] != p["predicted"]]
    samples = []
    for breed in ["Bengal", "Samoyed", "Pug"]:
        matches = [p for p in correct if p["actual"] == breed]
        if matches:
            samples.append(matches[0])
    if wrong:
        samples.append(max(wrong, key=lambda p: p["confidence"]))
    annotated = [p for p in predictions if p["pet_area"] > 0]
    samples.append(min(annotated, key=lambda p: p["iou"]))
    for p in samples:
        key = p["id"]
        (folder / f"{key}.jpg").write_bytes((DATA / f"images/{key}.jpg").read_bytes())
        with Image.open(DATA / f"annotations/trimaps/{key}.png") as mask:
            mask.save(folder / f"{key}.png")
    save_csv(OUT / "examples.csv", samples)
