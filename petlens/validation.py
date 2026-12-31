"""Validation chỉ đo trên dữ liệu giữ lại và chọn cấu hình, không cập nhật W, b."""
import json
import numpy as np
from sklearn.model_selection import train_test_split

from . import manual
from .pets import OUT, SEED, save_csv

REPORT = OUT / "compare"


def validate_epochs(X_val, Y_val, weights, biases):
    """Mỗi dòng được tính bằng W, b sau cập nhật ở đúng epoch đó."""
    history = []
    for epoch, (W, b) in enumerate(zip(weights, biases), start=1):
        P = manual.predict_proba(X_val, W, b)
        loss = float(manual.cross_entropy(Y_val, P))
        acc = float(manual.accuracy(Y_val, P))
        history.append(dict(epoch=epoch, val_loss=loss, val_acc=acc))
    return history


def select_rate(trials):
    """Cố định tiêu chí trước khi nhìn bảng điểm."""
    if not trials or any(not np.isfinite(t["val_loss"]) for t in trials):
        raise ValueError("Thiếu kết quả hoặc loss không hữu hạn")
    return min(trials, key=lambda t: t["val_loss"])


def confidence(z, y, temperature=1.0):
    """Tính loss từ logits để quan sát cả những lỗi có xác suất thật rất nhỏ."""
    a = z.astype(np.float64) / temperature
    a -= a.max(axis=1, keepdims=True)
    nll = np.log(np.exp(a).sum(axis=1)) - a[np.arange(len(y)), y]
    p = manual.softmax(a)
    wrong = p.argmax(axis=1) != y
    return dict(T=temperature, n=len(y), nll=nll.mean(), accuracy=1-wrong.mean(),
                mean_confidence=p.max(axis=1).mean(), wrong=int(wrong.sum()),
                wrong_above_99=int((wrong & (p.max(axis=1) > 0.99)).sum()))


def calibrate(X_val, y_val, model):
    """Chỉ dùng validation. Chọn T bằng một nửa, kiểm tra trên nửa còn lại."""
    z = model.decision_function(X_val)
    tune, check = train_test_split(np.arange(len(y_val)), test_size=0.5,
                                   random_state=SEED, stratify=y_val)
    trials = [confidence(z[tune], y_val[tune], T) for T in [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]]
    chosen = min(trials, key=lambda row: row["nll"])["T"]
    audit = [confidence(z[check], y_val[check], T) for T in [1, chosen]]
    save_csv(REPORT / "temperature_search.csv", trials)
    save_csv(REPORT / "temperature_check.csv", audit)
    # Giữ nguyên cả hai mô hình gốc để đối chiếu theo BTVN.
    (REPORT / "temperature.json").write_text(json.dumps(dict(T=chosen, seed=SEED)))
    return chosen

def verify_gradient(X_val, labels, snapshots):
    """Đo lại hai bản Softmax 200 bước trên cùng validation."""
    import torch
    x = torch.nn.functional.pad(X_val, (0, 1), value=1)
    rows = []
    for step, loss, w, auto in snapshots:
        rows.append(dict(step=step, train_loss=loss,
                         manual_acc=((x @ w).argmax(1) == labels).float().mean().item(),
                         torch_acc=((x @ auto).argmax(1) == labels).float().mean().item(),
                         max_weight_error=(w - auto).abs().max().item()))
    save_csv(OUT / "softmax.csv", rows)
    return rows[-1]


def choose_checkpoint(name, train_history, val_data):
    """Đánh giá từng checkpoint với model.eval(), không có optimizer."""
    import torch
    from .model import PetNet
    from .pets import normalize
    from .train import BATCH, CHECKPOINTS, losses, pet_iou
    images, masks, labels = val_data
    folder = CHECKPOINTS / "candidates" / name
    best, history = -1, []
    model = None
    with torch.inference_mode():
        for row in train_history:
            saved = torch.load(folder / f"{row['epoch']}.pt", map_location="cpu", weights_only=True)
            if model is None:
                model = PetNet(**saved["config"], pretrained=False).to(
                    "cuda", memory_format=torch.channels_last).eval()
            model.load_state_dict(saved["state"])
            totals = torch.zeros(3, device="cuda")
            for i in range(0, len(labels), BATCH):
                batch = slice(i, i+BATCH)
                x, y, trimap = normalize(images[batch]), labels[batch], masks[batch]
                with torch.autocast("cuda", dtype=torch.float16):
                    breed, mask = model(x.contiguous(memory_format=torch.channels_last))
                    loss = losses(breed, mask, y, trimap, saved["weight"])
                totals[0] += loss * len(y)
                if breed is not None:
                    totals[1] += (breed.argmax(1) == y).sum()
                if mask is not None:
                    totals[2] += pet_iou(mask.sigmoid(), trimap).sum()
            loss, acc, iou = (totals / len(labels)).tolist()
            history.append(dict(**row, val_loss=loss, val_acc=acc if breed is not None else None,
                                val_iou=iou if mask is not None else None))
            score = 0.75 * acc + 0.25 * iou
            if score > best:
                best, best_row = score, history[-1]
                saved["score"] = score
                temp = CHECKPOINTS / f"{name}.part"
                torch.save(saved, temp)
                temp.replace(CHECKPOINTS / f"{name}.pt")
    save_csv(OUT / f"{name}.csv", history)
    return best_row


def choose(val_data, candidates):
    from .evaluate import measure
    # So sánh các mạng đơn và ensemble hai mạng. Chỉ dùng validation để chọn.
    results = [measure(group, val_data)[0] for group in candidates]
    save_csv(OUT / "validation.csv", results)
    best = max(results, key=lambda r: 0.75*r["accuracy"] + 0.25*r["iou"])
    chosen = best["model"].split("+")
    (OUT / "selected.json").write_text(json.dumps(chosen))
    return chosen
