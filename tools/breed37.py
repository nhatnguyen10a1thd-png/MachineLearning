"""Thực nghiệm phân loại 37 giống với bộ trích đặc trưng c91e31 cố định."""
import json

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

from petlens import appearance as ap
from petlens.breed37 import load_head, logits
from petlens.calibration import fit_temperature, nll, reliability
from petlens.manual import softmax
from petlens.paths import ROOT
from petlens.v31 import BASE, check_base, digest

CACHE = ROOT / "data/oxford37_work"


def splits():
    if digest(BASE / "splits.csv") != check_base()["splits.csv"]:
        raise ValueError("Phép chia khác c91e31.")
    rows = pd.read_csv(BASE / "splits.csv").query("source == 'Oxford-IIIT Pet'").copy()
    rows["part"] = rows.role.map(dict(train_model="train", gate_fit="train", val_model="val",
                                     gate_calibration="cal", test="test"))
    paths = pd.read_csv(ap.DATA / "images.csv", usecols=["image_id", "raw_path", "breed"])
    rows = rows.merge(paths, on=["image_id", "breed"], how="left", validate="one_to_one")
    if (rows.part.value_counts().to_dict() != dict(train=5130, val=886, cal=213, test=1099)
            or rows[["part", "raw_path", "component", "group_id"]].isna().any().any()
            or rows.raw_path.duplicated().any() or rows.breed.nunique() != 37
            or any(rows.groupby(k).part.nunique().max() != 1 for k in ["group_id", "component"])):
        raise ValueError("Sai kích thước hoặc trùng nhóm giữa các tập.")
    return {part: frame.reset_index(drop=True) for part, frame in rows.groupby("part")}


def features(encoder, frame, flip=False):
    vectors = []
    for i in range(0, len(frame), 24):
        batch = []
        for name in frame.raw_path.iloc[i:i+24]:
            with Image.open(ROOT / name) as image:
                rgb = ap.prepare_image(image)
            batch.append(ImageOps.mirror(rgb) if flip else rgb)
        vectors.append(ap.encode(encoder, batch))
        if (i + 24) % 480 == 0 or i + 24 >= len(frame):
            print(f"{frame.part.iat[0]} flip={flip}: {min(i+24, len(frame))}/{len(frame)}", flush=True)
    return ap.unit_vectors(np.concatenate(vectors))


def vectors(encoder, frame, names, flip=False, *, cache=False, frozen=None):
    """Kiểm tra cấu hình trước cả khi đọc vector test có sẵn."""
    part = frame.part.iat[0]
    labels(frame, names, part)
    if part == "test":
        if frozen is None:
            raise ValueError("Chưa khóa mô hình trước test.")
        record, _, _ = load_head(names, frozen)
        if flip and not record["flip"]:
            raise ValueError("Không thử thêm hướng ảnh trên test.")
    if not cache:
        return features(encoder, frame, flip)
    path = CACHE / f"{part}_{int(flip)}.npz"
    manifest = json.loads((ROOT / "notebooks/features37.json").read_text())
    if digest(path) != manifest[path.name]:
        raise ValueError(f"Sai SHA-256 của {path.name}.")
    with np.load(path, allow_pickle=False) as data:
        x = data["x"]
        if (not np.array_equal(data["image_id"], frame.image_id) or data["names"].tolist() != names
                or x.shape != (len(frame), 2048) or not np.isfinite(x).all()
                or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)):
            raise ValueError("Sai thứ tự ảnh, nhãn hoặc đặc trưng.")
    return x


def labels(frame, names, part):
    if set(frame.part) != {part} or frame.image_id.duplicated().any():
        raise ValueError(f"Chỉ nhận ảnh thuộc tập {part}, mỗi mã đúng một lần.")
    return np.array([names.index(breed) for breed in frame.breed])


def metrics(z, y, t=1.):
    p = softmax(z / t)
    choice = p.argmax(axis=1)
    if not np.isfinite(p).all() or not np.array_equal(choice, z.argmax(axis=1)):
        raise ValueError("Hiệu chỉnh làm sai thứ hạng hoặc xác suất không hữu hạn.")
    _, ece = reliability(p, y)
    top3 = np.argsort(-p, kind="stable")[:, :3]
    return dict(n=len(y), correct=int((choice == y).sum()), accuracy=(choice == y).mean(),
                macro_f1=f1_score(y, choice, labels=np.arange(z.shape[1]), average="macro", zero_division=0),
                top3=(top3 == y[:, None]).any(axis=1).mean(), nll=nll(z, y, t), ece=ece)


def baseline(names):
    with np.load(ap.MODELS / "heads.npz", allow_pickle=False) as data:
        if data["names"].tolist() != names:
            raise ValueError("Sai thứ tự lớp V3.")
        return data["breed_w"], data["breed_b"]


def candidates(train, x, names):
    y = labels(train, names, "train")
    if len(np.unique(y)) != len(names):
        raise ValueError("Thiếu giống trong tập học.")
    yield "V3", 10, *baseline(names)
    for c in (1, 10, 100, 1000):
        with threadpool_limits(limits=2, user_api="blas"):
            clf = LogisticRegression(C=c, max_iter=500, tol=1e-6).fit(x, y)
        if clf.n_iter_.max() >= clf.max_iter:
            raise RuntimeError(f"Softmax chưa hội tụ ở C={c}.")
        yield "Oxford", c, clf.coef_.T, clf.intercept_


def choose(grid):
    return max(range(len(grid)), key=lambda i: (
        grid[i]["correct"], grid[i]["macro_f1"], -grid[i]["nll"], not grid[i]["flip"]))


def select(models, val, x, mirror, names):
    y = labels(val, names, "val")
    grid, heads = [], []
    for model, c, w, b in models:
        for flip in (False, True):
            z = logits(x, w, b, mirror if flip else None)
            grid.append(dict(model=model, C=c, flip=flip, selected=False, **metrics(z, y)))
            heads.append((w, b))
    idx = choose(grid)
    grid[idx]["selected"] = True
    return pd.DataFrame(grid), heads[idx]


def freeze(out, grid, head, cal, x, mirror, names):
    y = labels(cal, names, "cal")
    return _save_calibrated(out, grid, head, x, mirror, names, y)


def freeze_reference(out, val, x, names):
    """Tái lập đúng hiệu chỉnh V3 đã công bố trên 886 ảnh, không tìm thêm cấu hình."""
    y = labels(val, names, "val")
    head = baseline(names)
    row = dict(model="V3", C=10, flip=False, selected=True, **metrics(logits(x, *head), y))
    return _save_calibrated(out, pd.DataFrame([row]), head, x, None, names, y)


def _save_calibrated(out, grid, head, x, mirror, names, y):
    row = grid.loc[grid.selected].to_dict("records")
    if len(row) != 1:
        raise ValueError("Cần đúng một cấu hình được chọn.")
    winner = row[0]
    z = logits(x, *head, mirror if winner["flip"] else None)
    t = float(fit_temperature(z, y))
    comparison = pd.DataFrame([dict(temperature=k, **metrics(z, y, k)) for k in (1., t)])
    lock = check_base()
    out.mkdir(parents=True, exist_ok=False)
    grid.to_csv(out / "validation.csv", index=False, lineterminator="\n")
    comparison.to_csv(out / "calibration.csv", index=False, lineterminator="\n")
    params = out / "softmax.npz"
    np.savez(params, w=head[0], b=head[1])
    record = dict(encoder=lock["models/clean.pt"], splits=lock["splits.csv"], names=names,
                  model=winner["model"], C=winner["C"], flip=winner["flip"], temperature=t,
                  sha256=digest(params), validation=digest(out / "validation.csv"),
                  calibration=digest(out / "calibration.csv"))
    (out / "selection.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8", newline="\n")
    return comparison


def evaluate(out, names, test, x, mirror):
    record, w, b = load_head(names, out)
    y = labels(test, names, "test")
    if record["flip"] != (mirror is not None):
        raise ValueError("Sai số hướng ảnh trên test.")
    z = logits(x, w, b, mirror)
    base = logits(x, *baseline(names))
    t = record["temperature"]
    scores, bins = [], []
    for model, raw, temp in [("V3", base, 1.), ("selected", z, 1.), ("calibrated", z, t)]:
        scores.append(dict(model=model, temperature=temp, **metrics(raw, y, temp)))
        bins.append(reliability(softmax(raw / temp), y)[0].assign(model=model))
    probs = softmax(z / t)
    order = np.argsort(-probs, kind="stable")[:, :3]
    pred = test[["image_id", "breed"]].copy()
    pred["V3"] = np.array(names)[base.argmax(axis=1)]
    for k in range(3):
        pred[f"top{k+1}"] = np.array(names)[order[:, k]]
        pred[f"p{k+1}"] = probs[np.arange(len(y)), order[:, k]]
    pred["correct"] = pred.top1.eq(pred.breed)
    counts = confusion_matrix(y, order[:, 0], labels=np.arange(len(names)))
    table = pd.DataFrame(counts, index=names, columns=names).rename_axis("actual")
    per_class = classification_report(y, order[:, 0], labels=np.arange(len(names)),
                                      target_names=names, output_dict=True, zero_division=0)
    scores = pd.DataFrame(scores)
    for filename, frame in [("metrics", scores), ("predictions", pred), ("errors", pred[~pred.correct]),
                            ("baseline_errors", pred[pred.V3 != pred.breed]),
                            ("confidence_bins", pd.concat(bins).reset_index()),
                            ("confusion", table.reset_index()),
                            ("per_class", pd.DataFrame(per_class).T.loc[names].rename_axis("breed").reset_index())]:
        frame.to_csv(out / (filename + ".csv"), index=False, lineterminator="\n")
    return scores, pred, table
