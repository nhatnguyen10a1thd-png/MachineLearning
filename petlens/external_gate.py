"""Logistic cho mèo ngoài Oxford. Chỉ dùng ảnh phát triển để chọn cấu hình."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from . import appearance as ap, cat_gate as cat
from .course_gate import validate_rows


def _sample_weights(known, external, share):
    weights = np.empty(len(known))
    for group, mass in ((known & external, share), (known & ~external, .5 - share), (~known, .5)):
        if not group.any():
            raise ValueError("Thiếu nhóm nguồn hoặc nhãn trong lượt học.")
        weights[group] = mass * len(known) / group.sum()
    return weights


def _fit(x, known, external, c, share):
    weights = _sample_weights(known, external, share)
    scaler = StandardScaler().fit(x)
    lr = LogisticRegression(C=c, max_iter=1000).fit(scaler.transform(x), known, sample_weight=weights)
    coef = lr.coef_[0] / scaler.scale_
    return coef, float(lr.intercept_[0] - coef @ scaler.mean_)


def _rates(known, accepted):
    return float(accepted[known].mean()), float((~accepted[~known]).mean())


def _rank(accept, reject):
    return accept >= .90 and reject > .90, min(accept, reject), accept + reject


def _choose(oof, ext, use, accepted, known):
    scores = np.unique(oof[ext & use])
    if not len(scores):
        raise ValueError("Không có ảnh ngoài Oxford đi qua nhánh mèo.")
    cuts = np.r_[scores[0], (scores[1:] + scores[:-1]) / 2, np.nextafter(scores[-1], np.inf)]
    decisions = np.where(use, oof >= cuts[:, None], accepted)
    pos = decisions[:, ext & known].mean(1)
    neg = (~decisions[:, ext & ~known]).mean(1)
    i = max(range(len(cuts)), key=lambda j: (_rank(pos[j], neg[j]), -abs(cuts[j])))
    overall = _rates(known, decisions[i])
    return cuts[i], (pos[i], neg[i]), overall


def fit(rows, raw, z, h, base):
    """Dự đoán ngoài mẫu theo giống, giữ nguyên quyết định ngoài nhánh mèo."""
    validate_rows(rows)
    known = rows.scope.eq("known").to_numpy()
    ext = rows.source.ne("Oxford-IIIT Pet").to_numpy()
    if not known[ext].any() or not (~known[ext]).any():
        raise ValueError("Cần ảnh ngoài Oxford ở cả hai nhóm.")
    clip_only = {k: v for k, v in base.items() if not k.startswith("cat_")}
    probs, old, accepted, _ = ap.predict_batch(raw, clip_only, z)
    use = cat.route(probs.argmax(1), z, base)
    x = cat.margin_features(old, z, h, base)
    if not np.isfinite(x).all():
        raise ValueError("Đặc trưng không hữu hạn.")
    folds = list(GroupKFold(5).split(x, groups=rows.breed))
    best, report = None, []
    for cols in ((0, 1), (0, 1, 2), (0, 1, 2, 3), (0, 1, 3, 4, 5),
                 (6, 7, 8), (6, 7, 8, 3), (0, 2, 3, 6, 8, 9)):
        for c in (.01, .1, 1, 10):
            for share in (.25, .35, .45):
                oof = np.empty(len(x))
                for tr, va in folds:
                    coef, b = _fit(x[tr][:, cols], known[tr], ext[tr], c, share)
                    oof[va] = x[va][:, cols] @ coef + b
                cut, (accept, reject), overall = _choose(oof, ext, use, accepted, known)
                key = _rank(accept, reject), _rank(*overall), -c
                report.append(dict(columns=" ".join(map(str, cols)), C=c, external_mass=share,
                                   threshold=cut, accept=accept, reject=reject,
                                   overall_accept=overall[0], overall_reject=overall[1]))
                if best is None or key > best[0]:
                    best = key, cols, c, share, cut, len(report)-1
    _, cols, c, share, threshold, idx = best
    coef, b = _fit(x[:, cols], known, ext, c, share)
    expanded = np.zeros(x.shape[1])
    expanded[list(cols)] = coef
    out = {**clip_only, **{k: base[k] for k in ("cat_labels", "cat_text")},
           "cat_margin_w": expanded, "cat_b": b, "cat_threshold": threshold}
    table = pd.DataFrame(report)
    table["selected"] = table.index == idx
    return out, table


def _visual_fit(x, vectors, y, ext, c, strength):
    # Các hệ số chuẩn hóa và tâm ảnh đều chỉ học trên phần train của từng lượt.
    sc = StandardScaler().fit(x)
    center = vectors.mean(0)
    features = np.column_stack([sc.transform(x), strength * ap.unit_vectors(vectors - center)])
    sw = _sample_weights(y, ext, .35)
    lr = LogisticRegression(C=c, max_iter=1000).fit(features, y, sample_weight=sw)
    coef = lr.coef_[0, :x.shape[1]] / sc.scale_
    return dict(cat_margin_w=coef, cat_center=center, cat_image_w=strength * lr.coef_[0, x.shape[1]:],
                cat_b=float(lr.intercept_[0] - coef @ sc.mean_))


def fit_visual(rows, raw, z, h, base):
    """Chọn trên ảnh mới cùng các giống đã có ví dụ, tách nhóm gần trùng."""
    from sklearn.model_selection import StratifiedGroupKFold

    validate_rows(rows)
    known = rows.scope.eq("known").to_numpy()
    ext = rows.source.ne("Oxford-IIIT Pet").to_numpy()
    if not (ext & known).any() or not (ext & ~known).any():
        raise ValueError("Cần đủ hai nhóm ảnh ngoài Oxford.")
    heads = {k: v for k, v in base.items() if not k.startswith("cat_")}
    probs, old, accepted, _ = ap.predict_batch(raw, heads, z)
    use = cat.route(probs.argmax(1), z, base)
    heads.update(cat_labels=base["cat_labels"], cat_text=base["cat_text"])
    x = cat.margin_features(old, z, h, heads)
    vectors = np.column_stack([z, h])
    groups = rows.component.replace("", np.nan).fillna(rows.image_id)
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(
        x, rows.source + "|" + rows.scope, groups))
    report, best = [], None
    for c in (.01, .1, 1, 10):
        for strength in (0, 2, 6, 16, 40):
            oof = np.empty(len(rows))
            for tr, va in folds:
                model = _visual_fit(x[tr], vectors[tr], known[tr], ext[tr], c, strength)
                oof[va] = cat.cat_score(old[va], z[va], h[va], {**heads, **model})
            threshold, rates, overall = _choose(oof, ext, use, accepted, known)
            report.append(dict(C=c, image_scale=strength, threshold=threshold,
                               accept=rates[0], reject=rates[1], overall_accept=overall[0],
                               overall_reject=overall[1]))
            key = _rank(*rates), _rank(*overall), -c
            if best is None or key > best[0]:
                best = key, c, strength, threshold, len(report)-1
    _, c, strength, threshold, idx = best
    heads.update(_visual_fit(x, vectors, known, ext, c, strength), cat_threshold=threshold)
    table = pd.DataFrame(report)
    table["selected"] = table.index == idx
    return heads, table


def main():
    """Học lại ứng viên trong thư mục riêng, không mở ảnh kiểm tra."""
    import argparse
    import hashlib
    import shutil
    from pathlib import Path

    import torch
    from threadpoolctl import threadpool_limits
    from . import clip_gate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--visual", action="store_true", help="Vòng 2, bổ sung vector ảnh")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    baseline = Path("runs/integrated_36f643")
    extra = Path("runs/gate_cat_36f643/extra.csv")
    batch = Path("runs/gate_external_v3/manifest.csv" if args.visual else "runs/gate_external_v2/manifest.csv")
    old = cat.training_rows(baseline, extra)
    new = pd.read_csv(batch, keep_default_na=False)
    held = pd.read_csv("runs/gate_external_36f643/manifest.csv")
    images = pd.concat([pd.read_csv(ap.DATA/"images.csv"), old, held])
    if (not new.role.isin(["cat_fit", "external_audit"]).all()
            or not new.image_id.is_unique or not new.raw_sha256.is_unique
            or new.image_id.isin(images.image_id).any()
            or new.raw_sha256.isin(images.raw_sha256).any()):
        raise ValueError("Dữ liệu bổ sung trùng hoặc sai vai trò.")
    train = new[new.role == "cat_fit"]
    for row in train.itertuples():
        if hashlib.sha256(Path(row.raw_path).read_bytes()).hexdigest() != row.raw_sha256:
            raise ValueError(f"Sai nội dung ảnh {row.image_id}")
    rows = pd.concat([old[old.role != "gate_calibration"], train], ignore_index=True)
    rows["component"] = rows.component.replace("", np.nan).fillna(rows.image_id)
    validate_rows(rows)
    torch.set_num_threads(3)
    with np.load(baseline/"models/appearance/heads.npz") as archive:
        base = dict(archive)
    encoder, names = ap.load_encoder("cpu", baseline/"models")
    if names != base["names"].tolist():
        raise ValueError("Thứ tự giống không khớp.")
    raw, z = clip_gate.extract(rows, encoder, *clip_gate.load_clip())
    h = cat.extract_images(rows, cat.load_siglip())
    with threadpool_limits(2):
        trainer = fit_visual if args.visual else fit
        heads, table = trainer(rows, raw, z, h, base)
    (args.output/"models/appearance").mkdir(parents=True)
    shutil.copyfile(baseline/"models/clean.pt", args.output/"models/clean.pt")
    np.savez(args.output/"models/appearance/heads.npz", **heads)
    table.to_csv(args.output/"cross_validation.csv", index=False)
    print(table[table.selected].to_string(index=False))


if __name__ == "__main__":
    main()
