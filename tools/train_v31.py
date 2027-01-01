"""Huấn luyện, khóa và đối chiếu nhánh mảng trắng với V3 trên CPU."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from petlens import appearance as ap
from petlens.attribute_audit import VERIFIED_PATH, HUMAN_AUDIT_PATH
from petlens.paths import ROOT
from petlens.v31 import BASE, RUN, check_base, digest, load_patch


def samples():
    lock = check_base()
    if digest(BASE / "splits.csv") != lock["splits.csv"]:
        raise ValueError("Sai phép chia c91e31.")
    verified = pd.read_csv(VERIFIED_PATH, dtype=str, keep_default_na=False).set_index("image_id", verify_integrity=True)
    human = pd.read_csv(HUMAN_AUDIT_PATH, dtype=str, keep_default_na=False).set_index("image_id", verify_integrity=True)
    expected = pd.read_csv(ap.DATA / "attributes.csv").image_id
    seen = HUMAN_AUDIT_PATH.with_suffix(".seen")
    revealed = set(seen.read_text(encoding="utf-8").splitlines()) if seen.is_file() else set()
    if (len(verified) != 407 or set(verified.index) != set(expected) or set(human.index) != set(expected)
            or revealed.intersection(verified.index[verified.blind_mode.eq("True")])
            or not verified.reviewed.eq("True").all() or not verified.blind_mode.isin(["True", "False"]).all()
            or not verified.white_patch.isin(["no", "yes", "unclear"]).all()
            or not verified.white_patch.equals(human.loc[verified.index, "white_patch_human"])
            or not verified.blind_mode.equals(human.loc[verified.index, "blind_mode"])):
        raise ValueError("Cần đủ 407 nhãn người đã kiểm chứng, khớp tệp duyệt gốc.")
    splits = pd.read_csv(BASE / "splits.csv", index_col="image_id")
    paths = pd.read_csv(ap.DATA / "images.csv", index_col="image_id").raw_path
    df = splits.loc[verified.index, ["role", "component", "group_id"]].join(verified).join(paths)
    if (df.role.value_counts().to_dict() != {"train_model": 285, "val_model": 61, "test": 61}
            or df.raw_path.duplicated().any() or df.isna().any().any()
            or any(df.groupby(key).role.nunique().max() > 1 for key in ["component", "group_id"])):
        raise ValueError("Trùng nhóm hoặc thiếu ảnh trong phép chia.")
    return df


def features(encoder, rows):
    batches = []
    for start in range(0, len(rows), 24):
        images = []
        for path in rows.raw_path.iloc[start:start + 24]:
            with Image.open(ROOT / path) as im:
                images.append(ap.prepare_image(im))
        batches.append(ap.encode(encoder, images))
    return ap.unit_vectors(np.concatenate(batches))


def macro(y, pred):
    return f1_score(y, pred, labels=[False, True], average="macro", zero_division=0)


def choose_threshold(y, p):
    if len(np.unique(y)) != 2 or not np.isfinite(p).all() or len(p) != len(y) or ((p < 0) | (p > 1)).any():
        raise ValueError("Cần validation có hai lớp và xác suất hữu hạn.")
    rows = []
    for t in (.55, .60, .65, .70, .75, .80):
        shown = np.maximum(p, 1 - p) >= t
        rows.append(dict(threshold=t, n=len(y), shown=shown.sum(), coverage=shown.mean(),
                         macro_f1=macro(y[shown], p[shown] >= .5) if shown.any() else 0.))
    eligible = [r for r in rows if r["coverage"] >= .8]
    best = max(eligible, key=lambda r: (r["macro_f1"], r["coverage"], -r["threshold"]), default=None)
    return best["threshold"] if best else .5, pd.DataFrame(rows)


def fit(encoder, dev, out):
    if set(dev.role) != {"train_model", "val_model"}:
        raise ValueError("Chỉ dùng train_model và val_model trước khi khóa.")
    clear = dev.white_patch.isin(["yes", "no"])
    train = dev[clear & (dev.role == "train_model")]
    val = dev[clear & (dev.role == "val_model") & dev.blind_mode.eq("True")]
    clf = LogisticRegression(C=10, max_iter=500).fit(features(encoder, train), train.white_patch == "yes")
    p = clf.predict_proba(features(encoder, val))[:, 1]
    threshold, grid = choose_threshold(val.white_patch.eq("yes").to_numpy(), p)
    grid.to_csv(out / "validation.csv", index=False, lineterminator="\n")
    path = out / "white_patch.npz"
    np.savez(path, white_patch_w=clf.coef_[0], white_patch_b=clf.intercept_[0],
             white_patch_threshold=threshold)
    lock = check_base()
    selection = dict(version="3.1", base=lock["models/appearance/heads.npz"], encoder=lock["models/clean.pt"],
                     splits=lock["splits.csv"], verified=digest(VERIFIED_PATH), C=10, train=len(train),
                     validation=len(val), selected_on="val_model_blind_clear", min_coverage=.8,
                     threshold=threshold, sha256=digest(path))
    (out / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", newline="\n")
    print("Đã khóa trước test:", selection, flush=True)


def evaluate(encoder, test, out):
    patch = load_patch(out)
    if not test.role.eq("test").all():
        raise ValueError("Sai tập đánh giá.")
    x = features(encoder, test)
    gate = pd.read_csv(BASE / "results/predictions.csv", index_col="image_id").loc[test.index]
    results = test[["white_patch", "blind_mode"]].copy()
    results["accepted"] = gate.status.eq("accepted")
    eligible = (test.blind_mode.eq("True") & test.white_patch.ne("unclear")).to_numpy()
    y = test.white_patch.eq("yes").to_numpy()[eligible]
    summary = []
    with np.load(ap.MODELS / "heads.npz") as base:
        for version, w in [("V3", base), ("V3.1", patch)]:
            p = ap.sigmoid(x @ w["white_patch_w"] + w["white_patch_b"])
            pred = p >= .5
            results[version] = ap.predict_trait(x, w, "white_patch")
            show = results[version].ne("unclear").to_numpy()
            for stage, mask in [("binary", np.ones(len(test), bool)), ("confident", show),
                                ("displayed", show & results.accepted.to_numpy())]:
                keep = mask[eligible]
                guessed = pred[eligible][keep]
                summary.append(dict(version=version, stage=stage, n=len(y), shown=keep.sum(),
                                    shown_yes=(keep & y).sum(), shown_no=(keep & ~y).sum(),
                                    correct=(guessed == y[keep]).sum(), coverage=keep.mean(),
                                    macro_f1=macro(y[keep], guessed) if keep.any() else None))
    if not results.V3[results.accepted].equals(gate.white_patch_pred[results.accepted]):
        raise ValueError("Suy luận V3 không khớp mốc T4.")
    results.to_csv(out / "predictions.csv", lineterminator="\n")
    table = pd.DataFrame(summary)
    table.to_csv(out / "metrics.csv", index=False, lineterminator="\n")
    print(table.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUN)
    out = parser.parse_args().out
    torch.set_num_threads(4)
    df = samples()
    out.mkdir(parents=True, exist_ok=False)
    encoder, _ = ap.load_encoder("cpu")
    fit(encoder, df[df.role != "test"], out)
    evaluate(encoder, df[df.role == "test"], out)


if __name__ == "__main__":
    main()
