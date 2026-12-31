"""Hiệu chỉnh bộ lọc bổ sung trên bản T4 đã khóa. Chạy python -m petlens.clip_gate."""
import argparse
import hashlib
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from .appearance import (DATA, clip_gate_scores, encode, load_encoder, predict_batch,
                         prepare_image, unit_vectors)

CHECKPOINT = (Path.home() / ".cache/huggingface/hub/models--laion--CLIP-ViT-B-32-laion2B-s34B-b79K"
              / "snapshots/1a25a446712ba5ee05982a381eed697ef9b435cf/open_clip_model.safetensors")
DIGEST = "ac4f8c4b88af6d963118cbf40ad93176d092abbedfcb752601ae1866352656e6"


def load_clip():
    import open_clip

    path = Path(os.environ.get("PETLENS_CLIP", CHECKPOINT))
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("Trọng số CLIP không khớp bản đã hiệu chỉnh.")
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained=str(path))

    def transform(image):
        return preprocess(ImageOps.exif_transpose(image).convert("RGB"))

    return model.eval(), transform


@torch.inference_mode()
def encode_clip(model, tensors):
    return model.encode_image(torch.stack(tensors).to(next(model.parameters()).device), normalize=True).cpu().numpy()


@torch.inference_mode()
def text_vectors(model, labels):
    import open_clip

    templates = ["a photo of a {}.", "a close-up photo of a {}.", "a photo of the pet {}."]
    tokens = open_clip.tokenize([t.format(label) for t in templates for label in labels])
    vectors = torch.cat([model.encode_text(b.to(next(model.parameters()).device), normalize=True) for b in tokens.split(32)])
    return unit_vectors(vectors.reshape(len(templates), len(labels), -1).mean(0).cpu().numpy())


def thresholds(scores, cat, scope):
    # Không tách các ảnh hòa điểm. Chấp nhận nếu điểm >= ngưỡng.
    known, novel = scope == "known", scope == "unknown_breed"
    options = []
    for group in (cat, ~cat):
        pos, neg = scores[group & known], scores[group & novel]
        values = np.unique(np.r_[pos, neg].astype(float))
        if not len(pos) or not len(neg) or not np.isfinite(values).all():
            raise ValueError("Cần điểm hữu hạn cho cả giống quen và lạ của từng loài.")
        cuts = np.r_[values[0], (values[1:] + values[:-1]) / 2,
                     np.nextafter(values[-1], np.inf)]
        options.append([(t, int((pos >= t).sum()), int((neg < t).sum())) for t in cuts])

    n, m = int(known.sum()), int(novel.sum())

    def rank(pair):
        (a, i, j), (b, r, s) = pair
        recall, rejection = (i + r) / n, (j + s) / m
        return (recall >= .90 and rejection > .90, min(recall, rejection),
                recall + rejection, -abs(a - b))

    cats, dogs = max(((a, b) for a in options[0] for b in options[1]), key=rank)
    return cats[0], dogs[0]


def calibrate(rows, features, vectors, weights, text, labels):
    if not rows.role.eq("gate_calibration").all():
        raise ValueError("Chỉ được hiệu chỉnh trên gate_calibration.")
    names = weights["names"]
    expected = [n if n != "German Shorthaired" else "German Shorthaired Pointer" for n in names]
    if [s.rsplit(" ", 1)[0] for s in labels[:len(names)]] != expected:
        raise ValueError("Sai thứ tự mô tả giống.")
    cat = np.array([s.endswith(" cat") for s in labels[:len(names)]])
    x = unit_vectors(features)
    predicted = (x @ weights["breed_w"] + weights["breed_b"]).argmax(axis=1)
    factor = np.float32(6)
    scores = clip_gate_scores(x, vectors, weights["centers"], text, factor)
    a, b = thresholds(scores, cat[predicted], rows.scope.to_numpy())
    heads = {k: v for k, v in weights.items() if not k.startswith("gate_")}
    return dict(heads, clip_text=text, clip_factor=factor, clip_thresholds=np.where(cat, a, b))


def evaluate(rows, features, vectors, weights, output):
    probabilities, scores, accept, _ = predict_batch(features, weights, vectors)
    top = probabilities.argmax(1)
    table = rows[["image_id", "source", "scope", "breed"]].copy()
    table["prediction"] = weights["names"][top]
    table["score"] = scores
    table["threshold"] = weights["clip_thresholds"][top]
    table["accepted"] = accept
    table.to_csv(output / (rows.role.iloc[0] + ".csv"), index=False, encoding="utf-8-sig")
    print(table.groupby(["scope", "source"]).accepted.agg(["sum", "size"]))


def extract(rows, encoder, clip, transform):
    batch, vectors = [], []
    for start in range(0, len(rows), 16):
        normal, crops = [], []
        for path in rows.raw_path.iloc[start:start+16]:
            with Image.open(path) as image:
                normal.append(prepare_image(image))
                crops.append(transform(image))
        batch.append(encode(encoder, normal))
        vectors.append(encode_clip(clip, crops))
    return np.concatenate(batch), np.concatenate(vectors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    models = args.run / "models"
    encoder, names = load_encoder("cpu", models)
    with np.load(models / "appearance/heads.npz") as f:
        weights = dict(f)
    if names != weights["names"].tolist():
        raise ValueError("Sai thứ tự giống trong gói T4.")
    rows = pd.read_csv(args.run / "splits.csv", keep_default_na=False).merge(
        pd.read_csv(DATA / "images.csv", usecols=["image_id", "raw_path"]),
        on="image_id", how="left", validate="one_to_one")
    if rows.raw_path.isna().any():
        raise ValueError("Thiếu đường dẫn ảnh.")
    args.output.mkdir(exist_ok=False)
    target = args.output / "models"
    (target / "appearance").mkdir(parents=True)
    clip, transform = load_clip()
    labels = Path(__file__).with_name("clip_labels.txt").read_text(encoding="utf-8").splitlines()
    cal = rows[rows.role == "gate_calibration"]
    features, vectors = extract(cal, encoder, clip, transform)
    heads = calibrate(cal, features, vectors, weights, text_vectors(clip, labels), labels)
    shutil.copyfile(models / "clean.pt", target / "clean.pt")
    np.savez(target / "appearance/heads.npz", **heads)
    evaluate(cal, features, vectors, heads, args.output)
    test = rows[rows.role == "test"]
    evaluate(test, *extract(test, encoder, clip, transform), heads, args.output)


if __name__ == "__main__":
    main()
