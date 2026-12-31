"""Huấn luyện bộ lọc mèo từ đặc trưng đóng băng, giữ nguyên nhánh chó."""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import pil_to_tensor

from .appearance import DATA, unit_vectors

SIGLIP = Path(os.environ.get("PETLENS_SIGLIP", DATA.parent / "cat_extra/siglip2"))


def load_siglip():
    from transformers import SiglipModel
    return SiglipModel.from_pretrained(SIGLIP, local_files_only=True, use_safetensors=True).eval()


def prepare_cat(image):
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    return pil_to_tensor(rgb.resize((224, 224), Image.Resampling.BILINEAR))


@torch.inference_mode()
def encode_cat(model, tensors):
    features = model.get_image_features(pixel_values=torch.stack(tensors).to(next(model.parameters()).device).float() / 127.5 - 1)
    return torch.nn.functional.normalize(features, dim=1).cpu().numpy()


@torch.inference_mode()
def describe(model, labels):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(SIGLIP, local_files_only=True)
    templates = ["a photo of a {}.", "a close-up photo of a {}.", "a photo of the pet {}."]
    texts = [t.format(n.lower()) for t in templates for n in labels]
    tokens = tokenizer(texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
    vectors = [model.get_text_features(input_ids=batch.to(next(model.parameters()).device)) for batch in tokens.input_ids.split(16)]
    z = torch.nn.functional.normalize(torch.cat(vectors), dim=1)
    return unit_vectors(z.reshape(len(templates), len(labels), -1).mean(0).cpu().numpy())


def training_rows(run, manifest):
    rows = pd.read_csv(run / "splits.csv", keep_default_na=False)
    images = pd.read_csv(DATA / "images.csv", usecols=["image_id", "raw_path", "raw_sha256"])
    extra = pd.read_csv(manifest, keep_default_na=False)
    held = rows[rows.role.isin(["test", "gate_calibration"])]
    if (not extra.role.eq("cat_fit").all() or not extra.species.eq("cat").all()
            or not extra.scope.isin(["known", "unknown_breed"]).all()
            or not extra.raw_sha256.is_unique or not extra.image_id.is_unique
            or extra.raw_sha256.isin(images.raw_sha256).any()
            or extra.image_id.isin(rows.image_id).any()
            or extra[extra.scope == "unknown_breed"].breed.isin(held.breed).any()):
        raise ValueError("Sai tập ảnh bổ sung hoặc trùng dữ liệu giữ lại.")
    for row in extra.itertuples():
        with Path(row.raw_path).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row.raw_sha256:
                raise ValueError(f"Sai mã ảnh {row.image_id}")
    base = rows[rows.species.eq("cat") & rows.role.isin(["gate_fit", "val_model", "gate_calibration"])]
    base = base.merge(images, on="image_id", validate="one_to_one", how="left")
    return pd.concat([base, extra], ignore_index=True)


def cutoff(scores, known):
    values = np.unique(scores.astype(float))
    if len(values) < 2 or not np.isfinite(values).all() or len(np.unique(known)) != 2:
        raise ValueError("Cần đủ hai nhóm và các điểm hữu hạn khác nhau.")

    def rank(t):
        accept = (scores[known] >= t).mean()
        reject = (scores[~known] < t).mean()
        return (accept >= .9 and reject > .9, min(accept, reject), accept + reject)
    return max((values[:-1] + values[1:]) / 2, key=rank)


def route(predictions, clip, weights):
    # Chỉ chuyển nhánh khi hai mô hình cùng nhận ra mèo.
    cat = weights["cat_labels"]
    return cat[predictions] & cat[(clip @ weights["clip_text"].T).argmax(1)]


def signals(old_score, clip, sig, text):
    scores = sig @ text.T
    gap = scores[:, :12].max(1) - scores[:, 12:].max(1)
    return np.column_stack([old_score, gap]), np.column_stack([clip, sig])


def margin_features(old_score, clip, sig, weights):
    """So độ khớp 12 giống mèo trong Oxford với các mô tả ngoài phạm vi."""
    a = clip @ weights["clip_text"][weights["cat_labels"]].T
    b = sig @ weights["cat_text"].T

    def margin(scores):
        return scores[:, :12].max(1) - scores[:, 12:].max(1)

    def normalize(scores):
        return (scores - scores.mean(1, keepdims=True)) / np.maximum(scores.std(1, keepdims=True), 1e-7)

    joint = normalize(a) + normalize(b)
    # Sáu mô tả cuối là kiểu lông hoặc mèo nhà, có thể đúng với cả giống quen.
    agreement = a[:, :12].argmax(1) == b[:, :12].argmax(1)
    return np.column_stack([margin(b), margin(a), margin(joint), old_score,
                            joint[:, :12].max(1), joint[:, 12:].max(1),
                            margin(b[:, :-6]), margin(a[:, :-6]), margin(joint[:, :-6]),
                            agreement])


def cat_score(old_score, clip, sig, weights):
    if "cat_margin_w" in weights:
        values = margin_features(old_score, clip, sig, weights)
        scores = values @ weights["cat_margin_w"] + weights["cat_b"]
        if "cat_image_w" in weights:
            vectors = np.column_stack([clip, sig])
            scores += unit_vectors(vectors - weights["cat_center"]) @ weights["cat_image_w"]
        return scores
    pair, vectors = signals(old_score, clip, sig, weights["cat_text"])
    features = np.column_stack([(pair - weights["cat_mean"]) / weights["cat_scale"],
                                .5 * unit_vectors(vectors - weights["cat_center"])])
    return features @ weights["cat_w"] + weights["cat_b"]


def fit(rows, old_score, clip, sig, text, labels):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    if (not rows.species.eq("cat").all() or not rows.image_id.is_unique
            or not rows.role.isin(["gate_fit", "val_model", "cat_fit", "gate_calibration"]).all()
            or not rows.scope.isin(["known", "unknown_breed"]).all()):
        raise ValueError("Chỉ học từ ảnh mèo phát triển, mỗi ảnh đúng một lần.")
    known = rows.scope.eq("known").to_numpy()
    wiki = rows.source.eq("Wikimedia Commons").to_numpy()
    cal = rows.role.eq("gate_calibration").to_numpy()
    train = ~cal
    if not (train & wiki & known).any() or not (train & ~wiki & known).any():
        raise ValueError("Thiếu ảnh quen từ một trong hai nguồn.")
    if not (train & ~known).any() or not (cal & known).any() or not (cal & ~known).any():
        raise ValueError("Thiếu ảnh lạ để học hoặc thiếu một nhóm hiệu chỉnh.")
    if set(rows.breed[train & ~known]) & set(rows.breed[cal & ~known]):
        raise ValueError("Giống lạ dùng để học trùng với tập hiệu chỉnh.")
    pair, vectors = signals(old_score, clip, sig, text)
    center = vectors[train].mean(0)
    scale = StandardScaler().fit(pair[train])
    features = np.column_stack([scale.transform(pair), .5 * unit_vectors(vectors - center)])

    # Tăng trọng số cho nguồn có ít ảnh quen, sau đó cân bằng hai nhãn.
    sw = np.ones(len(rows))
    sw[wiki & known] = np.sqrt((train & known & ~wiki).sum() / (train & known & wiki).sum())
    for group in (known, ~known):
        sw[group] *= train.sum() / (2 * sw[group & train].sum())
    model = LogisticRegression(C=5, max_iter=1000).fit(
        features[train], known[train], sample_weight=sw[train])
    gate = dict(cat_labels=labels, cat_text=text, cat_mean=scale.mean_, cat_scale=scale.scale_,
                cat_center=center, cat_w=model.coef_[0], cat_b=model.intercept_[0])
    scores = cat_score(old_score[cal], clip[cal], sig[cal], gate)
    gate["cat_threshold"] = cutoff(scores, known[cal])
    return gate


def extract_images(rows, siglip):
    batches = []
    for start in range(0, len(rows), 16):
        images = []
        for path in rows.raw_path.iloc[start:start+16]:
            with Image.open(path) as im:
                images.append(prepare_cat(im))
        batches.append(encode_cat(siglip, images))
    return np.concatenate(batches)


def main():
    import argparse
    import shutil
    from .appearance import load_encoder, predict_batch
    from .clip_gate import extract, load_clip

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Thư mục chứa splits.csv của T4")
    parser.add_argument("baseline", type=Path, help="Thư mục kết quả T4 + CLIP")
    parser.add_argument("manifest", type=Path, help="Danh sách ảnh bổ sung đã kiểm tra")
    parser.add_argument("output", type=Path, help="Thư mục mới để lưu kết quả")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(4)
    rows = training_rows(args.run, args.manifest)
    models = args.baseline / "models"
    with np.load(models / "appearance/heads.npz") as archive:
        weights = dict(archive)
    encoder, names = load_encoder("cpu", models)
    labels = Path(__file__).with_name("clip_labels.txt").read_text(encoding="utf-8").splitlines()
    mask = np.array([n.endswith(" cat") for n in labels])
    if (weights["names"].tolist() != names or "cat_threshold" in weights
            or len(labels) != len(weights["clip_text"]) or mask[:len(names)].sum() != 12):
        raise ValueError("Cần đúng gói T4 + CLIP và 12 giống mèo quen.")
    features, clip = extract(rows, encoder, *load_clip())
    probabilities, old_score, _, _ = predict_batch(features, weights, clip)
    siglip = load_siglip()
    text = describe(siglip, [s for s in labels if s.endswith(" cat")])
    sig = extract_images(rows, siglip)
    gate = fit(rows, old_score, clip, sig, text, mask)
    weights.update(gate)
    selected = route(probabilities.argmax(1), clip, weights)
    _, _, accepted, _ = predict_batch(features, weights, clip, sig[selected])
    cal = rows[rows.role.eq("gate_calibration")].copy()
    cal["accepted"] = accepted[cal.index]
    print(cal.groupby("scope").accepted.agg(["sum", "size"]))
    args.output.mkdir(exist_ok=False)
    target = args.output / "models"
    (target / "appearance").mkdir(parents=True)
    shutil.copyfile(models / "clean.pt", target / "clean.pt")
    np.savez(target / "appearance/heads.npz", **weights)


if __name__ == "__main__":
    main()
