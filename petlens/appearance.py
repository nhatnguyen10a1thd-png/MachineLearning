"""Tiền xử lý và dự đoán chung cho bộ dữ liệu và Flask."""
import csv

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import pil_to_tensor

from .manual import sigmoid, softmax
from .model import SIZE, load_model
from .paths import DATA_DIR, MODELS_DIR, RESULTS_DIR
from .pets import normalize

DATA = DATA_DIR / "appearance"
MODELS = MODELS_DIR / "appearance"
RESULTS = RESULTS_DIR / "appearance"
TRAITS = {
    "ear_shape": ("drooping", "upright"),
    "coat_length": ("short", "long"),
    "white_patch": ("no", "yes"),
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def prepare_image(image):
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.pad(rgb, (SIZE, SIZE), method=Image.Resampling.BILINEAR,
                        color=(124, 116, 104))


def load_encoder(device, directory=MODELS_DIR):
    model, names = load_model(directory / "clean.pt", device)
    return torch.nn.Sequential(model.base, model.layer3, model.layer4).eval(), names


@torch.inference_mode()
def encode(encoder, images):
    batch = torch.stack([pil_to_tensor(image) for image in images])
    x = normalize(batch.to(next(encoder.parameters()).device))
    features = encoder(x.contiguous(memory_format=torch.channels_last))
    return features.mean((2, 3)).cpu().numpy()


def unit_vectors(features):
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)


def gate_inputs(features, probabilities, centers):
    similarity = (features @ centers.T).max(axis=1)
    # Phân biệt các điểm Softmax rất sát 1 trên cùng thang log-odds.
    score = probabilities.max(axis=1)
    log_odds = np.log(score) - np.log(np.maximum(1 - score, 1e-8))
    return np.column_stack((log_odds, similarity))


def clip_gate_scores(x, clip_features, centers, text, factor):
    # Mỗi giống phải khớp cả tâm ResNet và mô tả CLIP của chính giống đó.
    similarity = x @ centers.T
    similarity -= similarity.mean(axis=1, keepdims=True)
    alignment = clip_features @ text.T
    n = len(centers)
    margin = alignment[:, :n] - alignment[:, n:].max(axis=1, keepdims=True)
    return (similarity + factor * margin).max(axis=1)


def predict_trait(x, weights, name):
    neg, pos = TRAITS[name]
    p = sigmoid(x @ weights[name + "_w"] + weights[name + "_b"])
    confident = np.maximum(p, 1 - p) >= weights[name + "_threshold"]
    return np.where(confident, np.where(p >= 0.5, pos, neg), "unclear")


def predict_batch(features, weights, clip_features=None, cat_features=None):
    x = unit_vectors(features)
    scores = softmax(x @ weights["breed_w"] + weights["breed_b"])
    if "clip_text" in weights:
        if clip_features is None or len(clip_features) != len(x):
            raise ValueError("Thiếu đặc trưng CLIP tương ứng cho từng ảnh.")
        acceptance = clip_gate_scores(x, clip_features, weights["centers"],
                                      weights["clip_text"], weights["clip_factor"])
        accepted = acceptance >= weights["clip_thresholds"][scores.argmax(axis=1)]
        if "cat_threshold" in weights:
            from .cat_gate import cat_score, route
            use_cat = route(scores.argmax(1), clip_features, weights)
            if use_cat.any():
                if cat_features is None or len(cat_features) != use_cat.sum():
                    raise ValueError("Thiếu đặc trưng SigLIP2 cho nhánh mèo.")
                cat_scores = cat_score(acceptance[use_cat], clip_features[use_cat],
                                       cat_features, weights)
                acceptance = acceptance.astype(float)
                acceptance[use_cat] = cat_scores
                accepted[use_cat] = cat_scores >= weights["cat_threshold"]
    else:
        inputs = gate_inputs(x, scores, weights["centers"])
        acceptance = sigmoid(inputs @ weights["gate_w"] + weights["gate_b"])
        accepted = acceptance >= weights["gate_threshold"]
    traits = {name: predict_trait(x, weights, name) for name in TRAITS}
    return scores, acceptance, accepted, traits


def response(features, weights, clip_features=None, cat_features=None):
    scores, _, accepted, traits = predict_batch(features, weights, clip_features, cat_features)
    if not accepted[0]:
        return dict(status="rejected", message="PetLens chưa thể xác nhận ảnh thuộc 37 giống đã học.")
    top = [dict(name=str(weights["names"][i]), score=float(scores[0, i]))
           for i in scores[0].argsort()[::-1][:3]]
    return dict(status="accepted", top=top, attributes={k: str(v[0]) for k, v in traits.items()})
