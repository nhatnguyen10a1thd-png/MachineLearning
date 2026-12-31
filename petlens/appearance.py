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


def load_encoder(device):
    model, names = load_model(MODELS_DIR / "clean.pt", device)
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


def predict_batch(features, weights):
    x = unit_vectors(features)
    scores = softmax(x @ weights["breed_w"] + weights["breed_b"])
    inputs = gate_inputs(x, scores, weights["centers"])
    acceptance = sigmoid(inputs @ weights["gate_w"] + weights["gate_b"])
    accepted = acceptance >= weights["gate_threshold"]
    traits = {}
    for name, labels in TRAITS.items():
        p = sigmoid(x @ weights[name + "_w"] + weights[name + "_b"])
        guesses = np.where(p >= 0.5, labels[1], labels[0])
        confident = np.maximum(p, 1 - p) >= weights[name + "_threshold"]
        traits[name] = np.where(confident, guesses, "unclear")
    return scores, acceptance, accepted, traits


def response(features, weights):
    scores, _, accepted, traits = predict_batch(features, weights)
    if not accepted[0]:
        return dict(status="rejected", message="PetLens chưa thể xác nhận ảnh thuộc 37 giống đã học.")
    top = [dict(name=str(weights["names"][i]), score=float(scores[0, i]))
           for i in scores[0].argsort()[::-1][:3]]
    return dict(status="accepted", top=top, attributes={k: str(v[0]) for k, v in traits.items()})
