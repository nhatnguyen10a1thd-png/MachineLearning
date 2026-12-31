"""Demo nhận diện giống và đặc điểm ngoại hình trên CPU."""
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, UnidentifiedImageError

from .appearance import encode, load_encoder, prepare_image, response, unit_vectors
from .paths import MODELS_DIR, RESULTS_DIR

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
torch.set_num_threads(2)

directory = Path(os.environ.get("PETLENS_MODELS", MODELS_DIR))
encoder, breeds = load_encoder("cpu", directory)
with np.load(directory / "appearance" / "heads.npz") as checkpoint:
    weights = dict(checkpoint)
if weights["names"].tolist() != breeds:
    raise ValueError("Sai thứ tự giống giữa hai tệp trọng số.")
if "clip_text" in weights:
    from .clip_gate import load_clip, encode_clip
    try:
        clip, transform = load_clip()
    except (FileNotFoundError, OSError) as exc:
        raise RuntimeError(
            "Thiếu trọng số CLIP cho bộ lọc V3. Đặt biến PETLENS_CLIP trỏ tới open_clip_model.safetensors "
            "hoặc xem hướng dẫn trong README.md."
        ) from exc
if "cat_threshold" in weights:
    from .cat_gate import encode_cat, load_siglip, prepare_cat, route
    try:
        siglip = load_siglip()
    except (FileNotFoundError, OSError) as exc:
        raise RuntimeError(
            "Thiếu trọng số SigLIP2 cho nhánh mèo V3. Đặt biến PETLENS_SIGLIP trỏ tới thư mục siglip2 "
            "hoặc xem hướng dẫn trong README.md."
        ) from exc
with (RESULTS_DIR / "examples.csv").open(encoding="utf-8-sig") as file:
    examples = list(csv.DictReader(file))


@app.get("/")
def index():
    return render_template("index.html", examples=examples)


@app.get("/example/<key>")
def example(key):
    return send_from_directory(RESULTS_DIR / "examples", key + ".jpg")


@app.errorhandler(413)
def too_large(error):
    return jsonify(error="Vui lòng chọn ảnh nhỏ hơn 12 MB."), 413


@app.post("/predict")
def classify():
    upload = request.files.get("image")
    if upload is None:
        return jsonify(error="Bạn cần chọn một ảnh."), 400
    try:
        with Image.open(upload.stream, formats=["JPEG", "PNG", "WEBP"]) as image:
            if image.width * image.height > 25000000:
                return jsonify(error="Độ phân giải vượt quá 25 megapixel."), 400
            rgb = prepare_image(image)
            extra = transform(image) if "clip_text" in weights else None
            cat = prepare_cat(image) if "cat_threshold" in weights else None
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return jsonify(error="Không đọc được ảnh. Hãy thử JPG, PNG hoặc WebP."), 400

    start = time.perf_counter()
    vectors = encode_clip(clip, [extra]) if extra is not None else None
    features = encode(encoder, [rgb])
    cat_features = None
    if cat is not None:
        top = (unit_vectors(features) @ weights["breed_w"] + weights["breed_b"]).argmax(1)
        if route(top, vectors, weights)[0]:
            cat_features = encode_cat(siglip, [cat])
    result = response(features, weights, vectors, cat_features)
    milliseconds = round((time.perf_counter() - start) * 1000)
    return jsonify(**result, milliseconds=milliseconds)
