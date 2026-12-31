"""Demo nhận diện giống và đặc điểm ngoại hình trên CPU."""
import csv
import time

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, UnidentifiedImageError

from .appearance import MODELS, encode, load_encoder, prepare_image, response
from .paths import RESULTS_DIR

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
torch.set_num_threads(2)

encoder, breeds = load_encoder("cpu")
with np.load(MODELS / "heads.npz") as checkpoint:
    weights = dict(checkpoint)
if weights["names"].tolist() != breeds:
    raise ValueError("Sai thứ tự giống giữa hai tệp trọng số.")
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
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return jsonify(error="Không đọc được ảnh. Hãy thử JPG, PNG hoặc WebP."), 400

    start = time.perf_counter()
    result = response(encode(encoder, [rgb]), weights)
    milliseconds = round((time.perf_counter() - start) * 1000)
    return jsonify(**result, milliseconds=milliseconds)
