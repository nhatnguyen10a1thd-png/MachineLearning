"""Chạy demo trên máy sau khi tải trọng số từ Colab."""
import base64
import csv
import io
import json
import time

import torch
from flask import Flask, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError

from .model import load_model, predict
from .paths import MODELS_DIR, RESULTS_DIR
from .pets import image_tensor, normalize

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
torch.set_num_threads(2)

selected = json.loads((RESULTS_DIR / "selected.json").read_text())
models = []
for name in selected:
    model, breeds = load_model(MODELS_DIR / f"{name}.pt", "cpu")
    models.append(model)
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
            x = image_tensor(ImageOps.exif_transpose(image))
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return jsonify(error="Không đọc được ảnh. Hãy thử JPG, PNG hoặc WebP."), 400

    start = time.perf_counter()
    scores, mask = predict(models, normalize(x.unsqueeze(0)))
    milliseconds = round((time.perf_counter() - start) * 1000)
    values, indices = scores[0].topk(3)
    top = [dict(name=breeds[i], score=float(v)) for i, v in zip(indices, values)]
    pixels = (mask[0] >= 0.5).numpy()
    buffer = io.BytesIO()
    alpha = Image.fromarray(pixels).convert("L")
    cutout = Image.new("LA", alpha.size, (255, 0))
    cutout.putalpha(alpha)
    cutout.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return jsonify(top=top, mask=encoded, milliseconds=milliseconds)
