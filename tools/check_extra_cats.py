"""Thử thêm ảnh ngoài hai manifest. Chạy từ gốc bằng python -m tools.check_extra_cats."""
import hashlib
import io
import json
import os
from collections import Counter

import pandas as pd
from PIL import Image, ImageOps
from scipy.fft import dctn

from petlens.appearance import read_csv
from petlens.calibration import RUN, OUT
from petlens.paths import ROOT
from tools.build_colab import MANIFESTS


def fingerprints(row):
    data = (ROOT / row["raw_path"]).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if row["raw_sha256"] and digest != row["raw_sha256"]:
        raise ValueError(f"Sai SHA-256 {row['image_id']}")
    with Image.open(io.BytesIO(data)) as image:
        gray = ImageOps.exif_transpose(image).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    coeff = dctn(gray, norm="ortho")[:8, :8].ravel()[1:]
    median = sorted(coeff)[31]
    return digest, int("".join("1" if x > median else "0" for x in coeff), 2)


def select():
    seen, hashes, codes = set(), set(), []
    scopes = {}
    for manifest, _, _ in MANIFESTS:
        for row in read_csv(ROOT / manifest):
            if row["image_id"].startswith("hf_"):
                scopes[row["breed"]] = row["scope"]
            if row["image_id"] in seen:
                continue
            seen.add(row["image_id"])
            digest, code = fingerprints(row)
            hashes.add(digest)
            codes.append(code)
    counts = Counter()
    chosen = []
    for path in sorted((ROOT / "data/cats_round2/hf").glob("*_1.json")):
        for row in sorted(json.loads(path.read_text(encoding="utf-8")), key=lambda x: x["raw_sha256"]):
            breed = row["breed"]
            if counts[breed] >= 10 or row["image_id"] in seen:
                continue
            digest, code = fingerprints(row)
            if digest in hashes or any((code ^ old).bit_count() <= 8 for old in codes):
                continue
            chosen.append(dict(**row, scope=scopes[breed]))
            counts[breed] += 1
            codes.append(code)
            hashes.add(digest)
            seen.add(row["image_id"])
    if len(counts) != 15:
        raise ValueError(f"Thiếu dữ liệu ứng viên của 15 giống: {counts}")
    return pd.DataFrame(chosen)


def main():
    os.environ.setdefault("PETLENS_MODELS", str(ROOT / "models"))
    from petlens.app import app, directory
    lock = json.loads((RUN / "lock.json").read_text())
    for key in ("clean.pt", "appearance/heads.npz"):
        with (directory / key).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != lock["models/" + key]:
                raise ValueError("Cần mô hình c91e31.")
    OUT.mkdir(exist_ok=True)
    selected = select()
    manifest = OUT / "extra_cats.csv"
    if manifest.exists() and not selected.equals(pd.read_csv(manifest)):
        raise ValueError("Danh sách khác lần đầu, không thay thế mẫu đã chốt.")
    selected.to_csv(manifest, index=False)
    print(f"Đã chốt {len(selected)} ảnh trước suy luận.", flush=True)
    client = app.test_client()
    results = []
    for row in selected.itertuples():
        with (ROOT / row.raw_path).open("rb") as f:
            response = client.post("/predict", data={"image": (f, "sample.jpg")})
        if response.status_code != 200:
            raise RuntimeError(f"{row.image_id}: {response.status_code}")
        body = response.get_json()
        accepted = body["status"] == "accepted"
        results.append(dict(image_id=row.image_id, scope=row.scope, breed=row.breed,
                            accepted=accepted, prediction=body["top"][0]["name"] if accepted else ""))
    pd.DataFrame(results).to_csv(OUT / "extra_predictions.csv", index=False)
    print(Counter((x["scope"], x["accepted"], x["breed"] == x["prediction"]) for x in results))


if __name__ == "__main__":
    main()
