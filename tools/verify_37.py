"""Đối chiếu ứng dụng Flask với xác suất trên cùng tệp ảnh Oxford."""
import csv
import io
import os
from pathlib import Path

import numpy as np
from PIL import Image

from petlens.app import app, breeds, direct, examples
from petlens.breed37 import DEMO
from petlens.paths import ROOT


def main():
    if not direct:
        raise ValueError("Bỏ PETLENS_MODELS khi kiểm tra 37 giống.")
    folder = Path(os.environ.get("PETLENS_37_DIR", DEMO))
    with (folder / "predictions.csv").open(encoding="utf8") as stream:
        saved = {row["image_id"]: row for row in csv.DictReader(stream)}
    client = app.test_client()
    html = client.get("/").get_data(as_text=True)
    assert "PetLens 37" in html and "white_patch_v3" not in html
    assert len(saved) == 1099 and len(examples) == 4
    assert client.post("/predict").status_code == 400

    def post(data, name):
        return client.post("/predict", data={"image": (io.BytesIO(data), name)})

    assert post(b"wrong", "a.jpg").status_code == 400
    assert post(bytes(12 * 1024**2), "big.jpg").status_code == 413
    huge = io.BytesIO()
    Image.new("1", (5001, 5000)).save(huge, "PNG")
    assert post(huge.getvalue(), "big.png").status_code == 400
    for row in examples:
        key = row["id"]
        path = ROOT / "data/oxford-iiit-pet/images" / (key + ".jpg")
        expected = saved[key]
        assert expected["breed"] == row["actual"]
        body = post(path.read_bytes(), path.name).get_json()
        assert body["status"] == "accepted" and "white_patch_v3" not in body
        assert set(body["attributes"]) == {"white_patch", "ear_shape", "coat_length"}
        assert [p["name"] for p in body["top"]] == [expected[f"top{i}"] for i in (1, 2, 3)], key
        np.testing.assert_allclose([p["score"] for p in body["top"]],
                                   [float(expected[f"p{i}"]) for i in (1, 2, 3)], atol=2e-4, rtol=1e-4)
        gallery = client.get("/example/" + key)
        assert gallery.status_code == 200
        sample = post(gallery.data, path.name).get_json()
        gallery.close()
        assert sample["status"] == "accepted" and len(sample["top"]) == 3
        print(f'{key}: {body["top"][0]["name"]} ({body["top"][0]["score"]:.2%}), nhãn thật {row["actual"]}')
    for fmt in ("PNG", "WEBP"):
        buf = io.BytesIO()
        Image.new("RGB", (100, 75), "white").save(buf, fmt)
        body = post(buf.getvalue(), "example." + fmt.lower()).get_json()
        assert len({p["name"] for p in body["top"] if p["name"] in breeds}) == 3
    print("Khớp Top-3 trên 4 JPEG gốc. Đã thử 4 ảnh thư viện, PNG, WebP và 4 ca lỗi đầu vào.")


if __name__ == "__main__":
    main()
