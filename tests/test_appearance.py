import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from petlens.appearance import DATA, MODELS, TRAITS, prepare_image, read_csv
from petlens.prepare_appearance import validate_rows
from petlens.train_appearance import choose_threshold, load_labels


class Appearance(unittest.TestCase):
    def test_orientation_and_padding(self):
        source = Image.new("RGB", (100, 50), "red")
        source.getexif()[274] = 6
        result = prepare_image(source)
        self.assertEqual(result.size, (256, 256))
        self.assertEqual(result.getpixel((128, 0)), (255, 0, 0))
        self.assertEqual(result.getpixel((0, 128)), (124, 116, 104))

    def test_inputs_and_split_boundaries(self):
        rows = read_csv(DATA / "images.csv")
        validate_rows(rows)
        labels = load_labels(rows)
        self.assertTrue(labels)
        self.assertEqual(len({r["breed"] for r in rows if r["scope"] == "known"}), 37)
        for stage in ("fit", "calibration", "test"):
            scopes = {r["scope"] for r in rows if r["gate_split"] == stage}
            self.assertTrue({"known", "unknown_breed"}.issubset(scopes))
        with self.assertRaises(ValueError):
            validate_rows([rows[0], rows[0]])

    def test_threshold_rejects_ties(self):
        scores = np.array([0.3] * 9 + [0.7, 0.3, 0.9])
        scopes = np.array(["unknown_breed"] * 10 + ["known"] * 2)
        chosen = choose_threshold(scores, scopes)
        self.assertGreater(chosen["threshold"], 0.3)
        self.assertEqual(chosen["unknown_reject"], 0.9)
        self.assertEqual(chosen["known_accept"], 0.5)

    def test_api_contract(self):
        from petlens.app import app, direct, weights
        client = app.test_client()
        self.assertEqual(client.post("/predict").status_code, 400)
        bad = client.post("/predict", data={"image": (io.BytesIO(b"bad"), "x.jpg")})
        self.assertEqual(bad.status_code, 400)

        def post_blank():
            stream = io.BytesIO()
            Image.new("RGB", (30, 30)).save(stream, format="PNG")
            stream.seek(0)
            return client.post("/predict", data={"image": (stream, "a.png")})

        if direct:
            result = post_blank()
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json["status"], "accepted")
            self.assertEqual(len(result.json["top"]), 3)
            self.assertEqual(set(result.json["attributes"]), set(TRAITS))
            self.assertNotIn("white_patch_v3", result.json)
            return

        with np.load(MODELS / "heads.npz") as checkpoint:
            data = dict(checkpoint)
        if "clip_text" in data and "cat_threshold" in data:
            cat_labels = data["cat_labels"]
            n_breeds = len(data["names"])
            dog_idx = int(np.flatnonzero(~cat_labels[:n_breeds])[0])
            cat_idx = int(np.flatnonzero(cat_labels[:n_breeds])[0])
            # Nhánh chó: không đi vào nhánh mèo SigLIP2.
            dog_feat = data["centers"][dog_idx:dog_idx + 1]
            dog_clip = data["clip_text"][dog_idx:dog_idx + 1]
            with patch("petlens.app.encode", return_value=dog_feat), \
                 patch("petlens.app.encode_clip", return_value=dog_clip), \
                 patch("petlens.app.encode_cat", side_effect=AssertionError("Không được gọi SigLIP2 cho chó")):
                for thr, expected in [(-1e6, "accepted"), (1e6, "rejected")]:
                    with patch.dict(weights, clip_thresholds=np.full(n_breeds, thr)):
                        result = post_blank()
                    self.assertEqual(result.status_code, 200)
                    body = result.get_json()
                    self.assertEqual(body["status"], expected)
                    if expected == "accepted":
                        self.assertEqual(len(body["top"]), 3)
                        self.assertEqual(set(body["attributes"]), set(TRAITS))
                    else:
                        self.assertEqual(set(body), {"status", "message", "milliseconds"})
            # Nhánh mèo: ResNet và CLIP cùng dự đoán mèo -> gọi SigLIP2 và dùng cat_threshold.
            cat_feat = data["centers"][cat_idx:cat_idx + 1]
            cat_clip = data["clip_text"][cat_idx:cat_idx + 1]
            cat_sig = data["cat_text"][:1]
            with patch("petlens.app.encode", return_value=cat_feat), \
                 patch("petlens.app.encode_clip", return_value=cat_clip), \
                 patch("petlens.app.encode_cat", return_value=cat_sig) as mock_cat:
                with patch.dict(weights, cat_threshold=-1e6, white_patch_threshold=1.01):
                    result = post_blank()
                self.assertEqual(result.status_code, 200)
                body = result.get_json()
                self.assertEqual(body["status"], "accepted")
                self.assertEqual(len(body["top"]), 3)
                self.assertEqual(set(body["attributes"]), set(TRAITS))
                self.assertEqual(body["attributes"]["white_patch"], "unclear")
                mock_cat.assert_called_once()
                with patch.dict(weights, cat_threshold=1e6):
                    result = post_blank()
                self.assertEqual(result.status_code, 200)
                body = result.get_json()
                self.assertEqual(body["status"], "rejected")
                self.assertEqual(set(body), {"status", "message", "milliseconds"})
        else:
            feature = data["centers"][:1]
            with patch("petlens.app.encode", return_value=feature):
                for threshold, expected in [(0.0, "accepted"), (1.0, "rejected")]:
                    with patch.dict(weights, gate_threshold=threshold):
                        result = post_blank()
                    self.assertEqual(result.status_code, 200)
                    body = result.get_json()
                    self.assertEqual(body["status"], expected)
                    if expected == "accepted":
                        self.assertEqual(len(body["top"]), 3)
                        self.assertEqual(set(body["attributes"]), set(TRAITS))
                    else:
                        self.assertEqual(set(body), {"status", "message", "milliseconds"})
