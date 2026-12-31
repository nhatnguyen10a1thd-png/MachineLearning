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
        from petlens.app import app, weights
        client = app.test_client()
        self.assertEqual(client.post("/predict").status_code, 400)
        bad = client.post("/predict", data={"image": (io.BytesIO(b"bad"), "x.jpg")})
        self.assertEqual(bad.status_code, 400)
        with np.load(MODELS / "heads.npz") as checkpoint:
            feature = checkpoint["centers"][:1]
        with patch("petlens.app.encode", return_value=feature):
            for threshold, expected in [(0.0, "accepted"), (1.0, "rejected")]:
                stream = io.BytesIO()
                Image.new("RGB", (30, 30)).save(stream, format="PNG")
                stream.seek(0)
                with patch.dict(weights, gate_threshold=threshold):
                    result = client.post("/predict", data={"image": (stream, "a.png")})
                self.assertEqual(result.status_code, 200)
                body = result.get_json()
                self.assertEqual(body["status"], expected)
                if expected == "accepted":
                    self.assertEqual(len(body["top"]), 3)
                    self.assertEqual(set(body["attributes"]), set(TRAITS))
                else:
                    self.assertEqual(set(body), {"status", "message", "milliseconds"})
