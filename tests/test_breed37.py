"""Kiểm tra phép chia, huấn luyện, hiệu chỉnh và suy luận 37 giống."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from petlens import breed37 as live
from petlens.calibration import fit_temperature, nll
from petlens.manual import softmax
from tools import breed37 as study


class Breed37(unittest.TestCase):
    def test_role_boundaries(self):
        parts = study.splits()
        self.assertEqual({k: len(v) for k, v in parts.items()},
                         dict(train=5130, val=886, cal=213, test=1099))
        all_rows = pd.concat(parts.values())
        self.assertEqual(all_rows.source.unique().tolist(), ["Oxford-IIIT Pet"])
        self.assertEqual(all_rows.image_id.nunique(), 7328)
        self.assertEqual(all_rows.groupby("component").part.nunique().max(), 1)
        for part in ["train", "val", "cal"]:
            with self.assertRaises(ValueError):
                study.labels(parts["test"], [], part)
        with patch.object(study, "features", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "khóa"):
                study.vectors(None, parts["test"], sorted(all_rows.breed.unique()))

    def test_validation_priority(self):
        rows = [dict(correct=8, macro_f1=.8, nll=.1, flip=False),
                dict(correct=9, macro_f1=.7, nll=.2, flip=True),
                dict(correct=9, macro_f1=.8, nll=.3, flip=True),
                dict(correct=9, macro_f1=.8, nll=.2, flip=True),
                dict(correct=9, macro_f1=.8, nll=.2, flip=False)]
        for n in range(1, len(rows)+1):
            self.assertEqual(study.choose(rows[:n]), n-1)

    def test_flip_and_temperature(self):
        rng = np.random.default_rng(17)
        x, rev = rng.normal(size=(2, 18, 12))
        w, b = rng.normal(size=(12, 37)), rng.normal(size=37)
        z = live.logits(x, w, b, rev)
        np.testing.assert_allclose(z, (x @ w + b + rev @ w + b) / 2, atol=1e-12)
        with self.assertRaises(ValueError):
            live.logits(x, w, b, rev[:-1])
        y = np.arange(len(x))
        t = fit_temperature(z, y)
        self.assertLessEqual(nll(z, y, t), nll(z, y, 1))
        p = softmax(z / t)
        np.testing.assert_allclose(p.sum(axis=1), 1)
        np.testing.assert_array_equal(np.argsort(-p)[:, :3], np.argsort(-z)[:, :3])

    def test_release_consistency(self):
        folder = live.RUN
        grid = pd.read_csv(folder / "validation.csv")
        self.assertEqual(len(grid), 10)
        self.assertEqual(grid.index[grid.selected].tolist(), [study.choose(grid.to_dict("records"))])
        cal = pd.read_csv(folder / "calibration.csv")
        self.assertEqual(cal.n.tolist(), [213, 213])
        self.assertLessEqual(cal.nll.iloc[1], cal.nll.iloc[0] + 1e-12)
        test = pd.read_csv(folder / "predictions.csv").set_index("image_id", verify_integrity=True)
        old = pd.read_csv(study.BASE / "results/predictions.csv").set_index("image_id")
        self.assertEqual(len(test), 1099)
        self.assertTrue(test.V3.equals(old.loc[test.index, "breed_pred_raw"]))
        self.assertEqual((test.V3 == test.breed).sum(), 1048)
        self.assertTrue((test.p1 >= test.p2).all() and (test.p2 >= test.p3).all())
        metrics = pd.read_csv(folder / "metrics.csv").set_index("model")
        self.assertEqual(metrics.loc["calibrated", "correct"], (test.breed == test.top1).sum())
        self.assertEqual(metrics.loc["calibrated", "accuracy"], metrics.loc["selected", "accuracy"])
        cm = pd.read_csv(folder / "confusion.csv", index_col=0)
        self.assertEqual(cm.shape, (37,37))
        self.assertEqual(cm.values.trace(), int(test.correct.sum()))
        self.assertEqual(cm.values.sum(), len(test))

    def test_release_mismatch(self):
        import shutil
        with TemporaryDirectory() as tmp:
            target = Path(tmp)
            for f in ("validation.csv", "calibration.csv", "softmax.npz", "selection.json"):
                shutil.copyfile(live.RUN / f, target / f)
            path = target / "selection.json"
            info = json.loads(path.read_text())
            live.load_head(info["names"], target)
            with self.assertRaises(ValueError):
                live.load_head(info["names"][::-1], target)
            for key, value in [("temperature", -1), ("flip", not info["flip"]), ("sha256", "broken")]:
                path.write_text(json.dumps({**info, key: value}))
                with self.assertRaises(ValueError):
                    live.load_head(info["names"], target)

    def test_demo_preserves_v3_and_calibration(self):
        info = json.loads((live.DEMO / "selection.json").read_text())
        record, w, b = live.load_head(info["names"], live.DEMO)
        self.assertFalse(record["flip"])
        self.assertEqual(record["model"], "V3")
        W, B = study.baseline(record["names"])
        np.testing.assert_array_equal(W, w)
        np.testing.assert_array_equal(B, b)
        scores = pd.read_csv(live.DEMO / "metrics.csv")
        self.assertEqual(scores.correct.tolist(), [1048, 1048, 1048])
        self.assertLess(scores.iloc[-1].nll, scores.iloc[0].nll)
        deployed = pd.read_csv(live.DEMO / "predictions.csv")
        self.assertTrue(deployed.V3.equals(deployed.top1))

    @unittest.skipIf("PETLENS_MODELS" in os.environ, "Chỉ kiểm tra luồng mặc định 37 giống")
    def test_direct_has_no_gate_and_handles_extreme_thresholds(self):
        from petlens import app as web
        self.assertTrue(web.direct)
        self.assertFalse(hasattr(web, "clip") or hasattr(web, "siglip"))
        client = web.app.test_client()
        html = client.get("/").get_data(as_text=True)
        self.assertIn("PetLens 37", html)
        self.assertNotIn("Lykoi", html)
        self.assertNotIn("white_patch_v3", html)
        with patch.dict(web.weights, clip_thresholds=np.full(37, 1e9), cat_threshold=1e9):
            with (study.ROOT / "results/examples/boxer_59.jpg").open("rb") as f:
                resp = client.post("/predict", data={"image": (f, "photo.jpg")})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json["status"], "accepted")
        self.assertEqual(len(resp.json["top"]), 3)
        self.assertNotIn("white_patch_v3", resp.json)
