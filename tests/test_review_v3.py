import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from petlens import calibration as cal
from tools.colab_multiseed import seed42
from tools.report_v3 import summarize


class ReviewV3(unittest.TestCase):
    def test_calibration(self):
        y = np.array([0, 1])
        logits = np.array([[1e6, 0.], [1e6, 0.]])
        t = cal.fit_temperature(logits, y)
        self.assertLessEqual(cal.nll(logits, y, t), cal.nll(logits, y, 1))
        self.assertEqual(cal.nll(logits, y, 1), 500000)
        bins, ece = cal.reliability(np.array([[.5, .5], [1., 0.]]), y)
        self.assertEqual(bins.index.tolist(), [4, 9])
        self.assertEqual(ece, .75)
        with self.assertRaises(ValueError):
            cal.fit_temperature(np.array([[np.nan, 1]]), y[:1])

    def test_missing_seed_metric(self):
        self.assertEqual(seed42(cal.RUN)["test_macro_f1_raw"], .953716)
        frames = [pd.read_csv(cal.RUN / file) for file in
                  ("results/metrics.csv", "train_history.csv", "results/breed_grid.csv")]
        frames[0] = frames[0].query("metric != 'f1_macro'")
        with patch("tools.colab_multiseed.pd.read_csv", side_effect=frames):
            with self.assertRaisesRegex(ValueError, "f1_macro"):
                seed42(cal.RUN)

    def test_end_to_end(self):
        frame = pd.DataFrame(dict(image_id=list("abcd"), scope=["known"] * 3 + ["unknown_breed"],
                                  breed=list("abcd"), prediction=list("aacd"), accepted=[True, True, False, False]))
        result = summarize("example", frame)
        self.assertEqual(result["accuracy_all"], 1 / 3)
        self.assertEqual(result["accuracy_accepted"], .5)
        self.assertEqual(result["rejection"], 1)
        with self.assertRaises(ValueError):
            summarize("duplicate", pd.concat([frame, frame]))

    def test_extra_sample_is_separate_and_complete(self):
        sample = pd.read_csv(cal.OUT / "extra_cats.csv")
        predictions = pd.read_csv(cal.OUT / "extra_predictions.csv")
        self.assertEqual(sample.groupby("breed").size().tolist(), [10] * 15)
        self.assertTrue(sample.raw_sha256.is_unique)
        self.assertEqual(sample.image_id.tolist(), predictions.image_id.tolist())
        for v in ("v2", "v3"):
            prior = pd.read_csv(cal.RUN.parent / f"gate_external_{v}/manifest.csv")
            self.assertFalse(sample.image_id.isin(prior.image_id).any())
            self.assertFalse(sample.raw_sha256.isin(prior.raw_sha256).any())
        result = summarize("extra", predictions)
        self.assertEqual((result["accepted"], result["correct"], result["rejected"]), (82, 76, 47))
