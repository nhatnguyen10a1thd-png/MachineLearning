import unittest
import numpy as np
import pandas as pd

from petlens.appearance import TRAITS, predict_batch
from petlens.cat_gate import cat_score, cutoff, fit, route
from petlens.gate_study import audit, train


class CatGateTests(unittest.TestCase):
    def test_study_rejects_test_before_reading_features(self):
        rows = pd.DataFrame([dict(image_id="a", species="cat", role="test", scope="known",
                                  breed="A", source="Oxford", component="a")])
        with self.assertRaisesRegex(ValueError, "role"):
            train(rows, None, None, None, {}, None, None, None)

    def test_held_out_rows_rejected(self):
        rows = pd.DataFrame(dict(species=["cat"], role=["test"], image_id=["a"], scope=["known"]))
        with self.assertRaises(ValueError):
            fit(rows, None, None, None, None, None)

    def test_strict_threshold_and_equal_scores(self):
        known = np.array([True] * 10 + [False] * 10)
        s = np.array([1.] * 9 + [.5] * 2 + [0.] * 9)
        t = cutoff(s, known)
        self.assertGreater(t, .5)
        self.assertEqual((s >= t).sum(), 9)

    def test_fit_keeps_unknown_breeds_separate(self):
        rows = pd.DataFrame(dict(image_id=list("abcde"), species="cat",
                                 source=["Oxford", "Wikimedia Commons", "Wikimedia Commons",
                                         "Oxford", "Wikimedia Commons"],
                                 scope=["known", "known", "unknown_breed", "known", "unknown_breed"],
                                 breed=["A", "A", "B", "A", "C"],
                                 role=["gate_fit", "cat_fit", "cat_fit",
                                       "gate_calibration", "gate_calibration"]))
        scores = np.array([1., 1., -1., 1., -1.])
        clip = np.eye(2)[[0, 0, 1, 0, 1]]
        sig = np.eye(13)[[0, 0, 12, 0, 12]]
        inputs = scores, clip, sig, np.eye(13), np.ones(13, dtype=bool)
        gate = fit(rows, *inputs)
        accepted = cat_score(scores, clip, sig, gate) >= gate["cat_threshold"]
        np.testing.assert_array_equal(accepted, scores > 0)
        rows.loc[4, "breed"] = "B"
        with self.assertRaisesRegex(ValueError, "trùng"):
            fit(rows, *inputs)

    def test_agreement_only_and_frozen_dogs(self):
        cat = np.array([True] * 12 + [False, True])
        features = np.eye(13)[[12, 0, 0, 12]]
        clip = np.eye(14)[[12, 12, 0, 0]]
        w = dict(centers=np.eye(13), breed_w=np.eye(13), breed_b=np.zeros(13),
                 clip_factor=6., clip_text=np.eye(14), clip_thresholds=np.zeros(13))
        for name in TRAITS:
            w.update({name+"_w": np.zeros(13), name+"_b": 0., name+"_threshold": .5})
        old = predict_batch(features, w, clip)
        w.update(cat_labels=cat, cat_threshold=.5, cat_text=np.eye(13), cat_center=np.zeros(27),
                 cat_mean=np.zeros(2), cat_scale=np.ones(2), cat_w=np.zeros(29), cat_b=0.)
        selected = route(features.argmax(1), clip, w)
        self.assertEqual(selected.tolist(), [False, False, True, False])
        with self.assertRaises(ValueError):
            predict_batch(features, w, clip)
        current = predict_batch(features, w, clip, np.eye(13)[:1])
        self.assertFalse(current[2][2])
        np.testing.assert_array_equal(old[0], current[0])
        for i in (1, 2):
            np.testing.assert_array_equal(old[i][~selected], current[i][~selected])
        for name in TRAITS:
            np.testing.assert_array_equal(old[3][name], current[3][name])

        w["names"] = np.arange(13).astype(str)
        rows = pd.DataFrame(dict(image_id=list("abcd"), source="test", breed="A",
                                 species=["dog", "dog", "cat", ""],
                                 scope=["known", "mixed", "unknown_breed", "non_pet"]))
        report, metrics = audit(rows, features, clip, np.eye(13)[:1], w)
        np.testing.assert_array_equal(report.cat_route, selected)
        self.assertEqual(metrics["known_total"], 1)
        self.assertEqual(metrics["novel_total"], 1)
        self.assertEqual(metrics["dogs_changed"], 0)
        self.assertTrue(metrics["meets_goals"])
        with self.assertRaises(ValueError):
            audit(rows, features, clip, np.eye(13)[:2], w)
        rows.loc[2, "species"] = "dog"
        report2, metrics = audit(rows, features, clip, np.eye(13)[:1], w)
        np.testing.assert_array_equal(report.accepted, report2.accepted)
        self.assertEqual(metrics["dogs_changed"], 1)
        self.assertFalse(metrics["meets_goals"])
