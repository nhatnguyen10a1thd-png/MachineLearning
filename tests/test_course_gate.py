import unittest

import numpy as np
import pandas as pd

from petlens import cat_gate, course_gate as gate


class CourseGateTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({
            "image_id": list("abcdef"), "role": "cat_fit", "species": "cat",
            "breed": list("AABCDF"), "component": list("aabcde"),
            "source": ["Oxford", "Oxford"] + ["Wikimedia Commons"] * 4,
            "scope": ["known"] * 3 + ["unknown_breed"] * 3,
        })

    def test_block_holdout_and_straddling_groups(self):
        for role in ["test", "gate_calibration"]:
            with self.assertRaises(ValueError):
                gate.validate_rows(self.rows.assign(role=role))
        self.rows.loc[0, "breed"] = "X"
        with self.assertRaisesRegex(ValueError, "gần trùng"):
            gate.validate_rows(self.rows)

    def test_balanced_source_weights(self):
        known = self.rows.scope.eq("known").to_numpy()
        wiki = self.rows.source.eq("Wikimedia Commons").to_numpy()
        w = gate.sample_weights(known, wiki, False)
        self.assertAlmostEqual(w[known & wiki].sum(), w[known & ~wiki].sum())
        self.assertAlmostEqual(w[known].sum(), w[~known].sum())
        with self.assertRaises(ValueError):
            gate.sample_weights(known, ~known, False)

    def test_export_matches_classifier_and_does_not_learn_from_holdout(self):
        known = self.rows.scope.eq("known").to_numpy()
        wiki = self.rows.source.eq("Wikimedia Commons").to_numpy()
        sig = np.eye(13)[[0, 1, 2, 12, 12, 12]]
        clip = np.eye(6)
        old = np.linspace(.8, .3, 6)
        pair, vectors = cat_gate.signals(old, clip, sig, np.eye(13))
        arrays = pair, vectors, pair
        model, features, _, _ = gate.learn("scores", arrays, np.arange(6), known, wiki)
        weights = gate.export_scores(.65, self.rows, arrays)
        weights["cat_text"] = np.eye(13)
        score = cat_gate.cat_score(old, clip, sig, weights)
        np.testing.assert_allclose(score, model.decision_function(features))
        np.testing.assert_array_equal(score >= weights["cat_threshold"],
                                      model.predict_proba(features)[:, 1] >= .65)
        self.assertTrue(np.all(weights["cat_w"][2:] == 0))
        partial = np.array([0, 1, 2, 3, 4])
        _, _, scaler, _ = gate.learn("scores", arrays, partial, known, wiki)
        np.testing.assert_allclose(scaler.mean_, pair[partial].mean(0))
