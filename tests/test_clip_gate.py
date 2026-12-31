import unittest

import numpy as np
import pandas as pd

from petlens.appearance import TRAITS, predict_batch
from petlens.clip_gate import calibrate, thresholds


class ClipGateTests(unittest.TestCase):
    def test_strict_rejection_with_ties(self):
        # Một giống lạ hòa điểm với ảnh quen. Từ chối 9/10 chưa đạt.
        cat = np.array([True] * 15 + [False] * 15)
        scope = np.array((["known"] * 10 + ["unknown_breed"] * 5) * 2)
        scores = np.array([1.] * 9 + [.5, .5] + [0.] * 4 + [1.] * 10 + [0.] * 5)
        a, b = thresholds(scores, cat, scope)
        accepted = scores >= np.where(cat, a, b)
        self.assertEqual(accepted[scope == "known"].sum(), 19)
        self.assertFalse(accepted[scope == "unknown_breed"].any())

    def test_no_test_calibration(self):
        with self.assertRaisesRegex(ValueError, "gate_calibration"):
            calibrate(pd.DataFrame({"role": ["test"]}), None, None, None, None, None)

    def test_classification_unchanged_and_no_silent_fallback(self):
        x = np.eye(2)
        w = dict(breed_w=x, breed_b=np.zeros(2), centers=x,
                 gate_w=np.zeros(2), gate_b=0., gate_threshold=.5)
        for name in TRAITS:
            w.update({name+"_w": np.zeros(2), name+"_b": 0., name+"_threshold": .5})
        old, _, accept, traits = predict_batch(x, w)
        self.assertTrue(accept.all())
        w.update(clip_text=np.eye(3), clip_factor=1., clip_thresholds=np.array([1.5, 1.6]))
        with self.assertRaises(ValueError):
            predict_batch(x, w)
        new, scores, accept, attributes = predict_batch(x, w, np.eye(3)[:2])
        np.testing.assert_array_equal(old, new)
        np.testing.assert_allclose(scores, [1.5, 1.5])
        self.assertEqual(accept.tolist(), [True, False])
        for name in traits:
            np.testing.assert_array_equal(traits[name], attributes[name])
