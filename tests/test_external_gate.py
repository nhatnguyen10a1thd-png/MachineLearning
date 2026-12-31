import unittest

import numpy as np
import pandas as pd

from petlens import appearance as ap, cat_gate as cat, external_gate as gate


class ExternalGateTests(unittest.TestCase):
    def test_goal_and_strict_unknown_boundary(self):
        self.assertTrue(gate._rank(.90, .91)[0])
        self.assertFalse(gate._rank(.90, .90)[0])
        self.assertFalse(gate._rank(.89, .99)[0])

    def test_external_fit_and_unchanged_dog(self):
        rows = pd.DataFrame(dict(
            image_id=np.arange(30), component=np.arange(30), species="cat",
            role="cat_fit", breed=np.repeat(np.arange(10), 3),
            source=["Oxford-IIIT Pet", "other", "other"] * 10,
            scope=["known", "known", "unknown_breed"] * 10,
        ))
        w = dict(centers=np.eye(13), breed_w=np.eye(13), breed_b=np.zeros(13),
                 clip_factor=6., clip_text=np.eye(56), clip_thresholds=np.zeros(13),
                 cat_labels=np.arange(56) != 12, cat_text=np.eye(55))
        for name in ap.TRAITS:
            w.update({name+"_w": np.zeros(13), name+"_b": 0., name+"_threshold": .5})
        raw = np.eye(13)[[0] * 30]
        z = np.eye(56)[[0, 0, 13] * 10]
        h = np.eye(55)[[0, 0, 12] * 10]
        model, table = gate.fit(rows, raw, z, h, w)
        self.assertEqual(table.selected.sum(), 1)
        self.assertEqual(table.loc[table.selected, "accept"].item(), 1)
        self.assertEqual(table.loc[table.selected, "reject"].item(), 1)
        cat_raw = np.vstack([raw, np.eye(13)[12]])
        clip = np.vstack([z, np.eye(56)[12]])
        old = ap.predict_batch(cat_raw, w, clip)
        new = ap.predict_batch(cat_raw, model, clip, h)
        np.testing.assert_array_equal(old[0], new[0])
        for i in (1, 2):
            self.assertEqual(old[i][-1], new[i][-1])
        np.testing.assert_array_equal(new[2][:-1], rows.scope.eq("known"))
        self.assertNotIn("cat_margin_w", w)
        self.assertEqual(cat.route(raw.argmax(1), z, w).sum(), 30)
        visual, choices = gate.fit_visual(rows, raw, z, h, w)
        self.assertEqual(choices.selected.sum(), 1)
        predictions = ap.predict_batch(cat_raw, visual, clip, h)
        np.testing.assert_array_equal(predictions[2], new[2])
        self.assertEqual(old[1][-1], predictions[1][-1])
        for role in ("gate_calibration", "test", "external_audit"):
            rows.loc[0, "role"] = role
            for trainer in (gate.fit, gate.fit_visual):
                with self.assertRaises(ValueError):
                    trainer(rows, raw, z, h, w)
