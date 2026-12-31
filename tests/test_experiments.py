import unittest

import numpy as np

from petlens import experiments as exp


class ExperimentsTests(unittest.TestCase):
    def test_normalize_breed(self):
        self.assertEqual(exp.normalize_breed("Munchkin cats"), exp.normalize_breed("Munchkin"))
        self.assertEqual(exp.normalize_breed("Siberian (cat)"), exp.normalize_breed("Siberian"))
        self.assertEqual(exp.normalize_breed("Chausies"), "chausie")
        self.assertEqual(exp.normalize_breed("Ocicats"), "ocicat")
        self.assertEqual(exp.normalize_breed("German Rex cats"), "german rex")
        self.assertEqual(exp.normalize_breed("British_Shorthair"), "british shorthair")

    def test_fit_predict_variant_shapes_and_finite(self):
        rng = np.random.default_rng(0)
        x_tr = rng.normal(size=(40, 4))
        v_tr = rng.normal(size=(40, 12))
        y_tr = np.array([True, False] * 20)
        ext_tr = np.array([True, True, False, False] * 10)
        x_va = rng.normal(size=(10, 4))
        v_va = rng.normal(size=(10, 12))
        for clf in ("logreg", "pca64_logreg", "tree", "bernoulli_nb"):
            scores = exp._fit_predict_variant(
                x_tr, v_tr, y_tr, ext_tr, x_va, v_va,
                c=1.0, strength=2.0, share=0.35, classifier=clf,
            )
            self.assertEqual(scores.shape, (10,))
            self.assertTrue(np.isfinite(scores).all())
        # Uniform weighting (share=None) and visual_only (empty x)
        scores_u = exp._fit_predict_variant(
            np.empty((40, 0)), v_tr, y_tr, ext_tr, np.empty((10, 0)), v_va,
            c=1.0, strength=2.0, share=None, classifier="logreg",
        )
        self.assertEqual(scores_u.shape, (10,))
        self.assertTrue(np.isfinite(scores_u).all())


if __name__ == "__main__":
    unittest.main()
