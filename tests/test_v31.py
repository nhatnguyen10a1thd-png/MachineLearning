import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from petlens import appearance as ap
from petlens.v31 import RUN, digest, load_patch
from tools import train_v31 as train


class WhitePatchV31(unittest.TestCase):
    def test_threshold_coverage_tie_fallback_and_invalid_values(self):
        y = np.array([False, True, False, True, False])
        p = np.array([.1, .9, .1, .9, .56])
        chosen, grid = train.choose_threshold(y, p)
        self.assertEqual(chosen, .60)
        self.assertEqual(grid.loc[grid.threshold == chosen, "coverage"].item(), .80)
        self.assertEqual(train.choose_threshold(y, np.full(5, .51))[0], .5)
        for bad in (np.nan, np.inf, -1., 1.1):
            with self.assertRaises(ValueError):
                train.choose_threshold(y, np.full(5, bad))

    def test_no_test_feature_access_during_fit(self):
        dev = pd.DataFrame({"role": ["train_model", "val_model", "test"]})
        with patch.object(train, "features", side_effect=AssertionError) as encode:
            with self.assertRaisesRegex(ValueError, "train_model"):
                train.fit(None, dev, None)
            encode.assert_not_called()

    def test_only_white_patch_changes(self):
        with np.load(ap.MODELS / "heads.npz") as data:
            old = dict(data)
        changes = load_patch()
        self.assertEqual(set(changes), {"white_patch_w", "white_patch_b", "white_patch_threshold"})
        new = {**old, **changes}
        x = ap.unit_vectors(old["centers"])
        for trait in ("ear_shape", "coat_length"):
            np.testing.assert_array_equal(ap.predict_trait(x, old, trait), ap.predict_trait(x, new, trait))
        for key in old.keys() - changes.keys():
            self.assertIs(new[key], old[key])
        self.assertEqual(old["white_patch_threshold"], .65)
        self.assertEqual(new["white_patch_threshold"], .70)

    def test_tampering_and_unexpected_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder / "white_patch.npz"
            meta = folder / "selection.json"
            meta.write_bytes((RUN / meta.name).read_bytes())
            np.savez(path, **load_patch(), breed_b=np.zeros(37))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_patch(folder)
            info = json.loads(meta.read_text())
            info["sha256"] = digest(path)
            meta.write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, "không hợp lệ"):
                load_patch(folder)

    def test_blind_displayed_metrics(self):
        test = pd.read_csv(RUN / "predictions.csv")
        self.assertTrue(test.image_id.is_unique)
        self.assertEqual(len(test), 61)
        clear = test[test.blind_mode & test.white_patch.isin(["yes", "no"])]
        self.assertEqual(len(clear), 57)
        for version, n, correct in [("V3", 46, 36), ("V3.1", 48, 44)]:
            shown = clear[clear.accepted & clear[version].ne("unclear")]
            self.assertEqual(len(shown), n)
            self.assertEqual((shown[version] == shown.white_patch).sum(), correct)

    def test_flask_comparison(self):
        checks = pd.read_csv(RUN / "flask_check.csv").set_index("image", verify_integrity=True)
        self.assertEqual(len(checks), 131)
        self.assertTrue(checks.loc[checks.status == "rejected", ["V3", "V3.1"]].isna().all().all())
        accepted = checks[checks.status == "accepted"]
        self.assertEqual(len(accepted), 104)
        self.assertEqual((accepted.V3 != accepted["V3.1"]).sum(), 33)
        test = pd.read_csv(RUN / "predictions.csv").set_index("image_id")
        self.assertTrue(checks.loc[test.index, "status"].eq("accepted").equals(test.accepted))
        for version in ("V3", "V3.1"):
            shown = test.loc[test.accepted, version]
            self.assertTrue(accepted.loc[shown.index, version].equals(shown))

    def test_app_version(self):
        from petlens import app as web
        import os
        compare = os.environ.get("PETLENS_MODELS") == "v3.1"
        html = web.app.test_client().get("/").get_data(as_text=True)
        self.assertEqual("white_patch_v3" in html, compare)
        if compare:
            self.assertEqual(web.weights["white_patch_threshold"], .70)
            self.assertEqual(web.v3_weights["white_patch_threshold"], .65)
