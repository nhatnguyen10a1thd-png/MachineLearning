import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from petlens import attribute_audit as aa
from tools import review_attributes as rev


class AttributeAuditTests(unittest.TestCase):
    def test_retrain_scores_both_models_on_same_blind_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = list("abcdef")
            ai = pd.DataFrame(dict(image_id=ids, ear_shape=["upright", "drooping"] * 3,
                                   coat_length=["long", "short"] * 3, white_patch=["yes", "no"] * 3))
            ai.to_csv(root / "labels.csv", index=False)
            human = ai.rename(columns={k: k + "_human" for k in aa.ap.TRAITS})
            human["blind_mode"] = ["True"] * 4 + ["False"] * 2
            human.loc[2, "ear_shape_human"] = "drooping"
            human.loc[3, "ear_shape_human"] = "upright"
            pd.DataFrame(dict(image_id=ids, raw_path="results/examples/boxer_59.jpg")).to_csv(root / "images.csv", index=False)
            pd.DataFrame(dict(image_id=ids, role=["train_model"] * 2 + ["test"] * 4)).to_csv(root / "splits.csv", index=False)
            with patch.object(aa, "ATTR_PATH", root / "labels.csv"), patch.object(aa.ap, "DATA", root), \
                 patch.object(aa, "VERIFIED_PATH", root / "verified.csv"), patch.object(aa, "load_human_audit", return_value=human), \
                 patch.object(aa.ap, "load_encoder", return_value=(None, None)), \
                 patch.object(aa.ap, "encode", return_value=np.tile(np.eye(2), (3, 1))):
                table = aa.apply_verified_attributes(root / "splits.csv", out_dir=root)
            self.assertEqual(table.n_test.tolist(), [2] * 6)
            self.assertEqual(table.test_macro_f1.tolist(), [0, 0, 1, 1, 1, 1])

    def test_cohen_kappa_perfect_and_mismatch(self):
        ai = pd.DataFrame([
            dict(image_id="a", ear_shape="upright", coat_length="short", white_patch="yes"),
            dict(image_id="b", ear_shape="drooping", coat_length="long", white_patch="no"),
            dict(image_id="c", ear_shape="unclear", coat_length="short", white_patch="no"),
            dict(image_id="d", ear_shape="upright", coat_length="long", white_patch="yes"),
        ])
        hu_perfect = ai.rename(columns={c: f"{c}_human" for c in ("ear_shape", "coat_length", "white_patch")})
        rep = aa.cohen_kappa_summary(ai, hu_perfect)
        self.assertEqual(rep["n_reviewed"], 4)
        self.assertEqual(rep["traits"]["ear_shape"]["cohen_kappa_3class"], 1.0)
        self.assertEqual(rep["traits"]["ear_shape"]["n_clear_both"], 3)
        self.assertEqual(rep["traits"]["ear_shape"]["cohen_kappa_clear_both"], 1.0)

        hu_diff = hu_perfect.copy()
        hu_diff.loc[0, "ear_shape_human"] = "drooping"
        rep2 = aa.cohen_kappa_summary(ai, hu_diff)
        self.assertLess(rep2["traits"]["ear_shape"]["cohen_kappa_3class"], 1.0)
        self.assertEqual(rep2["traits"]["ear_shape"]["agreement_3class"], 0.75)
        single = aa.cohen_kappa_summary(ai.iloc[:1], hu_perfect.iloc[:1])["traits"]["ear_shape"]
        self.assertEqual(single["agreement_3class"], 1)
        self.assertIsNone(single["cohen_kappa_3class"])
        self.assertIsNone(single["cohen_kappa_clear_both"])

    def test_save_and_flask_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            audit_csv = td / "human_audit.csv"
            triage_csv = td / "triage.csv"
            pd.DataFrame([dict(
                image_id="beagle_155", raw_path="data/oxford-iiit-pet/images/beagle_155.jpg",
                breed="Beagle", species="dog", role="train_model",
                ear_shape="drooping", coat_length="short", white_patch="yes",
                priority_score=2.0, flags="test",
            )]).to_csv(triage_csv, index=False)

            app = rev.create_app(triage_path=triage_csv, audit_path=audit_csv)
            client = app.test_client()
            self.assertEqual(client.get("/").status_code, 200)
            items = client.get("/api/items?filter=priority").get_json()
            self.assertEqual(items["total"], 1)
            self.assertEqual(items["reviewed"], 0)
            self.assertNotIn("ear_shape", items["items"][0])
            bad = client.post("/api/save", json={"image_id": "beagle_155", "ear_shape_human": "bad"})
            self.assertEqual(bad.status_code, 400)
            ok = client.post("/api/save", json={
                "image_id": "beagle_155",
                "ear_shape_human": "drooping",
                "coat_length_human": "short",
                "white_patch_human": "yes",
                "blind_mode": True,
                "reviewer": "tester",
                "note": "clear",
            })
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.get_json()["reviewed"], 1)
            self.assertTrue(ok.get_json()["blind_mode"])
            self.assertEqual(client.post("/api/reveal/beagle_155").get_json()["ear_shape"], "drooping")
            client = rev.create_app(triage_csv, audit_csv).test_client()
            payload = dict(image_id="beagle_155", ear_shape_human="drooping", coat_length_human="short",
                           white_patch_human="no", blind_mode=True)
            self.assertFalse(client.post("/api/save", json=payload).get_json()["blind_mode"])
            payload["image_id"] = "invalid"
            self.assertEqual(client.post("/api/save", json=payload).status_code, 404)
            self.assertEqual(len(aa.load_human_audit(audit_csv)), 1)
            self.assertEqual(client.get("/api/stats").get_json()["n_reviewed"], 1)


if __name__ == "__main__":
    unittest.main()
