import tempfile
import unittest
from pathlib import Path

import pandas as pd

from petlens import attribute_audit as aa
from tools import review_attributes as rev


class AttributeAuditTests(unittest.TestCase):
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
            self.assertEqual(len(aa.load_human_audit(audit_csv)), 1)
            self.assertEqual(client.get("/api/stats").get_json()["n_reviewed"], 1)


if __name__ == "__main__":
    unittest.main()
