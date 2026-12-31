"""Kiểm tra ranh giới ba giai đoạn bằng ví dụ nhỏ và CSV của lần chạy."""
import csv
import json
import unittest
from unittest.mock import patch

import numpy as np

from petlens import manual, pets
from petlens.paths import RESULTS_DIR
from petlens.validation import select_rate, validate_epochs


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


class Stages(unittest.TestCase):
    def test_validation_selects_without_updating(self):
        X = np.array([[-1.0], [1.0]])
        Y = np.array([[0.0], [1.0]])
        W, b, _ = manual.fit(X, Y, lr=0.1, epochs=3)
        saved = W.copy(), b.copy()
        with patch.object(manual, "gradients", side_effect=AssertionError):
            direct = validate_epochs(X, Y, W, b)
            reverse = validate_epochs(X, 1 - Y, W, b)
        self.assertEqual(select_rate(direct)["epoch"], 3)
        self.assertEqual(select_rate(reverse)["epoch"], 1)
        np.testing.assert_array_equal(W, saved[0])
        np.testing.assert_array_equal(b, saved[1])

    def test_missing_selection_blocks_test_io(self):
        with patch.object(pets, "read_manifest") as read:
            with self.assertRaises(ValueError):
                pets.open_test([], [], None)
            read.assert_not_called()

    def test_saved_splits_are_disjoint(self):
        groups = [read_rows(RESULTS_DIR / "splits" / f"{k}.csv") for k in ("train", "validation", "test")]
        self.assertEqual([len(g) for g in groups], [3128, 552, 3669])
        pets.check_splits(*groups)
        with self.assertRaises(ValueError):
            pets.check_splits(groups[0], groups[0][:1])

    def test_saved_choices_minimize_validation_loss(self):
        folder = RESULTS_DIR / "compare"
        selection = json.loads((folder / "selection.json").read_text())
        for task, choice in selection["choices"].items():
            best = []
            for lr in (0.1, 5.0):
                history = read_rows(folder / f"{task}_validation_{lr}.csv")
                best.extend((float(r["val_loss"]), lr, int(r["epoch"])) for r in history)
            self.assertEqual(min(best), (choice["val_loss"], choice["lr"], choice["epoch"]))
        trials = read_rows(folder / "temperature_search.csv")
        self.assertEqual(selection["temperature"], int(min(trials, key=lambda r: float(r["nll"]))["T"]))


if __name__ == "__main__":
    unittest.main()
