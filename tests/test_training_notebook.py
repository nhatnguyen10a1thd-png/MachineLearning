"""Kiểm tra các hàm của notebook độc lập, không chạy huấn luyện hay đọc ảnh."""
import ast
import json
import random
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch


def notebook_functions(filename):
    path = Path(__file__).resolve().parents[1] / "notebooks" / filename
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    names = {"merge_groups", "scan_pairs", "check_groups", "repair_splits",
             "load_frozen", "evaluation_inputs"}
    ns = dict(np=np, pd=pd, torch=torch, random=random, json=json)
    for cell in cells:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, ast.FunctionDef) and node.name in names:
                    exec(compile(ast.Module([node], type_ignores=[]), str(path), "exec"), ns)
    return ns


class TrainingNotebook(unittest.TestCase):
    filename = "PetLens_Training.ipynb"

    @classmethod
    def setUpClass(cls):
        cls.fn = notebook_functions(cls.filename)

    def test_transitive_group_and_fixed_roles(self):
        rows = pd.DataFrame({
            "image_id": list("ABCDE"), "group_id": list("ABCDE"),
            "source": "Oxford", "breed": "Cat", "has_attr": False,
            "new_split": ["train","test","test","test","val"],
            "role": ["train_model","test","test","test","gate_calibration"],
        })
        # A và C chỉ nối qua B. D là ảnh đơn duy nhất có thể đổi.
        vectors = np.repeat(np.array([[0.], [4.], [8.], [13.], [50.]]), 768, axis=1)
        pairs = self.fn["scan_pairs"](list("ABCDE"), vectors)
        self.assertEqual(list(zip(pairs.a, pairs.b)), [("A","B"), ("B","C")])
        fixed, swaps = self.fn["repair_splits"](rows, pairs, 42)
        self.assertEqual(len(swaps), 1)
        self.assertEqual(fixed.role.tolist(), ["test"]*3 + ["train_model","gate_calibration"])
        self.assertEqual(fixed.component.tolist(), list("AAADE"))
        fixed.loc[0,"role"] = "gate_fit"
        with self.assertRaisesRegex(ValueError, "A, B"):
            self.fn["check_groups"](fixed, pairs)
        with self.assertRaisesRegex(ValueError, "A"):
            self.fn["repair_splits"](rows.drop(index=3), pairs, 42)

    def test_config_missing_before_test_io(self):
        reader = Mock(side_effect=AssertionError("Đọc ảnh trước khi khóa"))
        ns = notebook_functions(self.filename)
        ns.update(extract_role_features=reader, digest=Mock(side_effect=FileNotFoundError),
                  lock_hash="locked", locked_paths=("results/selection.json",))
        root = Path("unavailable-run")
        with self.assertRaises(FileNotFoundError):
            ns["evaluation_inputs"](root)
        ns["digest"] = Mock(side_effect=["locked", FileNotFoundError])
        with patch.object(Path, "read_text", return_value='{"results/selection.json":"expected"}'):
            with self.assertRaises(FileNotFoundError):
                ns["evaluation_inputs"](root)
        reader.assert_not_called()


class ArchivedTrainingNotebook(TrainingNotebook):
    filename = "archive/PetLens_Training_V3.ipynb"
