"""Kiểm tra các hàm của notebook độc lập, không chạy huấn luyện hay đọc ảnh."""
import ast
import hashlib
import json
import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch


def notebook_functions(filename, *, csv_pipeline=False):
    path = Path(__file__).resolve().parents[1] / "notebooks" / filename
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    names = {"merge_groups", "scan_pairs", "check_groups", "repair_splits",
             "load_frozen", "evaluation_inputs"}
    if csv_pipeline:
        names = {"validate_partition", "read_partition", "check_vectors", "needs_gate",
                 "write_features", "evaluation_inputs", "load_frozen", "digest",
                 "resnet_batches", "gate_groups", "unit_vectors"}
    ns = dict(np=np, pd=pd, torch=torch, random=random, json=json, Path=Path,
              hashlib=hashlib, tqdm=lambda batches, **kw: batches)
    constants = {"KEYS", "META", "FEATURES", "VISUAL", "HELD_OUT", "TRAITS", "PARTITION_HASH"}
    for cell in cells:
        if cell["cell_type"] == "code":
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node, ast.FunctionDef) and node.name in names:
                    exec(compile(ast.Module([node], type_ignores=[]), str(path), "exec"), ns)
                if csv_pipeline and isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                    if node.targets[0].id in constants:
                        exec(compile(ast.Module([node], type_ignores=[]), str(path), "exec"), ns)
    return ns


class TrainingNotebook(unittest.TestCase):
    filename = "archive/PetLens_Training_c91e31.ipynb"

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


class FeatureCSV(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.writer = notebook_functions("PetLens_Features.ipynb", csv_pipeline=True)
        cls.reader = notebook_functions("PetLens_Training.ipynb", csv_pipeline=True)
        cls.reader["cos_cols"] = ["clip_cos:example", "sig_cos:example"]

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "features.csv"
        self.rows = pd.DataFrame({
            "image_id": ["001", "002", "003"], "group_id": list("abc"),
            "component": list("abc"), "cohort": "main", "source": "Oxford-IIIT Pet",
            "role": ["test", "train_model", "gate_calibration"],
            "new_split": ["test", "train", "val"], "scope": "known", "species": "cat",
            "breed": "Bengal", "ear_shape": ["", "unclear", ""],
            "coat_length": "", "white_patch": "",
        })
        self.index = self.rows[self.reader["KEYS"]]
        rng = np.random.default_rng(42)
        self.x = rng.random((3, 2048), dtype=np.float32)
        self.x /= np.linalg.norm(self.x, axis=1, keepdims=True)
        self.extra = pd.DataFrame(0., index=[0, 2],
                                  columns=self.writer["VISUAL"] + self.reader["cos_cols"])
        self.extra.iloc[:, [0, 512]] = 1.
        self.extra.iloc[0, -1] = -0.75

    def test_resnet_batches_keep_original_ids_and_role_boundaries(self):
        frame = pd.DataFrame({
            "image_id": [f"id{i:03d}" for i in range(86)],
            "role": ["train_model"] * 65 + ["val_model"] * 4 + ["cat_fit"] * 17,
            "cohort": ["main"] * 69 + ["cat_v3"] * 17,
        }).sample(frac=1, random_state=42).reset_index(drop=True)
        batches = list(self.writer["resnet_batches"](frame))
        self.assertEqual([len(b) for b in batches], [64, 1, 4, 16, 1])
        ordered = frame.loc[np.concatenate(batches), "image_id"].tolist()
        self.assertEqual(ordered[:69], [f"id{i:03d}" for i in range(69)])
        self.assertEqual(ordered[69:], frame.loc[frame.cohort.eq("cat_v3"), "image_id"].tolist())

    def test_gate_preserves_original_cohorts_and_includes_dog_test(self):
        frame = pd.DataFrame({
            "role": ["gate_calibration", "cat_fit", "test", "val_model", "cat_fit", "external_audit"],
            "species": ["dog", "cat", "dog", "cat", "cat", "cat"],
            "cohort": ["main", "cat_v3", "main", "main", "cat_extra", "external_23"],
            "image_id": list("abcdef"),
        })
        groups = self.writer["gate_groups"](frame.loc[self.writer["needs_gate"](frame)])
        self.assertEqual([list(g.image_id) for g in groups], [list("dea"), ["b"], ["c"], ["f"]])

    def test_handoff_preserves_ids_labels_vectors_and_isolation(self):
        self.writer["write_features"](self.path, self.rows, self.x, self.extra)
        dev = self.reader["read_partition"](self.path, self.index, held_out=False)
        held = self.reader["read_partition"](self.path, self.index, held_out=True)
        self.assertEqual(dev.image_id.tolist(), ["002", "003"])
        self.assertEqual(dev.ear_shape.tolist(), ["unclear", ""])
        np.testing.assert_array_equal(dev[self.reader["FEATURES"]], self.x[1:])
        self.assertEqual(held.image_id.tolist(), ["001"])
        self.assertEqual(held.iloc[0]["sig_cos:example"], -0.75)
        np.testing.assert_array_equal(held[self.reader["FEATURES"]], self.x[:1])

    def test_corrupt_test_vector_not_loaded_before_evaluation(self):
        self.x[0, 0] = np.inf
        self.writer["write_features"](self.path, self.rows, self.x, self.extra)
        dev = self.reader["read_partition"](self.path, self.index, held_out=False)
        self.assertEqual(dev.image_id.tolist(), ["002", "003"])
        with self.assertRaisesRegex(ValueError, "hữu hạn"):
            self.reader["read_partition"](self.path, self.index, held_out=True)

    def test_shifted_gate_vectors_and_cross_role_groups_rejected(self):
        with self.assertRaisesRegex(ValueError, "liên kết"):
            self.writer["write_features"](self.path, self.rows, self.x, self.extra.iloc[::-1])
        with self.assertRaisesRegex(ValueError, "component"):
            self.reader["validate_partition"](self.index.assign(component=["a", "a", "b"]))
        with self.assertRaisesRegex(ValueError, "trùng"):
            self.reader["validate_partition"](self.index.assign(image_id=["002", "002", "003"]))

    def test_missing_lock_stops_before_csv_access(self):
        with self.assertRaises(FileNotFoundError) as error:
            self.reader["evaluation_inputs"](self.path.parent)
        self.assertEqual(Path(error.exception.filename).name, "lock.json")
