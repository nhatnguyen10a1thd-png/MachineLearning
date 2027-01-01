"""Kiểm tra bản phát hành kể cả khi CI không có ảnh và trọng số."""
import ast
import csv
import hashlib
import json
import re
import unittest
import zipfile

from tools.build_colab import ROOT, source_files, _sha256
from tools.build_37 import BUNDLE, files


class ColabBundle(unittest.TestCase):
    def test_main_notebook_and_inputs(self):
        nb = json.loads((ROOT / "notebooks/PetLens_Training.ipynb").read_text(encoding="utf8"))
        cells = nb["cells"]
        md = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
        self.assertEqual(re.findall(r"^## Giai đoạn (\d+)", md, re.M), list(map(str, range(1, 6))))
        self.assertEqual(re.findall(r"^### Bước (\d+)", md, re.M), list(map(str, range(1, 15))))
        code = []
        for cell in cells:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
                self.assertFalse(any(o["output_type"] == "error" for o in cell["outputs"]))
                code.extend(cell["source"])
        program = "".join(line + "\n" for line in code)
        self.assertLess(program.index("study.freeze("), program.index("study.vectors(encoder, test,"))
        lock = json.loads((ROOT / "notebooks/colab-37.json").read_text())
        self.assertEqual(re.findall('^INPUT_HASH = "([0-9a-f]+)"', program, re.M), [lock["sha256"]])
        self.assertEqual(set(lock["sources"]), set(files()))
        for name, expected in lock["sources"].items():
            if name.endswith((".py", ".html", ".css", ".js", ".txt")):
                src = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
                self.assertEqual(hashlib.sha256(src).hexdigest(), expected, name)
        if BUNDLE.exists():
            self.assertEqual(_sha256(BUNDLE), lock["sha256"])
            with zipfile.ZipFile(BUNDLE) as z:
                self.assertEqual(set(z.namelist()), set(files()))
                for name in z.namelist():
                    self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(), lock["sources"][name], name)

    def test_source_and_input_hash(self):
        lock = json.loads((ROOT / "notebooks/colab-input.json").read_text())
        sources = source_files()
        self.assertEqual(lock["sources"], {k: hashlib.sha256(v).hexdigest() for k, v in sources.items()})
        nb = json.loads((ROOT / "notebooks/archive/PetLens_Training_V3.ipynb").read_text(encoding="utf-8"))
        code = [l.strip() for c in nb["cells"] if c["cell_type"] == "code" for l in c["source"]]
        self.assertEqual([l for l in code if l.startswith("INPUT_HASH =")], [f'INPUT_HASH = "{lock["sha256"]}"'])
        self.assertIn("INPUT_HASH=" + lock["sha256"], (ROOT / "README.md").read_text(encoding="utf-8"))
        path = ROOT / "data/petlens-colab-v3.zip"
        if path.exists():
            self.assertEqual(_sha256(path), lock["sha256"])
            with zipfile.ZipFile(path) as archive:
                self.assertIsNone(archive.testzip())
                for name, data in sources.items():
                    self.assertEqual(archive.read(name), data, name)

    def test_published_seed_metrics(self):
        with (ROOT / "runs/review_v3/multiseed_resnet.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["seed"] for r in rows], ["42", "123", "2025"])
        for row in rows:
            for key in ("test_top1_raw", "test_macro_f1_raw"):
                self.assertTrue(0 <= float(row[key]) <= 1)
        self.assertEqual(float(rows[0]["test_top1_raw"]), 0.953594)
        self.assertEqual(float(rows[0]["test_macro_f1_raw"]), 0.953716)
