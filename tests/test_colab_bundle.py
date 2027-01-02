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
    def check_notebook(self, filename, stages, expected_hash):
        cells = json.loads((ROOT / "notebooks" / filename).read_text(encoding="utf8"))["cells"]
        md = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
        self.assertEqual(re.findall(r"^## Giai đoạn (\w+)", md, re.M), stages)
        self.assertEqual(re.findall(r"^### Bước (\d+)\b", md, re.M), list(map(str, range(1, 15))))
        code = []
        for cell in cells:
            if cell["cell_type"] == "code":
                self.assertFalse(any(o["output_type"] == "error" for o in cell["outputs"]))
                code.append(ast.unparse(ast.parse("".join(cell["source"]))))
        program = "\n".join(code)
        self.assertEqual(re.findall(r"^INPUT_HASH = (.+)$", program, re.M), [repr(expected_hash)])
        return program

    def test_c91e31_notebook_and_inputs(self):
        # Lượt c91e31 dùng gói phát hành riêng, khác gói V3 tạo lại từ mã nguồn hiện tại.
        expected = "11bc330576c047af76a704c7a1b5679179bcdece26c869386d2d23431c847874"
        program = self.check_notebook("archive/PetLens_Training_c91e31.ipynb", ["I", "II", "III", "IV", "V"], expected)
        self.assertLess(program.index("lock_hash = digest(RUN_DIR / 'lock.json')"),
                        program.index("evaluation_inputs(RUN_DIR)"))
        self.assertIn("INPUT_HASH=" + expected, (ROOT / "README.md").read_text(encoding="utf8"))
        filename = "petlens-colab-v3-c91e31.zip"
        release = ROOT / "runs/gpu_v3_20261231_171536_c91e31" / filename
        with release.open("rb") as stream:
            header = stream.read(256)
        if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
            self.assertEqual(header.splitlines()[1:], [
                f"oid sha256:{expected}".encode(), b"size 91370023",
            ])
        else:
            self.assertEqual(_sha256(release), expected)
            with zipfile.ZipFile(release) as archive:
                self.assertIsNone(archive.testzip())
        local = ROOT / "data" / filename
        if local.exists():
            self.assertEqual(_sha256(local), expected)

    def test_petlens_37_notebook_and_inputs(self):
        lock = json.loads((ROOT / "notebooks/colab-37.json").read_text())
        program = self.check_notebook("archive/PetLens_Training_37.ipynb", ["1", "2", "3", "4", "5"],
                                      lock["sha256"])
        self.assertLess(program.index("study.freeze("), program.index("study.vectors(encoder, test,"))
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
        self.check_notebook("archive/PetLens_Training_V3.ipynb", ["I", "II", "III", "IV", "V"],
                            lock["sha256"])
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
