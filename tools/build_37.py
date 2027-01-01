"""Gói Colab để học lại bộ phân loại 37 giống trên đặc trưng đã kiểm tra."""
import hashlib
import json
import zipfile

from tools.build_colab import ROOT, _sha256

BASE = "runs/gpu_v3_20261231_171536_c91e31"
BUNDLE = ROOT / "data/petlens-37-input.zip"


def files():
    # Không đưa trọng số Softmax mới, bảng điểm hoặc dự đoán test vào đầu vào.
    samples = ("american_bulldog_104", "Abyssinian_133", "Bengal_149", "boxer_59")
    raw = ("Abyssinian_1", "Bombay_70", "Egyptian_Mau_162", *samples)
    yield from ("app.py", "requirements.txt", "tools/breed37.py", "tools/verify_37.py", "results/examples.csv",
                "petlens/templates/index.html", "petlens/static/style.css", "petlens/static/demo.js",
                "data/appearance/images.csv", "models/clean.pt", "models/appearance/heads.npz",
                "runs/v3_1/selection.json", "runs/v3_1/white_patch.npz", "notebooks/features37.json")
    for module in ("__init__", "model", "manual", "appearance", "pets", "app", "paths",
                   "v31", "breed37", "calibration"):
        yield f"petlens/{module}.py"
    for name in ("lock.json", "train_history.csv", "splits.csv", "eda/train_descriptors.csv",
                 "eda/pairs.csv", "eda/fingerprints.csv"):
        yield f"{BASE}/{name}"
    for key in samples:
        yield f"results/examples/{key}.jpg"
    for key in raw:
        yield f"data/oxford-iiit-pet/images/{key}.jpg"
    for name in json.loads((ROOT / "notebooks/features37.json").read_text()):
        yield f"data/oxford37_work/{name}"


def build():
    cache = json.loads((ROOT / "notebooks/features37.json").read_text())
    sources = {}
    tmp = BUNDLE.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w") as z:
        for name in sorted(files()):
            path = ROOT / name
            content = path.read_bytes()
            if name.endswith((".py", ".html", ".css", ".js", ".txt")):
                content = content.replace(b"\r\n", b"\n")
            code = hashlib.sha256(content).hexdigest()
            if path.name in cache and code != cache[path.name]:
                raise ValueError(f"Đặc trưng đã thay đổi: {name}")
            sources[name] = code
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            z.writestr(info, content)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None or len(z.namelist()) != len(sources):
            raise ValueError("Gói bị lỗi hoặc trùng tệp.")
    tmp.replace(BUNDLE)
    lock = dict(sha256=_sha256(BUNDLE), sources=sources)
    (ROOT / "notebooks/colab-37.json").write_text(json.dumps(lock, indent=2) + "\n",
                                                   encoding="utf8", newline="\n")
    print("INPUT_HASH=" + lock["sha256"])


if __name__ == "__main__":
    build()
