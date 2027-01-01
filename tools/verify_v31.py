"""So sánh hai tiến trình Flask trên cùng ảnh, không thay trọng số trong bộ nhớ."""
import csv
import io
import json
import os
import subprocess
import sys

from petlens.paths import ROOT
from petlens.v31 import BASE, RUN, digest


def cases():
    paths = {}
    for path in ("data/appearance/images.csv", "runs/gate_external_v3/manifest.csv"):
        with (ROOT / path).open(encoding="utf-8-sig") as f:
            paths.update({r["image_id"]: ROOT / r["raw_path"] for r in csv.DictReader(f)})
    with (RUN / "predictions.csv").open() as f:
        ids = [r["image_id"] for r in csv.DictReader(f)]
    previous = json.loads((BASE / "windows_flask_check.json").read_text())
    ids.extend(r["id"] for r in previous["cases"])
    batch = {key: paths[key] for key in ids}
    with (RUN / "extra_cats.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            key, path = row["image_id"], ROOT / row["raw_path"]
            assert key not in batch and digest(path) == row["raw_sha256"], key
            batch[key] = path
    for folder in ("results/examples", "runs/demo_pack/images"):
        batch.update({f"{folder}/{p.name}": p for p in sorted((ROOT / folder).glob("*.jpg"))})
    return batch


def snapshot():
    from petlens.app import app

    client = app.test_client()
    assert client.get("/").status_code == 200
    assert client.post("/predict").status_code == 400
    for data, status in [(b"broken", 400), (bytes(12 * 1024**2), 413)]:
        assert client.post("/predict", data={"image": (io.BytesIO(data), "x.jpg")}).status_code == status
    out = {}
    for key, path in cases().items():
        with path.open("rb") as f:
            response = client.post("/predict", data={"image": (f, path.name)})
        assert response.status_code == 200, key
        body = response.get_json()
        body.pop("milliseconds")
        out[key] = body
    print(json.dumps(out))


def compare():
    env = dict(os.environ, PETLENS_MODELS=str(ROOT / "models"))
    cmd = [sys.executable, "-X", "utf8", "-B", "-m", "tools.verify_v31", "--snapshot"]
    old = json.loads(subprocess.check_output(cmd, cwd=ROOT, env=env))
    print(f"Đã chạy V3 trên {len(old)} ảnh.", flush=True)
    env["PETLENS_MODELS"] = "v3.1"
    new = json.loads(subprocess.check_output(cmd, cwd=ROOT, env=env))
    assert old.keys() == new.keys()
    with (RUN / "predictions.csv").open() as f:
        expected = {r["image_id"]: r for r in csv.DictReader(f)}
    legacy = json.loads((BASE / "windows_flask_check.json").read_text())
    assert all(old[r["id"]]["status"] == r["colab_status"] for r in legacy["cases"])
    rows = []
    for key, a in old.items():
        b = new[key]
        before = after = ""
        if a["status"] == "accepted":
            before = a["attributes"].pop("white_patch")
            after = b["attributes"].pop("white_patch")
            assert b.pop("white_patch_v3") == before, key
        else:
            assert set(b) == {"status", "message"}, key
        assert a == b, key
        if key in expected:
            r = expected[key]
            assert bool(before) == (r["accepted"] == "True"), key
            assert not before or (before, after) == (r["V3"], r["V3.1"]), key
        rows.append([key, a["status"], before, after])
    with (RUN / "flask_check.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["image", "status", "V3", "V3.1"])
        writer.writerows(rows)
    print(f"Khớp mọi trường ngoài mảng trắng và thời gian trên {len(rows)} ảnh.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--snapshot"]:
        snapshot()
    else:
        compare()
