"""Tạo gói đầu vào Colab V3 từ dữ liệu cục bộ, giữ nguyên petlens-colab-v2.zip cũ."""
import csv
import hashlib
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = (
    ("data/appearance/images.csv", 350, True),
    ("runs/gate_cat_36f643/extra.csv", 83, False),
    ("runs/gate_external_36f643/manifest.csv", 23, False),
    ("runs/gate_external_v3/manifest.csv", 458, False),
    ("runs/gate_external_v2/manifest.csv", 396, False),
)


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_files():
    files = {
        "data/appearance/attributes.csv",
        "results/compare/classes.json",
        "requirements-gates.txt",
        "petlens/clip_labels.txt",
        "tools/colab_multiseed.py",
        *(name for name, _, _ in MANIFESTS),
    }
    for module in (
        "__init__", "app", "model", "appearance", "manual", "pets", "paths",
        "clip_gate", "cat_gate", "course_gate", "gate_study", "external_gate", "experiments",
    ):
        files.add(f"petlens/{module}.py")

    return {name: (ROOT / name).read_bytes().replace(b"\r\n", b"\n") for name in sorted(files)}


def build():
    sources = source_files()
    files = set(sources)
    seen = {}  # sha256 -> (manifest, role, data_relpath)
    for manifest, count, wiki_only in MANIFESTS:
        with (ROOT / manifest).open(encoding="utf-8-sig") as stream:
            rows = [
                r for r in csv.DictReader(stream)
                if (not wiki_only or r["source"] == "Wikimedia Commons")
            ]
        if len(rows) != count:
            raise ValueError(f"{manifest}: kỳ vọng {count} dòng, thấy {len(rows)}")
        for row in rows:
            path = (ROOT / row["raw_path"]).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Thiếu ảnh: {path}")
            rel = path.relative_to(ROOT / "data").as_posix()
            digest = _sha256(path)
            if digest != row["raw_sha256"]:
                raise ValueError(f"Sai SHA-256 tại {manifest}: {rel}")
            role = row.get("role", "")
            if digest in seen:
                prev_manifest, prev_role, prev_rel = seen[digest]
                allowed_overlap = (
                    {prev_manifest, manifest}
                    == {"runs/gate_external_v2/manifest.csv", "runs/gate_external_v3/manifest.csv"}
                    and prev_role == "cat_fit"
                    and role == "cat_fit"
                    and prev_rel == rel
                )
                if not allowed_overlap:
                    raise ValueError(
                        f"Trùng ảnh ngoài ý muốn: {rel} ({manifest}/{role}) vs {prev_rel} ({prev_manifest}/{prev_role})"
                    )
            else:
                seen[digest] = (manifest, role, rel)
            files.add("data/" + rel)

    dest = ROOT / "data/petlens-colab-v3.zip"
    tmp = dest.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w") as archive:
        for name in sorted(files):
            data = sources[name] if name in sources else (ROOT / name).read_bytes()
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            archive.writestr(info, data)
    with zipfile.ZipFile(tmp) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP kiểm tra CRC thất bại")
    tmp.replace(dest)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"{dest} | {size_mb:.2f} MB | {len(files)} tệp | {len(seen)} ảnh duy nhất")
    digest = _sha256(dest)
    lock = dict(sha256=digest, sources={k: hashlib.sha256(v).hexdigest() for k, v in sources.items()})
    (ROOT / "notebooks/colab-input.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(f"INPUT_HASH={digest}")


if __name__ == "__main__":
    build()
