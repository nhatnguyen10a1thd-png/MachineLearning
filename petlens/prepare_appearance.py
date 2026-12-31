"""Tạo ảnh chuẩn, bảng đối soát và vector ResNet theo từng tập."""
import argparse
import hashlib
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

import numpy as np
import torch
from PIL import Image

from .appearance import DATA, encode, load_encoder, prepare_image, read_csv
from .paths import MODELS_DIR, RESULTS_DIR, ROOT
from .pets import download_data, save_csv


def validate_rows(rows):
    ids = set()
    groups = {}
    allowed = {"train": {""}, "val": {"", "fit", "calibration"}, "test": {"test"}}
    source_root = (ROOT / "data").resolve()
    known = {r["breed"].casefold() for r in rows if r["scope"] == "known"}
    for row in rows:
        key = row["image_id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key) or key.casefold() in ids:
            raise ValueError(f"ID ảnh không hợp lệ hoặc trùng: {key}")
        ids.add(key.casefold())
        split, gate = row["split"], row["gate_split"]
        if gate not in allowed.get(split, set()):
            raise ValueError(f"Sai tập dữ liệu: {key}")
        if row["scope"] not in {"known", "unknown_breed", "mixed", "non_pet"}:
            raise ValueError(f"Sai phạm vi: {key}")
        if row["scope"] != "known" and not gate:
            raise ValueError(f"Ảnh ngoài tập thiếu gate_split: {key}")
        group = row["group_id"]
        if not group or groups.setdefault(group, (split, gate)) != (split, gate):
            raise ValueError(f"Kiểm tra nhóm ảnh: {key}")
        if row["scope"] == "unknown_breed":
            breed = row["breed"].casefold()
            if not breed or breed in known or groups.setdefault(("breed", breed), gate) != gate:
                raise ValueError(f"Giống lạ bị chia giữa các tập: {key}")
        path = (ROOT / row["raw_path"]).resolve()
        if not path.is_relative_to(source_root):
            raise ValueError(f"Đường dẫn ngoài thư mục dữ liệu: {key}")


def download_sources(rows):
    """Tải lại đúng các ảnh có trong bảng đầu vào khi chạy trên máy mới."""
    validate_rows(rows)
    download_data()
    folder = DATA / "external"
    folder.mkdir(exist_ok=True)
    for row in rows:
        if row["source"] != "Wikimedia Commons":
            continue
        target = folder / (row["image_id"] + ".jpg")
        if target.exists():
            continue
        url = row["download_url"]
        if not url.startswith("https://thumb.wikimedia.org/wikipedia/commons/"):
            raise ValueError(f"Nguồn ảnh không hợp lệ: {url}")
        request = Request(url, headers={"User-Agent": "PetLensCoursework/1.0 (education)"})
        with urlopen(request, timeout=30) as response:
            content = response.read(12 * 1024 * 1024)
        if hashlib.sha256(content).hexdigest() != row["raw_sha256"]:
            raise ValueError(f"Ảnh tải về sai mã băm: {target.name}")
        target.write_bytes(content)


def process(row):
    key = row["image_id"]
    record = dict(image_id=key, processed_path="", original_width="", original_height="",
                  sha256="", status="error", error="")
    target = DATA / "processed" / "images" / f"{key}.png"
    try:
        source = ROOT / row["raw_path"]
        if row.get("raw_sha256") and hashlib.sha256(source.read_bytes()).hexdigest() != row["raw_sha256"]:
            raise ValueError("Ảnh nguồn đã thay đổi")
        with Image.open(source, formats=["JPEG", "PNG", "WEBP"]) as image:
            record["original_width"], record["original_height"] = image.size
            if image.width * image.height > 25_000_000:
                raise ValueError("Ảnh vượt quá 25 megapixel")
            rgb = prepare_image(image)
        rgb.save(target, compress_level=1)
        record.update(processed_path=target.relative_to(ROOT).as_posix(),
                      sha256=hashlib.sha256(target.read_bytes()).hexdigest(), status="ok")
        return record, rgb
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        record["error"] = str(error)
        return record, None


def prepare(rows):
    validate_rows(rows)
    (DATA / "processed/images").mkdir(parents=True, exist_ok=True)
    (DATA / "features").mkdir(exist_ok=True)
    encoder, _ = load_encoder("cuda" if torch.cuda.is_available() else "cpu")
    manifest = []
    seen = {}
    with ThreadPoolExecutor(max_workers=3) as workers:
        for split in ("train", "val", "test"):
            subset = [r for r in rows if r["split"] == split]
            if not subset:
                continue
            ids, features = [], []
            for start in range(0, len(subset), 16):
                batch = []
                for record, image in workers.map(process, subset[start:start+16]):
                    manifest.append(record)
                    if image is None:
                        continue
                    digest = record["sha256"]
                    if digest in seen:
                        record.update(status="error", processed_path="", error=f"Trùng {seen[digest]}")
                        continue
                    seen[digest] = record["image_id"]
                    ids.append(record["image_id"])
                    batch.append(image)
                if batch:
                    features.append(encode(encoder, batch))
                if start % 400 == 0:
                    print(split, start, "/", len(subset), flush=True)
            save_csv(DATA / "processed/manifest.csv", manifest)
            if not features:
                raise ValueError(f"Không có ảnh đọc được trong {split}")
            np.savez(DATA / "features" / f"{split}.npz", image_id=ids, X=np.vstack(features))
    if any(row["status"] == "error" for row in manifest):
        raise ValueError("Kiểm tra các dòng lỗi trong processed/manifest.csv")


def pack_inputs(rows):
    validate_rows(rows)
    paths = [DATA / "images.csv", DATA / "attributes.csv", MODELS_DIR / "clean.pt",
             RESULTS_DIR / "compare/classes.json", *(ROOT / "petlens").glob("*.py")]
    paths.extend(ROOT / row["raw_path"] for row in rows if row["source"] == "Wikimedia Commons")
    target = DATA.parent / "petlens-input.zip"
    with zipfile.ZipFile(target.with_suffix(".part"), "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(ROOT))
    target.with_suffix(".part").replace(target)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--download", action="store_true", help="Tải ảnh còn thiếu")
    actions.add_argument("--pack", action="store_true", help="Tạo gói đầu vào cho Colab")
    args = parser.parse_args()
    rows = read_csv(DATA / "images.csv")
    if args.download:
        download_sources(rows)
    elif args.pack:
        pack_inputs(rows)
    else:
        prepare(rows)
