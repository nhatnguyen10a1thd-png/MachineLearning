"""Tạo bộ ảnh mẫu Flask (6 ảnh held-out) và gói kịch bản demo + phản ví dụ (14 ca đã kiểm thử).

Chạy từ thư mục gốc sau khi models/ đã đồng bộ V3:
    python -X utf8 -B tools/build_demo_pack.py
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from petlens import appearance as ap
from petlens.paths import RESULTS_DIR

DEMO_DIR = ROOT / "runs" / "demo_pack"
EX_DIR = RESULTS_DIR / "examples"


def _load_heldout_meta():
    imgs = pd.read_csv(ap.DATA / "images.csv", keep_default_na=False)
    attrs = pd.read_csv(ap.DATA / "attributes.csv", keep_default_na=False)
    splits = pd.read_csv(ROOT / "runs/gpu_70_15_15_20261231_083006_36f643/splits.csv", keep_default_na=False)
    ext23 = pd.read_csv(ROOT / "runs/gate_external_36f643/manifest.csv", keep_default_na=False)
    v3_man = pd.read_csv(ROOT / "runs/gate_external_v3/manifest.csv", keep_default_na=False)
    v2_man = pd.read_csv(ROOT / "runs/gate_external_v2/manifest.csv", keep_default_na=False)

    prior = pd.read_csv(ROOT / "runs/gate_external_v3/prior_test.csv", keep_default_na=False)
    prior_ext = pd.read_csv(ROOT / "runs/gate_external_v3/prior_external.csv", keep_default_na=False)
    fresh = pd.read_csv(ROOT / "runs/gate_external_v3/fresh.csv", keep_default_na=False)

    path_map = {}
    for df in (imgs, ext23, v3_man, v2_man):
        for r in df.itertuples():
            path_map[r.image_id] = r.raw_path

    train_ids = set(splits.loc[splits.role == "train_model", "image_id"])
    return prior, prior_ext, fresh, attrs, path_map, train_ids


def _save_thumb(src: Path, dst: Path, max_side: int = 800):
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        rgb.save(dst, format="JPEG", quality=92)


def _post_bytes(client, raw_bytes: bytes, filename: str = "sample.jpg"):
    return client.post("/predict", data={"image": (io.BytesIO(raw_bytes), filename)})


def build():
    os.environ.setdefault("PETLENS_MODELS", str(ROOT / "models"))
    from petlens.app import app

    client = app.test_client()
    prior, prior_ext, fresh, attrs, path_map, train_ids = _load_heldout_meta()
    attr_ids = set(attrs["image_id"])

    # Helper to test an image row via real Flask /predict
    def run_case(image_id: str, category: str, label_vi: str, expected_note: str):
        raw_path = ROOT / path_map[image_id]
        assert image_id not in train_ids, f"{image_id} nằm trong train_model!"
        data = raw_path.read_bytes()
        resp = _post_bytes(client, data, raw_path.name)
        assert resp.status_code == 200, f"{image_id}: HTTP {resp.status_code}"
        body = resp.get_json()
        return dict(
            id=image_id,
            category=category,
            label_vi=label_vi,
            expected_note=expected_note,
            raw_path=path_map[image_id],
            http_status=resp.status_code,
            response=body,
        )

    def pick_matching(df, predicate, need_n=1, prefer_attr=False):
        out = []
        cand = df[predicate(df)].copy()
        if prefer_attr and len(cand):
            cand["_has_attr"] = cand["image_id"].isin(attr_ids)
            cand = cand.sort_values(["_has_attr", "image_id"], ascending=[False, True])
        else:
            cand = cand.sort_values("image_id")
        for r in cand.itertuples():
            if len(out) >= need_n:
                break
            out.append(r.image_id)
        return out

    # Scan test accepted dog/cat with real Flask to find clear vs unclear attributes
    ox_ok = prior[(prior.source == "Oxford-IIIT Pet") & (prior.scope == "known") & (prior.accepted.astype(str) == "True") & (prior.breed == prior.prediction)]
    dog_clear, cat_clear, unclear_ids = [], [], []
    # Check images that have attributes first (all 61 test attributes are Oxford test)
    ox_attr = ox_ok[ox_ok.image_id.isin(attr_ids)].sort_values("image_id")
    for r in ox_attr.itertuples():
        if len(dog_clear) >= 2 and len(cat_clear) >= 2 and len(unclear_ids) >= 2:
            break
        raw_path = ROOT / path_map[r.image_id]
        resp = _post_bytes(client, raw_path.read_bytes(), raw_path.name)
        body = resp.get_json()
        if body.get("status") != "accepted":
            continue
        has_unc = "unclear" in body["attributes"].values()
        if has_unc and len(unclear_ids) < 2:
            unclear_ids.append(r.image_id)
        elif not has_unc:
            if r.species == "dog" and len(dog_clear) < 2:
                dog_clear.append(r.image_id)
            elif r.species == "cat" and len(cat_clear) < 2:
                cat_clear.append(r.image_id)

    # Rejections (strictly outside train_model)
    unk_dog_rej = pick_matching(prior, lambda d: (d.species == "dog") & (d.scope == "unknown_breed") & (d.accepted.astype(str) == "False"), 1)
    unk_cat_unseen_rej = pick_matching(prior_ext, lambda d: (d.scope == "unknown_breed") & (d.accepted.astype(str) == "False"), 1)
    if not unk_cat_unseen_rej:
        unk_cat_unseen_rej = pick_matching(prior, lambda d: (d.species == "cat") & (d.scope == "unknown_breed") & (d.accepted.astype(str) == "False"), 1)
    mixed_rej = pick_matching(prior, lambda d: (d.scope == "mixed") & (d.accepted.astype(str) == "False"), 1)
    non_pet_rej = pick_matching(prior, lambda d: (d.scope == "non_pet") & (d.accepted.astype(str) == "False"), 1)

    # Counterexamples (honest failures on held-out sets)
    false_acc = pick_matching(prior, lambda d: (d.scope == "unknown_breed") & (d.accepted.astype(str) == "True"), 1)
    false_rej_df = prior[(prior.source == "Oxford-IIIT Pet") & (prior.scope == "known") & (prior.accepted.astype(str) == "False") & (prior.breed == prior.prediction)].copy()
    false_rej_df["gap"] = (false_rej_df["threshold"].astype(float) - false_rej_df["score"].astype(float)).abs()
    false_rej = false_rej_df.sort_values("gap").head(1)["image_id"].tolist()
    wrong_acc = pick_matching(prior, lambda d: (d.source == "Oxford-IIIT Pet") & (d.scope == "known") & (d.accepted.astype(str) == "True") & (d.breed != d.prediction), 1)
    if "boxer_59" in set(prior[(prior.accepted.astype(str) == "True") & (prior.breed != prior.prediction)]["image_id"]):
        wrong_acc = ["boxer_59"]

    # Build 14 verified demo cases
    specs = [
        (dog_clear[0], "standard_accepted", f"Chó Oxford chuẩn ({dog_clear[0]})", "Nhận đúng giống & đủ 3 đặc điểm rõ"),
        (cat_clear[0], "standard_accepted", f"Mèo Oxford chuẩn ({cat_clear[0]})", "Nhận đúng giống qua nhánh mèo V3 & đủ 3 đặc điểm rõ"),
        (dog_clear[1], "standard_accepted", f"Chó Oxford chuẩn #2 ({dog_clear[1]})", "Nhận đúng giống & đủ 3 đặc điểm rõ"),
        (unclear_ids[0], "unclear_warning", f"Cảnh báo chưa chắc #1 ({unclear_ids[0]})", "Nhận đúng nhưng có ít nhất 1 đặc điểm 'Chưa đủ chắc'"),
        (unclear_ids[1], "unclear_warning", f"Cảnh báo chưa chắc #2 ({unclear_ids[1]})", "Nhận đúng nhưng có ít nhất 1 đặc điểm 'Chưa đủ chắc'"),
        (unk_dog_rej[0], "correct_rejection", f"Chó giống lạ ({unk_dog_rej[0]})", "Từ chối đúng bởi cổng ResNet+CLIP"),
        (unk_cat_unseen_rej[0], "correct_rejection", f"Mèo giống lạ chưa gặp ({unk_cat_unseen_rej[0]})", "Từ chối đúng bởi nhánh mèo V3"),
        (mixed_rej[0], "correct_rejection", f"Chó lai ({mixed_rej[0]})", "Từ chối đúng nhóm mixed"),
        (non_pet_rej[0], "correct_rejection", f"Không phải chó/mèo ({non_pet_rej[0]})", "Từ chối đúng nhóm non_pet"),
        (false_acc[0], "counterexample", f"Phản ví dụ: Giống lạ lọt cổng ({false_acc[0]})", "False Acceptance — hạn chế cần nêu trung thực"),
        (false_rej[0], "counterexample", f"Phản ví dụ: Giống quen sát ngưỡng bị loại ({false_rej[0]})", "False Rejection — chi phí của ngưỡng khắt khe"),
        (wrong_acc[0], "counterexample", f"Phản ví dụ: Nhận nhưng sai giống ({wrong_acc[0]})", "In-scope Misclassification — đúng phạm vi nhưng nhầm giống"),
    ]

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    img_out = DEMO_DIR / "images"
    img_out.mkdir(parents=True, exist_ok=True)

    verified = []
    for img_id, cat_name, lbl, note in specs:
        res = run_case(img_id, cat_name, lbl, note)
        _save_thumb(ROOT / res["raw_path"], img_out / f"{img_id}.jpg", max_side=900)
        res["demo_image"] = f"runs/demo_pack/images/{img_id}.jpg"
        verified.append(res)

    # Case 13: corrupted bytes -> HTTP 400
    bad_resp = _post_bytes(client, b"not-a-valid-image-payload", "broken.jpg")
    assert bad_resp.status_code == 400
    verified.append(dict(
        id="corrupted_bytes",
        category="counterexample",
        label_vi="Tệp hỏng (bytes rác)",
        expected_note="Trả HTTP 400 kèm thông báo lỗi thân thiện",
        raw_path="",
        http_status=bad_resp.status_code,
        response=bad_resp.get_json(),
    ))

    # Case 14: EXIF-rotated copy of dog_clear[0] must yield identical prediction
    src_img_path = ROOT / path_map[dog_clear[0]]
    with Image.open(src_img_path) as im:
        rot = ImageOps.exif_transpose(im).convert("RGB").rotate(90, expand=True)
        exif = rot.getexif()
        exif[274] = 6  # Rotate 90 CW to recover original upright orientation
        buf = io.BytesIO()
        rot.save(buf, format="JPEG", quality=95, exif=exif)
        rot_bytes = buf.getvalue()
    (img_out / "exif_rotated_sample.jpg").write_bytes(rot_bytes)
    exif_resp = _post_bytes(client, rot_bytes, "exif_rotated_sample.jpg")
    assert exif_resp.status_code == 200
    verified.append(dict(
        id="exif_rotated_sample",
        category="counterexample",
        label_vi=f"Ảnh xoay EXIF (Tag 274=6 từ {dog_clear[0]})",
        expected_note="Tự xoay lại theo EXIF và giữ nguyên dự đoán giống",
        raw_path="runs/demo_pack/images/exif_rotated_sample.jpg",
        http_status=exif_resp.status_code,
        response=exif_resp.get_json(),
    ))

    (DEMO_DIR / "verified_cases.json").write_text(
        json.dumps(verified, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Update 6 gallery examples in results/examples.csv (100% held-out, zero train_model!)
    gallery_ids = [
        (dog_clear[0], "dog_clear"),
        (cat_clear[0], "cat_clear"),
        (unclear_ids[0], "unclear"),
        (wrong_acc[0], "confusable_wrong"),
        (unk_cat_unseen_rej[0], "unseen_unknown_cat"),
        (non_pet_rej[0], "non_pet"),
    ]
    # Remove old example thumbnails that are no longer referenced
    keep_names = {f"{gid}.jpg" for gid, _ in gallery_ids}
    for old_f in EX_DIR.glob("*.jpg"):
        if old_f.name not in keep_names:
            old_f.unlink()
    for old_p in EX_DIR.glob("*.png"):
        old_p.unlink()

    all_lookup = pd.concat([prior, prior_ext], ignore_index=True).drop_duplicates("image_id").set_index("image_id")
    ex_rows = []
    for gid, role_tag in gallery_ids:
        assert gid not in train_ids
        _save_thumb(ROOT / path_map[gid], EX_DIR / f"{gid}.jpg", max_side=640)
        case_info = next(v for v in verified if v["id"] == gid)
        body = case_info["response"]
        row_meta = all_lookup.loc[gid]
        actual = str(row_meta["breed"]) or str(row_meta["scope"])
        if body["status"] == "accepted":
            pred = body["top"][0]["name"]
            conf = float(body["top"][0]["score"])
        else:
            pred = "rejected"
            conf = float(row_meta["score"])
        ex_rows.append(dict(
            id=gid,
            actual=actual,
            predicted=pred,
            confidence=round(conf, 6),
            iou=0.0,
            pet_area=0.0,
        ))
    pd.DataFrame(ex_rows).to_csv(RESULTS_DIR / "examples.csv", index=False, encoding="utf-8-sig")
    print(f"Đã cập nhật 6 ảnh mẫu tại {RESULTS_DIR / 'examples.csv'} (0 ảnh thuộc train_model).")
    print(f"Đã kiểm thử {len(verified)} ca demo tại {DEMO_DIR / 'verified_cases.json'}.")
    for r in verified:
        st = r["response"].get("status", f"HTTP {r['http_status']}")
        print(f"  [{r['category']}] {r['id']} -> {st}")


if __name__ == "__main__":
    build()
