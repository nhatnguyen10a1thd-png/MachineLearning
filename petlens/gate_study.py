"""Kiểm định nhánh cổng mèo (cat gate) cho package petlens."""
from __future__ import annotations

import numpy as np
import pandas as pd
from . import appearance as ap, cat_gate as cat, clip_gate as clip, course_gate as course

_REQ_COLS = ("image_id", "source", "scope", "breed", "species")


def _finite(arr: np.ndarray, name: str, n: int, ndim: int = 2) -> np.ndarray:
    """Kiểm tra mảng số hữu hạn đúng số chiều và độ dài trục 0."""
    a = np.asarray(arr)
    if a.ndim != ndim or a.shape[0] != n or not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all():
        raise ValueError(f"{name} sai kích thước hoặc chứa giá trị không hữu hạn.")
    return a


def _bools(arr: np.ndarray, name: str, n: int) -> np.ndarray:
    """Kiểm tra mảng boolean 1 chiều có độ dài n."""
    a = np.asarray(arr)
    if a.shape != (n,) or a.dtype != np.bool_:
        raise ValueError(f"{name} phải là mảng boolean độ dài {n}.")
    return a


def audit(rows: pd.DataFrame, raw: np.ndarray, z: np.ndarray, h: np.ndarray | None, weights: dict) -> tuple[pd.DataFrame, dict]:
    """Kiểm định nhánh mèo so với dự đoán gốc, không dùng nhãn thật khi quyết định."""
    if any(c not in rows.columns for c in _REQ_COLS) or rows["image_id"].isna().any() or not rows["image_id"].is_unique:
        raise ValueError("rows thiếu cột bắt buộc hoặc image_id trùng/rỗng.")
    if not {"names", "cat_threshold", "clip_thresholds"}.issubset(weights):
        raise ValueError("weights thiếu names, cat_threshold hoặc clip_thresholds.")
    n = len(rows)
    raw, z = _finite(raw, "raw", n), _finite(z, "z", n)
    names = np.asarray(weights["names"])
    cat_thr = float(weights["cat_threshold"])
    clip_thrs = _finite(weights["clip_thresholds"], "clip_thresholds", len(names), 1).astype(float)
    if not len(names) or not np.isfinite(cat_thr):
        raise ValueError("names rỗng hoặc cat_threshold không hữu hạn.")

    base = {k: v for k, v in weights.items() if not k.startswith("cat_")}
    base_probs, base_score, clip_acc, base_traits = ap.predict_batch(raw, base, z)
    base_probs, base_score = _finite(base_probs, "base_probs", n), _finite(base_score, "base_score", n, 1).astype(float)
    clip_acc = _bools(clip_acc, "clip_accepted", n)
    if base_probs.shape[1] != len(names):
        raise ValueError("Số lớp của base_probs không khớp weights['names'].")
    top = base_probs.argmax(1) if n else np.empty(0, dtype=int)
    route = _bools(cat.route(top, z, weights), "route", n)
    if h is None and route.any():
        raise ValueError("Thiếu đặc trưng SigLIP2 h cho các ảnh được route.")
    h_arr = None if h is None else _finite(h, "h", int(route.sum()))

    probs, score, accepted, traits = ap.predict_batch(raw, weights, z, h_arr)
    probs, score, accepted = _finite(probs, "probs", n), _finite(score, "score", n, 1).astype(float), _bools(accepted, "accepted", n)
    if probs.shape != base_probs.shape or not np.allclose(probs, base_probs, rtol=1e-6, atol=1e-6) or (n and not np.array_equal(probs.argmax(1), top)):
        raise ValueError("Xác suất dự đoán thay đổi hoặc sai kích thước sau nhánh mèo.")
    if set(traits) != set(base_traits) or any(len(base_traits[k]) != n or not np.array_equal(traits[k], base_traits[k]) for k in base_traits):
        raise ValueError("traits sai chiều dài hoặc thay đổi sau nhánh mèo.")
    if not np.allclose(score[~route], base_score[~route], rtol=1e-6, atol=1e-6) or not np.array_equal(accepted[~route], clip_acc[~route]):
        raise ValueError("Điểm hoặc quyết định ngoài route đã thay đổi.")

    scope = rows["scope"].to_numpy()
    known, novel = scope == "known", scope == "unknown_breed"
    dogs_changed = int(((rows["species"].to_numpy() == "dog") & (accepted != clip_acc)).sum())
    known_total, known_accepted = int(known.sum()), int((known & accepted).sum())
    novel_total, novel_rejected = int(novel.sum()), int((novel & ~accepted).sum())
    meets = bool(known_total and novel_total and 10 * known_accepted >= 9 * known_total and 10 * novel_rejected > 9 * novel_total and not dogs_changed)
    report = pd.DataFrame({
        "image_id": rows["image_id"].to_numpy(), "source": rows["source"].to_numpy(), "scope": scope, "species": rows["species"].to_numpy(),
        "breed": rows["breed"].to_numpy(), "prediction": names[top], "clip_accepted": clip_acc, "accepted": accepted,
        "cat_route": route, "score": score, "threshold": np.where(route, cat_thr, clip_thrs[top]),
    })
    return report, {"dogs_changed": dogs_changed, "known_accepted": known_accepted, "known_total": known_total, "novel_rejected": novel_rejected, "novel_total": novel_total, "meets_goals": meets}


_COLS = {"image_id", "role", "species", "scope", "breed", "source", "component"}
_VALID = {
    "role": {"gate_calibration", "gate_fit", "val_model", "cat_fit"},
    "species": {"cat", "dog", ""},
    "scope": {"known", "unknown_breed", "non_pet", "mixed"},
}


def train(rows, raw, z, h, weights, text, labels, sig_text):
    """Hiệu chỉnh CLIP, ghép nhánh mèo, báo cáo so sánh và xuất bảng hiệu chỉnh."""
    if not isinstance(rows, pd.DataFrame) or len(rows) == 0 or not isinstance(rows.index, pd.RangeIndex) or not rows.index.equals(pd.RangeIndex(len(rows))):
        raise ValueError("rows phải là DataFrame không rỗng với RangeIndex chuẩn 0..N-1")
    n = len(rows)
    if _COLS - set(rows.columns) or rows["image_id"].isna().any() or not rows["image_id"].is_unique:
        raise ValueError("rows thiếu cột bắt buộc hoặc trùng/rỗng image_id")
    for col, allowed in _VALID.items():
        if rows[col].isna().any() or not set(rows[col].unique()).issubset(allowed):
            raise ValueError(f"{col} chứa giá trị không hợp lệ")
    if any(np.issubdtype(np.asarray(v).dtype, np.number) and not np.isfinite(v).all() for v in weights.values()):
        raise ValueError("Trọng số phải hữu hạn")
    raw, z, h = _finite(raw, "raw", n), _finite(z, "z", n), _finite(h, "h", n)
    t_arr, s_arr = np.asarray(text), np.asarray(sig_text)
    if t_arr.ndim < 1 or t_arr.shape[0] == 0 or t_arr.shape[0] != len(labels) or s_arr.ndim < 1 or s_arr.shape[0] == 0:
        raise ValueError("text, labels hoặc sig_text rỗng hoặc lệch số dòng")
    if any(np.issubdtype(a.dtype, np.number) and not np.isfinite(a).all() for a in (t_arr, s_arr)):
        raise ValueError("text hoặc sig_text chứa nonfinite")
    cal = (rows["role"] == "gate_calibration").to_numpy(dtype=bool)
    cat_mask = (rows["species"] == "cat").to_numpy(dtype=bool)
    if not cal.any() or not cat_mask.any():
        raise ValueError("Thiếu dòng gate_calibration hoặc species=='cat'")

    # 1. Hiệu chỉnh đầu CLIP trên gate_calibration và dự đoán gốc
    heads = clip.calibrate(rows.loc[cal], raw[cal], z[cal], weights, text, labels)
    probs, score, _, _ = ap.predict_batch(raw, heads, z)

    # 2. Huấn luyện nhánh mèo bằng h[cat_mask] và ghép final (cấm trùng khóa với heads)
    cats = rows.loc[cat_mask].reset_index(drop=True)
    g = cat.fit(cats, score[cat_mask], z[cat_mask], h[cat_mask], sig_text, np.array([label.endswith(" cat") for label in labels]))
    if not isinstance(g, dict) or (heads.keys() & g.keys()):
        raise ValueError("cat.fit phải trả dict không trùng khóa với heads")
    final = {**heads, **g}
    if "cat_threshold" not in final or not np.isfinite(float(final["cat_threshold"])):
        raise ValueError("final thiếu cat_threshold hữu hạn")

    # 3. So sánh đặc trưng trên mèo ngoài gate_calibration (chỉ báo cáo, không sửa final)
    fitmask = (cats["role"] != "gate_calibration").to_numpy(dtype=bool)
    if not fitmask.any():
        raise ValueError("Thiếu dòng mèo ngoài gate_calibration")
    arrays = course.study_features(raw[cat_mask][fitmask], z[cat_mask][fitmask], h[cat_mask][fitmask], final)
    compare_df = course.compare(cats.loc[fitmask].reset_index(drop=True), arrays, float(final["cat_threshold"]))

    route = cat.route(probs.argmax(1), z, final)
    report, _ = audit(rows, raw, z, h[route], final)
    return final, compare_df, report.loc[cal].reset_index(drop=True)
