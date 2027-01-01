"""Sàng lọc tự động và thống kê kiểm chứng người dùng cho 407 nhãn ngoại hình."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

from . import appearance as ap, cat_gate as cat, clip_gate as clip, manual
from .paths import DATA_DIR, MODELS_DIR, ROOT

ATTR_PATH = DATA_DIR / "appearance" / "attributes.csv"
HUMAN_AUDIT_PATH = DATA_DIR / "appearance" / "human_audit.csv"
VERIFIED_PATH = DATA_DIR / "appearance" / "attributes_verified.csv"
AUDIT_OUT = ROOT / "runs" / "attribute_audit"
DEFAULT_SPLITS = ROOT / "runs" / "gpu_v3_20261231_171536_c91e31" / "splits.csv"

HUMAN_COLS = [
    "image_id",
    "ear_shape_human",
    "coat_length_human",
    "white_patch_human",
    "blind_mode",
    "reviewer",
    "reviewed_at",
    "note",
]

TRAIT_PROMPTS = {
    "ear_shape": {
        "drooping": [
            "a photo of a pet with floppy drooping folded ears",
            "a close-up photo of an animal with hanging ears down",
        ],
        "upright": [
            "a photo of a pet with pointed upright erect ears",
            "a close-up photo of an animal with perked standing ears",
        ],
    },
    "coat_length": {
        "short": [
            "a photo of a pet with very short smooth fur coat",
            "a close-up photo of a short-haired dog or cat",
        ],
        "long": [
            "a photo of a pet with long fluffy thick fur coat",
            "a close-up photo of a long-haired shaggy dog or cat",
        ],
    },
    "white_patch": {
        "no": [
            "a photo of a solid-colored pet with no white fur patches",
            "a dog or cat without white chest, paws, or face markings",
        ],
        "yes": [
            "a photo of a pet with clearly visible white fur patches",
            "a dog or cat with white chest, paws, or white markings",
        ],
    },
}


def _encode_prompt_dict(clip_model, trait_prompts: dict) -> dict:
    import open_clip

    device = next(clip_model.parameters()).device
    out = {}
    with torch.inference_mode():
        for trait, kv in trait_prompts.items():
            out[trait] = {}
            for label, texts in kv.items():
                toks = open_clip.tokenize(texts).to(device)
                vecs = clip_model.encode_text(toks, normalize=True).cpu().numpy()
                out[trait][label] = ap.unit_vectors(vecs.mean(axis=0, keepdims=True))[0]
    return out


def _encode_siglip_prompt_dict(sig_model, trait_prompts: dict) -> dict:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cat.SIGLIP, local_files_only=True)
    device = next(sig_model.parameters()).device
    out = {}
    with torch.inference_mode():
        for trait, kv in trait_prompts.items():
            out[trait] = {}
            for label, texts in kv.items():
                toks = tokenizer(texts, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
                vecs = sig_model.get_text_features(input_ids=toks.input_ids.to(device))
                vecs = torch.nn.functional.normalize(vecs, dim=1).cpu().numpy()
                out[trait][label] = ap.unit_vectors(vecs.mean(axis=0, keepdims=True))[0]
    return out


def run_auto_triage(splits_path: Path = DEFAULT_SPLITS, models_dir: Path = MODELS_DIR, out_dir: Path = AUDIT_OUT) -> pd.DataFrame:
    """Chạy tiền sàng lọc tự động bằng VLM (CLIP + SigLIP2) và mô hình Logistic hiện hành.

    Kết quả CHỈ phục vụ xếp thứ tự ưu tiên cho người duyệt, KHÔNG phải nhãn kiểm chứng của người.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    attrs = pd.read_csv(ATTR_PATH, keep_default_na=False)
    imgs = pd.read_csv(ap.DATA / "images.csv", usecols=["image_id", "raw_path", "species", "breed"], keep_default_na=False)
    splits = pd.read_csv(splits_path, usecols=["image_id", "role"], keep_default_na=False)
    df = attrs.merge(imgs, on="image_id", how="left", validate="one_to_one")
    df = df.merge(splits, on="image_id", how="left", validate="one_to_one")
    assert len(df) == 407 and not df["raw_path"].isna().any(), "Danh sách 407 nhãn ngoại hình không hợp lệ."

    # Check which breeds have both values inside train/all (within_breed variance)
    within_breeds = {}
    for trait, (neg, pos) in ap.TRAITS.items():
        clear = df[df[trait].isin([neg, pos])]
        multi = clear.groupby("breed")[trait].nunique()
        within_breeds[trait] = set(multi[multi > 1].index)
        maj = clear.groupby("breed")[trait].agg(lambda s: s.value_counts().idxmax()).to_dict()
        df[f"{trait}_breed_maj"] = df["breed"].map(maj).fillna("")

    torch.set_num_threads(4)
    encoder, _ = ap.load_encoder("cpu", models_dir)
    with np.load(models_dir / "appearance" / "heads.npz", allow_pickle=False) as f:
        weights = dict(f)
    clip_model, transform = clip.load_clip()
    sig_model = cat.load_siglip()

    clip_txt = _encode_prompt_dict(clip_model, TRAIT_PROMPTS)
    sig_txt = _encode_siglip_prompt_dict(sig_model, TRAIT_PROMPTS)

    raw_list, z_list, h_list = [], [], []
    paths = df["raw_path"].tolist()
    for start in range(0, len(paths), 32):
        normal, crops, cats_in = [], [], []
        for p in paths[start:start + 32]:
            with Image.open(ROOT / p) as im:
                normal.append(ap.prepare_image(im))
                crops.append(transform(im))
                cats_in.append(cat.prepare_cat(im))
        raw_list.append(ap.encode(encoder, normal))
        z_list.append(clip.encode_clip(clip_model, crops))
        h_list.append(cat.encode_cat(sig_model, cats_in))
    x = ap.unit_vectors(np.concatenate(raw_list, axis=0))
    z = np.concatenate(z_list, axis=0)
    h = np.concatenate(h_list, axis=0)

    triage_rows = []
    summary_rows = []
    for trait, (neg, pos) in ap.TRAITS.items():
        lr_p = manual.sigmoid(x @ weights[trait + "_w"] + weights[trait + "_b"])
        lr_pred = np.where(lr_p >= 0.5, pos, neg)
        lr_conf = np.maximum(lr_p, 1 - lr_p)
        c_diff = (z @ clip_txt[trait][pos]) - (z @ clip_txt[trait][neg])
        s_diff = (h @ sig_txt[trait][pos]) - (h @ sig_txt[trait][neg])
        vlm_vote = np.where((c_diff > 0) == (s_diff > 0), np.where(c_diff > 0, pos, neg), "disagree")

        ai_col = df[trait].to_numpy()
        is_clear = np.isin(ai_col, [neg, pos])
        ai_vs_lr_mismatch = is_clear & (ai_col != lr_pred)
        ai_vs_vlm_mismatch = is_clear & (vlm_vote != "disagree") & (ai_col != vlm_vote)
        ai_vs_maj_mismatch = is_clear & (ai_col != df[f"{trait}_breed_maj"].to_numpy())
        is_unclear = ai_col == "unclear"
        is_within = df["breed"].isin(within_breeds[trait]).to_numpy()

        df[f"{trait}_lr_pred"] = lr_pred
        df[f"{trait}_lr_conf"] = np.round(lr_conf, 4)
        df[f"{trait}_vlm_vote"] = vlm_vote
        df[f"{trait}_mismatch_lr"] = ai_vs_lr_mismatch
        df[f"{trait}_mismatch_vlm"] = ai_vs_vlm_mismatch
        df[f"{trait}_mismatch_maj"] = ai_vs_maj_mismatch
        df[f"{trait}_within_breed"] = is_within

        vlm_agreed_mask = is_clear & (vlm_vote != "disagree")
        summary_rows.append(dict(
            trait=trait,
            n_total=len(df),
            n_ai_clear=int(is_clear.sum()),
            n_ai_unclear=int(is_unclear.sum()),
            n_mismatch_logistic=int(ai_vs_lr_mismatch.sum()),
            n_mismatch_vlm_consensus=int(ai_vs_vlm_mismatch.sum()),
            n_vlm_consensus_clear=int(vlm_agreed_mask.sum()),
            vlm_agreement_on_clear=round(float((ai_col[vlm_agreed_mask] == vlm_vote[vlm_agreed_mask]).mean()), 4) if vlm_agreed_mask.any() else None,
            n_mismatch_breed_majority=int(ai_vs_maj_mismatch.sum()),
            n_within_breed_images=int(is_within.sum()),
            note="Automated pre-screening only (NOT human verification)",
        ))

    # Compute overall triage priority score (higher = review first)
    priority = np.zeros(len(df), dtype=float)
    flags = []
    for i, r in df.iterrows():
        p = 0.0
        reasons = []
        if r["role"] == "test":
            p += 1.5
            reasons.append("test_split")
        for trait in ap.TRAITS:
            if r[trait] == "unclear":
                p += 3.0
                reasons.append(f"{trait}:unclear")
            if r[f"{trait}_mismatch_vlm"]:
                p += 4.0
                reasons.append(f"{trait}:vlm_diff")
            if r[f"{trait}_mismatch_lr"]:
                p += 3.5
                reasons.append(f"{trait}:lr_diff")
            if r[f"{trait}_mismatch_maj"]:
                p += 2.0
                reasons.append(f"{trait}:maj_diff")
            if r[f"{trait}_within_breed"]:
                p += 1.0
                reasons.append(f"{trait}:within")
        priority[i] = p
        flags.append("|".join(reasons))

    df["priority_score"] = np.round(priority, 2)
    df["flags"] = flags
    df = df.sort_values(["priority_score", "role", "image_id"], ascending=[False, True, True]).reset_index(drop=True)
    df.to_csv(out_dir / "triage.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary_rows).to_csv(out_dir / "auto_audit_summary.csv", index=False, encoding="utf-8-sig")
    print(f"[attribute_audit] Đã lưu {out_dir / 'triage.csv'} và auto_audit_summary.csv")
    return df


def load_human_audit(path: Path = HUMAN_AUDIT_PATH) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=HUMAN_COLS)
    return pd.read_csv(path, keep_default_na=False, dtype=str)


def save_human_record(record: dict, path: Path = HUMAN_AUDIT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = load_human_audit(path)
    img_id = str(record["image_id"])
    row = {col: str(record.get(col, "")) for col in HUMAN_COLS}
    if img_id in set(df["image_id"]):
        idx = df.index[df["image_id"] == img_id][0]
        for col, val in row.items():
            df.at[idx, col] = val
    else:
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    tmp = path.with_suffix(".part")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def _bootstrap_kappa_ci(y_ai: np.ndarray, y_hu: np.ndarray, labels: list[str], n_boot: int = 2000, seed: int = 42):
    if len(y_ai) < 2 or (len(set(y_ai)) == 1 and len(set(y_hu)) == 1):
        return None, None
    lmap = {lbl: i for i, lbl in enumerate(labels)}
    k = len(labels)
    a_idx = np.array([lmap[v] for v in y_ai], dtype=np.int32)
    b_idx = np.array([lmap[v] for v in y_hu], dtype=np.int32)
    pair_idx = a_idx * k + b_idx
    rng = np.random.default_rng(seed)
    n = len(y_ai)
    vals = np.empty(n_boot, dtype=np.float64)
    count = 0
    for _ in range(n_boot):
        draw = pair_idx[rng.integers(0, n, size=n)]
        cm = np.bincount(draw, minlength=k * k).reshape(k, k).astype(np.float64)
        po = np.trace(cm) / n
        pe = (cm.sum(axis=1) @ cm.sum(axis=0)) / (n * n)
        if pe < 1.0:
            vals[count] = (po - pe) / (1.0 - pe)
            count += 1
    if count == 0:
        return None, None
    lo, hi = np.percentile(vals[:count], [2.5, 97.5])
    return round(float(lo), 4), round(float(hi), 4)


def cohen_kappa_summary(ai_df: pd.DataFrame, human_df: pd.DataFrame) -> dict:
    """Tính tỷ lệ đồng thuận, Cohen's kappa (3 lớp & 2 lớp rõ) và ma trận nhầm lẫn AI vs Human."""
    merged = ai_df[["image_id", *ap.TRAITS.keys()]].merge(
        human_df[["image_id", *(f"{t}_human" for t in ap.TRAITS)]],
        on="image_id",
        how="inner",
        validate="one_to_one",
    )
    report = {
        "n_total_ai": int(len(ai_df)),
        "n_reviewed": int(len(merged)),
        "traits": {},
    }
    if len(merged) == 0:
        return report

    for trait, (neg, pos) in ap.TRAITS.items():
        labels_3 = [neg, pos, "unclear"]
        labels_2 = [neg, pos]
        sub = merged[merged[trait].isin(labels_3) & merged[f"{trait}_human"].isin(labels_3)]
        y_ai = sub[trait].to_numpy(dtype=str)
        y_hu = sub[f"{trait}_human"].to_numpy(dtype=str)
        if len(sub) == 0:
            report["traits"][trait] = {"n": 0}
            continue
        agree_3 = float((y_ai == y_hu).mean())
        kappa_3 = float(cohen_kappa_score(y_ai, y_hu, labels=labels_3)) if len(set(y_ai) | set(y_hu)) > 1 else np.nan
        lo_3, hi_3 = _bootstrap_kappa_ci(y_ai, y_hu, labels_3)
        cm_3 = confusion_matrix(y_ai, y_hu, labels=labels_3).tolist()

        clear_m = np.isin(y_ai, labels_2) & np.isin(y_hu, labels_2)
        if clear_m.any():
            ai_c, hu_c = y_ai[clear_m], y_hu[clear_m]
            agree_2 = float((ai_c == hu_c).mean())
            kappa_2 = float(cohen_kappa_score(ai_c, hu_c, labels=labels_2)) if len(set(ai_c) | set(hu_c)) > 1 else None
            lo_2, hi_2 = _bootstrap_kappa_ci(ai_c, hu_c, labels_2)
            cm_2 = confusion_matrix(ai_c, hu_c, labels=labels_2).tolist()
        else:
            agree_2, kappa_2, lo_2, hi_2, cm_2 = None, None, None, None, []

        report["traits"][trait] = {
            "n": int(len(sub)),
            "labels_3": labels_3,
            "agreement_3class": round(agree_3, 4),
            "cohen_kappa_3class": round(kappa_3, 4) if np.isfinite(kappa_3) else None,
            "kappa_3class_ci95": [lo_3, hi_3],
            "confusion_3class_ai_rows_human_cols": cm_3,
            "n_clear_both": int(clear_m.sum()),
            "agreement_clear_both": round(agree_2, 4) if agree_2 is not None else None,
            "cohen_kappa_clear_both": round(kappa_2, 4) if (kappa_2 is not None and np.isfinite(kappa_2)) else None,
            "kappa_clear_ci95": [lo_2, hi_2],
            "confusion_2class_ai_rows_human_cols": cm_2,
        }
    return report


def write_human_report(out_dir: Path = AUDIT_OUT) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    ai_df = pd.read_csv(ATTR_PATH, keep_default_na=False)
    human_df = load_human_audit()
    rep = cohen_kappa_summary(ai_df, human_df)
    blind = human_df[human_df.blind_mode.str.lower() == "true"]
    rep["blind_only"] = cohen_kappa_summary(ai_df, blind)
    (out_dir / "human_audit_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

    lines = [
        "# Báo cáo kiểm chứng nhãn ngoại hình (AI vs Người duyệt)",
        "",
        f"- Đã duyệt: **{rep['n_reviewed']}/{rep['n_total_ai']}** ảnh",
        f"- Trong đó duyệt mù: **{rep['blind_only']['n_reviewed']}** ảnh. Dấu — chỉ giá trị không xác định.",
        "",
    ]
    for title, summary in [("Tất cả lượt duyệt", rep), ("Chỉ lượt mù", rep["blind_only"])]:
        if not summary["n_reviewed"]:
            continue
        lines.extend([
            f"## {title}", "",
            "| Đặc điểm | n | Đồng thuận (3 lớp) | Cohen's κ (3 lớp) | CI 95% | n cùng rõ | Đồng thuận (2 lớp) | Cohen's κ (2 lớp) |",
            "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
        ])
        for trait, info in summary["traits"].items():
            if not info.get("n"):
                continue
            ci = info["kappa_3class_ci95"]
            ci_s = f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci[0] is not None else "—"
            ag2 = f"{info['agreement_clear_both']*100:.2f}%" if info["agreement_clear_both"] is not None else "—"
            k2 = f"{info['cohen_kappa_clear_both']:.4f}" if info["cohen_kappa_clear_both"] is not None else "—"
            k3 = f"{info['cohen_kappa_3class']:.4f}" if info["cohen_kappa_3class"] is not None else "—"
            lines.append(
                f"| `{trait}` | {info['n']} | {info['agreement_3class']*100:.2f}% | "
                f"{k3} | {ci_s} | {info['n_clear_both']} | {ag2} | {k2} |"
            )
        lines.append("")
    if not rep["n_reviewed"]:
        lines.append("Chưa có lượt duyệt của người trong `data/appearance/human_audit.csv`. Chạy `python tools/review_attributes.py` để bắt đầu duyệt.")
    (out_dir / "human_audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return rep


def apply_verified_attributes(splits_path: Path = DEFAULT_SPLITS, models_dir: Path = MODELS_DIR, out_dir: Path = AUDIT_OUT) -> pd.DataFrame:
    """Xuất data/appearance/attributes_verified.csv (ưu tiên nhãn người duyệt) và đánh giá lại 3 đầu Logistic."""
    ai_df = pd.read_csv(ATTR_PATH, keep_default_na=False)
    human_df = load_human_audit()
    if len(human_df) == 0:
        raise ValueError("Chưa có dữ liệu trong data/appearance/human_audit.csv.")
    if not human_df.image_id.isin(ai_df.image_id).all():
        raise ValueError("Có ID nằm ngoài danh sách kiểm chứng.")
    for trait, labels in ap.TRAITS.items():
        if not human_df[f"{trait}_human"].isin([*labels, "unclear"]).all():
            raise ValueError(f"Nhãn người duyệt không hợp lệ: {trait}")
    verified = ai_df.merge(
        human_df[["image_id", "blind_mode", *(f"{t}_human" for t in ap.TRAITS)]],
        on="image_id", how="left", validate="one_to_one",
    )
    verified["reviewed"] = verified.image_id.isin(human_df.image_id)
    for trait, (neg, pos) in ap.TRAITS.items():
        valid = {neg, pos, "unclear"}
        hcol = f"{trait}_human"
        mask = verified[hcol].isin(valid)
        verified.loc[mask, trait] = verified.loc[mask, hcol]
        verified.drop(columns=[hcol], inplace=True)
    # Hai mô hình cùng được chấm trên nhãn rõ do người duyệt mù cung cấp.
    imgs = pd.read_csv(ap.DATA / "images.csv", usecols=["image_id", "raw_path"], keep_default_na=False)
    splits = pd.read_csv(splits_path, usecols=["image_id", "role"], keep_default_na=False)
    meta = ai_df[["image_id"]].merge(imgs, validate="one_to_one").merge(splits, validate="one_to_one")
    if not meta.image_id.equals(ai_df.image_id):
        raise ValueError("Thiếu hoặc lệch thứ tự ảnh trong phép chia.")
    encoder, _ = ap.load_encoder("cpu", models_dir)
    feats = []
    paths = meta["raw_path"].tolist()
    for start in range(0, len(paths), 32):
        batch = []
        for p in paths[start:start + 32]:
            with Image.open(ROOT / p) as im:
                batch.append(ap.prepare_image(im))
        feats.append(ap.encode(encoder, batch))
    x = ap.unit_vectors(np.concatenate(feats, axis=0))
    tr_m = meta["role"].eq("train_model").to_numpy()
    te_m = meta["role"].eq("test").to_numpy()

    rows = []
    for trait, (neg, pos) in ap.TRAITS.items():
        truth = verified[trait].to_numpy()
        te_ok = te_m & verified.blind_mode.str.lower().eq("true").to_numpy() & np.isin(truth, [neg, pos])
        for tag, table in [("AI_original", ai_df), ("Verified_human_merged", verified)]:
            y = table[trait].to_numpy()
            tr_ok = tr_m & np.isin(y, [neg, pos])
            clf = LogisticRegression(C=10, max_iter=500).fit(x[tr_ok], (y[tr_ok] == pos).astype(int))
            gt = (truth[te_ok] == pos).astype(int)
            score = None
            if len(np.unique(gt)) == 2:
                score = round(float(f1_score(gt, clf.predict(x[te_ok]), average="macro")), 4)
            rows.append(dict(
                trait=trait, label_source=tag, n_train=int(tr_ok.sum()), n_test=int(te_ok.sum()),
                test_macro_f1=score,
            ))
    cmp_df = pd.DataFrame(rows)
    verified.to_csv(VERIFIED_PATH, index=False, encoding="utf-8-sig")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmp_df.to_csv(out_dir / "verified_retrain_comparison.csv", index=False, encoding="utf-8-sig")
    print(f"Đã xuất {VERIFIED_PATH}")
    print(cmp_df.to_string(index=False))
    return cmp_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--triage", action="store_true", help="Chạy sàng lọc tự động CLIP/SigLIP2/Logistic trên 407 ảnh")
    parser.add_argument("--report", action="store_true", help="Xuất báo cáo Cohen's kappa")
    parser.add_argument("--apply", action="store_true", help="Áp dụng nhãn người duyệt và huấn luyện/chấm lại 3 đầu Logistic")
    args = parser.parse_args()
    if args.triage or (not args.report and not args.apply):
        run_auto_triage()
    if args.report:
        write_human_report()
    if args.apply:
        apply_verified_attributes()


if __name__ == "__main__":
    main()
