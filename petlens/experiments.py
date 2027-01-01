"""Thí nghiệm khoa học cho PetLens V3: giống mèo chưa gặp, ablation và độ ổn định.

Hỗ trợ chạy trên GPU (Colab T4) hoặc CPU cục bộ:
    python -X utf8 -B -m petlens.experiments --stage all --device auto
    python -X utf8 -B -m petlens.experiments --stage all --device cuda --run-dir runs/<tag> \
        --out-dir runs/<tag>/results/experiments_v3 --fig-dir runs/<tag>/figures --cache-dir /tmp/petlens_exp_cache
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.naive_bayes import BernoulliNB
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from torchvision import models

from . import appearance as ap, cat_gate as cat, clip_gate as clip, external_gate as ext, manual
from .paths import DATA_DIR, ROOT

CACHE_DIR = DATA_DIR / "cache_experiments_v3"
OUT_DIR = ROOT / "runs" / "experiments_v3"
FIG_DIR = ROOT / "docs" / "figures"

RUN_T4 = ROOT / "runs" / "gpu_70_15_15_20261231_083006_36f643"
RUN_V59 = ROOT / "runs" / "integrated_36f643"
RUN_V2 = ROOT / "runs" / "gate_external_v2"
RUN_V3 = ROOT / "runs" / "gate_external_v3"
RUN_EXT23 = ROOT / "runs" / "gate_external_36f643"
RUN_CAT = ROOT / "runs" / "gate_cat_36f643"

MULTI_SEEDS = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]
SOLVER_SEEDS = [42, 123, 2024, 2025, 777]


def _resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device_arg)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Đã yêu cầu CUDA nhưng không tìm thấy GPU khả dụng.")
    return dev


def normalize_breed(name: str) -> str:
    """Chuẩn hóa tên giống để tránh lệch hậu tố giữa các nguồn."""
    s = str(name).lower().replace(" cats", "").replace(" (cat)", "").replace("_", " ").strip()
    if s.endswith("ies"):
        return s[:-3] + "ie"
    if s.endswith("s") and not s.endswith("ss"):
        return s[:-1]
    return s


def _clip_cat_norm_set() -> set[str]:
    labels = Path(__file__).with_name("clip_labels.txt").read_text(encoding="utf-8").splitlines()
    return {normalize_breed(l[:-4]) for l in labels if l.endswith(" cat")}


def _load_tables(run_dir: Path | None = None):
    splits_src = run_dir if run_dir is not None else RUN_T4
    splits = pd.read_csv(splits_src / "splits.csv", keep_default_na=False)
    imgs = pd.read_csv(ap.DATA / "images.csv", usecols=["image_id", "raw_path", "raw_sha256"], keep_default_na=False)
    attrs = pd.read_csv(ap.DATA / "attributes.csv", keep_default_na=False)
    splits = splits.merge(imgs, on="image_id", how="left", validate="one_to_one")
    splits = splits.merge(attrs, on="image_id", how="left")

    extra = pd.read_csv(RUN_CAT / "extra.csv", keep_default_na=False)
    ext23 = pd.read_csv(RUN_EXT23 / "manifest.csv", keep_default_na=False)
    v2_man = pd.read_csv(RUN_V2 / "manifest.csv", keep_default_na=False)
    v3_man = pd.read_csv(RUN_V3 / "manifest.csv", keep_default_na=False)

    old_cats = cat.training_rows(splits_src, RUN_CAT / "extra.csv")
    old_fit = old_cats[old_cats.role != "gate_calibration"].copy()
    v2_train = v2_man[v2_man.role == "cat_fit"].copy()
    v3_train = v3_man[v3_man.role == "cat_fit"].copy()

    v2_dev = pd.concat([old_fit, v2_train], ignore_index=True)
    v2_dev["component"] = v2_dev["component"].replace("", np.nan).fillna(v2_dev["image_id"])
    v3_dev = pd.concat([old_fit, v3_train], ignore_index=True)
    v3_dev["component"] = v3_dev["component"].replace("", np.nan).fillna(v3_dev["image_id"])

    return dict(
        splits=splits,
        extra=extra,
        ext23=ext23,
        v2_dev=v2_dev.reset_index(drop=True),
        v2_audit=v2_man[v2_man.role == "external_audit"].reset_index(drop=True),
        v3_fresh=v3_man[v3_man.role == "external_audit"].reset_index(drop=True),
        v3_dev=v3_dev.reset_index(drop=True),
        prior_test=splits[splits.role == "test"].reset_index(drop=True),
        gate_fit=splits[splits.role == "gate_fit"].reset_index(drop=True),
        gate_cal=splits[splits.role == "gate_calibration"].reset_index(drop=True),
    )


def _load_heads(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: np.array(v, copy=True) for k, v in f.items()}


def _models_dir(run_dir: Path | None) -> Path:
    return (run_dir / "models") if run_dir is not None else (RUN_V3 / "models")


def _unique_gate_manifest(tables: dict) -> pd.DataFrame:
    frames = [
        tables["gate_fit"][["image_id", "raw_path", "species"]],
        tables["gate_cal"][["image_id", "raw_path", "species"]],
        tables["prior_test"][["image_id", "raw_path", "species"]],
        tables["v3_dev"][["image_id", "raw_path", "species"]],
        tables["ext23"][["image_id", "raw_path", "species"]],
        tables["v2_audit"][["image_id", "raw_path", "species"]],
        tables["v3_fresh"][["image_id", "raw_path", "species"]],
    ]
    return pd.concat(frames, ignore_index=True).drop_duplicates("image_id").reset_index(drop=True)


def _extract_resnet_paths(encoder, paths: list[str], batch_size: int = 64, label: str = "ResNet") -> np.ndarray:
    t0 = time.perf_counter()
    feats = []
    for start in range(0, len(paths), batch_size):
        imgs = []
        for p in paths[start:start + batch_size]:
            with Image.open(ROOT / p) as im:
                imgs.append(ap.prepare_image(im))
        feats.append(ap.encode(encoder, imgs))
        done = min(start + batch_size, len(paths))
        if done == len(paths) or done % (batch_size * 10) == 0:
            print(f"  [{label}] {done}/{len(paths)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return np.concatenate(feats, axis=0).astype(np.float32)


def build_gate_cache(
    *, force: bool = False, device_arg: str = "auto", run_dir: Path | None = None, cache_dir: Path = CACHE_DIR
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "gate_features.npz"
    if dest.is_file() and not force:
        print(f"Dùng lại cache gate: {dest}")
        return dest

    device = _resolve_device(device_arg)
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 4))
    tables = _load_tables(run_dir)
    manifest = _unique_gate_manifest(tables)
    print(f"Trích đặc trưng Gate ({device}) cho {len(manifest)} ảnh duy nhất...", flush=True)

    mdir = _models_dir(run_dir)
    encoder, _ = ap.load_encoder(device, mdir)
    clip_model, transform = clip.load_clip()
    clip_model = clip_model.to(device).eval()
    sig_model = cat.load_siglip().to(device).eval()

    paths = manifest["raw_path"].tolist()
    bs = 64 if device.type == "cuda" else 32
    raw_list, z_list = [], []
    t0 = time.perf_counter()
    for start in range(0, len(paths), bs):
        normal, crops = [], []
        for p in paths[start:start + bs]:
            with Image.open(ROOT / p) as im:
                normal.append(ap.prepare_image(im))
                crops.append(transform(im))
        raw_list.append(ap.encode(encoder, normal))
        z_list.append(clip.encode_clip(clip_model, crops))
        done = min(start + bs, len(paths))
        if done == len(paths) or done % (bs * 10) == 0:
            print(f"  [ResNet+CLIP] {done}/{len(paths)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    raw = np.concatenate(raw_list, axis=0).astype(np.float32)
    z = np.concatenate(z_list, axis=0).astype(np.float32)

    w_v3 = _load_heads(mdir / "appearance/heads.npz")
    top = (ap.unit_vectors(raw) @ w_v3["breed_w"] + w_v3["breed_b"]).argmax(1)
    need_sig = manifest["species"].eq("cat").to_numpy() | cat.route(top, z, w_v3)
    sig_idx = np.flatnonzero(need_sig)
    print(f"Trích đặc trưng SigLIP2 ({device}) cho {len(sig_idx)} ảnh mèo/routed...", flush=True)
    h = np.zeros((len(manifest), w_v3["cat_text"].shape[1]), dtype=np.float32)
    t1 = time.perf_counter()
    for start in range(0, len(sig_idx), bs):
        sub = sig_idx[start:start + bs]
        imgs = []
        for i in sub:
            with Image.open(ROOT / paths[i]) as im:
                imgs.append(cat.prepare_cat(im))
        h[sub] = cat.encode_cat(sig_model, imgs)
        done = min(start + bs, len(sig_idx))
        if done == len(sig_idx) or done % (bs * 10) == 0:
            print(f"  [SigLIP2] {done}/{len(sig_idx)} ({time.perf_counter() - t1:.1f}s)", flush=True)

    np.savez(dest, image_ids=manifest["image_id"].to_numpy(dtype=str), raw=raw, z=z, h=h, has_sig=need_sig)
    print(f"Đã lưu {dest} ({dest.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)
    return dest


def build_breed_cache(
    *, force: bool = False, device_arg: str = "auto", run_dir: Path | None = None, cache_dir: Path = CACHE_DIR
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    dest = cache_dir / "breed_features.npz"
    if dest.is_file() and not force:
        print(f"Dùng lại cache breed: {dest}")
        return dest

    device = _resolve_device(device_arg)
    if device.type == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 4))
    tables = _load_tables(run_dir)
    sp = tables["splits"]
    ox = sp[(sp.source == "Oxford-IIIT Pet") & (sp.role.isin(["train_model", "val_model", "test"]))].sort_values("image_id").reset_index(drop=True)
    paths = ox["raw_path"].tolist()
    bs = 128 if device.type == "cuda" else 64
    print(f"Trích đặc trưng breed ({device}) cho {len(paths)} ảnh Oxford (T4 finetuned + ImageNet V2 frozen)...", flush=True)

    t4_enc, names = ap.load_encoder(device, _models_dir(run_dir))
    raw_t4 = _extract_resnet_paths(t4_enc, paths, batch_size=bs, label="T4-finetuned")

    net = models.get_model("resnet50", weights="IMAGENET1K_V2").eval()
    frozen_enc = torch.nn.Sequential(
        net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4
    ).to(device).eval()
    raw_frozen = _extract_resnet_paths(frozen_enc, paths, batch_size=bs, label="ImageNetV2-frozen")

    np.savez(
        dest,
        image_ids=ox["image_id"].to_numpy(dtype=str),
        roles=ox["role"].to_numpy(dtype=str),
        breeds=ox["breed"].to_numpy(dtype=str),
        names=np.array(names),
        raw_t4=raw_t4,
        raw_frozen=raw_frozen,
    )
    print(f"Đã lưu {dest} ({dest.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)
    return dest


def _load_gate_cache(cache_dir: Path):
    with np.load(cache_dir / "gate_features.npz", allow_pickle=False) as f:
        ids = f["image_ids"].tolist()
        idx_map = {k: i for i, k in enumerate(ids)}
        raw, z, h, has_sig = f["raw"], f["z"], f["h"], f["has_sig"]
    return idx_map, raw, z, h, has_sig


def _slice_features(rows: pd.DataFrame, idx_map: dict, raw, z, h):
    idx = np.array([idx_map[i] for i in rows["image_id"]], dtype=int)
    return raw[idx], z[idx], h[idx]


def _score_model(rows: pd.DataFrame, raw, z, h, heads: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if "clip_text" not in heads:
        probs, score, acc, _ = ap.predict_batch(raw, heads)
        return probs, score, acc
    if "cat_threshold" not in heads:
        probs, score, acc, _ = ap.predict_batch(raw, heads, z)
        return probs, score, acc
    top = (ap.unit_vectors(raw) @ heads["breed_w"] + heads["breed_b"]).argmax(1)
    rt = cat.route(top, z, heads)
    probs, score, acc, _ = ap.predict_batch(raw, heads, z, h[rt] if rt.any() else None)
    return probs, score, acc


def _load_model_suite(run_dir: Path | None, tables: dict, idx_map: dict, raw, z, h):
    """Nạp trọn bộ 5 mốc mô hình; tự chủ hoàn toàn khi run_dir được truyền vào."""
    if run_dir is not None:
        w_t4 = _load_heads(run_dir / "models/appearance/base_heads.npz")
        w_v59 = _load_heads(run_dir / "models/appearance/v59_heads.npz")
        w_v3 = _load_heads(run_dir / "models/appearance/heads.npz")
        w_clip = {k: np.array(v, copy=True) for k, v in w_v3.items() if not k.startswith("cat_")}
        # Tái tạo nhanh mốc V2 (margin-only) từ 450 + 208 ảnh v2_dev trên cache (<0.5s)
        v2_dev = tables["v2_dev"]
        v2_r, v2_z, v2_h = _slice_features(v2_dev, idx_map, raw, z, h)
        with threadpool_limits(2):
            w_v2, _ = ext.fit(v2_dev, v2_r, v2_z, v2_h, w_v59)
    else:
        w_t4 = _load_heads(RUN_T4 / "models/appearance/heads.npz")
        w_clip = _load_heads(ROOT / "runs/gate_clip_36f643/models/appearance/heads.npz")
        w_v59 = _load_heads(RUN_V59 / "models/appearance/heads.npz")
        w_v2 = _load_heads(RUN_V2 / "models/appearance/heads.npz")
        w_v3 = _load_heads(RUN_V3 / "models/appearance/heads.npz")
    return w_t4, w_clip, w_v59, w_v2, w_v3


def _build_cat_features(old_score, z, h, base_heads, mode: str):
    if mode == "full_v3":
        x = cat.margin_features(old_score, z, h, base_heads)
        vecs = np.column_stack([z, h])
    elif mode == "no_clip":
        b = h @ base_heads["cat_text"].T
        m_all = b[:, :12].max(1) - b[:, 12:].max(1)
        m_no6 = b[:, :12].max(1) - b[:, 12:-6].max(1)
        x = np.column_stack([m_all, m_no6, b[:, :12].max(1), b[:, 12:].max(1)])
        vecs = h
    elif mode == "no_siglip":
        a = z @ base_heads["clip_text"][base_heads["cat_labels"]].T
        m_all = a[:, :12].max(1) - a[:, 12:].max(1)
        m_no6 = a[:, :12].max(1) - a[:, 12:-6].max(1)
        x = np.column_stack([m_all, m_no6, old_score, a[:, :12].max(1), a[:, 12:].max(1)])
        vecs = z
    elif mode == "margin_only":
        x = cat.margin_features(old_score, z, h, base_heads)
        vecs = None
    elif mode == "visual_only":
        x = np.empty((len(old_score), 0), dtype=float)
        vecs = np.column_stack([z, h])
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return x, vecs


def _fit_predict_variant(
    x_tr, v_tr, y_tr, ext_tr, x_va, v_va,
    *, c: float = 1.0, strength: float = 2.0, share: float | None = 0.35, classifier: str = "logreg"
) -> np.ndarray:
    if share is None:
        sw = np.where(y_tr, len(y_tr) / (2 * y_tr.sum()), len(y_tr) / (2 * (~y_tr).sum()))
    else:
        sw = ext._sample_weights(y_tr, ext_tr, share)

    parts_tr, parts_va = [], []
    if x_tr.shape[1] > 0:
        sc = StandardScaler().fit(x_tr)
        parts_tr.append(sc.transform(x_tr))
        parts_va.append(sc.transform(x_va))
    if v_tr is not None and strength > 0:
        center = v_tr.mean(0)
        parts_tr.append(strength * ap.unit_vectors(v_tr - center))
        parts_va.append(strength * ap.unit_vectors(v_va - center))
    f_tr = np.column_stack(parts_tr)
    f_va = np.column_stack(parts_va)

    if classifier == "logreg":
        m = LogisticRegression(C=c, max_iter=1000).fit(f_tr, y_tr, sample_weight=sw)
        return m.decision_function(f_va)
    if classifier == "pca64_logreg":
        k = min(64, f_tr.shape[1], f_tr.shape[0] - 1)
        pca = PCA(n_components=k, random_state=42).fit(f_tr)
        m = LogisticRegression(C=c, max_iter=1000).fit(pca.transform(f_tr), y_tr, sample_weight=sw)
        return m.decision_function(pca.transform(f_va))
    if classifier == "tree":
        m = DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=42).fit(f_tr, y_tr, sample_weight=sw)
        p = np.clip(m.predict_proba(f_va)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    if classifier == "bernoulli_nb":
        m = BernoulliNB(binarize=0.0).fit(f_tr, y_tr, sample_weight=sw)
        p = np.clip(m.predict_proba(f_va)[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    raise ValueError(f"Unknown classifier: {classifier}")


def _eval_custom_gate(rows, raw, z, h, base_heads, fit_state: dict) -> np.ndarray:
    clip_only = {k: v for k, v in base_heads.items() if not k.startswith("cat_")}
    probs, old_score, base_acc, _ = ap.predict_batch(raw, clip_only, z)
    use = cat.route(probs.argmax(1), z, base_heads)
    if not use.any():
        return base_acc
    x, vecs = _build_cat_features(old_score[use], z[use], h[use], base_heads, fit_state["mode"])
    parts = []
    if x.shape[1] > 0:
        parts.append(fit_state["scaler"].transform(x))
    if vecs is not None and fit_state["strength"] > 0:
        parts.append(fit_state["strength"] * ap.unit_vectors(vecs - fit_state["center"]))
    feats = np.column_stack(parts)
    if fit_state["pca"] is not None:
        feats = fit_state["pca"].transform(feats)
    clf = fit_state["clf"]
    if hasattr(clf, "decision_function"):
        scores = clf.decision_function(feats)
    else:
        p = np.clip(clf.predict_proba(feats)[:, 1], 1e-6, 1 - 1e-6)
        scores = np.log(p / (1 - p))
    out = base_acc.copy()
    out[use] = scores >= fit_state["threshold"]
    return out


def _fit_full_custom(rows, raw, z, h, base_heads, *, mode, c, strength, share, classifier, threshold):
    clip_only = {k: v for k, v in base_heads.items() if not k.startswith("cat_")}
    _, old_score, _, _ = ap.predict_batch(raw, clip_only, z)
    known = rows.scope.eq("known").to_numpy()
    ext_m = rows.source.ne("Oxford-IIIT Pet").to_numpy()
    x, vecs = _build_cat_features(old_score, z, h, base_heads, mode)
    sw = np.where(known, len(known) / (2 * known.sum()), len(known) / (2 * (~known).sum())) if share is None else ext._sample_weights(known, ext_m, share)
    parts = []
    scaler = None
    if x.shape[1] > 0:
        scaler = StandardScaler().fit(x)
        parts.append(scaler.transform(x))
    center = None
    if vecs is not None and strength > 0:
        center = vecs.mean(0)
        parts.append(strength * ap.unit_vectors(vecs - center))
    feats = np.column_stack(parts)
    pca = None
    if classifier == "pca64_logreg":
        k = min(64, feats.shape[1], feats.shape[0] - 1)
        pca = PCA(n_components=k, random_state=42).fit(feats)
        clf = LogisticRegression(C=c, max_iter=1000).fit(pca.transform(feats), known, sample_weight=sw)
    elif classifier == "logreg":
        clf = LogisticRegression(C=c, max_iter=1000).fit(feats, known, sample_weight=sw)
    elif classifier == "tree":
        clf = DecisionTreeClassifier(max_depth=5, min_samples_leaf=5, random_state=42).fit(feats, known, sample_weight=sw)
    elif classifier == "bernoulli_nb":
        clf = BernoulliNB(binarize=0.0).fit(feats, known, sample_weight=sw)
    else:
        raise ValueError(classifier)
    return dict(mode=mode, strength=strength, scaler=scaler, center=center, pca=pca, clf=clf, threshold=threshold)


def run_unseen_breeds(*, run_dir: Path | None = None, out_dir: Path = OUT_DIR, fig_dir: Path = FIG_DIR, cache_dir: Path = CACHE_DIR):
    out = out_dir / "unseen_breeds"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    tables = _load_tables(run_dir)
    idx_map, raw, z, h, _ = _load_gate_cache(cache_dir)
    w_t4, w_clip, w_v59, w_v2, w_v3 = _load_model_suite(run_dir, tables, idx_map, raw, z, h)
    models_map = [
        ("T4_Base_Logistic", w_t4),
        ("T4_CLIP", w_clip),
        ("V5.9_Integrated", w_v59),
        ("V2_MarginOnly", w_v2),
        ("V3_MarginVisual", w_v3),
    ]

    dev = tables["v3_dev"].copy()
    dev["norm_breed"] = dev["breed"].map(normalize_breed)
    dev_raw, dev_z, dev_h = _slice_features(dev, idx_map, raw, z, h)
    clip_only = {k: v for k, v in w_v3.items() if not k.startswith("cat_")}
    probs, old_score, clip_acc, _ = ap.predict_batch(dev_raw, clip_only, dev_z)
    use = cat.route(probs.argmax(1), dev_z, w_v3)
    known = dev.scope.eq("known").to_numpy()
    ext_m = dev.source.ne("Oxford-IIIT Pet").to_numpy()

    lbo_folds = list(GroupKFold(n_splits=5).split(dev, groups=dev["norm_breed"]))
    sgk_folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
        dev, dev["source"] + "|" + dev["scope"], dev["component"]
    ))
    for tr, va in lbo_folds:
        assert not (set(dev.iloc[tr]["norm_breed"]) & set(dev.iloc[va]["norm_breed"]))

    lbo_rows = []
    with threadpool_limits(2):
        lbo_rows.append(dict(
            cv_scheme="Fixed_CLIP_Baseline",
            method="T4_CLIP",
            oof_known_accept=round(float(clip_acc[known].mean()), 4),
            oof_unknown_reject=round(float((~clip_acc[~known]).mean()), 4),
            oof_ext_known_accept=round(float(clip_acc[ext_m & known].mean()), 4),
            oof_ext_unknown_reject=round(float((~clip_acc[ext_m & ~known]).mean()), 4),
            oof_roc_auc_ext=round(float(roc_auc_score(known[ext_m], old_score[ext_m])), 4),
            threshold=round(float(w_v3["clip_thresholds"][w_v3["cat_labels"][:len(w_v3["names"])]][0]), 6),
        ))
        for scheme_name, folds in [("StratifiedGroupKFold_component", sgk_folds), ("LeaveBreedsOut_norm_breed", lbo_folds)]:
            for method_name, mode, c_val, strength in [
                ("V2_MarginOnly_C0.1", "margin_only", 0.1, 0.0),
                ("V3_MarginVisual_C1_s2", "full_v3", 1.0, 2.0),
                ("VisualOnly_C1_s2", "visual_only", 1.0, 2.0),
            ]:
                x_all, v_all = _build_cat_features(old_score, dev_z, dev_h, w_v3, mode)
                oof = np.empty(len(dev))
                for tr, va in folds:
                    v_tr = None if v_all is None else v_all[tr]
                    v_va = None if v_all is None else v_all[va]
                    oof[va] = _fit_predict_variant(
                        x_all[tr], v_tr, known[tr], ext_m[tr], x_all[va], v_va,
                        c=c_val, strength=strength, share=0.35, classifier="logreg",
                    )
                cut, (ea, er), (oa, orj) = ext._choose(oof, ext_m, use, clip_acc, known)
                lbo_rows.append(dict(
                    cv_scheme=scheme_name,
                    method=method_name,
                    oof_known_accept=round(oa, 4),
                    oof_unknown_reject=round(orj, 4),
                    oof_ext_known_accept=round(ea, 4),
                    oof_ext_unknown_reject=round(er, 4),
                    oof_roc_auc_ext=round(float(roc_auc_score(known[ext_m], oof[ext_m])), 4),
                    threshold=round(float(cut), 6),
                ))
    lbo_df = pd.DataFrame(lbo_rows)
    lbo_df.to_csv(out / "lbo_cv.csv", index=False)

    train_unk = {normalize_breed(b) for b in dev.loc[dev.scope == "unknown_breed", "breed"]}
    clip_cats = _clip_cat_norm_set()
    held_all = pd.concat([
        tables["prior_test"].assign(dataset="prior_test"),
        tables["ext23"].assign(dataset="ext23"),
        tables["v2_audit"].assign(dataset="v2_audit"),
        tables["v3_fresh"].assign(dataset="v3_fresh"),
    ], ignore_index=True)
    held_unk = held_all[(held_all.species == "cat") & (held_all.scope == "unknown_breed")].drop_duplicates("image_id").copy()
    held_unk["norm_breed"] = held_unk["breed"].map(normalize_breed)

    def _tier(b):
        if b in train_unk:
            return "T1_seen_in_v3_fit"
        return "T2_unseen_in_clip_labels" if b in clip_cats else "T3_unseen_not_in_clip_labels"

    held_unk["tier"] = held_unk["norm_breed"].map(_tier)
    hu_raw, hu_z, hu_h = _slice_features(held_unk, idx_map, raw, z, h)

    cal_unk = tables["gate_cal"][(tables["gate_cal"].species == "cat") & (tables["gate_cal"].scope == "unknown_breed")].copy()
    cal_unk["norm_breed"] = cal_unk["breed"].map(normalize_breed)
    cal_unk = cal_unk[~cal_unk["norm_breed"].isin(train_unk)].reset_index(drop=True)
    cu_raw, cu_z, cu_h = _slice_features(cal_unk, idx_map, raw, z, h)

    strata_rows, breed_rows = [], []
    for m_name, heads in models_map:
        _, _, acc_hu = _score_model(held_unk, hu_raw, hu_z, hu_h, heads)
        held_unk[f"rej_{m_name}"] = ~acc_hu
        for t_name in ("T1_seen_in_v3_fit", "T2_unseen_in_clip_labels", "T3_unseen_not_in_clip_labels"):
            sub = held_unk[held_unk.tier == t_name]
            rej = int(sub[f"rej_{m_name}"].sum())
            strata_rows.append(dict(
                tier=t_name, model=m_name, n=len(sub), n_breeds=int(sub["norm_breed"].nunique()),
                rejected=rej, reject_rate=round(rej / len(sub), 4) if len(sub) else np.nan,
            ))
        sub_u = held_unk[held_unk.tier.isin(["T2_unseen_in_clip_labels", "T3_unseen_not_in_clip_labels"])]
        rej_u = int(sub_u[f"rej_{m_name}"].sum())
        strata_rows.append(dict(
            tier="T2_plus_T3_all_unseen", model=m_name, n=len(sub_u), n_breeds=int(sub_u["norm_breed"].nunique()),
            rejected=rej_u, reject_rate=round(rej_u / len(sub_u), 4) if len(sub_u) else np.nan,
        ))
        _, _, acc_cu = _score_model(cal_unk, cu_raw, cu_z, cu_h, heads)
        strata_rows.append(dict(
            tier="NOTE_gate_cal_unseen_not_blind", model=m_name, n=len(cal_unk),
            n_breeds=int(cal_unk["norm_breed"].nunique()),
            rejected=int((~acc_cu).sum()), reject_rate=round(float((~acc_cu).mean()), 4),
        ))

    for (tier, nb), grp in held_unk.groupby(["tier", "norm_breed"]):
        row = dict(tier=tier, breed=nb, n=len(grp), datasets=",".join(sorted(grp["dataset"].unique())))
        for m_name, _ in models_map:
            r = int(grp[f"rej_{m_name}"].sum())
            row[f"{m_name}_rej"] = r
            row[f"{m_name}_rate"] = round(r / len(grp), 4)
        breed_rows.append(row)

    strata_df = pd.DataFrame(strata_rows)
    breed_df = pd.DataFrame(breed_rows).sort_values(["tier", "breed"])
    strata_df.to_csv(out / "strata_summary.csv", index=False)
    breed_df.to_csv(out / "by_breed.csv", index=False)
    held_unk.to_csv(out / "predictions_by_image.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    ax = axes[0]
    tiers = [
        ("T1_seen_in_v3_fit", "T1 · Đã học V3\n(n=160)"),
        ("T2_unseen_in_clip_labels", "T2 · Chưa học,\ncó CLIP label (n=25)"),
        ("T3_unseen_not_in_clip_labels", "T3 · Zero-shot\nngoài CLIP (n=16)"),
    ]
    x = np.arange(len(tiers))
    m_keys = [
        ("T4_Base_Logistic", "T4 Base", "#94a3b8"),
        ("T4_CLIP", "T4 + CLIP", "#f59e0b"),
        ("V5.9_Integrated", "V5.9", "#10b981"),
        ("V2_MarginOnly", "V2", "#6366f1"),
        ("V3_MarginVisual", "V3", "#2563eb"),
    ]
    w = 0.16
    for i, (mk, ml, clr) in enumerate(m_keys):
        vals = [strata_df[(strata_df.tier == tk) & (strata_df.model == mk)]["reject_rate"].iloc[0] * 100 for tk, _ in tiers]
        bars = ax.bar(x + (i - 2) * w, vals, w, label=ml, color=clr)
        if mk == "V3_MarginVisual":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.axhline(90, ls="--", color="#ef4444", lw=1)
    ax.set_xticks(x); ax.set_xticklabels([tl for _, tl in tiers], fontsize=8.5)
    ax.set_ylim(0, 114); ax.set_ylabel("Tỷ lệ từ chối giống lạ (%)")
    ax.set_title("Khả năng từ chối theo 3 tầng độ lạ (held-out)")
    ax.legend(loc="lower left", fontsize=7.5, ncol=2)

    ax = axes[1]
    methods = [("V2_MarginOnly_C0.1", "V2\n(margin)"), ("V3_MarginVisual_C1_s2", "V3\n(margin+visual)"), ("VisualOnly_C1_s2", "Chỉ vector\nảnh")]
    x2 = np.arange(len(methods))
    w2 = 0.34
    for i, (sc, lbl, clr) in enumerate([
        ("StratifiedGroupKFold_component", "SGK theo nhóm ảnh (có thấy giống)", "#93c5fd"),
        ("LeaveBreedsOut_norm_breed", "Leave-Breeds-Out (100% giống lạ)", "#1d4ed8"),
    ]):
        vals = [lbo_df[(lbo_df.cv_scheme == sc) & (lbo_df.method == m)]["oof_ext_unknown_reject"].iloc[0] * 100 for m, _ in methods]
        for b, v in zip(ax.bar(x2 + (i - 0.5) * w2, vals, w2, label=lbl, color=clr), vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.axhline(90, ls="--", color="#ef4444", lw=1)
    ax.set_xticks(x2); ax.set_xticklabels([ml for _, ml in methods], fontsize=8.5)
    ax.set_ylim(0, 114); ax.set_ylabel("OOF từ chối giống lạ ngoài Oxford (%)")
    ax.set_title("Leave-Breeds-Out CV vs StratifiedGroupKFold (n=772)")
    ax.legend(loc="lower right", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(fig_dir / "29_unseen_cat_breeds.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[unseen] Đã lưu {out} và {fig_dir / '29_unseen_cat_breeds.png'}", flush=True)


def run_ablation(*, run_dir: Path | None = None, out_dir: Path = OUT_DIR, fig_dir: Path = FIG_DIR, cache_dir: Path = CACHE_DIR):
    out = out_dir / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    tables = _load_tables(run_dir)
    idx_map, raw, z, h, _ = _load_gate_cache(cache_dir)
    w_t4, w_clip, _, _, w_v3 = _load_model_suite(run_dir, tables, idx_map, raw, z, h)

    test_df = tables["prior_test"]
    ext_df = pd.concat([tables["v2_audit"], tables["v3_fresh"]], ignore_index=True)
    held_all = pd.concat([test_df, tables["ext23"], ext_df], ignore_index=True)
    dev = tables["v3_dev"]
    train_unk = {normalize_breed(b) for b in dev.loc[dev.scope == "unknown_breed", "breed"]}
    unseen_df = held_all[(held_all.species == "cat") & (held_all.scope == "unknown_breed")].drop_duplicates("image_id").copy()
    unseen_df = unseen_df[~unseen_df["breed"].map(normalize_breed).isin(train_unk)].reset_index(drop=True)

    t_raw, t_z, t_h = _slice_features(test_df, idx_map, raw, z, h)
    e_raw, e_z, e_h = _slice_features(ext_df, idx_map, raw, z, h)
    u_raw, u_z, u_h = _slice_features(unseen_df, idx_map, raw, z, h)
    d_raw, d_z, d_h = _slice_features(dev, idx_map, raw, z, h)

    def _summarize(name: str, acc_t, acc_e, acc_u, extra_info: dict | None = None):
        tk, tu = test_df.scope.eq("known").to_numpy(), test_df.scope.eq("unknown_breed").to_numpy()
        ek, eu = ext_df.scope.eq("known").to_numpy(), ext_df.scope.eq("unknown_breed").to_numpy()
        row = dict(
            variant=name,
            test_known_accept=round(float(acc_t[tk].mean()), 4),
            test_unknown_reject=round(float((~acc_t[tu]).mean()), 4),
            ext324_known_accept=round(float(acc_e[ek].mean()), 4),
            ext324_unknown_reject=round(float((~acc_e[eu]).mean()), 4),
            unseen41_reject=round(float((~acc_u).mean()), 4),
            unseen41_rejected_n=int((~acc_u).sum()),
        )
        if extra_info:
            row.update(extra_info)
        return row

    sm_thr = float(w_t4["softmax_threshold"])
    def _sm_acc(r):
        return ap.softmax(ap.unit_vectors(r) @ w_t4["breed_w"] + w_t4["breed_b"]).max(1) >= sm_thr

    prog_rows = [
        _summarize("A0_MaxSoftmax", _sm_acc(t_raw), _sm_acc(e_raw), _sm_acc(u_raw)),
        _summarize("A1_ResNet_Logistic", _score_model(test_df, t_raw, t_z, t_h, w_t4)[2], _score_model(ext_df, e_raw, e_z, e_h, w_t4)[2], _score_model(unseen_df, u_raw, u_z, u_h, w_t4)[2]),
        _summarize("A2_ResNet_CLIP", _score_model(test_df, t_raw, t_z, t_h, w_clip)[2], _score_model(ext_df, e_raw, e_z, e_h, w_clip)[2], _score_model(unseen_df, u_raw, u_z, u_h, w_clip)[2]),
    ]

    clip_only = {k: v for k, v in w_v3.items() if not k.startswith("cat_")}
    probs_d, old_d, clip_acc_d, _ = ap.predict_batch(d_raw, clip_only, d_z)
    use_d = cat.route(probs_d.argmax(1), d_z, w_v3)
    known_d = dev.scope.eq("known").to_numpy()
    ext_d = dev.source.ne("Oxford-IIIT Pet").to_numpy()
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(
        dev, dev["source"] + "|" + dev["scope"], dev["component"]
    ))

    configs = [
        ("V3_Full_LogReg", dict(mode="full_v3", c=1.0, strength=2.0, share=0.35, classifier="logreg")),
        ("Drop_CLIP_in_CatGate", dict(mode="no_clip", c=1.0, strength=2.0, share=0.35, classifier="logreg")),
        ("Drop_SigLIP2_in_CatGate", dict(mode="no_siglip", c=1.0, strength=2.0, share=0.35, classifier="logreg")),
        ("Drop_VisualVectors_MarginOnly", dict(mode="margin_only", c=1.0, strength=0.0, share=0.35, classifier="logreg")),
        ("Drop_Margins_VisualOnly", dict(mode="visual_only", c=1.0, strength=2.0, share=0.35, classifier="logreg")),
        ("Drop_SourceWeighting_Uniform", dict(mode="full_v3", c=1.0, strength=2.0, share=None, classifier="logreg")),
        ("Swap_PCA64_LogReg", dict(mode="full_v3", c=1.0, strength=2.0, share=0.35, classifier="pca64_logreg")),
        ("Swap_DecisionTree_d5", dict(mode="full_v3", c=1.0, strength=2.0, share=0.35, classifier="tree")),
        ("Swap_BernoulliNB", dict(mode="full_v3", c=1.0, strength=2.0, share=0.35, classifier="bernoulli_nb")),
    ]
    sf_rows = []
    with threadpool_limits(2):
        for v_name, cfg in configs:
            x_all, v_all = _build_cat_features(old_d, d_z, d_h, w_v3, cfg["mode"])
            oof = np.empty(len(dev))
            for tr, va in folds:
                v_tr = None if v_all is None else v_all[tr]
                v_va = None if v_all is None else v_all[va]
                oof[va] = _fit_predict_variant(
                    x_all[tr], v_tr, known_d[tr], ext_d[tr], x_all[va], v_va,
                    c=cfg["c"], strength=cfg["strength"], share=cfg["share"], classifier=cfg["classifier"],
                )
            cut, (ea, er), (oa, orj) = ext._choose(oof, ext_d, use_d, clip_acc_d, known_d)
            state = _fit_full_custom(dev, d_raw, d_z, d_h, w_v3, threshold=cut, **cfg)
            acc_t = _eval_custom_gate(test_df, t_raw, t_z, t_h, w_v3, state)
            acc_e = _eval_custom_gate(ext_df, e_raw, e_z, e_h, w_v3, state)
            acc_u = _eval_custom_gate(unseen_df, u_raw, u_z, u_h, w_v3, state)
            sf_rows.append(_summarize(v_name, acc_t, acc_e, acc_u, dict(
                oof_ext_known=round(ea, 4), oof_ext_reject=round(er, 4),
                oof_overall_known=round(oa, 4), oof_overall_reject=round(orj, 4),
                threshold=round(float(cut), 6),
            )))
            if v_name == "Drop_VisualVectors_MarginOnly":
                prog_rows.append(_summarize("A3_CatGate_MarginOnly", acc_t, acc_e, acc_u))
            elif v_name == "Drop_Margins_VisualOnly":
                prog_rows.append(_summarize("A4_CatGate_VisualOnly", acc_t, acc_e, acc_u))
            elif v_name == "V3_Full_LogReg":
                prog_rows.append(_summarize(
                    "A5_Full_V3_Exported",
                    _score_model(test_df, t_raw, t_z, t_h, w_v3)[2],
                    _score_model(ext_df, e_raw, e_z, e_h, w_v3)[2],
                    _score_model(unseen_df, u_raw, u_z, u_h, w_v3)[2],
                ))

    prog_order = [
        "A0_MaxSoftmax", "A1_ResNet_Logistic", "A2_ResNet_CLIP",
        "A3_CatGate_MarginOnly", "A4_CatGate_VisualOnly", "A5_Full_V3_Exported",
    ]
    gate_abl_df = pd.DataFrame(prog_rows).set_index("variant").loc[prog_order].reset_index()
    sf_abl_df = pd.DataFrame(sf_rows)
    gate_abl_df.to_csv(out / "gate_ablation.csv", index=False)
    sf_abl_df.to_csv(out / "single_factor_ablation.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))
    ax = axes[0]
    labels_p = ["A0\nSoftmax", "A1\nResNet", "A2\n+CLIP", "A3\n+Margin", "A4\n+Visual", "A5\nFull V3"]
    xp = np.arange(len(labels_p))
    wp = 0.25
    for i, (col, lbl, clr) in enumerate([
        ("test_known_accept", "Test cũ quen", "#2563eb"),
        ("ext324_known_accept", "324 ngoài quen", "#0ea5e9"),
        ("ext324_unknown_reject", "324 ngoài lạ", "#16a34a"),
    ]):
        ax.bar(xp + (i - 1) * wp, gate_abl_df[col].to_numpy() * 100, wp, label=lbl, color=clr)
    ax.axhline(90, ls="--", color="#ef4444", lw=1)
    ax.set_xticks(xp); ax.set_xticklabels(labels_p, fontsize=8.5)
    ax.set_ylim(40, 108); ax.set_ylabel("Tỷ lệ (%)")
    ax.set_title("Ablation lũy tiến theo kiến trúc Gate")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.92)

    ax = axes[1]
    short_names = [
        "V3 đầy đủ", "− CLIP (mèo)", "− SigLIP2 (mèo)", "− Vector ảnh",
        "− Điểm margin", "− Trọng số nguồn", "PCA-64 + LR", "Cây QĐ (d=5)", "Bernoulli NB"
    ]
    ys = np.arange(len(sf_abl_df))[::-1]
    ax.barh(ys + 0.18, sf_abl_df["ext324_known_accept"] * 100, 0.34, label="324 ngoài · Nhận quen", color="#2563eb")
    ax.barh(ys - 0.18, sf_abl_df["ext324_unknown_reject"] * 100, 0.34, label="324 ngoài · Loại lạ", color="#16a34a")
    ax.axvline(90, ls="--", color="#ef4444", lw=1)
    ax.set_yticks(ys); ax.set_yticklabels(short_names, fontsize=8.5)
    ax.set_xlim(40, 108); ax.set_xlabel("Tỷ lệ (%)")
    ax.set_title("Loại bỏ 1 yếu tố trên cùng 772 ảnh & 5 fold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8, frameon=True)
    plt.tight_layout()
    plt.savefig(fig_dir / "30_ablation_gate.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    with np.load(cache_dir / "breed_features.npz", allow_pickle=False) as f:
        b_ids, b_roles, b_breeds = f["image_ids"], f["roles"], f["breeds"]
        b_names, raw_t4, raw_fr = f["names"].tolist(), f["raw_t4"], f["raw_frozen"]
    tr_m, va_m, te_m = b_roles == "train_model", b_roles == "val_model", b_roles == "test"
    y_all = np.array([b_names.index(b) for b in b_breeds], dtype=int)
    attrs = pd.read_csv(ap.DATA / "attributes.csv", keep_default_na=False)
    attr_df = pd.DataFrame({"image_id": b_ids, "role": b_roles, "breed": b_breeds}).merge(attrs, on="image_id", how="left")

    bt_rows = []
    with threadpool_limits(2):
        for enc_name, mat in [("ResNet50_FineTuned_T4", ap.unit_vectors(raw_t4)), ("ResNet50_Frozen_ImageNetV2", ap.unit_vectors(raw_fr))]:
            clf = LogisticRegression(C=10, max_iter=500).fit(mat[tr_m], y_all[tr_m])
            p_va, p_te = clf.predict_proba(mat[va_m]), clf.predict_proba(mat[te_m])
            bt_rows.append(dict(
                experiment="encoder", variant=enc_name, C=10, l2_norm=True,
                val_log_loss=round(float(log_loss(y_all[va_m], p_va, labels=list(range(37)))), 5),
                val_top1=round(float(accuracy_score(y_all[va_m], p_va.argmax(1))), 4),
                test_top1=round(float(accuracy_score(y_all[te_m], p_te.argmax(1))), 4),
                test_macro_f1=round(float(f1_score(y_all[te_m], p_te.argmax(1), average="macro")), 4),
            ))
        for norm_flag, label in [(True, "L2_Normalized"), (False, "Raw_Unnormalized_GAP")]:
            mat = ap.unit_vectors(raw_t4) if norm_flag else raw_t4
            clf = LogisticRegression(C=10, max_iter=500).fit(mat[tr_m], y_all[tr_m])
            p_va, p_te = clf.predict_proba(mat[va_m]), clf.predict_proba(mat[te_m])
            bt_rows.append(dict(
                experiment="l2_norm", variant=label, C=10, l2_norm=norm_flag,
                val_log_loss=round(float(log_loss(y_all[va_m], p_va, labels=list(range(37)))), 5),
                val_top1=round(float(accuracy_score(y_all[va_m], p_va.argmax(1))), 4),
                test_top1=round(float(accuracy_score(y_all[te_m], p_te.argmax(1))), 4),
                test_macro_f1=round(float(f1_score(y_all[te_m], p_te.argmax(1), average="macro")), 4),
            ))
        mat_t4 = ap.unit_vectors(raw_t4)
        for c_val in (0.1, 1, 10, 100, 1000):
            clf = LogisticRegression(C=c_val, max_iter=500).fit(mat_t4[tr_m], y_all[tr_m])
            p_va, p_te = clf.predict_proba(mat_t4[va_m]), clf.predict_proba(mat_t4[te_m])
            bt_rows.append(dict(
                experiment="C_grid", variant=f"Softmax_C={c_val}", C=c_val, l2_norm=True,
                val_log_loss=round(float(log_loss(y_all[va_m], p_va, labels=list(range(37)))), 5),
                val_top1=round(float(accuracy_score(y_all[va_m], p_va.argmax(1))), 4),
                test_top1=round(float(accuracy_score(y_all[te_m], p_te.argmax(1))), 4),
                test_macro_f1=round(float(f1_score(y_all[te_m], p_te.argmax(1), average="macro")), 4),
            ))

        pred_te_idx = (mat_t4[te_m] @ w_v3["breed_w"] + w_v3["breed_b"]).argmax(1)
        te_attr = attr_df[te_m].reset_index(drop=True)
        te_attr["pred_breed"] = [b_names[i] for i in pred_te_idx]
        tr_attr = attr_df[tr_m].reset_index(drop=True)
        for trait, (neg_lbl, pos_lbl) in ap.TRAITS.items():
            valid_tr = tr_attr[trait].isin([neg_lbl, pos_lbl]).to_numpy()
            valid_te = te_attr[trait].isin([neg_lbl, pos_lbl]).to_numpy()
            y_t_tr = (tr_attr.loc[valid_tr, trait] == pos_lbl).astype(int).to_numpy()
            y_t_te = (te_attr.loc[valid_te, trait] == pos_lbl).astype(int).to_numpy()
            maj = tr_attr.loc[valid_tr].groupby("breed")[trait].agg(lambda s: 1 if (s == pos_lbl).mean() >= 0.5 else 0).to_dict()
            global_maj = int(y_t_tr.mean() >= 0.5)
            lookup_pred = np.array([maj.get(b, global_maj) for b in te_attr.loc[valid_te, "pred_breed"]])
            bt_rows.append(dict(
                experiment=f"trait_{trait}", variant="Breed_Lookup", C=None, l2_norm=None,
                val_log_loss=None, val_top1=None,
                test_top1=round(float(accuracy_score(y_t_te, lookup_pred)), 4),
                test_macro_f1=round(float(f1_score(y_t_te, lookup_pred, average="macro")), 4),
            ))
            for v_tag, m_full, norm_f in [
                ("Frozen_ImageNetV2_L2", ap.unit_vectors(raw_fr), True),
                ("FineTuned_T4_Raw", raw_t4, False),
                ("FineTuned_T4_L2_raw0.50", mat_t4, True),
            ]:
                tm = LogisticRegression(C=10, max_iter=500).fit(m_full[tr_m][valid_tr], y_t_tr)
                preds = (tm.predict_proba(m_full[te_m][valid_te])[:, 1] >= 0.5).astype(int)
                bt_rows.append(dict(
                    experiment=f"trait_{trait}", variant=v_tag, C=10, l2_norm=norm_f,
                    val_log_loss=None, val_top1=None,
                    test_top1=round(float(accuracy_score(y_t_te, preds)), 4),
                    test_macro_f1=round(float(f1_score(y_t_te, preds, average="macro")), 4),
                ))
            p_v3 = manual.sigmoid(mat_t4[te_m][valid_te] @ w_v3[trait + "_w"] + w_v3[trait + "_b"])
            thr = float(w_v3[trait + "_threshold"])
            conf = np.maximum(p_v3, 1 - p_v3) >= thr
            bt_rows.append(dict(
                experiment=f"trait_{trait}", variant=f"FineTuned_T4_L2_thr{thr:.2f}_clear", C=10, l2_norm=True,
                val_log_loss=None, val_top1=None,
                test_top1=round(float(accuracy_score(y_t_te[conf], (p_v3[conf] >= 0.5).astype(int))), 4),
                test_macro_f1=round(float(f1_score(y_t_te[conf], (p_v3[conf] >= 0.5).astype(int), average="macro")), 4),
            ))

    bt_df = pd.DataFrame(bt_rows)
    bt_df.to_csv(out / "breed_trait_ablation.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3))
    ax = axes[0]
    labels1 = ["T4\n+ L2", "ImageNet V2\nđóng băng", "T4 không\nchuẩn hóa L2"]
    vals1 = [
        bt_df[(bt_df.experiment == "encoder") & (bt_df.variant == "ResNet50_FineTuned_T4")]["test_top1"].iloc[0] * 100,
        bt_df[(bt_df.experiment == "encoder") & (bt_df.variant == "ResNet50_Frozen_ImageNetV2")]["test_top1"].iloc[0] * 100,
        bt_df[(bt_df.experiment == "l2_norm") & (bt_df.variant == "Raw_Unnormalized_GAP")]["test_top1"].iloc[0] * 100,
    ]
    bars = ax.bar(labels1, vals1, color=["#2563eb", "#94a3b8", "#f59e0b"], width=0.58)
    for b, v in zip(bars, vals1):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(min(vals1) - 10, 102); ax.set_ylabel("Oxford Test Top-1 (%)")
    ax.set_title("Encoder & chuẩn hóa L2 (C=10)")

    ax = axes[1]
    cg = bt_df[bt_df.experiment == "C_grid"].copy()
    xc = np.arange(len(cg))
    ax.plot(xc, cg["val_log_loss"], marker="o", color="#ef4444", lw=2, label="Val log-loss")
    ax.set_xticks(xc); ax.set_xticklabels([str(c) for c in cg["C"]])
    ax.set_xlabel("Hệ số C (Softmax)"); ax.set_ylabel("Validation Log-loss", color="#ef4444")
    ax2 = ax.twinx()
    ax2.plot(xc, cg["test_top1"] * 100, marker="s", color="#2563eb", lw=2, ls="--", label="Test Top-1 (%)")
    ax2.set_ylabel("Oxford Test Top-1 (%)", color="#2563eb")
    ax.set_title("Lưới siêu tham số C")

    ax = axes[2]
    tr_keys = ["ear_shape", "coat_length", "white_patch"]
    xt = np.arange(len(tr_keys))
    wt = 0.20
    for i, (vk, vl, clr) in enumerate([
        ("Breed_Lookup", "Tra giống", "#94a3b8"),
        ("Frozen_ImageNetV2_L2", "Frozen", "#f59e0b"),
        ("FineTuned_T4_L2_raw0.50", "T4 (0.50)", "#2563eb"),
    ]):
        vs = [bt_df[(bt_df.experiment == f"trait_{tk}") & (bt_df.variant == vk)]["test_macro_f1"].iloc[0] * 100 for tk in tr_keys]
        ax.bar(xt + (i - 1) * wt, vs, wt, label=vl, color=clr)
    ax.set_xticks(xt); ax.set_xticklabels(["Dáng tai", "Độ dài lông", "Mảng trắng"])
    ax.set_ylim(60, 106); ax.set_ylabel("Test Macro-F1 (%)")
    ax.set_title("Đặc điểm ngoại hình (61 ảnh test)")
    ax.legend(loc="lower left", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(fig_dir / "31_ablation_breed_traits.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[ablation] Đã lưu {out} và biểu đồ 30/31", flush=True)


def run_stability(*, run_dir: Path | None = None, out_dir: Path = OUT_DIR, fig_dir: Path = FIG_DIR, cache_dir: Path = CACHE_DIR):
    out = out_dir / "stability"
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    tables = _load_tables(run_dir)
    idx_map, raw, z, h, _ = _load_gate_cache(cache_dir)
    _, _, _, _, w_v3 = _load_model_suite(run_dir, tables, idx_map, raw, z, h)

    dev = tables["v3_dev"].copy()
    test_df = tables["prior_test"].copy()
    fresh_df = tables["v3_fresh"].copy()
    prev_df = tables["v2_audit"].copy()
    comb_df = pd.concat([fresh_df, prev_df], ignore_index=True)
    train_unk = {normalize_breed(b) for b in dev.loc[dev.scope == "unknown_breed", "breed"]}
    held_all = pd.concat([test_df, tables["ext23"], comb_df], ignore_index=True)
    unseen_df = held_all[(held_all.species == "cat") & (held_all.scope == "unknown_breed")].drop_duplicates("image_id").copy()
    unseen_df = unseen_df[~unseen_df["breed"].map(normalize_breed).isin(train_unk)].reset_index(drop=True)

    d_raw, d_z, d_h = _slice_features(dev, idx_map, raw, z, h)
    t_raw, t_z, t_h = _slice_features(test_df, idx_map, raw, z, h)
    f_raw, f_z, f_h = _slice_features(fresh_df, idx_map, raw, z, h)
    p_raw, p_z, p_h = _slice_features(prev_df, idx_map, raw, z, h)
    u_raw, u_z, u_h = _slice_features(unseen_df, idx_map, raw, z, h)

    clip_only = {k: v for k, v in w_v3.items() if not k.startswith("cat_")}
    probs_d, old_d, clip_acc_d, _ = ap.predict_batch(d_raw, clip_only, d_z)
    use_d = cat.route(probs_d.argmax(1), d_z, w_v3)
    known_d = dev.scope.eq("known").to_numpy()
    ext_d = dev.source.ne("Oxford-IIIT Pet").to_numpy()
    x_d = cat.margin_features(old_d, d_z, d_h, w_v3)
    vecs_d = np.column_stack([d_z, d_h])

    seed_rows = []
    with threadpool_limits(2):
        for seed in MULTI_SEEDS:
            folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(
                dev, dev["source"] + "|" + dev["scope"], dev["component"]
            ))
            best = None
            for c_val in (0.01, 0.1, 1, 10):
                for strength in (0, 2, 6, 16, 40):
                    oof = np.empty(len(dev))
                    for tr, va in folds:
                        model = ext._visual_fit(x_d[tr], vecs_d[tr], known_d[tr], ext_d[tr], c_val, strength)
                        oof[va] = cat.cat_score(old_d[va], d_z[va], d_h[va], {**clip_only, "cat_labels": w_v3["cat_labels"], "cat_text": w_v3["cat_text"], **model})
                    cut, rates, overall = ext._choose(oof, ext_d, use_d, clip_acc_d, known_d)
                    key = ext._rank(*rates), ext._rank(*overall), -c_val
                    if best is None or key > best[0]:
                        best = key, c_val, strength, cut, rates, overall
            _, c_val, strength, cut, rates, overall = best
            heads = {**clip_only, "cat_labels": w_v3["cat_labels"], "cat_text": w_v3["cat_text"]}
            heads.update(ext._visual_fit(x_d, vecs_d, known_d, ext_d, c_val, strength), cat_threshold=cut)

            acc_t = _score_model(test_df, t_raw, t_z, t_h, heads)[2]
            acc_f = _score_model(fresh_df, f_raw, f_z, f_h, heads)[2]
            acc_p = _score_model(prev_df, p_raw, p_z, p_h, heads)[2]
            acc_u = _score_model(unseen_df, u_raw, u_z, u_h, heads)[2]
            acc_c = np.concatenate([acc_f, acc_p])

            tk, tu = test_df.scope.eq("known").to_numpy(), test_df.scope.eq("unknown_breed").to_numpy()
            fk, fu = fresh_df.scope.eq("known").to_numpy(), fresh_df.scope.eq("unknown_breed").to_numpy()
            ck, cu = comb_df.scope.eq("known").to_numpy(), comb_df.scope.eq("unknown_breed").to_numpy()
            seed_rows.append(dict(
                seed=seed, C=c_val, image_scale=strength, threshold=round(float(cut), 6),
                oof_ext_known=round(rates[0], 4), oof_ext_reject=round(rates[1], 4),
                test_known=round(float(acc_t[tk].mean()), 4), test_reject=round(float((~acc_t[tu]).mean()), 4),
                fresh136_known=round(float(acc_f[fk].mean()), 4), fresh136_reject=round(float((~acc_f[fu]).mean()), 4),
                ext324_known=round(float(acc_c[ck].mean()), 4), ext324_reject=round(float((~acc_c[cu]).mean()), 4),
                unseen41_reject=round(float((~acc_u).mean()), 4),
            ))
            print(f"  [multi-seed] seed={seed} -> C={c_val}, s={strength}, fresh=({acc_f[fk].mean():.3f}/{(~acc_f[fu]).mean():.3f})", flush=True)

    ms_df = pd.DataFrame(seed_rows)
    ms_df.to_csv(out / "v3_multiseed.csv", index=False)
    metric_cols = ["test_known", "test_reject", "fresh136_known", "fresh136_reject", "ext324_known", "ext324_reject", "unseen41_reject"]
    sum_rows = [dict(metric=c, mean=round(float(ms_df[c].mean()), 4), std=round(float(ms_df[c].std(ddof=1)), 4),
                     min=round(float(ms_df[c].min()), 4), max=round(float(ms_df[c].max()), 4)) for c in metric_cols]
    pd.DataFrame(sum_rows).to_csv(out / "v3_multiseed_summary.csv", index=False)

    with np.load(cache_dir / "breed_features.npz", allow_pickle=False) as f:
        b_roles, b_breeds, b_names, raw_t4 = f["roles"], f["breeds"], f["names"].tolist(), f["raw_t4"]
    mat_t4 = ap.unit_vectors(raw_t4)
    tr_m, va_m, te_m = b_roles == "train_model", b_roles == "val_model", b_roles == "test"
    y_all = np.array([b_names.index(b) for b in b_breeds], dtype=int)
    y_tr_oh = np.eye(37)[y_all[tr_m]]

    solver_rows = []
    with threadpool_limits(2):
        lbfgs = LogisticRegression(C=10, max_iter=500).fit(mat_t4[tr_m], y_all[tr_m])
        p_lbfgs_te = lbfgs.predict_proba(mat_t4[te_m])
        acc_lbfgs_te = float(accuracy_score(y_all[te_m], p_lbfgs_te.argmax(1)))
        for s in SOLVER_SEEDS:
            rng = np.random.default_rng(s)
            W = rng.normal(0.0, 0.01, size=(mat_t4.shape[1], 37))
            b = np.zeros(37)
            n_tr = tr_m.sum()
            for _ in range(400):
                p = manual.softmax(mat_t4[tr_m] @ W + b)
                diff = (p - y_tr_oh) / n_tr
                W -= 2.0 * (mat_t4[tr_m].T @ diff + W / (10.0 * n_tr))
                b -= 2.0 * diff.sum(0)
            p_va = manual.softmax(mat_t4[va_m] @ W + b)
            p_te = manual.softmax(mat_t4[te_m] @ W + b)
            solver_rows.append(dict(
                seed=s, solver="GD_L2_400steps",
                val_log_loss=round(float(log_loss(y_all[va_m], p_va, labels=list(range(37)))), 5),
                val_acc=round(float(accuracy_score(y_all[va_m], p_va.argmax(1))), 4),
                test_acc=round(float(accuracy_score(y_all[te_m], p_te.argmax(1))), 4),
                max_prob_diff_vs_lbfgs=round(float(np.abs(p_te - p_lbfgs_te).max()), 5),
                lbfgs_test_acc=round(acc_lbfgs_te, 4),
            ))
    pd.DataFrame(solver_rows).to_csv(out / "solver_multiseed.csv", index=False)

    rng = np.random.default_rng(42)
    n_boot = 5000
    def _boot_ci(arr: np.ndarray, clusters: np.ndarray | None = None):
        pt = float(arr.mean())
        if clusters is None:
            means = arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))].mean(axis=1)
        else:
            uniq = np.unique(clusters)
            g_sums = np.array([arr[clusters == g].sum() for g in uniq], dtype=float)
            g_cnts = np.array([(clusters == g).sum() for g in uniq], dtype=float)
            picks = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
            means = g_sums[picks].sum(axis=1) / g_cnts[picks].sum(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        return pt, float(lo), float(hi)

    acc_t_v3 = _score_model(test_df, t_raw, t_z, t_h, w_v3)[2]
    acc_f_v3 = _score_model(fresh_df, f_raw, f_z, f_h, w_v3)[2]
    acc_c_v3 = np.concatenate([acc_f_v3, _score_model(prev_df, p_raw, p_z, p_h, w_v3)[2]])
    acc_u_v3 = _score_model(unseen_df, u_raw, u_z, u_h, w_v3)[2]
    ox_mask = test_df.source.eq("Oxford-IIIT Pet").to_numpy()
    probs_ox = ap.softmax(ap.unit_vectors(t_raw[ox_mask]) @ w_v3["breed_w"] + w_v3["breed_b"])
    ox_correct = (w_v3["names"][probs_ox.argmax(1)] == test_df.loc[ox_mask, "breed"].to_numpy()).astype(float)
    ox_disp = (ox_correct * acc_t_v3[ox_mask]).astype(float)

    ci_specs = [
        ("Oxford_test_top1_raw", ox_correct, None),
        ("Oxford_test_top1_end_to_end", ox_disp, None),
        ("Test1249_known_accept", acc_t_v3[test_df.scope == "known"].astype(float), None),
        ("Test1249_unknown_reject", (~acc_t_v3[test_df.scope == "unknown_breed"]).astype(float), None),
        ("Fresh136_known_accept", acc_f_v3[fresh_df.scope == "known"].astype(float), None),
        ("Fresh136_unknown_reject", (~acc_f_v3[fresh_df.scope == "unknown_breed"]).astype(float), None),
        ("Ext324_known_accept", acc_c_v3[comb_df.scope == "known"].astype(float), None),
        ("Ext324_unknown_reject", (~acc_c_v3[comb_df.scope == "unknown_breed"]).astype(float), None),
        ("Ext324_unknown_reject_cluster_breed", (~acc_c_v3[comb_df.scope == "unknown_breed"]).astype(float),
         comb_df.loc[comb_df.scope == "unknown_breed", "breed"].map(normalize_breed).to_numpy()),
        ("Unseen41_reject_image", (~acc_u_v3).astype(float), None),
        ("Unseen41_reject_cluster_breed", (~acc_u_v3).astype(float),
         unseen_df["breed"].map(normalize_breed).to_numpy()),
    ]
    ci_rows = []
    for name, arr, cl in ci_specs:
        pt, lo, hi = _boot_ci(arr, cl)
        ci_rows.append(dict(metric=name, n=len(arr), estimate=round(pt, 4), ci95_low=round(lo, 4), ci95_high=round(hi, 4),
                            n_clusters=int(len(np.unique(cl))) if cl is not None else len(arr)))
    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(out / "bootstrap_ci.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    ax = axes[0]
    m_labels = ["Test 1249\nquen", "Test 1249\nlạ", "Đợt 2 (136)\nquen", "Đợt 2 (136)\nlạ", "Gộp (324)\nquen", "Gộp (324)\nlạ", "41 ảnh\nchưa gặp"]
    xs = np.arange(len(metric_cols))
    bp = ax.boxplot([ms_df[c].to_numpy() * 100 for c in metric_cols], positions=xs, widths=0.55, patch_artist=True, showmeans=True)
    for patch in bp["boxes"]:
        patch.set_facecolor("#bfdbfe")
        patch.set_edgecolor("#1d4ed8")
    ax.axhline(90, ls="--", color="#ef4444", lw=1)
    ax.set_xticks(xs); ax.set_xticklabels(m_labels, fontsize=8)
    ax.set_ylabel("Tỷ lệ (%)"); ax.set_ylim(55, 105)
    ax.set_title("Độ ổn định V3 qua 10 seed chia fold (mean/median)")

    ax = axes[1]
    ci_plot = ci_df[ci_df.metric.isin([
        "Oxford_test_top1_raw", "Oxford_test_top1_end_to_end",
        "Test1249_known_accept", "Test1249_unknown_reject",
        "Fresh136_known_accept", "Fresh136_unknown_reject",
        "Ext324_known_accept", "Ext324_unknown_reject", "Unseen41_reject_cluster_breed",
    ])].iloc[::-1].reset_index(drop=True)
    yl = np.arange(len(ci_plot))
    est = ci_plot["estimate"].to_numpy() * 100
    lo_e = est - ci_plot["ci95_low"].to_numpy() * 100
    hi_e = ci_plot["ci95_high"].to_numpy() * 100 - est
    ax.errorbar(est, yl, xerr=[lo_e, hi_e], fmt="o", color="#1d4ed8", ecolor="#64748b", capsize=4, lw=1.8)
    ax.axvline(90, ls="--", color="#ef4444", lw=1)
    pretty = {
        "Oxford_test_top1_raw": "Oxford Top-1 trước lọc",
        "Oxford_test_top1_end_to_end": "Oxford Top-1 sau lọc",
        "Test1249_known_accept": "Test 1249 · Nhận quen",
        "Test1249_unknown_reject": "Test 1249 · Loại lạ",
        "Fresh136_known_accept": "Đợt 2 (136) · Nhận quen",
        "Fresh136_unknown_reject": "Đợt 2 (136) · Loại lạ",
        "Ext324_known_accept": "Gộp 324 · Nhận quen",
        "Ext324_unknown_reject": "Gộp 324 · Loại lạ",
        "Unseen41_reject_cluster_breed": "41 chưa gặp (cluster CI)",
    }
    ax.set_yticks(yl); ax.set_yticklabels([pretty[m] for m in ci_plot["metric"]], fontsize=8.5)
    ax.set_xlim(40, 105); ax.set_xlabel("Ước lượng & khoảng tin cậy Bootstrap 95% (%)")
    ax.set_title("Khoảng tin cậy 95% (5.000 lượt bootstrap)")
    plt.tight_layout()
    plt.savefig(fig_dir / "32_stability_multiseed.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[stability] Đã lưu {out} và {fig_dir / '32_stability_multiseed.png'}", flush=True)


def run_all(*, device_arg: str = "auto", run_dir: Path | None = None, out_dir: Path = OUT_DIR, fig_dir: Path = FIG_DIR, cache_dir: Path = CACHE_DIR, force_cache: bool = False):
    build_gate_cache(force=force_cache, device_arg=device_arg, run_dir=run_dir, cache_dir=cache_dir)
    build_breed_cache(force=force_cache, device_arg=device_arg, run_dir=run_dir, cache_dir=cache_dir)
    run_unseen_breeds(run_dir=run_dir, out_dir=out_dir, fig_dir=fig_dir, cache_dir=cache_dir)
    run_ablation(run_dir=run_dir, out_dir=out_dir, fig_dir=fig_dir, cache_dir=cache_dir)
    run_stability(run_dir=run_dir, out_dir=out_dir, fig_dir=fig_dir, cache_dir=cache_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("cache-gate", "cache-breed", "unseen", "ablation", "stability", "all"), default="all")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--force-cache", action="store_true")
    args = parser.parse_args()
    if args.stage in ("cache-gate", "all"):
        build_gate_cache(force=args.force_cache, device_arg=args.device, run_dir=args.run_dir, cache_dir=args.cache_dir)
    if args.stage in ("cache-breed", "all"):
        build_breed_cache(force=args.force_cache, device_arg=args.device, run_dir=args.run_dir, cache_dir=args.cache_dir)
    if args.stage in ("unseen", "all"):
        run_unseen_breeds(run_dir=args.run_dir, out_dir=args.out_dir, fig_dir=args.fig_dir, cache_dir=args.cache_dir)
    if args.stage in ("ablation", "all"):
        run_ablation(run_dir=args.run_dir, out_dir=args.out_dir, fig_dir=args.fig_dir, cache_dir=args.cache_dir)
    if args.stage in ("stability", "all"):
        run_stability(run_dir=args.run_dir, out_dir=args.out_dir, fig_dir=args.fig_dir, cache_dir=args.cache_dir)


if __name__ == "__main__":
    main()
