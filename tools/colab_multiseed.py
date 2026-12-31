"""Đánh giá tùy chọn độ ổn định ResNet-50 qua nhiều seed trên Colab T4 GPU.

Chạy sau khi hoàn tất lượt chính trong PetLens_Training.ipynb:
    python tools/colab_multiseed.py runs/<run_tag> --seeds 123 2025
Không sửa đổi lock.json, models/ hay kết quả của lượt chạy chính.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from torch import nn
from torch.nn import functional as F
from torchvision import models
from torchvision.transforms.functional import pil_to_tensor

SIZE = 256
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def prepare_image(image):
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.pad(rgb, (SIZE, SIZE), method=Image.Resampling.BILINEAR, color=(124, 116, 104))


def normalize_images(batch):
    mean = torch.tensor(IMAGENET_MEAN, device=batch.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=batch.device).view(1, 3, 1, 1)
    return (batch.float() / 255.0 - mean) / std


def augment_batch(images):
    n, _, h, w = images.shape
    out = images.clone()
    flip = torch.rand(n, device=images.device) < 0.5
    if flip.any():
        out[flip] = torch.flip(out[flip], dims=[3])
    scale = torch.empty(n, device=images.device).uniform_(0.78, 1.0)
    cropped = torch.empty_like(out)
    for i in range(n):
        side = max(32, int(round(h * float(scale[i]))))
        y0 = int(torch.randint(0, h - side + 1, (1,)).item())
        x0 = int(torch.randint(0, w - side + 1, (1,)).item())
        patch = out[i:i + 1, :, y0:y0 + side, x0:x0 + side].float()
        cropped[i] = F.interpolate(patch, size=(h, w), mode="bilinear", align_corners=False)[0].clamp(0, 255).to(torch.uint8)
    gain = torch.empty(n, 1, 1, 1, device=images.device).uniform_(0.90, 1.10)
    return (cropped.float() * gain).clamp(0, 255).to(torch.uint8)


class PetNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        net = models.get_model("resnet50", weights="IMAGENET1K_V2" if pretrained else None)
        self.base = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2).requires_grad_(False)
        self.layer3 = net.layer3
        self.layer4 = net.layer4
        self.classify = nn.Linear(2048, 37)

    def forward(self, x):
        feats = self.layer4(self.layer3(self.base(x))).mean((2, 3))
        return self.classify(feats).float(), feats


def load_u8(rows, root):
    arr = torch.empty((len(rows), 3, SIZE, SIZE), dtype=torch.uint8)
    for i, row in enumerate(rows.itertuples()):
        with Image.open(root / row.raw_path, formats=["JPEG", "PNG", "WEBP"]) as im:
            arr[i] = pil_to_tensor(prepare_image(im))
    return arr


@torch.inference_mode()
def extract(model, imgs, device, bs=64):
    model.eval()
    feats = []
    for chunk in imgs.split(bs):
        x = normalize_images(chunk.to(device)).contiguous(memory_format=torch.channels_last)
        _, f = model(x)
        feats.append(f.cpu().numpy())
    arr = np.concatenate(feats)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)


def train_one_seed(seed, tr_imgs, y_tr, va_imgs, y_va, te_imgs, y_te, device, epochs=8, batch_size=48, lr=1e-4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    t0 = time.perf_counter()
    model = PetNet(pretrained=True).to(device, memory_format=torch.channels_last)
    groups = [
        {"params": model.layer3.parameters()},
        {"params": model.layer4.parameters()},
        {"params": model.classify.parameters()},
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = (len(y_tr) + batch_size - 1) // batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, [lr / 2, lr, 0.003], epochs=epochs, steps_per_epoch=steps, pct_start=0.15
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    best_loss, best_epoch, best_state = float("inf"), 0, None
    for ep in range(1, epochs + 1):
        model.train()
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        for idx in torch.randperm(len(y_tr)).split(batch_size):
            xb = normalize_images(augment_batch(tr_imgs[idx].to(device))).contiguous(memory_format=torch.channels_last)
            yb = y_tr[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits, _ = model(xb)
                loss = F.cross_entropy(logits, yb)
            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            scheduler.step()
        model.eval()
        va_loss_sum = 0.0
        with torch.inference_mode():
            for idx in torch.arange(len(y_va)).split(64):
                xb = normalize_images(va_imgs[idx].to(device)).contiguous(memory_format=torch.channels_last)
                yb = y_va[idx].to(device)
                logits, _ = model(xb)
                va_loss_sum += float(F.cross_entropy(logits, yb, reduction="sum").item())
        va_loss = va_loss_sum / len(y_va)
        if va_loss < best_loss:
            best_loss = va_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    x_tr = extract(model, tr_imgs, device)
    x_va = extract(model, va_imgs, device)
    x_te = extract(model, te_imgs, device)
    clf = LogisticRegression(C=10, max_iter=500).fit(x_tr, y_tr.numpy())
    p_va = clf.predict_proba(x_va)
    p_te = clf.predict_proba(x_te)
    pred_te = p_te.argmax(1)
    elapsed = time.perf_counter() - t0
    return dict(
        seed=seed,
        best_epoch=best_epoch,
        val_log_loss_resnet=round(best_loss, 6),
        val_log_loss_softmax_c10=round(float(log_loss(y_va.numpy(), p_va, labels=list(range(37)))), 6),
        val_acc_softmax_c10=round(float(accuracy_score(y_va.numpy(), p_va.argmax(1))), 6),
        test_top1_raw=round(float(accuracy_score(y_te.numpy(), pred_te)), 6),
        test_macro_f1_raw=round(float(f1_score(y_te.numpy(), pred_te, average="macro")), 6),
        elapsed_sec=round(elapsed, 2),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--seeds", type=int, nargs="+", default=[123, 2025])
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Cần GPU CUDA để chạy multi-seed ResNet-50.")
    splits = pd.read_csv(args.run_dir / "splits.csv", keep_default_na=False)
    imgs_meta = pd.read_csv(args.root / "data/appearance/images.csv", usecols=["image_id", "raw_path"])
    df = splits.merge(imgs_meta, on="image_id", how="left", validate="one_to_one")
    names = json.loads((args.root / "results/compare/classes.json").read_text(encoding="utf-8"))
    if isinstance(names, dict):
        names = names.get("names", list(names.values()))
    tr = df[df.role == "train_model"].sort_values("image_id").reset_index(drop=True)
    va = df[df.role == "val_model"].sort_values("image_id").reset_index(drop=True)
    te = df[(df.role == "test") & (df.source == "Oxford-IIIT Pet")].sort_values("image_id").reset_index(drop=True)
    print(f"Đang nạp ảnh: train={len(tr)}, val={len(va)}, test={len(te)}")
    tr_imgs, va_imgs, te_imgs = load_u8(tr, args.root), load_u8(va, args.root), load_u8(te, args.root)
    y_tr = torch.tensor([names.index(b) for b in tr.breed], dtype=torch.long)
    y_va = torch.tensor([names.index(b) for b in va.breed], dtype=torch.long)
    y_te = torch.tensor([names.index(b) for b in te.breed], dtype=torch.long)

    rows = []
    # Ghi nhận seed 42 từ lượt chính nếu đã có kết quả.
    metrics_path = args.run_dir / "results/metrics.csv"
    hist_path = args.run_dir / "train_history.csv"
    bgrid_path = args.run_dir / "results/breed_grid.csv"
    if metrics_path.is_file() and hist_path.is_file() and bgrid_path.is_file():
        m = pd.read_csv(metrics_path)
        h = pd.read_csv(hist_path)
        bg = pd.read_csv(bgrid_path)
        best_row = h.loc[h["val_loss"].idxmin()]
        c10 = bg[bg["C"] == 10].iloc[0]
        top1 = m[(m.group == "Oxford-IIIT Pet") & (m.task == "breed") & (m.metric == "top1_before_gate")]["value"]
        mf1 = m[(m.group == "Oxford-IIIT Pet") & (m.task == "breed") & (m.metric == "f1_macro")]["value"]
        rows.append(dict(
            seed=42,
            best_epoch=int(best_row["epoch"]),
            val_log_loss_resnet=round(float(best_row["val_loss"]), 6),
            val_log_loss_softmax_c10=round(float(c10["val_log_loss"]), 6),
            val_acc_softmax_c10=round(float(c10["val_acc"]), 6),
            test_top1_raw=round(float(top1.iloc[0]), 6) if len(top1) else None,
            test_macro_f1_raw=round(float(mf1.iloc[0]), 6) if len(mf1) else None,
            elapsed_sec=round(float(h["seconds"].sum()), 2) if "seconds" in h.columns else None,
        ))
    for seed in args.seeds:
        print(f"=== Đang chạy seed={seed} ===")
        res = train_one_seed(seed, tr_imgs, y_tr, va_imgs, y_va, te_imgs, y_te, device, epochs=args.epochs)
        print(res, flush=True)
        rows.append(res)
    out = args.run_dir / "results/multiseed_resnet.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Đã lưu {out}")


if __name__ == "__main__":
    main()
