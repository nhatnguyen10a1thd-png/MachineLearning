"""TRAIN · Chỉ học từ train. Mỗi epoch lưu một ứng viên để chấm sau."""
import json
import platform
import time

import PIL
import sklearn
import torch
import torchvision
from torch import nn
from torch.nn import functional as F

from .model import PetNet
from .paths import MODELS_DIR
from .pets import OUT, SEED, augment, normalize, prepare, save_csv

CHECKPOINTS = MODELS_DIR
BATCH = 48
EPOCHS = 8


def losses(breed, mask, labels, trimap, weight):
    loss = 0
    if breed is not None:
        loss = F.cross_entropy(breed, labels)
    if mask is not None:
        # Buổi 7. Bỏ qua vùng chưa rõ (nhãn 3) ở cả loss lẫn IoU.
        valid = trimap != 3
        target = (trimap == 1).float()
        bce = F.binary_cross_entropy_with_logits(mask, target, reduction="none")
        loss = loss + weight * (bce * valid).sum() / valid.sum().clamp_min(1)
    return loss


def pet_iou(probability, trimap):
    pred = (probability >= 0.5) & (trimap != 3)
    true = trimap == 1
    intersection = (pred & true).sum((1, 2))
    union = (pred | true).sum((1, 2))
    return intersection / union.clamp_min(1)


def train_epoch(model, train_data, weight, optimizer, scheduler, scaler):
    images, masks, labels = train_data
    model.train()
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.eval()
    order = torch.randperm(len(labels), device="cuda")
    totals = torch.zeros(3, device="cuda")
    for idx in order.split(BATCH):
        x, trimap = augment(images[idx], masks[idx])
        y = labels[idx]
        x = normalize(x).contiguous(memory_format=torch.channels_last)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            breed, mask = model(x)
            loss = losses(breed, mask, y, trimap, weight)
        scaler.scale(loss).backward()
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= previous_scale:
            scheduler.step()
        totals[0] += loss.detach() * len(idx)
        if breed is not None:
            totals[1] += (breed.detach().argmax(1) == y).sum()
        if mask is not None:
            totals[2] += pet_iou(mask.detach().sigmoid(), trimap).sum()
    return (totals / len(order)).tolist()


def fit(train_data, names, name, task="joint", guided=False,
        weight=1.0, lr=0.0001, backbone="resnet50"):
    torch.manual_seed(SEED)
    config = dict(backbone=backbone, task=task, guided=guided)
    model = PetNet(**config).to("cuda", memory_format=torch.channels_last)
    # Học chậm ở ResNet, nhanh hơn ở hai đầu khởi tạo ngẫu nhiên.
    heads = [p for key, p in model.named_parameters()
             if p.requires_grad and not key.startswith("layer")]
    groups = [{"params": model.layer3.parameters()}, {"params": model.layer4.parameters()},
              {"params": heads}]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = (len(train_data[2]) + BATCH - 1) // BATCH
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, [lr/2, lr, 0.003], epochs=EPOCHS, steps_per_epoch=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda")
    history = []
    folder = CHECKPOINTS / "candidates" / name
    folder.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, EPOCHS + 1):
        start = time.perf_counter()
        loss, acc, iou = train_epoch(model, train_data, weight, optimizer, scheduler, scaler)
        row = dict(epoch=epoch, train_loss=loss,
                   train_acc=acc if task != "mask" else None,
                   train_iou=iou if task != "breed" else None,
                   seconds=round(time.perf_counter()-start, 2))
        history.append(row)
        print(name, row, flush=True)
        save_csv(OUT / f"{name}_train.csv", history)
        torch.save(dict(config=config, names=names, epoch=epoch, weight=weight,
                        lr=lr, state=model.state_dict()), folder / f"{epoch}.pt")
    return history


def ignore_empty_masks(train_data):
    images, masks, labels = train_data
    cleaned = masks.clone()
    cleaned[~(masks == 1).flatten(1).any(1)] = 3
    return images, cleaned, labels


def record_run():
    """Ghi môi trường cho cả script và notebook đã nạp dữ liệu trước đó."""
    CHECKPOINTS.mkdir(exist_ok=True)
    environment = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                       cuda=torch.version.cuda, seed=SEED, batch=BATCH, epochs=EPOCHS,
                       python=platform.python_version(), torchvision=str(torchvision.__version__),
                       sklearn=sklearn.__version__, pillow=PIL.__version__)
    print(environment, flush=True)
    (OUT / "run.json").write_text(json.dumps(environment, indent=2))


def experiments(train_data, names):
    record_run()
    return {
        "joint": fit(train_data, names, "joint"),
        "guided": fit(train_data, names, "guided", guided=True),
        "breed": fit(train_data, names, "breed", task="breed"),
        "mask": fit(train_data, names, "mask", task="mask"),
        "tuned": fit(train_data, names, "tuned", guided=True, weight=0.5, lr=0.00006),
        "deep": fit(train_data, names, "deep", guided=True, weight=0.5, lr=0.00006,
                    backbone="resnet101"),
        "clean": fit(ignore_empty_masks(train_data), names, "clean", guided=True,
                     weight=0.5, lr=0.00006),
    }


if __name__ == "__main__":
    train_data, _, _, _, names = prepare()
    experiments(train_data, names)
