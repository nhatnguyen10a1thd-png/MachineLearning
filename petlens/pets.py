"""Dữ liệu Oxford-IIIT Pet. 1 = thú cưng, 2 = nền, 3 = vùng chưa rõ."""
import csv
import hashlib
import tarfile

from PIL import Image
import torch
from torch.nn import functional as F
from sklearn.model_selection import train_test_split
from torchvision.datasets import OxfordIIITPet
from torchvision.datasets.utils import download_url
from torchvision.transforms.functional import pil_to_tensor

from .model import MEAN, SIZE, STD
from .paths import DATA_DIR, RESULTS_DIR

SEED = 42
OUT = RESULTS_DIR
DATA = DATA_DIR / "oxford-iiit-pet"


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def image_tensor(image):
    rgb = image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return pil_to_tensor(rgb)


def normalize(images):
    x = images.float() / 255
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std


def download_data():
    """Bản fast.ai chứa cả ảnh và nhãn Oxford trong một tệp."""
    if not (DATA / "annotations/trainval.txt").exists() or not (DATA / "images").exists():
        url = "https://s3.amazonaws.com/fast-ai-imageclas/oxford-iiit-pet.tgz"
        download_url(url, DATA_DIR, md5="3d707834de5f83b3fdae9f0c4dd38847")
        with tarfile.open(DATA_DIR / "oxford-iiit-pet.tgz") as archive:
            archive.extractall(DATA_DIR, filter="data")


def read_manifest(part):
    """Chỉ mở danh sách nhãn của tập đang dùng."""
    expected = {
        "trainval": "408f3f609481b939c94634169e6413414b733a3faeba440cbdcc5c02142eebdc",
        "test": "a5454003774ffe01f4f322756d3ba5495bae21cb30bb217ab285dbfa2bef245c",
    }
    path = DATA / "annotations" / f"{part}.txt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected[part]:
        raise ValueError(f"Sai danh sách {part}.txt")
    rows = []
    for line in path.read_text().splitlines():
        key, label, species, _ = line.split()
        rows.append(dict(id=key, label=int(label)-1, species=int(species), split=part))
    return rows


def read_images(rows):
    """Đọc một tập. Giữ cùng thứ tự cho ảnh, mặt nạ và nhãn giống."""
    images = torch.empty(len(rows), 3, SIZE, SIZE, dtype=torch.uint8)
    masks = torch.empty(len(rows), SIZE, SIZE, dtype=torch.uint8)
    for i, row in enumerate(rows):
        key = row["id"]
        with Image.open(DATA / "images" / f"{key}.jpg") as image:
            row.update(width=image.width, height=image.height, mode=image.mode)
            images[i] = image_tensor(image)
        with Image.open(DATA / "annotations" / "trimaps" / f"{key}.png") as mask:
            resized = mask.resize((SIZE, SIZE), Image.Resampling.NEAREST)
            masks[i] = pil_to_tensor(resized).squeeze(0)
        row["digest"] = hashlib.sha256(images[i].numpy().tobytes()).hexdigest()
        row["pet_area"] = round((masks[i] == 1).float().mean().item(), 5)

    if masks.min() < 1 or masks.max() > 3:
        raise ValueError("Nhãn trimap ngoài khoảng 1 đến 3")
    labels = torch.tensor([r["label"] for r in rows])
    return images.cuda(), masks.cuda(), labels.cuda()


def check_splits(*groups):
    rows = [r for group in groups for r in group]
    for field in ("id", "digest"):
        if len({r[field] for r in rows}) != len(rows):
            raise ValueError(f"Phát hiện dữ liệu trùng theo {field}. Dừng để kiểm tra.")
    if not all(0 <= int(r["label"]) < 37 for r in rows):
        raise ValueError("Nhãn giống ngoài khoảng 0–36.")


def prepare():
    """Chỉ chuẩn bị train và validation từ danh sách phát triển chính thức."""
    download_data()
    (OUT / "splits").mkdir(parents=True, exist_ok=True)
    rows = read_manifest("trainval")
    names = OxfordIIITPet(DATA_DIR, split="trainval").classes
    train_rows, val_rows = train_test_split(
        rows, test_size=0.15, random_state=SEED, stratify=[r["label"] for r in rows])
    for group, part in [(train_rows, "train"), (val_rows, "val")]:
        for row in group:
            row["split"] = part
    train_data = read_images(train_rows)
    val_data = read_images(val_rows)
    check_splits(train_rows, val_rows)
    save_csv(OUT / "splits/train.csv", train_rows)
    save_csv(OUT / "splits/validation.csv", val_rows)
    print("Train", len(train_rows), "Validation", len(val_rows))
    return train_data, val_data, train_rows, val_rows, names


def open_test(train_rows, val_rows, selection):
    """Chỉ gọi sau khi đã chọn cấu hình trên validation."""
    if not selection or selection.get("selected_on") != "validation":
        raise ValueError("Chưa chốt cấu hình bằng validation.")
    test_rows = read_manifest("test")
    test_data = read_images(test_rows)
    check_splits(train_rows, val_rows, test_rows)
    assert len(test_rows) == 3669
    save_csv(OUT / "splits/test.csv", test_rows)
    save_csv(OUT / "split.csv", train_rows + val_rows + test_rows)
    print("Test", len(test_rows), "ảnh. Không trùng ID hoặc nội dung ảnh giữa ba tập.")
    return test_data, test_rows


def augment(images, masks):
    """Cắt và lật ảnh cùng mặt nạ. Chỉ thay đổi độ sáng của ảnh."""
    count = images.size(0)
    device = images.device
    scale = 0.78 + 0.22 * torch.rand(count, device=device)
    flip = torch.randint(2, (count,), device=device) * 2 - 1
    matrix = torch.zeros(count, 2, 3, device=device)
    matrix[:, 0, 0] = scale * flip
    matrix[:, 1, 1] = scale
    matrix[:, :, 2] = (torch.rand(count, 2, device=device) * 2 - 1) * (1 - scale[:, None])
    grid = F.affine_grid(matrix, images.shape, align_corners=False)
    images = F.grid_sample(images.float(), grid, align_corners=False, padding_mode="border")
    masks = F.grid_sample(masks[:, None].float(), grid, mode="nearest",
                          align_corners=False, padding_mode="border")
    brightness = 0.9 + 0.2 * torch.rand(count, 1, 1, 1, device=device)
    return (images * brightness).clamp(0, 255), masks[:, 0]
