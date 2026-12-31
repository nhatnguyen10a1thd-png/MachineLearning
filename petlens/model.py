"""ResNet dùng chung cho Softmax Regression và Logistic Regression."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

SIZE = 256
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class PetNet(nn.Module):
    def __init__(self, backbone="resnet50", task="joint", guided=False, pretrained=True):
        super().__init__()
        weights = "IMAGENET1K_V2" if pretrained else None
        net = models.get_model(backbone, weights=weights)
        # Giữ cố định các tầng đầu. Hai loss cùng cập nhật layer3 và layer4.
        self.base = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                                  net.layer1, net.layer2).requires_grad_(False)
        self.layer3 = net.layer3
        self.layer4 = net.layer4
        self.guided = guided
        self.classify = nn.Linear(2048, 37) if task != "mask" else None
        if task != "breed":
            # FCN. Mỗi tích chập 1x1 là phép tuyến tính tại từng vị trí.
            self.fine = nn.Conv2d(512, 1, 1)
            self.middle = nn.Conv2d(1024, 1, 1)
            self.coarse = nn.Conv2d(2048, 1, 1)
        else:
            self.fine = None

    def forward(self, image):
        x2 = self.base(image)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        mask = breed = None
        if self.fine is not None:
            logits = self.middle(x3) + resize(self.coarse(x4), x3.shape[-2:])
            logits = self.fine(x2) + resize(logits, x2.shape[-2:])
            mask = resize(logits.float(), image.shape[-2:]).squeeze(1)

        if self.classify is not None:
            features = x4.mean((2, 3))
            if self.guided:
                # Chỉ dùng mặt nạ do mô hình dự đoán. Giữ một phần thông tin nền.
                weight = 0.5 + F.adaptive_avg_pool2d(logits.float().sigmoid(), x4.shape[-2:])
                features = (x4 * weight).sum((2, 3)) / weight.sum((2, 3))
            breed = self.classify(features).float()
        # CrossEntropy và BCEWithLogits nhận điểm thô, tự tính softmax và sigmoid.
        return breed, mask


def load_model(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = PetNet(**saved["config"], pretrained=False)
    model.load_state_dict(saved["state"])
    return model.eval().to(device, memory_format=torch.channels_last), saved["names"]


@torch.inference_mode()
def predict(models, x):
    """Trung bình xác suất, cũng dùng được với một mô hình."""
    scores, masks = [], []
    for model in models:
        breed, mask = model(x)
        if breed is not None:
            scores.append(breed.softmax(1))
        if mask is not None:
            masks.append(mask.sigmoid())
    probabilities = torch.stack(scores).mean(0) if scores else None
    mask = torch.stack(masks).mean(0) if masks else None
    return probabilities, mask
