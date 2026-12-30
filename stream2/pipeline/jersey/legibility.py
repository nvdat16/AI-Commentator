"""Phân loại crop cầu thủ có nhìn rõ số áo không (ResNet34, weights của Koshkina & Elder, CVPRW 2024)."""
import numpy as np
import torch
from torch import nn
from torchvision import models

from pipeline.common.images import IMAGENET_MEAN, IMAGENET_STD, channel_tensor, crops_to_tensor

INPUT_SIZE = (256, 256)


class LegibilityClassifier34(nn.Module):
    """ResNet34 với 1 đầu ra. Không đổi tên module: phải khớp file trọng số."""

    def __init__(self):
        """Mạng chưa có trọng số."""
        super().__init__()
        self.model_ft = models.resnet34(weights=None)
        self.model_ft.fc = nn.Linear(self.model_ft.fc.in_features, 1)

    def forward(self, x):
        """-> xác suất rõ số (N, 1)."""
        return torch.sigmoid(self.model_ft(x))


class LegibilityModel:
    """fp16 trên GPU, fp32 trên CPU (CPU chạy fp16 chậm / thiếu kernel)."""

    def __init__(self, weights_path, device):
        """Nạp trọng số lên device."""
        self.device = device
        self.dtype = torch.float32 if device == "cpu" else torch.float16
        self.model = LegibilityClassifier34()
        self.model.load_state_dict(torch.load(str(weights_path), map_location="cpu"))
        self.model.eval().to(device, self.dtype)
        self.mean = channel_tensor(IMAGENET_MEAN, device, self.dtype)
        self.std = channel_tensor(IMAGENET_STD, device, self.dtype)

    @torch.no_grad()
    def predict(self, crops_bgr):
        """-> xác suất rõ số của từng crop (BGR)."""
        if not crops_bgr:
            return np.zeros(0)
        x = crops_to_tensor(crops_bgr, INPUT_SIZE, self.device).to(self.dtype)
        x = (x - self.mean) / self.std
        return self.model(x).squeeze(1).float().cpu().numpy()
