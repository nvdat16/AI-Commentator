"""Legibility classifier (ResNet34) — ảnh cầu thủ có nhìn thấy/đọc được số áo không.

Kiến trúc và tiền xử lý giống `LegibilityClassifier34` + transform 'test' trong
jersey-number-pipeline, để load trực tiếp weights SoccerNet đã train sẵn.

Tốc độ (2026-12-12, experiments/legibility_speed_2026-12-12): tiền xử lý bằng cv2.resize (bilinear, như
transforms.Resize) + chuẩn hoá trên GPU thay cho PIL / ToTensor trên CPU, và forward fp16 trên CUDA / MPS.
Trên 1 390 crop thật: 66.5 -> 54.9 ms / frame detect, xác suất lệch TB 0.0004, không crop nào đổi quyết định ở 0.5.
"""
from typing import List

import cv2
import numpy as np
import torch
from torch import nn
from torchvision import models

INPUT_SIZE = 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class LegibilityClassifier34(nn.Module):
    def __init__(self):
        super().__init__()
        self.model_ft = models.resnet34(weights=None)
        self.model_ft.fc = nn.Linear(self.model_ft.fc.in_features, 1)

    def forward(self, x):
        return torch.sigmoid(self.model_ft(x))


class LegibilityModel:
    def __init__(self, weights_path, device: str, threshold: float = 0.5, half: bool = None):
        self.device = device
        self.threshold = threshold
        self.model = LegibilityClassifier34()
        state = torch.load(str(weights_path), map_location="cpu")
        self.model.load_state_dict(state)
        # fp16 chỉ trên GPU (CPU chạy fp16 chậm / thiếu kernel)
        self.half = (str(device).split(":")[0] in ("cuda", "mps")) if half is None else half
        self.model.to(device).eval()
        if self.half:
            self.model.half()
        dt = torch.float16 if self.half else torch.float32
        # ảnh BGR uint8 -> RGB, (x / 255 - mean) / std = (x - 255 mean) / (255 std)
        self.mean = torch.tensor(MEAN, device=device, dtype=dt).view(1, 3, 1, 1) * 255
        self.std = torch.tensor(STD, device=device, dtype=dt).view(1, 3, 1, 1) * 255

    @torch.no_grad()
    def predict(self, crops_bgr: List[np.ndarray]) -> np.ndarray:
        """Trả về xác suất legible cho từng crop (BGR)."""
        if not crops_bgr:
            return np.zeros(0)
        a = np.stack([cv2.resize(c, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR) for c in crops_bgr])
        x = torch.from_numpy(a).to(self.device).permute(0, 3, 1, 2).flip(1)         # NHWC BGR -> NCHW RGB
        x = (x.half() if self.half else x.float()).sub_(self.mean).div_(self.std)
        return self.model(x).squeeze(1).float().cpu().numpy()
