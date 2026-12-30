"""Chuẩn bị batch ảnh cho các model train trên ImageNet."""
import cv2
import numpy as np
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def crops_to_tensor(crops, size, device):
    """List ảnh BGR -> tensor uint8 RGB (N, 3, cao, rộng). size = (rộng, cao)."""
    resized = [cv2.resize(c, size, interpolation=cv2.INTER_LINEAR) for c in crops]
    batch = torch.from_numpy(np.stack(resized)).to(device)
    return batch.permute(0, 3, 1, 2).flip(1)


def channel_tensor(values, device, dtype=torch.float32):
    """3 giá trị theo kênh (thang 0..1) -> tensor (1, 3, 1, 1) thang 0..255."""
    return torch.tensor(values, device=device, dtype=dtype).view(1, 3, 1, 1) * 255
