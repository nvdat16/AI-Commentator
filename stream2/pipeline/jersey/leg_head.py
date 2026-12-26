"""Đầu chấm độ rõ số áo gắn trên đặc trưng của detector (run.py --leg-head).

ResNet34 (pipeline/jersey/legibility.py) là bước tốn GPU nhất và loại ~80% ảnh nó xem. Đầu này dùng lại feature map mà
YOLO đã tính ở frame detect: RoIAlign theo box người ở 3 mức (stride 4, 8, 16) -> mạng conv nhỏ (~0.33 M tham số) ->
xác suất "ResNet34 sẽ thấy rõ số". Box dưới ngưỡng bị bỏ, box còn lại vẫn qua ResNet34 như cũ (lọc 2 tầng). Detector
không bị train lại nên box người / bóng không đổi.

Train: tools/train/train_leg_head.py (nhãn = điểm ResNet34, không cần nhãn tay). File trọng số chứa cả ngưỡng.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align

LAYERS = (2, 16, 19)                      # chỉ số module trong YOLO26: C3k2 stride 4, neck P3 (8), neck P4 (16)
STRIDES = (4, 8, 16)
GRID = ((12, 6), (12, 6), (6, 3))         # lưới RoIAlign (cao, rộng) mỗi mức


class LegHead(nn.Module):
    def __init__(self, channels, d=48):
        super().__init__()
        self.lat = nn.ModuleList(nn.Conv2d(c, d, 1) for c in channels)
        self.net = nn.Sequential(
            nn.BatchNorm2d(3 * d), nn.SiLU(),
            nn.Conv2d(3 * d, 96, 3, padding=1), nn.BatchNorm2d(96), nn.SiLU(),
            nn.Conv2d(96, 96, 3, 2, 1), nn.BatchNorm2d(96), nn.SiLU(),
            nn.Conv2d(96, 128, 3, 2, 1), nn.BatchNorm2d(128), nn.SiLU(),
            nn.Flatten(), nn.Dropout(0.3), nn.Linear(128 * 3 * 2, 1))

    def forward(self, x):
        """x: 3 tensor RoI (N, C, h, w) theo GRID -> logit (N,)."""
        z = [lat(v) for lat, v in zip(self.lat, x)]
        z[2] = F.interpolate(z[2], size=GRID[0])
        return self.net(torch.cat(z, 1)).squeeze(1)


def letterbox_map(shape, net_shape):
    """(s, pad_x, pad_y): toạ độ ảnh gốc -> ảnh vào mạng của ultralytics LetterBox (đệm giữa)."""
    h, w = shape[:2]
    H, W = net_shape
    s = min(H / h, W / w)
    dw, dh = (W - round(w * s)) / 2, (H - round(h * s)) / 2
    return s, round(dw - 0.1), round(dh - 0.1)


def pool(feats, boxes, shape):
    """feats: 3 feature map (1, C, H, W) của 1 ảnh; boxes xyxy ảnh gốc; shape ảnh gốc -> 3 tensor RoI."""
    H, W = feats[0].shape[2] * STRIDES[0], feats[0].shape[3] * STRIDES[0]
    s, px, py = letterbox_map(shape, (H, W))
    b = np.asarray(boxes, np.float32).reshape(-1, 4) * s + np.array([px, py, px, py], np.float32)
    r = torch.from_numpy(np.c_[np.zeros(len(b), np.float32), b].astype(np.float32)).to(feats[0].device)
    return [roi_align(f.float(), r, g, 1 / st, aligned=True) for f, g, st in zip(feats, GRID, STRIDES)]


class LegHeadScorer:
    def __init__(self, path, device, det_model=None):
        ck = torch.load(str(path), map_location="cpu", weights_only=True)
        if det_model and ck.get("det_model") != det_model:
            raise SystemExit(f"--leg-head: {path} train trên đặc trưng của {ck.get('det_model')}, không dùng được với "
                             f"--det-model {det_model}. Train lại bằng tools/train/train_leg_head.py.")
        self.threshold = float(ck["threshold"])
        self.model = LegHead(ck["channels"])
        self.model.load_state_dict(ck["state"])
        self.model.to(device).eval()

    @torch.no_grad()
    def __call__(self, feats, boxes, shape) -> np.ndarray:
        """Điểm rõ số (0..1) của từng box."""
        if not len(boxes):
            return np.zeros(0)
        return torch.sigmoid(self.model(pool(feats, boxes, shape))).cpu().numpy()
