"""Lọc nhanh crop không rõ số áo bằng đặc trưng có sẵn của detector, trước khi tới ResNet34.

RoIAlign ở 3 mức đặc trưng của YOLO -> mạng conv nhỏ -> xác suất "ResNet34 sẽ thấy rõ số". File trọng số chứa cả ngưỡng
và chỉ dùng được với đúng detector đã train cùng.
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
    """Mạng conv nhỏ trên đặc trưng RoI. Không đổi tên module: phải khớp file trọng số."""

    def __init__(self, channels, d=48):
        """channels: số kênh của 3 mức đặc trưng."""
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
    """(tỉ lệ, đệm x, đệm y): toạ độ ảnh gốc -> ảnh vào mạng của ultralytics LetterBox (đệm giữa)."""
    h, w = shape[:2]
    net_h, net_w = net_shape
    scale = min(net_h / h, net_w / w)
    pad_x = (net_w - round(w * scale)) / 2
    pad_y = (net_h - round(h * scale)) / 2
    return scale, round(pad_x - 0.1), round(pad_y - 0.1)


def pool(feats, boxes, shape):
    """feats: 3 feature map (1, C, H, W) của 1 ảnh; boxes xyxy ảnh gốc; shape ảnh gốc -> 3 tensor RoI."""
    net_shape = feats[0].shape[2] * STRIDES[0], feats[0].shape[3] * STRIDES[0]
    scale, pad_x, pad_y = letterbox_map(shape, net_shape)
    rois = np.zeros((len(boxes), 5), np.float32)              # cột đầu = vị trí ảnh trong batch, luôn 0
    rois[:, 1:] = np.asarray(boxes, np.float32) * scale + np.array([pad_x, pad_y, pad_x, pad_y], np.float32)
    rois = torch.from_numpy(rois).to(feats[0].device)
    return [roi_align(f.float(), rois, grid, 1 / stride, aligned=True)
            for f, grid, stride in zip(feats, GRID, STRIDES)]


class LegHeadScorer:
    """Chấm điểm rõ số cho các box của 1 keyframe."""

    def __init__(self, path, device, det_name):
        """Nạp trọng số, dừng nếu không khớp detector det_name."""
        ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
        if ckpt.get("det_model") != det_name:
            raise SystemExit(f"{path} train trên đặc trưng của {ckpt.get('det_model')}, không dùng được với {det_name}")
        self.threshold = float(ckpt["threshold"])
        self.model = LegHead(ckpt["channels"])
        self.model.load_state_dict(ckpt["state"])
        self.model.to(device).eval()

    @torch.no_grad()
    def __call__(self, feats, boxes, shape):
        """-> điểm rõ số (0..1) của từng box."""
        if not len(boxes):
            return np.zeros(0)
        logits = self.model(pool(feats, boxes, shape))
        return torch.sigmoid(logits).cpu().numpy()
