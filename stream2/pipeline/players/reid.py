"""Đặc trưng ngoại hình cầu thủ: OSNet x1.0 train trên SoccerNet-ReID, 512 chiều, chuẩn hoá L2.

Kiến trúc rút gọn từ torchreid (Kaiyang Zhou, MIT License): Zhou et al. "Omni-Scale Feature Learning for Person
Re-Identification", ICCV 2019. Giữ nguyên tên module để nạp được weights.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipeline.common.images import IMAGENET_MEAN, IMAGENET_STD, channel_tensor, crops_to_tensor


class ConvLayer(nn.Module):
    """Conv + BatchNorm + ReLU."""

    def __init__(self, cin, cout, k, stride=1, padding=0):
        """Tạo các lớp."""
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU()

    def forward(self, x):
        """Lan truyền xuôi."""
        return self.relu(self.bn(self.conv(x)))


class Conv1x1(ConvLayer):
    """ConvLayer với kernel 1x1."""

    def __init__(self, cin, cout):
        """Tạo các lớp."""
        super().__init__(cin, cout, 1)


class Conv1x1Linear(nn.Module):
    """Conv 1x1 + BatchNorm, không có ReLU."""

    def __init__(self, cin, cout):
        """Tạo các lớp."""
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        """Lan truyền xuôi."""
        return self.bn(self.conv(x))


class LightConv3x3(nn.Module):
    """Conv 1x1 rồi conv 3x3 theo từng kênh."""

    def __init__(self, cin, cout):
        """Tạo các lớp."""
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 1, stride=1, padding=0, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, stride=1, padding=1, bias=False, groups=cout)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU()

    def forward(self, x):
        """Lan truyền xuôi."""
        return self.relu(self.bn(self.conv2(self.conv1(x))))


class ChannelGate(nn.Module):
    """Trọng số theo kênh, tính từ trung bình toàn ảnh."""

    def __init__(self, cin, reduction=16):
        """Tạo các lớp."""
        super().__init__()
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(cin, cin // reduction, kernel_size=1, bias=True, padding=0)
        self.relu = nn.ReLU()
        self.fc2 = nn.Conv2d(cin // reduction, cin, kernel_size=1, bias=True, padding=0)
        self.gate_activation = nn.Sigmoid()

    def forward(self, x):
        """Lan truyền xuôi."""
        g = self.gate_activation(self.fc2(self.relu(self.fc1(self.global_avgpool(x)))))
        return x * g


class OSBlock(nn.Module):
    """4 nhánh có vùng nhìn khác nhau, cộng lại qua ChannelGate, nối tắt."""

    def __init__(self, cin, cout, reduction=4):
        """Tạo các lớp."""
        super().__init__()
        mid = cout // reduction
        self.conv1 = Conv1x1(cin, mid)
        self.conv2a = LightConv3x3(mid, mid)
        self.conv2b = nn.Sequential(*[LightConv3x3(mid, mid) for _ in range(2)])
        self.conv2c = nn.Sequential(*[LightConv3x3(mid, mid) for _ in range(3)])
        self.conv2d = nn.Sequential(*[LightConv3x3(mid, mid) for _ in range(4)])
        self.gate = ChannelGate(mid)
        self.conv3 = Conv1x1Linear(mid, cout)
        self.downsample = Conv1x1Linear(cin, cout) if cin != cout else None

    def forward(self, x):
        """Lan truyền xuôi."""
        x1 = self.conv1(x)
        branches = (self.conv2a, self.conv2b, self.conv2c, self.conv2d)
        x2 = sum(self.gate(branch(x1)) for branch in branches)
        identity = self.downsample(x) if self.downsample is not None else x
        return F.relu(self.conv3(x2) + identity)


class OSNet(nn.Module):
    """OSNet x1.0, bỏ lớp phân loại."""

    def __init__(self, channels=(64, 256, 384, 512), feature_dim=512):
        """Tạo các lớp."""
        super().__init__()
        c = channels
        self.conv1 = ConvLayer(3, c[0], 7, stride=2, padding=3)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = nn.Sequential(OSBlock(c[0], c[1]), OSBlock(c[1], c[1]),
                                   nn.Sequential(Conv1x1(c[1], c[1]), nn.AvgPool2d(2, stride=2)))
        self.conv3 = nn.Sequential(OSBlock(c[1], c[2]), OSBlock(c[2], c[2]),
                                   nn.Sequential(Conv1x1(c[2], c[2]), nn.AvgPool2d(2, stride=2)))
        self.conv4 = nn.Sequential(OSBlock(c[2], c[3]), OSBlock(c[3], c[3]))
        self.conv5 = Conv1x1(c[3], c[3])
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(c[3], feature_dim), nn.BatchNorm1d(feature_dim), nn.ReLU())

    def forward(self, x):
        """Ảnh (N, 3, H, W) -> đặc trưng (N, 512)."""
        x = self.maxpool(self.conv1(x))
        for layer in (self.conv2, self.conv3, self.conv4, self.conv5):
            x = layer(x)
        return self.fc(self.global_avgpool(x).flatten(1))


def load_osnet(weights):
    """Nạp OSNet từ checkpoint, bỏ lớp phân loại và tiền tố "module."."""
    state = torch.load(str(weights), map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    state = {k.replace("module.", "", 1): v for k, v in state.items() if "classifier" not in k}
    model = OSNet()
    model.load_state_dict(state)
    return model.eval()


class Embedder:
    """fp16 trên GPU (CPU: fp32), luôn chạy đúng 1 cỡ batch vì MPS phải biên dịch lại cho mỗi cỡ mới."""
    SIZE = (128, 256)                                     # (rộng, cao) như lúc train

    def __init__(self, weights, device, batch=64):
        """Nạp trọng số và chạy thử 1 lần để biên dịch trước khi vào video."""
        self.device, self.batch = device, batch
        self.dtype = torch.float32 if device == "cpu" else torch.float16
        self.model = load_osnet(weights).to(device, self.dtype)
        self.mean = channel_tensor(IMAGENET_MEAN, device)
        self.std = channel_tensor(IMAGENET_STD, device)
        self([np.zeros((256, 128, 3), np.uint8)])

    @torch.no_grad()
    def __call__(self, crops):
        """List ảnh BGR -> (N, 512), mỗi hàng chuẩn hoá L2."""
        out = [np.zeros((0, 512))]
        for i in range(0, len(crops), self.batch):
            part = crops[i:i + self.batch]
            padded = part + [part[-1]] * (self.batch - len(part))
            x = crops_to_tensor(padded, self.SIZE, self.device).float()
            x = (x - self.mean) / self.std
            features = F.normalize(self.model(x.to(self.dtype)).float(), dim=1)
            out.append(features[:len(part)].cpu().numpy())
        return np.concatenate(out).astype(np.float64)
