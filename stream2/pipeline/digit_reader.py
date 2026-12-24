"""Đọc số áo bằng detector chữ số (YOLO, 10 class '0'..'9') trên crop TOÀN THÂN cầu thủ (run.py --reader yolo).

Thay cho legibility -> torso -> PARSeq: detector tự quyết định có thấy chữ số hay không (không thấy = không đọc).
Ghép số: lấy chữ số conf cao nhất, thêm tối đa 1 chữ số nữa nếu cùng hàng và cùng cỡ với nó, sắp theo x.
prob = trung bình nhân conf các chữ số -> dùng chung TrackletVoter (lọc prob < 0.2, tổng > 1.0). Không dùng tích:
tích làm số 2 chữ số bị loại ở ngưỡng 0.2 nhiều hơn hẳn (video1, 2026-12-09: 25% lần đọc 2 chữ số vs 0% 1 chữ số).
"""
from typing import List, Tuple

import numpy as np
from ultralytics import YOLO


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def compose_number(xyxy: np.ndarray, cls: np.ndarray, conf: np.ndarray, names: dict) -> Tuple[str, float]:
    """Các box chữ số của 1 crop -> (số, prob). Không có chữ số -> ('', 0.0)."""
    if len(conf) == 0:
        return "", 0.0
    order = np.argsort(-conf)
    best = order[0]
    keep = [best]
    b0 = xyxy[best]
    h0, cy0 = b0[3] - b0[1], (b0[1] + b0[3]) / 2
    for j in order[1:]:
        b = xyxy[j]
        h, cy = b[3] - b[1], (b[1] + b[3]) / 2
        same_row = abs(cy - cy0) < 0.5 * h0
        same_size = 0.6 <= h / max(h0, 1e-6) <= 1.67
        if same_row and same_size and _iou(b, b0) < 0.3:   # IoU lớn = cùng 1 chữ số bị detect 2 class
            keep.append(j)
            break
    keep.sort(key=lambda j: xyxy[j][0] + xyxy[j][2])
    label = "".join(str(names[int(cls[j])]) for j in keep)
    return label, float(np.prod(conf[keep]) ** (1.0 / len(keep)))   # trung bình nhân: số 2 chữ số không bị phạt


class DigitJerseyReader:
    def __init__(self, weights, device: str, imgsz: int = 320, conf: float = 0.25):
        self.model = YOLO(str(weights))
        self.device, self.imgsz, self.conf = device, imgsz, conf
        self.names = self.model.names

    def predict(self, crops_bgr: List[np.ndarray]) -> List[Tuple[str, float]]:
        if not crops_bgr:
            return []
        out = []
        for r in self.model.predict(crops_bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False):
            bx = r.boxes
            if bx is None or len(bx) == 0:
                out.append(("", 0.0))
                continue
            out.append(compose_number(bx.xyxy.cpu().numpy(), bx.cls.cpu().numpy(), bx.conf.cpu().numpy(),
                                      self.names))
        return out
