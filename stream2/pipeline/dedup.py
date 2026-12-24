"""Bỏ box trùng KHÁC class trên cùng một người (vd. 'goalkeeper' 0.78 + 'referee' 0.58 chồng khít nhau).

YOLO26 là end2end (NMS-free) -> `agnostic_nms=True` không có tác dụng, mỗi class tự giữ box riêng. Nếu để
nguyên, tracker tạo 2 track cho 1 người. Ở đây: trong các class người (gk/player/ref), sắp theo conf giảm dần,
box nào IoU > ngưỡng với một box KHÁC class đã giữ thì bỏ. Box cùng class không đụng tới (model đã tự lọc,
cặp cùng class chồng nhiều thường là 2 cầu thủ che nhau thật). Bóng không bị ảnh hưởng.
"""
import numpy as np


def cross_class_keep(xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray, person_classes, iou_th: float) -> np.ndarray:
    """Trả về index (theo thứ tự gốc) các box được giữ."""
    n = len(xyxy)
    if n < 2:
        return np.arange(n)
    is_person = np.isin(cls, list(person_classes))
    x1, y1, x2, y2 = xyxy.T
    area = (x2 - x1) * (y2 - y1)
    xx1 = np.maximum(x1[:, None], x1[None]); yy1 = np.maximum(y1[:, None], y1[None])
    xx2 = np.minimum(x2[:, None], x2[None]); yy2 = np.minimum(y2[:, None], y2[None])
    inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
    iou = inter / (area[:, None] + area[None] - inter + 1e-9)
    dup = (iou > iou_th) & (cls[:, None] != cls[None]) & is_person[:, None] & is_person[None]
    removed = np.zeros(n, bool)
    for i in np.argsort(-conf):
        if removed[i]:
            continue
        removed |= dup[i] & (conf < conf[i]) | dup[i] & (conf == conf[i]) & (np.arange(n) > i)
    return np.flatnonzero(~removed)


def add_dedup_callback(detector, person_classes, iou_th: float, counter: dict):
    """Gắn vào ĐẦU danh sách on_predict_postprocess_end -> chạy trước callback tracker (cả .track và .predict)."""
    person_classes = set(int(c) for c in person_classes)

    def _dedup(predictor):
        for i, r in enumerate(predictor.results):
            if r.boxes is None or len(r.boxes) < 2:
                continue
            b = r.boxes
            keep = cross_class_keep(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int),
                                    person_classes, iou_th)
            if len(keep) < len(b):
                counter["removed"] = counter.get("removed", 0) + len(b) - len(keep)
                predictor.results[i] = r[keep]

    detector.callbacks["on_predict_postprocess_end"].insert(0, _dedup)
