"""Phép tính trên box (x1, y1, x2, y2)."""
import numpy as np


def area(boxes):
    """Diện tích từng box."""
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def intersection(a, b):
    """Diện tích giao của mọi cặp box -> mảng (len(a), len(b))."""
    w = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    h = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    return np.clip(w, 0, None) * np.clip(h, 0, None)


def iou(a, b):
    """IoU của mọi cặp box -> mảng (len(a), len(b))."""
    inter = intersection(a, b)
    union = area(a)[:, None] + area(b)[None] - inter
    return inter / (union + 1e-9)


def crop(frame, box):
    """Phần ảnh nằm trong box (không copy)."""
    x1, y1, x2, y2 = (int(v) for v in box[:4])
    return frame[y1:y2, x1:x2]


def clip_boxes(boxes, shape):
    """Cắt box (sửa tại chỗ) cho nằm trong khung hình."""
    h, w = shape[:2]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return boxes
