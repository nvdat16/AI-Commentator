"""Phát hiện cắt cảnh bằng histogram màu HSV của frame thu nhỏ.

  - cắt cứng: khác frame trước vượt ngưỡng VÀ lớn hơn nhiều lần mức gần đây (camera lia nhanh cũng làm histogram đổi);
  - chuyển cảnh mờ: so với frame cách đó `gradual_window` frame.
"""
from collections import deque

import cv2
import numpy as np


def _histogram(small):
    """Histogram Hue x Saturation đã chuẩn hoá."""
    hsv = cv2.cvtColor(cv2.resize(small, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
    return cv2.normalize(h, h, 1, 0, cv2.NORM_L1)


def _distance(a, b):
    """Khoảng cách Bhattacharyya giữa 2 histogram."""
    return cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)


class ShotDetector:
    """Sau update(): shot_id = số thứ tự shot, last_diff = khoảng cách histogram với frame trước."""

    def __init__(self, threshold=0.4, adaptive=3.0, gradual_threshold=0.5, gradual_window=8, min_shot_len=10,
                 history=30):
        """min_shot_len: số frame bỏ qua sau mỗi lần cắt, để 1 lần chuyển mờ không bị đếm nhiều lần."""
        self.threshold = threshold
        self.adaptive = adaptive
        self.gradual_threshold = gradual_threshold
        self.gradual_window = gradual_window
        self.min_shot_len = min_shot_len
        self.diffs = deque(maxlen=history)               # khoảng cách giữa các frame liền kề gần đây
        self.hists = deque(maxlen=gradual_window + 1)
        self.shot_id = -1
        self.since_cut = 0
        self.last_diff = 0.0

    def update(self, small):
        """small: ảnh BGR đã thu nhỏ. -> True nếu frame này mở đầu shot mới (kể cả frame đầu tiên)."""
        hist = _histogram(small)
        is_cut = not self.hists or self._is_cut(hist)
        if is_cut:
            self.shot_id += 1
            self.since_cut = 0
            self.hists.clear()
        self.since_cut += 1
        self.hists.append(hist)
        return is_cut

    def _is_cut(self, hist):
        """So với các frame trước, cập nhật last_diff."""
        self.last_diff = _distance(self.hists[-1], hist)
        typical = float(np.median(self.diffs)) if self.diffs else 0.0
        self.diffs.append(self.last_diff)
        if self.since_cut < self.min_shot_len:
            return False
        if self.last_diff > max(self.threshold, self.adaptive * typical):
            return True
        window_full = len(self.hists) > self.gradual_window
        return window_full and _distance(self.hists[0], hist) > self.gradual_threshold
