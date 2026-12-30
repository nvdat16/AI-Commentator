"""Queue frame giữa stream 1 và một stream nhận.

Mỗi stream nhận có queue riêng nên stream chậm không giữ chân stream nhanh. Ảnh dùng chung giữa các queue, không copy, nên
chỉ đọc: muốn vẽ lên ảnh thì gọi frame.image.copy().
"""
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

PTS_EPS = 1e-6            # sai số khi so thời điểm frame


@dataclass(frozen=True, eq=False)
class Frame:
    """1 frame từ nguồn."""
    index: int            # số thứ tự từ 0; giữ nguyên kể cả khi có frame bị bỏ
    pts: float            # giây kể từ frame đầu
    captured: float       # time.monotonic() lúc frame xuất hiện
    image: np.ndarray     # BGR uint8, chỉ đọc

    @property
    def age(self):
        """Số giây đã trôi qua từ lúc frame xuất hiện."""
        return time.monotonic() - self.captured


class FrameQueue:
    """Tạo bằng FrameReader.subscribe(). Đọc bằng `for frame in q` hoặc q.get(timeout)."""

    def __init__(self, name, maxsize, drop, fps=None):
        """Khi đầy: drop=True bỏ frame CŨ NHẤT (live, độ trễ có giới hạn), drop=False thì stream 1 chờ (không mất frame).
        fps: chỉ nhận bấy nhiêu frame mỗi giây."""
        if maxsize < 1:
            raise ValueError("maxsize phải >= 1")
        if fps is not None and fps <= 0:
            raise ValueError("fps phải > 0")
        self.name, self.maxsize, self.drop, self.fps = name, maxsize, drop, fps
        self.accepted = 0          # số frame đã vào queue
        self.dropped = 0           # số frame bị bỏ vì stream nhận không kịp
        self._items = deque()
        self._cond = threading.Condition()
        self._next_pts = 0.0       # mốc lấy mẫu kế tiếp khi có fps
        self._ended = False        # nguồn đã hết
        self._closed = False       # stream nhận đã nghỉ
        self._error = None

    def __len__(self):
        """Số frame đang chờ."""
        return len(self._items)

    # --- phía stream nhận ---
    def get(self, timeout=None):
        """Frame kế tiếp, hoặc None khi nguồn đã hết. Quá timeout giây chưa có frame: queue.Empty.
        Nguồn bị lỗi: trả nốt các frame còn trong queue rồi mới báo lỗi."""
        with self._cond:
            if not self._cond.wait_for(lambda: self._items or self._ended or self._closed, timeout):
                raise queue.Empty
            if self._items:
                frame = self._items.popleft()
                self._cond.notify_all()
                return frame
            if self._error is not None:
                raise RuntimeError(f"stream 1 dừng vì lỗi: {self._error}") from self._error
            return None

    def __iter__(self):
        """Yield frame tới khi nguồn hết."""
        while (frame := self.get()) is not None:
            yield frame

    def close(self):
        """Stream nhận nghỉ giữa chừng: bỏ các frame còn lại, stream 1 không gửi hay chờ queue này nữa."""
        with self._cond:
            self._closed = True
            self._items.clear()
            self._cond.notify_all()

    # --- phía stream 1 ---
    def _is_due(self, pts):
        """Frame này có tới lượt lấy mẫu không (theo fps của queue)."""
        if self.fps is None:
            return True
        if pts + PTS_EPS < self._next_pts:
            return False
        while self._next_pts <= pts + PTS_EPS:
            self._next_pts += 1.0 / self.fps
        return True

    def _has_room(self):
        """Hết phải chờ: còn chỗ, hoặc queue đã dừng."""
        return len(self._items) < self.maxsize or self._closed or self._ended

    def _put(self, frame):
        """Thêm 1 frame, xử lý khi đầy theo drop."""
        if not self._is_due(frame.pts):
            return
        with self._cond:
            if not self.drop:
                self._cond.wait_for(self._has_room)
            if self._closed or self._ended:
                return
            if len(self._items) >= self.maxsize:
                self._items.popleft()
                self.dropped += 1
            self._items.append(frame)
            self.accepted += 1
            self._cond.notify_all()

    def _end(self, error=None):
        """Báo nguồn đã hết, chỉ lần gọi đầu có tác dụng."""
        with self._cond:
            if not self._ended:
                self._ended, self._error = True, error
                self._cond.notify_all()
