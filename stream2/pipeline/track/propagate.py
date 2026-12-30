"""Box ở các frame KHÔNG chạy detector: dời theo optical flow rồi đưa ngược vào tracker.

Box dịch theo trung vị độ dời của lưới điểm bên trong, giữ nguyên kích thước. Dời cả track chưa xác nhận: tracker xoá
chúng nếu lần cập nhật kế tiếp không có box khớp.
"""
import cv2
import numpy as np

import config
from pipeline.common.geometry import clip_boxes

_LK = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
_GRID = np.array([(x, y) for y in np.linspace(0.1, 0.7, 4) for x in np.linspace(0.2, 0.8, 4)])   # tỉ lệ trong box
MIN_POINTS = 3


class BoxPropagator:
    """Mỗi frame: step() để dời box (nếu không detect), rồi seed() với track vừa cập nhật."""

    def __init__(self):
        """Chưa có box nào."""
        self.scale = 1.0
        self.gray = None
        self._frame = None                                       # frame ứng với self.gray
        self.boxes = np.zeros((0, 4), np.float32)
        self.confs = np.zeros(0, np.float32)
        self.clss = np.zeros(0, int)

    def _set_frame(self, frame):
        """Cập nhật ảnh xám, bỏ qua nếu vẫn là frame đó."""
        if self._frame is frame:
            return
        self._frame = frame
        self.scale = min(1.0, config.FLOW_WIDTH / frame.shape[1])
        if self.scale < 1:
            frame = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def seed(self, frame, live, flow_boxes=None):
        """Lấy track vừa cập nhật (Tracker.live) làm điểm xuất phát cho frame sau. flow_boxes: box đã đưa vào tracker ở
        frame này; có thì dùng nó thay cho box Kalman đã làm mượt."""
        if flow_boxes is None:
            boxes = [np.asarray(s.xyxy, np.float32) for s in live]
        else:
            live = [s for s in live if 0 <= int(s.idx) < len(flow_boxes)]
            boxes = [flow_boxes[int(s.idx)] for s in live]
        self.boxes = np.array(boxes, np.float32).reshape(-1, 4)
        self.confs = np.array([float(s.score) for s in live], np.float32)
        self.clss = np.array([int(s.cls) for s in live], int)
        self._set_frame(frame)

    def step(self, frame):
        """-> (boxes xyxy, confs, clss) dời từ frame trước sang frame này."""
        boxes = clip_boxes(self._flow(frame), frame.shape)
        keep = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
        return boxes[keep], self.confs[keep], self.clss[keep]

    def _flow(self, frame):
        """Box đã dời, chưa cắt theo khung hình."""
        prev = self.gray
        self._set_frame(frame)
        boxes = self.boxes.copy()
        if not len(boxes) or prev is None:
            return boxes
        size = boxes[:, 2:] - boxes[:, :2]
        points = boxes[:, None, :2] + size[:, None] * _GRID
        points = points.reshape(-1, 1, 2).astype(np.float32) * np.float32(self.scale)
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(prev, self.gray, points, None, **_LK)
        shift = ((moved - points) / np.float32(self.scale)).reshape(len(boxes), -1, 2)
        ok = ok.reshape(len(boxes), -1).astype(bool)
        for i in range(len(boxes)):
            if ok[i].sum() >= MIN_POINTS:
                boxes[i] += np.tile(np.median(shift[i][ok[i]], 0), 2)
        return boxes
