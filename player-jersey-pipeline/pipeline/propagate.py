"""Dự đoán bbox ở các frame KHÔNG chạy detector (run.py --phi N): detector + tracker chỉ chạy mỗi N frame, frame ở giữa
lấy bbox bằng optical flow rồi đưa ngược vào tracker (flow-track).

  flow-track: optical flow Lucas-Kanade trên lưới điểm trong từng box, frame trước -> frame này; box dịch theo trung vị
          độ dời của các điểm theo được (giữ nguyên kích thước), bắt được cả camera lia / zoom chậm. Box flow được đưa
          NGƯỢC vào tracker như detection giả ở mọi frame dự đoán -> tracker cập nhật từng frame (Kalman, track_buffer
          tính theo frame thật), ID ở frame dự đoán do tracker gán, và ở frame detect kế tiếp tracker chỉ phải ghép qua
          1 frame thay vì N frame. Detection giả không được tạo track mới. Flow chạy cho mọi track tracker vừa cập nhật,
          KỂ CẢ track chưa xác nhận (ByteTrack xoá track chưa xác nhận nếu lần update kế tiếp không có detection khớp).
          So với chỉ flow / Kalman: experiments/det_every_2026-12-04, experiments/flow_track_2026-12-05.
"""
import cv2
import numpy as np

_LK = dict(winSize=(15, 15), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
_GX = np.linspace(0.2, 0.8, 4)
_GY = np.linspace(0.1, 0.7, 4)


class BoxPropagator:
    def __init__(self, width=0):
        """width > 0 (run.py --flow-width): optical flow trên ảnh xám thu về bề rộng này, và ảnh xám của 1 frame chỉ
        tính 1 lần (step rồi seed_from_tracker dùng chung). 0: ảnh gốc."""
        self.width, self.scale = width, 1.0
        self._src = None                                         # frame của ảnh xám trong self.gray
        self.gray = None
        self.boxes = np.zeros((0, 4), np.float32)
        self.ids = np.zeros(0, int)
        self.confs = np.zeros(0, np.float32)
        self.clss = np.zeros(0, int)

    def _gray(self, frame):
        if not self.width:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._src is frame:
            return self.gray
        self._src = frame
        self.scale = min(1.0, self.width / frame.shape[1])
        if self.scale < 1:
            frame = cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def keyframe(self, frame, boxes, ids, confs, clss):
        """Điểm xuất phát flow cho frame sau."""
        self.boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        self.ids, self.confs, self.clss = np.asarray(ids), np.asarray(confs, np.float32), np.asarray(clss)
        self.gray = self._gray(frame)

    def seed_from_tracker(self, frame, tracker, flow_boxes=None):
        """Lấy các track tracker vừa cập nhật ở frame này (cả track chưa xác nhận) làm điểm xuất phát flow.
        flow_boxes = box đã đưa vào tracker ở frame dự đoán (giữ vị trí flow, không lấy box Kalman đã làm mượt)."""
        live = [s for s in tracker.tracked_stracks if s.frame_id == tracker.frame_id]
        if flow_boxes is not None:
            live = [s for s in live if 0 <= int(s.idx) < len(flow_boxes)]
            boxes = [flow_boxes[int(s.idx)] for s in live]
        else:
            boxes = [np.asarray(s.xyxy, np.float32) for s in live]
        self.keyframe(frame, np.array(boxes, np.float32).reshape(-1, 4), [int(s.track_id) for s in live],
                      [float(s.score) for s in live], [int(s.cls) for s in live])

    def step(self, frame):
        """-> (boxes xyxy, ids, confs, clss) dời theo optical flow từ frame trước sang frame này."""
        h, w = frame.shape[:2]
        out = self._flow(frame)
        boxes = out[0]
        if len(boxes):
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
            keep = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
            out = tuple(v[keep] for v in out)
        return out

    def _flow(self, frame):
        prev = self.gray
        gray = self._gray(frame)
        s = self.scale
        boxes = self.boxes.copy()
        if len(boxes) and prev is not None:
            x1, y1, x2, y2 = boxes.T
            px = (x1[:, None, None] + (x2 - x1)[:, None, None] * _GX[None, None, :]) + 0 * _GY[None, :, None]
            py = (y1[:, None, None] + (y2 - y1)[:, None, None] * _GY[None, :, None]) + 0 * _GX[None, None, :]
            pts = np.stack([px, py], -1).reshape(-1, 1, 2).astype(np.float32) * np.float32(s)
            nxt, ok, _ = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None, **_LK)
            d = ((nxt - pts) / np.float32(s)).reshape(len(boxes), -1, 2)
            ok = ok.reshape(len(boxes), -1).astype(bool)
            for i in range(len(boxes)):
                if ok[i].sum() >= 3:
                    boxes[i] += np.tile(np.median(d[i][ok[i]], 0), 2)
        self.gray, self.boxes = gray, boxes                      # frame sau dịch tiếp từ vị trí này
        return boxes.copy(), self.ids.copy(), self.confs.copy(), self.clss.copy()


def feed_tracker(tracker, frame, boxes, confs, clss):
    """Cập nhật tracker bằng box dự đoán (detection giả). Không cho tạo track mới (new_track_thresh = inf).
    -> mảng [x1, y1, x2, y2, track_id, score, cls, idx] các track đã xác nhận, như model.track()."""
    from ultralytics.engine.results import Boxes

    data = (np.c_[boxes, confs, clss].astype(np.float32) if len(boxes) else np.zeros((0, 6), np.float32))
    old, reid = tracker.args.new_track_thresh, getattr(tracker.args, "with_reid", False)
    tracker.args.new_track_thresh = float("inf")
    tracker.args.with_reid = False                    # box flow: không tính embedding ReID (chỉ ở frame detect)
    try:
        out = tracker.update(Boxes(data, frame.shape[:2]), frame)
    finally:
        tracker.args.new_track_thresh = old
        tracker.args.with_reid = reid
    out = np.asarray(out, np.float32).reshape(-1, 8)
    h, w = frame.shape[:2]
    out[:, [0, 2]] = out[:, [0, 2]].clip(0, w)
    out[:, [1, 3]] = out[:, [1, 3]].clip(0, h)
    return out

