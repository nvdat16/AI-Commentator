"""Detect cầu thủ và bóng ở keyframe, theo batch, trên luồng riêng.

Lịch keyframe (đầu video, cắt cảnh, mỗi DET_EVERY frame) chỉ phụ thuộc ảnh nên xác định trước được. Hai luồng nền:
  1. đọc frame, xếp lịch keyframe, gom DET_BATCH keyframe thành 1 batch;
  2. chạy detector trên batch, tách bóng, bỏ box trùng.
"""
import queue
import threading
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Optional

import numpy as np
from ultralytics import YOLO

import config
from pipeline.common.geometry import iou
from pipeline.common.worker import AsyncWorker
from pipeline.jersey.leg_head import LAYERS


@dataclass
class Detection:
    """Kết quả detect của 1 ảnh."""
    boxes: np.ndarray                     # xyxy, ảnh gốc, chỉ cầu thủ và thủ môn
    conf: np.ndarray
    cls: np.ndarray
    ball: Optional[tuple]                 # (cx, cy, w, conf)
    feats: list                           # feature map của ảnh này theo leg_head.LAYERS
    n_dup: int                            # số box trùng đã bỏ


def cross_class_keep(xyxy, conf, cls, iou_th):
    """Vị trí các box được giữ. YOLO26 không có NMS giữa các class nên 1 người có thể có cả box 'player' và 'goalkeeper'
    -> bỏ box yếu hơn. Box cùng class chồng nhau thường là 2 người thật nên giữ."""
    n = len(xyxy)
    duplicate = (iou(xyxy, xyxy) > iou_th) & (cls[:, None] != cls[None])
    removed = np.zeros(n, bool)
    for i in np.argsort(-conf):
        if removed[i]:
            continue
        weaker = conf < conf[i]
        tie_after = (conf == conf[i]) & (np.arange(n) > i)
        removed |= duplicate[i] & (weaker | tie_after)
    return np.flatnonzero(~removed)


def _best_ball(xyxy, conf, image_width):
    """Bóng chắc nhất và không quá to -> (cx, cy, w, conf), hoặc None."""
    width = xyxy[:, 2] - xyxy[:, 0]
    valid = np.flatnonzero((conf >= config.BALL_CONF) & (width <= config.BALL_MAX_W * image_width))
    if not len(valid):
        return None
    best = valid[conf[valid].argmax()]
    x1, y1, x2, y2 = xyxy[best].tolist()
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, float(conf[best])


class KeyDetector:
    """YOLO cho 1 batch ảnh cùng cỡ, giữ lại đặc trưng ở các lớp mà leg-head cần."""

    def __init__(self, device):
        """Nạp config.DET_MODEL."""
        self.model = YOLO(str(config.DET_MODEL))
        self.names = self.model.names
        ids = {name: i for i, name in self.names.items()}
        self.ball = ids[config.BALL_CLASS]
        classes = sorted([*(ids[c] for c in config.PLAYER_CLASSES), self.ball])
        self.kw = dict(conf=config.DET_CONF, imgsz=config.DET_IMGSZ, device=device, verbose=False, classes=classes)
        self._feats, self._hooked = {}, False
        self.model.add_callback("on_predict_start", self._hook)     # predictor tạo xong mới có model đã fuse

    def _hook(self, predictor):
        """Gắn hook lấy đặc trưng, chỉ 1 lần."""
        if self._hooked:
            return
        for i in LAYERS:
            predictor.model.model.model[i].register_forward_hook(self._keep_feature(i))
        self._hooked = True

    def _keep_feature(self, layer):
        """Hook lưu đầu ra của 1 lớp."""
        def save(_module, _inputs, output):
            """Lưu đầu ra vào _feats."""
            self._feats[layer] = output
        return save

    def __call__(self, frames):
        """List ảnh BGR -> list Detection."""
        results = self.model.predict(list(frames), **self.kw)
        out = [self._parse(k, r) for k, r in enumerate(results)]
        self._feats.clear()
        return out

    def _parse(self, k, result):
        """Kết quả YOLO của ảnh thứ k trong batch -> Detection."""
        data = result.boxes.data.cpu().numpy()
        xyxy, conf, cls = data[:, :4], data[:, 4], data[:, 5].astype(int)
        is_ball = cls == self.ball
        ball = _best_ball(xyxy[is_ball], conf[is_ball], result.orig_shape[1])
        xyxy, conf, cls = xyxy[~is_ball], conf[~is_ball], cls[~is_ball]
        keep = cross_class_keep(xyxy, conf, cls, config.DEDUP_IOU)
        feats = [self._feats[i][k:k + 1] for i in LAYERS]
        return Detection(xyxy[keep], conf[keep], cls[keep], ball, feats, len(xyxy) - len(keep))


_END = object()


class KeyframeStream:
    """Lặp ra (số frame, ảnh, thông tin, Future[Detection] | None) đúng thứ tự frame. Lỗi ở luồng nền được ném lại ở
    luồng chính."""

    def __init__(self, frames, plan, detect, device):
        """frames: iterator (số frame, ảnh); plan(số frame, ảnh) -> (thông tin, là keyframe?);
        detect(list ảnh) -> list Detection."""
        self.frames, self.plan, self.detect = frames, plan, detect
        # hàng đợi phải chứa trọn 1 batch keyframe, nếu không luồng chính và luồng đọc chờ nhau
        self.queue = queue.Queue(maxsize=2 * config.DET_EVERY * config.DET_BATCH + 1)
        self.stop = threading.Event()
        self.worker = AsyncWorker(self._run_batch, maxsize=2, device=device, name="detect")

    def __iter__(self):
        """Bắt đầu đọc và yield từng frame; dừng 2 luồng nền khi kết thúc."""
        reader = threading.Thread(target=self._read, name="reader", daemon=True)
        reader.start()
        try:
            while (item := self.queue.get()) is not _END:
                if isinstance(item, BaseException):
                    raise RuntimeError("luồng đọc frame lỗi") from item
                yield item
        finally:
            self.stop.set()
            reader.join(timeout=5)
            self.worker.close()

    def _run_batch(self, batch):
        """batch: [(ảnh, Future)]. Chạy trên luồng detect."""
        try:
            results = self.detect([frame for frame, _ in batch])
            for (_, future), detection in zip(batch, results):
                future.set_result(detection)
        except BaseException as e:                          # noqa: BLE001 - luồng chính nhận qua future.result()
            for _, future in batch:
                if not future.done():
                    future.set_exception(e)

    def _put(self, item):
        """Đưa vào hàng đợi, bỏ cuộc nếu luồng chính đã dừng."""
        while not self.stop.is_set():
            try:
                self.queue.put(item, timeout=0.5)
                return
            except queue.Full:
                pass

    def _read(self):
        """Vòng lặp của luồng đọc."""
        try:
            self._read_all()
            self._put(_END)
        except BaseException as e:                          # noqa: BLE001
            self._put(e)

    def _read_all(self):
        """Đọc hết frame, gom keyframe thành batch."""
        batch = []
        for idx, frame in self.frames:
            if self.stop.is_set():
                return
            info, is_key = self.plan(idx, frame)
            future = Future() if is_key else None
            if is_key:
                batch.append((frame, future))
            if len(batch) >= config.DET_BATCH:
                self.worker.submit(batch)
                batch = []
            self._put((idx, frame, info, future))
        if batch:
            self.worker.submit(batch)
