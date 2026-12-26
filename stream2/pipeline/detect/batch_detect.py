"""Detect keyframe theo lô trên luồng riêng (run.py --det-batch N).

Lịch keyframe (đầu video, cắt cảnh, mỗi --phi frame) chỉ phụ thuộc ảnh, không phụ thuộc tracker, nên xác định trước
được. Hai luồng nền:
  1. đọc frame + tìm cắt cảnh + xếp lịch keyframe, gom N keyframe thành 1 lô;
  2. chạy detector trên lô, lọc box trùng, tách bóng.
Luồng chính nhận frame đúng thứ tự, chờ kết quả detect ở keyframe rồi cập nhật tracker tuần tự như cũ. Đổi lại kết quả
trễ tối đa ~N x phi frame (nhìn trước), không hợp nếu cần trả kết quả ngay từng frame.
"""
import queue
import threading
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Optional

import numpy as np

from pipeline.common.async_ocr import AsyncWorker
from pipeline.detect.dedup import cross_class_keep


@dataclass
class Detection:
    boxes: np.ndarray                     # xyxy, ảnh gốc
    conf: np.ndarray
    cls: np.ndarray
    ball: Optional[tuple]                 # (cx, cy, w, conf)
    feats: Optional[list]                 # feature map 1 ảnh theo leg_head.LAYERS
    speed: dict


class KeyDetector:
    """Detector (ultralytics .predict) cho 1 lô ảnh cùng cỡ, KHÔNG gọi tracker. Lọc bóng / box trùng giống
    ball.add_ball_callback và dedup.add_dedup_callback."""

    def __init__(self, model_path, kw, ball=None, dedup=None, feat_layers=()):
        """ball: (class, conf tối thiểu, bề rộng tối đa theo tỉ lệ ảnh) | None; dedup: (class người, IoU, counter) | None."""
        from ultralytics import YOLO
        self.model, self.kw, self.ball, self.dedup = YOLO(model_path), kw, ball, dedup
        self.feat_layers, self._feats = tuple(feat_layers), {}
        if self.feat_layers:                                # predictor tạo xong mới có model thật (đã fuse)
            self.model.add_callback("on_predict_start", self._hook)
        self._hooked = False

    def _hook(self, predictor):
        if self._hooked:
            return
        for i in self.feat_layers:
            predictor.model.model.model[i].register_forward_hook(
                lambda m, a, out, i=i: self._feats.__setitem__(i, out))
        self._hooked = True

    def __call__(self, frames):
        res = self.model.predict(list(frames), **self.kw)
        out = []
        for k, r in enumerate(res):
            d = r.boxes.data.cpu().numpy()
            xyxy, conf, cls = d[:, :4], d[:, 4], d[:, 5].astype(int)
            ball = None
            if self.ball is not None:
                c, th, max_w = self.ball
                m = cls == c
                ok = np.flatnonzero(m & (conf >= th) & (xyxy[:, 2] - xyxy[:, 0] <= max_w * r.orig_shape[1]))
                if len(ok):
                    j = ok[conf[ok].argmax()]
                    x1, y1, x2, y2 = xyxy[j].tolist()
                    ball = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, float(conf[j]))
                xyxy, conf, cls = xyxy[~m], conf[~m], cls[~m]
            if self.dedup is not None:
                person, iou, counter = self.dedup
                keep = cross_class_keep(xyxy, conf, cls, person, iou)
                counter["removed"] += len(xyxy) - len(keep)
                xyxy, conf, cls = xyxy[keep], conf[keep], cls[keep]
            feats = [self._feats[i][k:k + 1] for i in self.feat_layers] or None
            out.append(Detection(xyxy, conf, cls, ball, feats, r.speed))
        self._feats.clear()
        return out


_END = object()


def lookahead(frames, plan, detect, batch, phi, device):
    """frames: iterator (idx, ảnh); plan(idx, ảnh) -> (info, is_key); detect(list ảnh) -> list Detection.
    Yield (idx, ảnh, info, is_key, Future | None) đúng thứ tự. Lỗi ở luồng nền được ném lại ở luồng chính."""
    # hàng đợi phải chứa trọn 1 lô keyframe, nếu không luồng chính chờ lô chưa đầy còn luồng đọc chờ hàng đợi
    q = queue.Queue(maxsize=2 * phi * batch + 1)
    stop = threading.Event()

    def run_batch(job):
        try:
            for (_, fut), det in zip(job, detect([f for f, _ in job])):
                fut.set_result(det)
        except BaseException as e:                          # noqa: BLE001 - luồng chính nhận qua fut.result()
            for _, fut in job:
                if not fut.done():
                    fut.set_exception(e)

    worker = AsyncWorker(run_batch, maxsize=2, device=device, name="detect")

    def put(x):
        while not stop.is_set():
            try:
                q.put(x, timeout=0.5)
                return
            except queue.Full:
                pass

    def read():
        pend = []
        try:
            for idx, frame in frames:
                if stop.is_set():
                    return
                info, is_key = plan(idx, frame)
                fut = None
                if is_key:
                    fut = Future()
                    pend.append((frame, fut))
                    if len(pend) >= batch:
                        worker.submit(pend)
                        pend = []
                put((idx, frame, info, is_key, fut))
            if pend:
                worker.submit(pend)
            put(_END)
        except BaseException as e:                          # noqa: BLE001
            put(e)

    t = threading.Thread(target=read, name="reader", daemon=True)
    t.start()
    try:
        while True:
            x = q.get()
            if x is _END:
                break
            if isinstance(x, BaseException):
                raise RuntimeError("luồng đọc frame lỗi") from x
            yield x
    finally:
        stop.set()
        t.join(timeout=5)
        worker.close()
