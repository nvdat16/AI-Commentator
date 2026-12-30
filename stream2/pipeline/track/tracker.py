"""BoT-SORT của ultralytics gọi trực tiếp, với chuyển động camera do pipeline tính sẵn."""
import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.track import TRACKER_MAP
from ultralytics.utils import YAML, IterableSimpleNamespace

import config
from pipeline.common.geometry import clip_boxes


class ExternalGMC:
    """Thay GMC của ultralytics. warp được đặt trước mỗi lần cập nhật tracker và chỉ dùng 1 lần."""
    method = "external"                              # khác None -> tracker gọi apply()

    def __init__(self):
        """Mặc định camera đứng yên."""
        self.reset_params()

    def apply(self, raw_frame=None, detections=None):
        """Tracker gọi để lấy warp của frame này."""
        warp = self.warp
        self.reset_params()
        return warp

    def reset_params(self):
        """Đặt lại camera đứng yên."""
        self.warp = np.eye(2, 3)


class Tracker:
    """update*() -> mảng [x1, y1, x2, y2, track_id, score, class, vị trí trong đầu vào] của các track đã xác nhận."""

    def __init__(self):
        """Tạo tracker theo config.TRACKER."""
        cfg = IterableSimpleNamespace(**YAML.load(config.TRACKER))
        self.bot = TRACKER_MAP[cfg.tracker_type](args=cfg)
        self.bot.gmc = ExternalGMC()

    def set_camera_motion(self, affine):
        """affine 2x3 frame trước -> frame này, None = coi như đứng yên. Gọi trước update*()."""
        if affine is not None:
            self.bot.gmc.warp = np.array(affine, np.float64)
        else:
            self.bot.gmc.reset_params()

    def update(self, boxes, conf, cls, frame):
        """Cập nhật bằng box của detector."""
        data = np.c_[boxes, conf, cls].astype(np.float32).reshape(-1, 6)
        tracks = self.bot.update(Boxes(data, frame.shape[:2]), frame)
        tracks = np.asarray(tracks, np.float32).reshape(-1, 8)
        return clip_boxes(tracks, frame.shape)       # box từ Kalman có thể tràn khỏi khung hình

    def update_from_flow(self, boxes, conf, cls, frame):
        """Cập nhật bằng box dời theo optical flow. Box này không được tạo track mới."""
        args = self.bot.args
        old = args.new_track_thresh
        args.new_track_thresh = float("inf")
        try:
            return self.update(boxes, conf, cls, frame)
        finally:
            args.new_track_thresh = old

    def live(self):
        """Các track vừa được cập nhật ở frame này, kể cả track chưa xác nhận."""
        return [s for s in self.bot.tracked_stracks if s.frame_id == self.bot.frame_id]
