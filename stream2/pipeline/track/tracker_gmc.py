"""BoT-SORT (ultralytics) dùng chuyển động camera do pipeline tính sẵn (pipeline/common/camera.MotionTracker, 320 px)
thay cho GMC riêng của ultralytics (sparseOptFlow ở 960 px mỗi frame, chậm hơn ByteTrack 25% trên GSR 1080p).

Bật bằng yaml tracker có `gmc_external: True` (và `gmc_method: none`), vd trackers/botsort_soccer_ext.yaml.
Mỗi frame, TRƯỚC khi cập nhật tracker: attach(tracker).set(M) với M = homography ảnh frame trước -> frame này
(None = không ước lượng được / cắt cảnh -> đứng yên). Tracker gọi gmc.apply() đúng 1 lần mỗi lần update.
"""
import numpy as np


class ExternalGMC:
    method = "external"                              # khác None -> BYTETracker._pre_first_associate gọi apply()

    def __init__(self):
        self.warp = np.eye(2, 3)
        self._grid, self._grid_shape = None, None

    def set(self, M, shape):
        """M: homography 3x3 (ảnh frame trước -> frame này, full-res) | None; shape: (h, w) ảnh.
        -> warp affine 2x3 cho lần apply kế: affine khớp nhất (bình phương tối thiểu) với M trên lưới điểm phủ ảnh
        (bỏ 20% trên cùng như khi ước lượng M). Lấy thẳng 2 hàng đầu của M thì sai: tịnh tiến của M là độ dời tại
        gốc (0, 0) và bỏ mất phần phối cảnh -> trên GSR warp lệch GMC gốc trung vị 1 px, p95 6 px, IDF1 kém ByteTrack."""
        if M is None:
            self.warp = np.eye(2, 3)
            return
        h, w = shape[:2]
        if self._grid is None or self._grid_shape != (h, w):
            xs, ys = np.meshgrid(np.linspace(0, w, 9), np.linspace(0.2 * h, h, 7))
            self._grid = np.c_[xs.ravel(), ys.ravel(), np.ones(xs.size)]
            self._grid_shape = (h, w)
        q = self._grid @ np.asarray(M, np.float64).T
        dst = q[:, :2] / q[:, 2:3]
        A, *_ = np.linalg.lstsq(self._grid, dst, rcond=None)   # (3, 2): [x y 1] @ A = dst
        self.warp = A.T.copy()

    def set_affine(self, A):
        """A: affine 2x3 (full-res, frame trước -> frame này; MotionTracker.affine) | None -> đứng yên."""
        self.warp = np.eye(2, 3) if A is None else np.asarray(A, np.float64).copy()

    def apply(self, raw_frame=None, detections=None):
        w, self.warp = self.warp, np.eye(2, 3)       # dùng 1 lần: lần update sau mà chưa set -> đứng yên
        return w

    def reset_params(self):
        self.warp = np.eye(2, 3)


def wants_external(tracker_yaml) -> bool:
    from pathlib import Path
    txt = Path(tracker_yaml).read_text().lower()
    return any(line.split("#")[0].replace(" ", "") == "gmc_external:true" for line in txt.splitlines())


def attach(tracker):
    """Thay GMC của tracker (BOTSORT) bằng ExternalGMC (1 lần) -> trả ExternalGMC."""
    if not isinstance(getattr(tracker, "gmc", None), ExternalGMC):
        tracker.gmc = ExternalGMC()
    return tracker.gmc
