"""Chuyển động camera giữa 2 frame liên tiếp, và toạ độ ảnh đã bù chuyển động camera (để nối track đứt)."""
import cv2
import numpy as np

IGNORE_TOP = 0.2           # bảng tỉ số, logo kênh đứng yên -> kéo chuyển động về 0
MIN_POINTS = 30


def _background_mask(shape, boxes, scale):
    """Mask nền: bỏ dải trên cùng và cầu thủ (cầu thủ tự chuyển động)."""
    mask = np.full(shape, 255, np.uint8)
    mask[:int(IGNORE_TOP * shape[0])] = 0
    for x1, y1, x2, y2 in boxes:
        pad = 0.2 * (x2 - x1)
        top = max(int((y1 - pad) * scale), 0)
        bottom = int((y2 + pad) * scale) + 1
        left = max(int((x1 - pad) * scale), 0)
        right = int((x2 + pad) * scale) + 1
        mask[top:bottom, left:right] = 0
    return mask


def _track_background(prev, cur, mask):
    """Điểm nền ở 2 ảnh -> (điểm trước, điểm sau), None nếu quá ít điểm."""
    p0 = cv2.goodFeaturesToTrack(prev, maxCorners=300, qualityLevel=0.01, minDistance=8, mask=mask)
    if p0 is None or len(p0) < MIN_POINTS:
        return None
    p1, status, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(21, 21), maxLevel=3)
    ok = status.ravel().astype(bool)
    if ok.sum() < MIN_POINTS:
        return None
    return p0[ok], p1[ok]


def camera_motion(prev, cur, boxes, scale):
    """prev, cur: ảnh xám đã thu nhỏ; boxes ở ảnh gốc. -> (homography để nối track, affine 2x3 cho tracker) theo toạ độ
    ảnh gốc, frame trước -> frame này. None = không rõ. Lấy affine từ homography thì kém chính xác hơn."""
    points = _track_background(prev, cur, _background_mask(prev.shape, boxes, scale))
    if points is None:
        return None, None
    p0, p1 = points
    affine, _ = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if affine is not None:
        affine = affine.astype(np.float64)
        affine[:, 2] /= scale                         # ảnh thu nhỏ -> ảnh gốc
    homography, inliers = cv2.findHomography(p0, p1, cv2.RANSAC, 1.5)
    if homography is None or inliers.sum() < max(20, 0.5 * len(p0)):
        return None, affine
    to_small = np.diag([scale, scale, 1.0])
    return np.linalg.inv(to_small) @ homography @ to_small, affine


class MotionTracker:
    """Chuyển động camera của từng frame so với frame trước."""

    def __init__(self, width=320):
        """width: bề rộng ảnh thu nhỏ."""
        self.width = width
        self.prev = None

    def small(self, frame):
        """-> (ảnh BGR thu nhỏ, tỉ lệ). Dùng chung cho ShotDetector."""
        scale = self.width / frame.shape[1]
        return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR), scale

    def update(self, small, is_cut, boxes):
        """small: kết quả small(frame); boxes: box của frame trước. -> như camera_motion()."""
        image, scale = small
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        prev, self.prev = self.prev, gray
        if is_cut or prev is None:
            return None, None
        return camera_motion(prev, gray, boxes, scale)


def stabilise(motion, shot_of, hist_diff, max_hold=5, hd_break=0.25):
    """-> {frame: (mảnh, C)}, C đưa ảnh của frame về ảnh của frame đầu mảnh.
    Mảnh mới khi: đổi shot, frame không liên tiếp, thiếu homography mà histogram đổi > hd_break (cắt cảnh bị bỏ sót),
    hoặc thiếu quá max_hold frame liền. Thiếu ít hơn thì coi camera đi tiếp như lần gần nhất."""
    out = {}
    piece, C, last_M, missing, prev = -1, None, None, 0, None
    for f in sorted(shot_of):
        M = motion.get(f)
        is_new = prev is None or f != prev + 1 or shot_of[f] != shot_of[prev]
        if not is_new and M is None:
            missing += 1
            is_new = last_M is None or missing > max_hold or hist_diff.get(f, 0.0) > hd_break
            M = last_M
        elif not is_new:
            missing, last_M = 0, M

        if is_new:
            piece, C, last_M, missing = piece + 1, np.eye(3), None, 0
        else:
            C = C @ np.linalg.inv(M)
            C = C / C[2, 2]
        out[f] = (piece, C)
        prev = f
    return out


def to_ref(C, x, y):
    """Điểm (x, y) của frame -> toạ độ ở ảnh tham chiếu."""
    v = C @ np.array([x, y, 1.0])
    return v[0] / v[2], v[1] / v[2]


def zoom(C, x, y, d=10.0):
    """1 px quanh (x, y) ở frame ứng với bao nhiêu px ở ảnh tham chiếu."""
    a = np.array(to_ref(C, x, y - d / 2))
    b = np.array(to_ref(C, x, y + d / 2))
    return float(np.linalg.norm(b - a) / d)


def image_points(boxes, motion, shot_of, hist_diff):
    """{(frame, track): box} -> {(frame, track): (x, y, h, mảnh)}: điểm chân và chiều cao trong ảnh tham chiếu."""
    stable = stabilise(motion, shot_of, hist_diff)
    out = {}
    for (f, t), (x1, y1, x2, y2) in boxes.items():
        piece, C = stable[f]
        cx = (x1 + x2) / 2
        x, y = to_ref(C, cx, y2)
        out[(f, t)] = (x, y, (y2 - y1) * zoom(C, cx, y2), piece)
    return out
