"""Chuyển động camera giữa 2 frame liên tiếp + toạ độ ảnh đã bù chuyển động camera (để nối track khi không có H).

- camera_motion(): homography M (ảnh frame trước -> ảnh frame này, full-res) từ optical flow của nền (bỏ cầu thủ,
  bỏ dải trên cùng có bảng tỉ số). Cùng thuật toán với PitchCalibrator._camera_motion.
- stabilise(): mỗi "mảnh" = đoạn frame liên tiếp trong 1 shot mà chuỗi M không đứt -> ánh xạ ảnh frame f về ảnh
  frame đầu mảnh (C_f = C_{f-1} · M_f⁻¹). Hai điểm ở 2 frame khác nhau của cùng mảnh so sánh được với nhau.
"""
import cv2
import numpy as np

FLOW_WIDTH = 640           # optical flow chạy trên frame thu nhỏ
FLOW_IGNORE_TOP = 0.2      # bỏ 20% trên cùng (bảng tỉ số, logo kênh đứng yên -> kéo camera motion về 0)


def gray_small(frame, width=FLOW_WIDTH):
    s = width / frame.shape[1]
    return cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), s


def camera_motion(prev, cur, boxes, s, ignore_top=FLOW_IGNORE_TOP, affine=False):
    """Homography M: ảnh frame trước -> ảnh frame này (full-res), hoặc None nếu không ước lượng được.
    prev, cur: ảnh xám thu nhỏ (gray_small); boxes: box cầu thủ (full-res) để che; s: tỉ lệ thu nhỏ.
    affine=True -> (M, A): thêm A = affine 4 bậc tự do 2x3 (full-res, cv2.estimateAffinePartial2D trên cùng các điểm)
    cho GMC của tracker; ở 320 px A khớp GMC gốc 960 px của ultralytics p95 1.3 px, còn lấy affine từ M thì p95 9.9 px."""
    if affine:
        return _motion_pair(prev, cur, boxes, s, ignore_top)
    return _motion_pair(prev, cur, boxes, s, ignore_top, want_affine=False)[0]


def _motion_pair(prev, cur, boxes, s, ignore_top, want_affine=True):
    mask = np.full(prev.shape, 255, np.uint8)
    mask[: int(ignore_top * prev.shape[0])] = 0
    for x1, y1, x2, y2 in boxes:                       # cầu thủ tự chuyển động -> không dùng
        pad = 0.2 * (x2 - x1)
        mask[max(int((y1 - pad) * s), 0): int((y2 + pad) * s) + 1,
             max(int((x1 - pad) * s), 0): int((x2 + pad) * s) + 1] = 0
    p0 = cv2.goodFeaturesToTrack(prev, maxCorners=300, qualityLevel=0.01, minDistance=8, mask=mask)
    if p0 is None or len(p0) < 30:
        return None, None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(21, 21), maxLevel=3)
    st = st.ravel().astype(bool)
    if st.sum() < 30:
        return None, None
    A = None
    if want_affine:
        A, _ = cv2.estimateAffinePartial2D(p0[st], p1[st], method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if A is not None:
            A = A.astype(np.float64)
            A[:, 2] /= s                                  # ảnh thu nhỏ -> full-res
    M, inl = cv2.findHomography(p0[st], p1[st], cv2.RANSAC, 1.5)
    if M is None or inl.sum() < max(20, 0.5 * st.sum()):
        return None, A
    S = np.diag([s, s, 1.0])
    return np.linalg.inv(S) @ M @ S, A


class MotionTracker:
    """Tính M cho từng frame khi đọc video tuần tự (dùng khi không có PitchCalibrator, vd chạy không --minimap).
    Mặc định 320 px + INTER_LINEAR: 1.4 ms/frame ở 1080p (640 px INTER_AREA: 3.5 ms), lệch so với 640 px trung vị
    0.2 px (ảnh gốc). small() thu nhỏ frame 1 lần, dùng chung cho ShotDetector (update(..., small=))."""

    def __init__(self, width=320):
        self.width, self.prev = width, None
        self.affine = None                     # affine 2x3 của frame vừa update (cho GMC tracker), None = không có

    def small(self, frame):
        """-> (ảnh BGR thu nhỏ, tỉ lệ)."""
        s = self.width / frame.shape[1]
        return cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR), s

    def update(self, small, is_cut, boxes=()):
        """small: kết quả small(frame)."""
        im, s = small
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        M, self.affine = (None, None) if is_cut or self.prev is None else \
            camera_motion(self.prev, gray, boxes, s, affine=True)
        self.prev = gray
        return M


def stabilise(motion, shot_of, hd=None, max_hold=5, hd_break=0.25):
    """motion: {frame: M | None} (M: ảnh frame-1 -> ảnh frame), shot_of: {frame: shot},
    hd: {frame: khoảng cách histogram với frame trước} | None.
    Trả {frame: (mảnh, C)} với C: ảnh frame -> ảnh frame đầu mảnh. Mảnh mới khi: đổi shot, frame không liên tiếp,
    thiếu M mà histogram đổi > hd_break (cắt cảnh ShotDetector bỏ sót, vd cảnh rộng -> cận cảnh cùng màu sân), hoặc
    thiếu M quá `max_hold` frame liền. Thiếu ít hơn: coi camera đi tiếp như M gần nhất."""
    out, piece, C, last_M, miss, prev_f = {}, -1, None, None, 0, None
    for f in sorted(shot_of):
        M = motion.get(f)
        new = prev_f is None or f != prev_f + 1 or shot_of[f] != shot_of[prev_f]
        if not new and M is None:
            miss += 1
            if last_M is None or miss > max_hold or (hd is not None and hd.get(f, 0.0) > hd_break):
                new = True
            else:
                M = last_M
        if new:
            piece, C, last_M, miss = piece + 1, np.eye(3), None, 0
        else:
            if motion.get(f) is not None:
                miss, last_M = 0, M
            C = C @ np.linalg.inv(M)
            C = C / C[2, 2]
        out[f] = (piece, C)
        prev_f = f
    return out


def image_points(boxes, motion, shot_of, hd=None, max_hold=5, hd_break=0.25):
    """boxes: {(frame, track): (x1, y1, x2, y2)} -> {(frame, track): (x, y, h, mảnh)}: điểm chân và chiều cao box
    trong ảnh tham chiếu của mảnh (đầu mảnh), dùng cho IdentityLinker.run(img=)."""
    st = stabilise(motion, shot_of, hd, max_hold, hd_break)
    out = {}
    for (f, t), (x1, y1, x2, y2) in boxes.items():
        if f not in st:
            continue
        piece, C = st[f]
        cx = (x1 + x2) / 2
        x, y = to_ref(C, cx, y2)
        out[(f, t)] = (x, y, (y2 - y1) * zoom(C, cx, y2), piece)
    return out


def load_npz(path):
    """camera_motion.npz (tools/offline/camera_motion.py / run.py) -> (motion {frame: M | None}, hd {frame: float} | None)."""
    z = np.load(path)
    motion = {int(f): (M if ok else None) for f, M, ok in zip(z["frame"], z["M"], z["ok"])}
    hd = {int(f): float(h) for f, h in zip(z["frame"], z["hd"])} if "hd" in z.files else None
    return motion, hd


def to_ref(C, x, y):
    """Điểm (x, y) ảnh frame -> ảnh frame đầu mảnh."""
    v = C @ np.array([x, y, 1.0])
    return v[0] / v[2], v[1] / v[2]


def zoom(C, x, y, d=10.0):
    """Hệ số phóng cục bộ của C quanh (x, y) (độ dài 1 px ở frame -> bao nhiêu px ở ảnh tham chiếu)."""
    a = np.array(to_ref(C, x, y - d / 2))
    b = np.array(to_ref(C, x, y + d / 2))
    return float(np.linalg.norm(b - a) / d)
