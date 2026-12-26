"""Camera đang nhìn vào đâu trên sân: pitch keypoints -> homography ảnh (pixel) -> sân (mét).

Mỗi frame:
  1. Model YOLO-pose (Roboflow `sports`, football-pitch-detection.pt) tìm 32 điểm mốc trên sân.
  2. Điểm đủ tin cậy + toạ độ thật của chúng trên sân -> cv2.findHomography (RANSAC).
  3. Kiểm tra H có hợp lý không (lỗi reprojection, sân nhìn thấy có diện tích hợp lý, không nhảy).
  4. Camera chuyển động giữa 2 frame (optical flow) -> dự đoán H từ frame trước. Dùng để
     (a) lấp frame thiếu điểm mốc trong cùng shot, (b) làm mượt H mà không bị trễ khi camera pan.
  Cắt cảnh -> reset() (góc máy mới, H cũ vô nghĩa).
  5. Sau cả video, fill_gaps(): frame vẫn chưa có H (đầu shot trước lần đo đầu tiên, hoặc H mất giữa shot
     tới lần đo tốt tiếp theo) -> lan NGƯỢC từ frame có H phía sau qua chuyển động camera đã lưu (bước 4 chỉ
     lan xuôi được).

Hệ toạ độ sân: gốc (0, 0) = góc sân trái-trên của minimap, x dọc chiều dài (0..L), y dọc chiều rộng
(0..W), đơn vị mét.
"""
import time
from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import cv2
import numpy as np

from pipeline.common.camera import camera_motion


@dataclass(frozen=True)
class PitchConfig:
    """Kích thước sân (mét). Mặc định theo luật FIFA, sân 105 x 68.

    32 điểm mốc giữ ĐÚNG THỨ TỰ keypoint của model Roboflow (SoccerPitchConfiguration trong repo
    roboflow/sports). Nhưng toạ độ dùng kích thước thật: config gốc của Roboflow là sân 120 x 70 với
    vòng cấm sâu 20.15 m (không theo luật), trong khi model nhận ra các vạch THẬT trên sân -> dùng
    toạ độ Roboflow thì homography bị méo.
    """
    length: float = 105.0
    width: float = 68.0
    penalty_box_length: float = 16.5
    penalty_box_width: float = 40.32
    goal_box_length: float = 5.5
    goal_box_width: float = 18.32
    centre_circle_radius: float = 9.15
    penalty_spot_distance: float = 11.0

    @property
    def arc_half_chord(self) -> float:
        """Nửa dây cung: cung phạt đền cắt vạch vòng cấm cách trục giữa sân bao nhiêu mét."""
        d = self.penalty_box_length - self.penalty_spot_distance
        return sqrt(max(self.centre_circle_radius ** 2 - d ** 2, 0.0))

    @property
    def vertices(self) -> np.ndarray:
        """(32, 2) toạ độ sân của 32 keypoint, theo thứ tự output của model."""
        L, W = self.length, self.width
        pb, gb = self.penalty_box_width / 2, self.goal_box_width / 2
        PL, GL, PS, R = self.penalty_box_length, self.goal_box_length, self.penalty_spot_distance, \
            self.centre_circle_radius
        cy = W / 2
        # keypoint 10, 11 (0-based) nằm trên vạch vòng cấm, giữa 2 góc vòng cấm. Roboflow đặt chúng
        # ngang hàng vạch vòng 5m50 (±9.16 m) -- với sân Roboflow đó cũng đúng là chỗ cung phạt đền
        # chạm vạch vòng cấm. Trên sân thật, cung phạt đền cắt vạch vòng cấm ở ±arc_half_chord (7.31 m).
        a = self.arc_half_chord
        v = [
            (0, 0), (0, cy - pb), (0, cy - gb), (0, cy + gb), (0, cy + pb), (0, W),     # 0-5 vạch cầu môn trái
            (GL, cy - gb), (GL, cy + gb),                                              # 6-7 vòng 5m50 trái
            (PS, cy),                                                                  # 8 chấm 11m trái
            (PL, cy - pb), (PL, cy - a), (PL, cy + a), (PL, cy + pb),                  # 9-12 vạch vòng cấm trái
            (L / 2, 0), (L / 2, cy - R), (L / 2, cy + R), (L / 2, W),                  # 13-16 vạch giữa sân
            (L - PL, cy - pb), (L - PL, cy - a), (L - PL, cy + a), (L - PL, cy + pb),  # 17-20 vòng cấm phải
            (L - PS, cy),                                                              # 21 chấm 11m phải
            (L - GL, cy - gb), (L - GL, cy + gb),                                      # 22-23 vòng 5m50 phải
            (L, 0), (L, cy - pb), (L, cy - gb), (L, cy + gb), (L, cy + pb), (L, W),    # 24-29 vạch cầu môn phải
            (L / 2 - R, cy), (L / 2 + R, cy),                                          # 30-31 mép vòng tròn giữa
        ]
        return np.asarray(v, dtype=np.float32)


def pitch_lines(cfg: PitchConfig):
    """Các vạch sân dạng polyline (mét) + các chấm (tâm, chấm 11m). Dùng cho minimap và debug."""
    L, W, cy = cfg.length, cfg.width, cfg.width / 2
    pb, gb = cfg.penalty_box_width / 2, cfg.goal_box_width / 2
    R = cfg.centre_circle_radius
    lines = [np.array([(0, 0), (L, 0), (L, W), (0, W), (0, 0)]),
             np.array([(L / 2, 0), (L / 2, W)])]
    t = np.linspace(0, 2 * np.pi, 73)
    lines.append(np.stack([L / 2 + R * np.cos(t), cy + R * np.sin(t)], 1))
    for x0, s in ((0.0, 1.0), (L, -1.0)):           # s = hướng vào trong sân
        for depth, half in ((cfg.penalty_box_length, pb), (cfg.goal_box_length, gb)):
            lines.append(np.array([(x0, cy - half), (x0 + s * depth, cy - half),
                                   (x0 + s * depth, cy + half), (x0, cy + half)]))
        # cung phạt đền: phần đường tròn tâm chấm 11m nằm ngoài vòng cấm
        d = cfg.penalty_box_length - cfg.penalty_spot_distance
        th = np.arccos(np.clip(d / R, -1, 1))
        t = np.linspace(-th, th, 25)
        lines.append(np.stack([x0 + s * (cfg.penalty_spot_distance + R * np.cos(t)), cy + R * np.sin(t)], 1))
    spots = np.array([(L / 2, cy), (cfg.penalty_spot_distance, cy), (L - cfg.penalty_spot_distance, cy)])
    return [ln.astype(np.float64) for ln in lines], spots


def project(H: np.ndarray, pts) -> tuple:
    """Áp homography lên (N, 2) điểm. Trả (xy (N, 2), w (N,)); w <= 0 = điểm nằm sau đường chân trời."""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ H.T
    w = q[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        xy = q[:, :2] / w[:, None]
    return xy, w


def camera_from_H(H: np.ndarray, shape):
    """Tham số camera pinhole ứng với H (ảnh px -> sân m): principal point giữa frame, pixel vuông, không méo.

    G = H⁻¹ (sân -> ảnh) = K [r1 r2 t], K = diag(f, f, 1) sau khi dời gốc ảnh về giữa frame. Hai ràng buộc của r1, r2
    (vuông góc, cùng độ dài) cho 1/f² theo bình phương tối thiểu (Hartley & Zisserman 8.8); 1/f² <= 0 -> không camera
    thật nào cho ra H này. Trả dict hoặc None:
      f_px, fov_deg (ngang), cam_x, cam_y (vị trí chiếu xuống sân, m, cùng hệ toạ độ PitchConfig), height (m),
      tilt_deg (trục quang chúi xuống dưới đường chân trời), roll_deg (0 = khung hình không nghiêng),
      ortho, aspect: phần dư của 2 ràng buộc (0 = đúng là 1 camera pinhole, principal point giữa frame)."""
    h, w = shape[:2]
    try:
        G = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    G = np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1]]) @ G
    (a1, a2), (b1, b2), (c1, c2) = G[0, :2], G[1, :2], G[2, :2]
    p = np.array([a1 * a2 + b1 * b2, a1 ** 2 + b1 ** 2 - a2 ** 2 - b2 ** 2])
    q = np.array([c1 * c2, c1 ** 2 - c2 ** 2])
    if p @ p < 1e-24:
        return None
    x = -(p @ q) / (p @ p)                                  # 1/f²
    if not np.isfinite(x) or x <= 0:
        return None
    f = 1 / np.sqrt(x)
    M = np.diag([1 / f, 1 / f, 1.0]) @ G                    # = λ⁻¹ [r1 r2 t]
    n1, n2 = np.linalg.norm(M[:, 0]), np.linalg.norm(M[:, 1])
    # phần dư: H của camera pinhole thật thì r1 ⟂ r2 và |r1| = |r2| đúng tuyệt đối; H ghép từ điểm mốc sai thường không
    ortho = float(abs(M[:, 0] @ M[:, 1]) / (n1 * n2))       # |cos góc(r1, r2)|
    aspect = float(abs(np.log(n1 / n2)))                    # |log(|r1| / |r2|)|
    lam = 2 / (n1 + n2)
    # dấu λ: điểm sân thấy ở đáy frame phải nằm TRƯỚC camera (độ sâu > 0)
    P, _ = project(H, [(w / 2, h - 1)])
    if M[2] @ np.r_[P[0], 1.0] * lam < 0:
        lam = -lam
    r1, r2, t = M[:, 0] * lam, M[:, 1] * lam, M[:, 2] * lam
    U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        return None
    C = -R.T @ t                                            # tâm camera (sân m, z ⟂ mặt sân)
    up = np.array([0, 0, np.sign(C[2]) or 1.0])             # "lên trên" = phía mặt sân có camera
    axis, up_cam = R[2], R @ up                             # trục quang (toạ độ sân), "lên" trong toạ độ camera
    return {"f_px": float(f), "fov_deg": float(np.degrees(2 * np.arctan(w / 2 / f))),
            "cam_x": float(C[0]), "cam_y": float(C[1]), "height": float(abs(C[2])),
            "tilt_deg": float(np.degrees(np.arcsin(np.clip(-axis @ up, -1, 1)))),
            "roll_deg": float(np.degrees(np.arctan2(up_cam[0], -up_cam[1]))),
            "ortho": ortho, "aspect": aspect}


def _view_rows(shape, top=0.4):
    """Lưới 3x3 điểm ảnh ở phần dưới frame (từ `top` * h xuống đáy) -- vùng gần như luôn là mặt sân."""
    h, w = shape[:2]
    xs = np.array([0.0, 0.5, 1.0]) * (w - 1)
    ys = np.array([top, (1 + top) / 2, 1.0]) * (h - 1)
    return np.array([(x, y) for y in ys for x in xs], dtype=np.float64)


class PitchCalibrator:
    FLOW_WIDTH = 640           # optical flow chạy trên frame thu nhỏ
    FLOW_IGNORE_TOP = 0.2      # bỏ 20% trên cùng (bảng tỉ số, logo kênh đứng yên -> kéo camera motion về 0)

    def __init__(self, model_path, device, cfg: PitchConfig, imgsz=640, det_conf=0.3, kpt_conf=0.5,
                 ransac_m=1.0, max_reproj_m=1.0, min_inliers=4, max_jump_m=5.0, ema=0.5,
                 max_flow_frames=50, switch_after=12, pnl=None, max_reproj_px=8.0, mirror="flip", camera_gate=None,
                 far_top=None):
        """pnl: PnLCalibModel (pipeline/field/calib_pnl.py) -> dùng nó thay cho model 32 điểm Roboflow.
        mirror: H đo được bị lật gương (xem _orient) -> 'flip' lật lại x -> L - x, 'reject' bỏ, 'off' không kiểm tra.
        camera_gate: dict ngưỡng tham số camera giải từ H (xem camera_ok) | None = không kiểm tra.
        far_top: điểm mốc theo quy ước SoccerNet ("Side line top" = đường biên xa camera, y = 0) -> camera_check
          được xoay H 180° khi camera nằm sau đường biên xa. None = tự nhận: PnLCalib, hoặc model 32 điểm train
          trên pitch32.yaml của tools/train/pitch_pose_data.py (model Roboflow có quy ước khác -> False)."""
        from ultralytics import YOLO
        self.pnl, self.max_reproj_px = pnl, max_reproj_px
        self.model = YOLO(str(model_path)) if model_path is not None and pnl is None else None
        self.device, self.cfg, self.imgsz = device, cfg, imgsz
        self.det_conf, self.kpt_conf = det_conf, kpt_conf
        self.ransac_m, self.max_reproj_m, self.min_inliers = ransac_m, max_reproj_m, min_inliers
        self.max_jump_m, self.ema, self.max_flow_frames = max_jump_m, ema, max_flow_frames
        self.switch_after = switch_after
        self.mirror = mirror
        self.n_mirror = 0          # số lần đo bị lật gương (đã lật lại / bỏ)
        self.camera_gate = camera_gate
        self.n_camera_reject = 0   # số lần đo bị camera gate loại
        self.n_rotated = 0         # số lần đo bị xoay 180° (camera giải ra nằm sau đường biên xa)
        self.V = cfg.vertices.astype(np.float64)
        if far_top is None:
            data = str(((getattr(self.model, "ckpt", None) or {}).get("train_args") or {}).get("data", ""))
            far_top = pnl is not None or Path(data).name == "pitch32.yaml"
        self.far_top = bool(far_top)
        self.reset()

    def reset(self):
        self.H = None              # H (ảnh -> sân) của frame trước, None = chưa/không biết
        self.prev_gray = None
        self.flow_frames = 0       # số frame liên tiếp chỉ dựa vào optical flow
        self.cand = None           # H mới bị loại vì nhảy xa (ứng viên thay H hiện tại)
        self.cand_n = 0            # số lần đo liên tiếp khớp với ứng viên

    # ------------------------------------------------------------------ keypoints -> H
    def measure(self, frame):
        """Một lần đo homography từ chính frame này (chưa xét liên tục theo thời gian): (H | None, info)."""
        if self.pnl is not None:
            H, info = self.pnl.estimate(frame)
            if H is not None:
                H = self._normalise(H, frame.shape)
                if H is None or info.get("rep_err_px", np.inf) > self.max_reproj_px:
                    H = None
                else:
                    H = self._orient(H, frame.shape, info)
                    if H is not None and not self.plausible(H, frame.shape):
                        H, info["rejected"] = None, "implausible"
                    elif H is not None:
                        H = self.camera_check(H, frame.shape, info)
            return H, info
        t0 = time.perf_counter()
        xy, conf = self.keypoints(frame)
        info = {"model_ms": (time.perf_counter() - t0) * 1000}
        if xy is None:
            return None, info
        info["kp_xy"], info["kp_conf"] = xy, conf
        H, fit_info = self.fit(xy, conf, frame.shape)
        info.update(fit_info)
        return H, info

    def keypoints(self, frame):
        """(xy (32, 2), conf (32,)) của sân nhận ra tốt nhất, hoặc (None, None)."""
        r = self.model(frame, imgsz=self.imgsz, conf=self.det_conf, device=self.device, verbose=False)[0]
        if r.keypoints is None or len(r.keypoints) == 0:
            return None, None
        i = int(r.boxes.conf.argmax()) if r.boxes is not None and len(r.boxes) else 0
        xy = r.keypoints.xy[i].cpu().numpy().astype(np.float64)
        conf = r.keypoints.conf[i].cpu().numpy() if r.keypoints.conf is not None else np.ones(len(xy))
        return xy, conf

    def fit(self, xy, conf, shape):
        """Homography từ keypoints, hoặc None nếu không đủ tin cậy. Trả (H, info)."""
        ok = (conf >= self.kpt_conf) & (xy[:, 0] > 1) & (xy[:, 1] > 1)   # ultralytics trả (0,0) cho điểm ẩn
        info = {"n_kp": int(ok.sum())}
        if ok.sum() < 4:
            return None, info
        src, dst = xy[ok], self.V[ok]
        if cv2.contourArea(cv2.convexHull(dst.astype(np.float32))) < 30:   # các điểm gần thẳng hàng
            return None, info
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, self.ransac_m)
        if H is None:
            return None, info
        inl = inl.ravel().astype(bool)
        info["n_inliers"] = int(inl.sum())
        if inl.sum() < self.min_inliers:
            return None, info
        p, _ = project(H, src[inl])
        info["err_m"] = float(np.median(np.linalg.norm(p - dst[inl], axis=1)))
        if info["err_m"] > self.max_reproj_m:
            return None, info
        H = self._normalise(H, shape)
        if H is not None:
            H = self._orient(H, shape, info)
        if H is None or not self.plausible(H, shape):
            return None, info
        H = self.camera_check(H, shape, info)
        return H, info

    def camera_check(self, H, shape, info):
        """Camera giải ra từ H (camera_from_H) có giống máy quay truyền hình thật không -> H (có thể đã sửa) | None.
        Ý tưởng từ paper Constructor Tech (2504.06357): mô hình camera vật lý thay vì H tự do. Khoá của camera_gate
        (bỏ khoá nào = không kiểm tra khoá đó):
          rotate_below_y (m) — camera nằm SAU đường biên xa (cam_y < ngưỡng): PnLCalib gọi đường biên xa camera là
            "Side line top" (y = 0) nên H đúng luôn đặt camera phía y lớn; camera phía y < 0 = H bị xoay 180° (sân
            đối xứng tâm, định thức vẫn dương nên _orient không bắt được) -> xoay lại (x, y) -> (L - x, W - y).
            GSR valid: 7/7 frame như vậy sai 66-96 m, xoay lại còn 0.3-2 m;
          min_height, max_height (m) — camera thấp hơn / cao hơn mọi máy quay thật;
          max_roll (độ) — máy quay truyền hình gần như không nghiêng khung hình;
          min_fov, max_fov (độ) — tiêu cự ngoài dải ống kính thật.
        H không ứng với camera pinhole nào (camera_from_H None) luôn bị loại khi gate bật.
        Lưu ý (camgate_2026-12-09): camera cáp (spidercam) bay thấp 4-9 m trên sân, FOV ~90° -> min_height không
        tách được H sai của camera thấp cạnh khung thành; gate chỉ dùng cho lỗi thô."""
        g = self.camera_gate
        if not g:
            return H
        cam = camera_from_H(H, shape)
        # quy ước "Side line top" đúng với PnLCalib và model train bằng tools/train/pitch_pose_data.py (không với Roboflow)
        if self.far_top and cam is not None and cam["cam_y"] < g.get("rotate_below_y", -np.inf):
            R = np.array([[-1.0, 0, self.cfg.length], [0, -1, self.cfg.width], [0, 0, 1]])
            H2 = self._normalise(R @ H, shape)
            if H2 is not None and self.plausible(H2, shape):
                H, cam = H2, camera_from_H(H2, shape)
                self.n_rotated += 1
                info["rotated"] = True
        info["camera"] = cam
        bad = None
        if cam is None:
            bad = "no-camera"
        elif cam["height"] < g.get("min_height", -np.inf):
            bad = "low"
        elif cam["height"] > g.get("max_height", np.inf):
            bad = "high"
        elif abs(cam["roll_deg"]) > g.get("max_roll", np.inf):
            bad = "roll"
        elif not g.get("min_fov", 0) <= cam["fov_deg"] <= g.get("max_fov", 180):
            bad = "fov"
        if bad:
            self.n_camera_reject += 1
            info["rejected"] = f"camera-{bad}"
            return None
        return H

    def _orient(self, H, shape, info):
        """Camera thật nhìn mặt sân từ trên xuống không bao giờ cho ảnh gương: ánh xạ ảnh -> sân luôn giữ chiều
        (định thức Jacobian > 0 với trục sân x dọc, y ngang như PitchConfig; đúng cho mọi góc máy, kể cả góc ngược
        và sau khung thành vì đó là phép quay). H lật gương = model nhầm tên điểm mốc trái <-> phải (video1, 2026-11-30:
        PnLCalib đặt cảnh giao bóng ở x~81 trong 208 frame). Sân đối xứng qua vạch giữa -> lật lại x -> L - x."""
        if self.mirror == "off":
            return H
        h, w = shape[:2]
        c = np.array([(w / 2, 0.75 * h), (w / 2 + 10, 0.75 * h), (w / 2, 0.75 * h + 10)])
        q, _ = project(H, c)
        du, dv = q[1] - q[0], q[2] - q[0]
        if du[0] * dv[1] - du[1] * dv[0] > 0:
            return H
        self.n_mirror += 1
        info["mirrored"] = True
        if self.mirror == "reject":
            info["rejected"] = "mirror"
            return None
        R = np.array([[-1.0, 0, self.cfg.length], [0, 1, 0], [0, 0, 1]])
        return self._normalise(R @ H, shape)

    @staticmethod
    def _normalise(H, shape):
        """Đổi dấu sao cho w > 0 ở đáy frame; chia cho H[2,2]."""
        h, w = shape[:2]
        _, ww = project(H, [(w / 2, h - 1)])
        if not np.isfinite(ww[0]) or abs(ww[0]) < 1e-12:
            return None
        return H if ww[0] > 0 else -H

    def plausible(self, H, shape) -> bool:
        """Phần dưới frame chiếu lên sân phải là tứ giác thật, kích thước hợp lý, nằm quanh sân."""
        L, W = self.cfg.length, self.cfg.width
        h, w = shape[:2]
        quad = np.array([(0, 0.4 * h), (w - 1, 0.4 * h), (w - 1, h - 1), (0, h - 1)])
        q, ww = project(H, quad)
        if not np.all(ww > 0) or not np.all(np.isfinite(q)):
            return False                                   # có góc nằm sau chân trời -> không phải mặt sân
        area = cv2.contourArea(q.astype(np.float32))
        if not 30 < area < 2 * L * W:                      # close-up (vài m²) hoặc phép chiếu bùng nổ
            return False
        bc, _ = project(H, [(w / 2, h - 1)])
        x, y = bc[0]
        return -20 < x < L + 20 and -20 < y < W + 20

    def _jump(self, Ha, Hb, shape) -> float:
        g = _view_rows(shape)
        a, _ = project(Ha, g)
        b, _ = project(Hb, g)
        return float(np.median(np.linalg.norm(a - b, axis=1)))

    def _blend(self, H_meas, H_ref, shape):
        """Trộn H đo được với H dự đoán (EMA) trên lưới điểm ảnh -> không làm méo phép chiếu."""
        g = _view_rows(shape)
        a, _ = project(H_meas, g)
        b, _ = project(H_ref, g)
        H, _ = cv2.findHomography(g, self.ema * a + (1 - self.ema) * b, 0)
        return self._normalise(H, shape) if H is not None else H_meas

    # ------------------------------------------------------------------ camera motion
    def _gray(self, frame):
        s = self.FLOW_WIDTH / frame.shape[1]
        return cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY), s

    def _camera_motion(self, prev, cur, boxes, s):
        """Homography M: ảnh frame trước -> ảnh frame này (full-res), hoặc None nếu không ước lượng được."""
        return camera_motion(prev, cur, boxes, s, self.FLOW_IGNORE_TOP)

    # ------------------------------------------------------------------ main
    def update(self, frame, is_cut: bool, boxes=(), run_model: bool = True):
        """Trả (H | None, status, info). status: 'kp' (từ keypoints), 'flow' (nối bằng optical flow), 'none'."""
        if is_cut:
            self.reset()
        gray, s = self._gray(frame)
        info = {}

        pred = None                                        # H của frame trước, dời theo chuyển động camera
        M = None                                           # luôn tính (kể cả khi chưa có H) -> fill_gaps lan ngược
        if self.prev_gray is not None:
            M = self._camera_motion(self.prev_gray, gray, boxes, s)
            if M is not None and self.H is not None:
                pred = self._normalise(self.H @ np.linalg.inv(M), frame.shape)
        info["motion"] = M
        ref = pred if pred is not None else self.H

        meas, switch = None, False
        if run_model:
            meas, m_info = self.measure(frame)
            info.update(m_info)
            # Trong 1 shot camera không "dịch chuyển tức thời": H mới lệch xa H dự đoán gần như luôn là model
            # sai (hay gặp: nhầm khung thành trái/phải). Chỉ chuyển khi `switch_after` lần đo liên tiếp cùng
            # chỉ về vị trí mới (lúc đó H cũ mới là sai), và chuyển hẳn -- trộn 2 H khác xa nhau ra H rác.
            if meas is not None and ref is not None and self._jump(meas, ref, frame.shape) > self.max_jump_m:
                if self.cand is not None and self._jump(meas, self.cand, frame.shape) <= self.max_jump_m:
                    self.cand_n += 1
                else:
                    self.cand_n = 1
                self.cand = meas
                if self.cand_n < self.switch_after:
                    meas = None
                    info["rejected"] = "jump"
                else:
                    switch = True
            elif meas is not None:
                self.cand, self.cand_n = None, 0

        if meas is not None:
            self.cand, self.cand_n = None, 0
            self.flow_frames = 0
            H, status = (self._blend(meas, ref, frame.shape) if ref is not None and not switch else meas), "kp"
        elif pred is not None and self.flow_frames < self.max_flow_frames:
            self.flow_frames += 1
            H, status = pred, "flow"
        else:
            H, status = None, "none"
        if H is not None and not self.plausible(H, frame.shape):
            H, status = None, "none"

        self.H = H
        self.prev_gray = gray
        return H, status, info

    def fill_gaps(self, homs, motion, shot_of, shape):
        """Lấp frame chưa có H sau khi xử lý xong video.

        homs: frame -> H | None; motion: frame -> M (ảnh frame-1 -> ảnh frame) | None; shot_of: frame -> shot.
        Mỗi đoạn frame liên tiếp không có H trong cùng shot: lan H từ frame có H ngay trước (xuôi: H·M⁻¹) và ngay
        sau (ngược: H·M), tối đa max_flow_frames bước, dừng khi 1 bước không có chuyển động camera hoặc H không hợp
        lý; frame lấp được từ cả 2 phía lấy phía gần hơn. Trả {frame: H}."""
        out = {}
        frames = sorted(homs)
        i = 0
        while i < len(frames):
            f = frames[i]
            if homs[f] is not None:
                i += 1
                continue
            j = i
            while (j + 1 < len(frames) and homs[frames[j + 1]] is None and frames[j + 1] == frames[j] + 1
                   and shot_of.get(frames[j + 1]) == shot_of.get(f)):
                j += 1
            run, best = frames[i:j + 1], {}
            for direction in (1, -1):
                anchor = run[0] - 1 if direction == 1 else run[-1] + 1
                H = homs.get(anchor)
                if H is None or shot_of.get(anchor) != shot_of.get(f):
                    continue
                for k, g in enumerate(run if direction == 1 else run[::-1]):
                    M = motion.get(g if direction == 1 else g + 1)
                    if M is None or k >= self.max_flow_frames:
                        break
                    H = self._normalise(H @ np.linalg.inv(M) if direction == 1 else H @ M, shape)
                    if H is None or not self.plausible(H, shape):
                        break
                    if g not in best or best[g][0] > k:
                        best[g] = (k, H)
            out.update({g: H for g, (_, H) in best.items()})
            i = j + 1
        return out
