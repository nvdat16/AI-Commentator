"""Bóng + giữ bóng -> nối định danh QUA CẮT CẢNH (close-up không có phép chiếu nên IdentityLinker không nối được).

Ý tưởng: cầu thủ đang giữ bóng ngay trước khi camera cắt cảnh và cầu thủ giữ bóng ngay sau khi cắt thường là cùng
một người (cảnh rộng -> close-up người đang dẫn bóng -> cảnh rộng). Nối 2 track đó lại thì số áo đọc được ở
close-up được truyền sang cầu thủ trên minimap.

  1. BallDetector: 1 detector riêng (config.BALL_MODEL, mặc định = DET_MODEL), chỉ class
     bóng, giữ 1 bóng conf cao nhất mỗi frame.
  2. holders(): người giữ bóng ở mỗi frame = cầu thủ có chân (đáy-giữa bbox) gần bóng nhất, khoảng cách chia cho
     chiều cao box <= BALL_HOLD_R; người thứ hai cũng gần gần bằng (chênh < BALL_HOLD_MARGIN) -> không ai.
     Box bị cắt ở mép dưới frame (close-up): chân nằm ngoài khung -> lấy điểm đáy frame.
  3. bridges(): mỗi cắt cảnh (shot s -> s+1): người giữ bóng chiếm đa số trong BALL_WINDOW_S giây cuối shot s và
     trong BALL_WINDOW_S giây đầu shot s+1 -> 1 cặp nối, nếu: đủ BALL_MIN_FRAMES frame giữ bóng mỗi bên, chiếm
     >= BALL_MIN_SHARE số frame giữ bóng của cửa sổ, cùng đội (nếu biết), cùng vai trò, shot đủ dài.
"""
from collections import Counter, defaultdict

import numpy as np


class BallDetector:
    def __init__(self, model_path, device, imgsz, conf):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        ids = [i for i, n in self.model.names.items() if str(n).lower() in ("ball", "sports ball")]
        if not ids:
            raise SystemExit(f"--ball-model {model_path} không có class bóng: {self.model.names}")
        self.cls, self.device, self.imgsz, self.conf = ids[0], device, imgsz, conf

    def __call__(self, frame):
        """-> (cx, cy, w, conf) của bóng conf cao nhất, hoặc None."""
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, classes=[self.cls], device=self.device,
                               verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return None
        i = int(r.boxes.conf.argmax())
        x1, y1, x2, y2 = r.boxes.xyxy[i].tolist()
        return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, float(r.boxes.conf[i])


def add_ball_callback(detector, ball_cls: int, conf_th: float, holder: dict, max_w: float = 1.0):
    """Lấy bóng từ chính lượt detect cầu thủ: callback chạy TRƯỚC tracker (đầu on_predict_postprocess_end), ghi
    holder["ball"] = (cx, cy, w, conf) của box bóng conf cao nhất (>= conf_th, rộng <= max_w x chiều rộng ảnh) rồi bỏ
    mọi box bóng khỏi kết quả để tracker chỉ thấy người. max_w chặn logo tròn (logo Premier League lúc chuyển cảnh
    replay bị nhận là bóng, rộng ~9% ảnh)."""
    def _ball(predictor):
        for i, r in enumerate(predictor.results):
            if r.boxes is None or len(r.boxes) == 0:
                continue
            cls = r.boxes.cls.cpu().numpy().astype(int)
            m = cls == ball_cls
            if not m.any():
                continue
            conf = r.boxes.conf.cpu().numpy()
            xyxy = r.boxes.xyxy.cpu().numpy()
            ok = m & (conf >= conf_th) & (xyxy[:, 2] - xyxy[:, 0] <= max_w * r.orig_shape[1])
            if ok.any():
                j = int(np.flatnonzero(ok)[conf[ok].argmax()])
                x1, y1, x2, y2 = r.boxes.xyxy[j].tolist()
                holder["ball"] = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, float(conf[j]))
            predictor.results[i] = r[np.flatnonzero(~m)]

    detector.callbacks["on_predict_postprocess_end"].insert(0, _ball)


def ball_at(ball: dict, frames: list, idx: int, max_gap: int):
    """Bóng ở frame idx: có detect thì trả luôn; không thì nội suy tuyến tính giữa 2 lần detect gần nhất nếu cách
    nhau <= max_gap frame (khoảng giữa 2 frame detect của --phi). frames = sorted(ball)."""
    if idx in ball:
        return ball[idx]
    import bisect
    k = bisect.bisect_left(frames, idx)
    if k == 0 or k == len(frames):
        return None
    f0, f1 = frames[k - 1], frames[k]
    if f1 - f0 > max_gap:
        return None
    t = (idx - f0) / (f1 - f0)
    b0, b1 = ball[f0], ball[f1]
    return tuple(a + (b - a) * t for a, b in zip(b0, b1))


def holders(rows_by_frame, ball, frame_h, roles, hold_r, margin):
    """rows_by_frame: frame -> [(track, x1, y1, x2, y2)]; ball: frame -> (cx, cy, w, conf).
    -> frame -> track đang giữ bóng (chỉ những frame xác định được)."""
    out = {}
    for f, b in ball.items():
        cands = []
        for t, x1, y1, x2, y2 in rows_by_frame.get(f, ()):
            if roles.get(t) == "referee":
                continue
            h = max(y2 - y1, 1.0)
            fy = min(y2, frame_h - 1)                       # box bị cắt mép dưới: chân ở ngoài khung -> đáy frame
            d = np.hypot(b[0] - (x1 + x2) / 2, b[1] - fy) / h
            if d <= hold_r:
                cands.append((d, t))
        if not cands:
            continue
        cands.sort()
        if len(cands) > 1 and cands[1][0] - cands[0][0] < margin:
            continue                                         # 2 người tranh bóng -> không rõ
        out[f] = cands[0][1]
    return out


def _window_holder(hold, frames, min_frames, min_share):
    c = Counter(hold[f] for f in frames if f in hold)
    if not c:
        return None, 0
    t, n = c.most_common(1)[0]
    if n < min_frames or n < min_share * sum(c.values()):
        return None, n
    return t, n


def bridges(rows_by_frame, ball, shot_of, frame_h, roles, team_of, fps, cfg):
    """shot_of: frame -> shot id; team_of: (frame, track) -> đội.
    -> (danh sách cặp (track_a, frame_a, track_b, frame_b, info), thống kê, holder theo frame)."""
    hold = holders(rows_by_frame, ball, frame_h, roles, cfg.BALL_HOLD_R, cfg.BALL_HOLD_MARGIN)
    frames_of = defaultdict(list)
    for f, s in shot_of.items():
        frames_of[s].append(f)
    for v in frames_of.values():
        v.sort()
    w = max(1, int(round(cfg.BALL_WINDOW_S * fps)))
    min_len = int(round(cfg.BALL_MIN_SHOT_S * fps))
    track_frames = defaultdict(list)
    for f, rows in rows_by_frame.items():
        for t, *_ in rows:
            track_frames[t].append(f)

    def team(t, frames):
        c = Counter(team_of.get((f, t), -1) for f in frames)
        c.pop(-1, None)
        return c.most_common(1)[0][0] if c else -1

    shots = sorted(frames_of)
    out, st = [], Counter()
    for s0, s1 in zip(shots, shots[1:]):
        st["cuts"] += 1
        if s1 != s0 + 1:                                     # có shot ở giữa không có frame nào (vd. không ai)
            st["non_adjacent"] += 1
            continue
        fa, fb = frames_of[s0], frames_of[s1]
        if len(fa) < min_len or len(fb) < min_len:
            st["shot_too_short"] += 1
            continue
        ta, na = _window_holder(hold, fa[-w:], cfg.BALL_MIN_FRAMES, cfg.BALL_MIN_SHARE)
        tb, nb = _window_holder(hold, fb[:w], cfg.BALL_MIN_FRAMES, cfg.BALL_MIN_SHARE)
        st["holder_before"] += ta is not None
        st["holder_after"] += tb is not None
        if ta is None or tb is None:
            continue
        if roles.get(ta, "player") != roles.get(tb, "player"):
            st["role_mismatch"] += 1
            continue
        a_fr = [f for f in track_frames[ta] if shot_of.get(f) == s0]
        b_fr = [f for f in track_frames[tb] if shot_of.get(f) == s1]
        ka, kb = team(ta, a_fr), team(tb, b_fr)
        if ka >= 0 and kb >= 0 and ka != kb:
            st["team_mismatch"] += 1
            continue
        st["bridges"] += 1
        out.append((ta, a_fr[-1], tb, b_fr[0], {"shot_from": s0, "shot_to": s1, "hold_frames": (na, nb),
                                                "team": (ka, kb), "cut_frame": fb[0]}))
    st["frames_with_ball"] = len(ball)
    st["frames_with_holder"] = len(hold)
    return out, dict(st), hold
