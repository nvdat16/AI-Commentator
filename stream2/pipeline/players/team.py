"""Chia đội theo màu áo: histogram HSV vùng thân áo -> KMeans 2 cụm -> đội của từng box.

Lấy mẫu trong lúc video chạy, fit() 1 lần khi hết video. Mỗi MẪU được gán đội rồi làm mượt trong track, không gán 1 đội cho
cả track, vì tracker có thể nhảy sang cầu thủ đội kia. Mẫu xa cả 2 tâm cụm -> đội -1.
Thủ môn thật (áo khác cả 2 đội) có đội -1. Track 'goalkeeper' mà áo khớp màu 1 đội là cầu thủ bị detector nhận nhầm.
"""
from collections import defaultdict
from typing import NamedTuple

import cv2
import numpy as np

import config

N_HUE = 18
GRASS_HUE = (35, 85)          # OpenCV hue 0..179
FEAT_DIM = N_HUE + 3          # các bin màu + đen, xám, trắng
MIN_SATURATION = 60           # nhạt hơn thì coi là không màu
MIN_VALUE = 50                # tối hơn thì coi là đen
WHITE_VALUE = 170
MAX_GRASS = 0.7               # nhiều "cỏ" hơn thì đó là áo xanh lá, giữ lại
GK_COLOR_MATCH = 0.7          # track 'goalkeeper' có >= 70% mẫu khớp màu đội -> là cầu thủ
UNKNOWN_TEAM = {"team": -1, "team_conf": 0.0, "team_switches": 0}
COLOR_NAMES = ["đỏ", "cam", "cam vàng", "vàng", "xanh lá", "xanh lá", "xanh lá", "xanh lá", "xanh lá", "xanh lơ",
               "xanh dương", "xanh dương", "xanh dương", "tím", "tím", "hồng", "hồng", "đỏ", "đen", "xám", "trắng"]


class _Sample(NamedTuple):
    """Màu áo của 1 box."""
    frame: int
    feature: np.ndarray       # FEAT_DIM chiều
    color: np.ndarray         # BGR trung bình


def jersey_feature(crop):
    """Crop BGR -> (đặc trưng FEAT_DIM chiều, màu BGR trung bình của pixel áo), None nếu quá ít pixel."""
    if crop.size == 0 or min(crop.shape[:2]) < 4:
        return None
    hue, sat, val = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.int32).T
    colored = (sat >= MIN_SATURATION) & (val >= MIN_VALUE)
    grass = colored & (hue >= GRASS_HUE[0]) & (hue <= GRASS_HUE[1])
    keep = ~grass if grass.mean() <= MAX_GRASS else np.ones_like(grass)
    if keep.sum() < 16:
        return None
    # dịch hue 5 đơn vị để màu đỏ (quanh 0/179) nằm gọn trong 1 bin
    hue_bin = ((hue[keep & colored] + 5) % 180) * N_HUE // 180
    gray_val = val[keep & ~colored]
    n_black = (gray_val < MIN_VALUE).sum()
    n_white = (gray_val >= WHITE_VALUE).sum()
    feature = np.zeros(FEAT_DIM, np.float32)
    feature[:N_HUE] = np.bincount(hue_bin, minlength=N_HUE)
    feature[N_HUE:] = n_black, len(gray_val) - n_black - n_white, n_white
    return np.sqrt(feature / feature.sum()), crop.reshape(-1, 3)[keep].mean(0)


def _cluster(X, seed):
    """KMeans 2 cụm -> (nhãn, tâm). Đội 0 = cụm đông hơn, để đánh số ổn định giữa các lần chạy."""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
    cv2.setRNGSeed(seed)
    _, labels, centers = cv2.kmeans(X, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    if (labels == 1).sum() > (labels == 0).sum():
        return 1 - labels, centers[::-1].copy()
    return labels, centers


def _outlier_limits(X, labels, centers):
    """Khoảng cách tối đa tới tâm của mỗi cụm: median + TEAM_OUTLIER_MAD x MAD."""
    distance = np.linalg.norm(X - centers[labels], axis=1)
    limits = []
    for team in (0, 1):
        d = distance[labels == team]
        median = np.median(d)
        mad = np.median(np.abs(d - median)) + 1e-6
        limits.append(median + config.TEAM_OUTLIER_MAD * 1.4826 * mad)
    return np.array(limits)


def _nearest_team(features, centers, limits):
    """Đội gần nhất của từng mẫu, -1 nếu xa cả 2 tâm."""
    distance = np.linalg.norm(features[:, None, :] - centers[None], axis=2)
    team = distance.argmin(1)
    return np.where(distance.min(1) <= limits[team], team, -1)


def _smooth(labels):
    """Đa số trong cửa sổ ±TEAM_SMOOTH mẫu (bỏ qua -1); hoà thì giữ nhãn gốc."""
    out = labels.copy()
    w = config.TEAM_SMOOTH
    for i in range(len(labels)):
        window = labels[max(0, i - w): i + w + 1]
        n0, n1 = (window == 0).sum(), (window == 1).sum()
        if n0 != n1:
            out[i] = 0 if n0 > n1 else 1
    return out


class TeamClassifier:
    """add() trong lúc video chạy -> fit() khi hết video -> team_at(), track_summary()."""

    def __init__(self, seed=0):
        """seed: cho kết quả lặp lại được."""
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.samples = defaultdict(list)      # track -> [_Sample]
        self.label = {}                       # track -> (frames[], đội[]) sau fit
        self.as_player = set()                # track 'goalkeeper' thật ra là cầu thủ

    def add(self, track, frame_idx, crop):
        """Thêm mẫu màu áo của 1 box."""
        result = jersey_feature(crop)
        if result is not None:
            self.samples[track].append(_Sample(frame_idx, *result))

    def _fit_samples(self, tracks):
        """Tối đa TEAM_FIT_SAMPLES mẫu ngẫu nhiên mỗi track, để track dài không lấn át."""
        picked = []
        for t in tracks:
            samples = self.samples[t]
            n = min(len(samples), config.TEAM_FIT_SAMPLES)
            picked += [samples[i].feature for i in self.rng.choice(len(samples), n, replace=False)]
        return np.stack(picked).astype(np.float32)

    def fit(self, roles):
        """roles: track -> player | goalkeeper. -> thông tin để ghi vào tracks.json."""
        players = [t for t, samples in self.samples.items()
                   if roles.get(t, "player") == "player" and len(samples) >= config.TEAM_MIN_SAMPLES]
        if len(players) < 2:
            return {"ok": False, "reason": f"chỉ có {len(players)} track cầu thủ đủ mẫu"}
        X = self._fit_samples(players)
        labels, centers = _cluster(X, self.seed)
        limits = _outlier_limits(X, labels, centers)

        n_outliers, n_samples = 0, 0
        colors = ([], [])                                      # màu áo các mẫu của mỗi đội
        for t, samples in self.samples.items():
            samples.sort(key=lambda s: s.frame)
            raw = _nearest_team(np.stack([s.feature for s in samples]), centers, limits)
            if roles.get(t, "player") == "goalkeeper":
                if (raw >= 0).mean() < GK_COLOR_MATCH:
                    continue                                   # áo khác cả 2 đội -> thủ môn thật
                self.as_player.add(t)
            n_outliers += int((raw < 0).sum())
            n_samples += len(raw)
            smooth = _smooth(raw)
            self.label[t] = np.array([s.frame for s in samples]), smooth
            for sample, team in zip(samples, smooth):
                if team >= 0:
                    colors[team].append(sample.color)
        return {"ok": True, "n_player_tracks": len(players),
                "pct_outlier_samples": round(100 * n_outliers / max(n_samples, 1), 1),
                "n_goalkeeper_as_player": len(self.as_player),
                "teams": [self._team_info(team, colors[team], centers[team]) for team in (0, 1)]}

    def _team_info(self, team, colors, center):
        """Số track, màu hiển thị và tên màu của 1 đội."""
        color = vivid(np.median(np.stack(colors), 0)) if colors else (200, 200, 200)
        n_tracks = sum(self.track_summary(t)["team"] == team for t in self.label)
        return {"team": team, "n_tracks": n_tracks, "color_bgr": [int(round(c)) for c in color],
                "dominant": describe(center)}

    def team_at(self, track, frame_idx):
        """Đội của track ở frame này = nhãn mẫu gần nhất theo thời gian, -1 nếu chưa rõ."""
        if track not in self.label:
            return -1
        frames, teams = self.label[track]
        nearest = np.abs(frames - frame_idx).argmin()          # bằng nhau thì lấy mẫu trước
        return int(teams[nearest])

    def track_summary(self, track):
        """team = đội chiếm đa số; team_conf = tỉ lệ; team_switches = số lần đổi đội (dấu hiệu đổi ID)."""
        if track not in self.label:
            return dict(UNKNOWN_TEAM)
        teams = self.label[track][1]
        known = teams[teams >= 0]
        if not len(known):
            return dict(UNKNOWN_TEAM)
        team = int(np.bincount(known, minlength=2).argmax())
        n_switches = int((np.diff(known) != 0).sum())
        return {"team": team, "team_conf": round(float((known == team).mean()), 3), "team_switches": n_switches}


def describe(center):
    """Tên 2 màu chiếm ưu thế trong tâm cụm (chỉ để in log)."""
    weight = center ** 2
    top = np.argsort(-weight)[:2]
    return " + ".join(f"{COLOR_NAMES[i]} {100 * weight[i] / weight.sum():.0f}%" for i in top)


def vivid(bgr):
    """Tăng S, V để màu áo dễ nhìn trên video (màu trung bình bị tối vì bóng, da, số áo). Áo không màu giữ nguyên."""
    pixel = np.uint8([[np.clip(bgr, 0, 255)]])
    h, s, v = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0, 0].astype(float)
    if s < MIN_SATURATION:
        return np.asarray(bgr, float)
    hsv = np.uint8([[[h, min(255, s * 1.5), max(v, 200)]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(float)


def text_ink(bgr):
    """Chữ đen trên nền sáng, chữ trắng trên nền tối."""
    b, g, r = bgr
    brightness = 0.114 * b + 0.587 * g + 0.299 * r
    return (0, 0, 0) if brightness > 140 else (255, 255, 255)
