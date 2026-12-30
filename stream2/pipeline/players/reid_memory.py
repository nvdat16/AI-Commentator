"""Memory cầu thủ: sửa danh tính bằng ngoại hình, chạy 1 lần khi hết video, sau bước nối track (identity.py).

  0. cắt player_id ở chỗ 2 đồng đội chạm nhau rồi đổi người, bỏ phiếu số áo lại (swap_cut.py);
  1. nối ngắn (mất dấu <= 6 giây): chuyển động đã bù camera + ngoại hình;
  2. nối dài (mất dấu > 6 giây, cùng shot): ngoại hình, độ bỏ xa đối thủ gần nhất, thời gian mất dấu.
Trong lúc video chạy chỉ giữ crop (CropStore); OSNet chạy khi hết video.

Bước nối không đổi jersey_number. Số suy ra qua liên kết trả riêng (number_guess / guess_status): dùng nó làm số thật thì
thêm box đúng nhưng số cầu thủ đúng giảm. Hệ số trong reid_memory.json học từ 57 clip GSR train.
"""
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from pipeline.common.geometry import crop
from pipeline.jersey.aggregator import vote
from pipeline.players.shared import (FPS, SPLIT_GAP, centre, cosine, logistic, main_team, mean_look,
                                     rows_by_pid)
from pipeline.players.swap_cut import SwapCutter

MODEL = json.loads(Path(__file__).with_suffix(".json").read_text())
STEP = 10             # giữ crop mỗi N frame
MIN_LENGTH = 8        # số box tối thiểu của 1 đoạn
SHORT_GAP = 150       # ranh giới nối ngắn / nối dài
WEAK = 0.3            # số phiếu tối thiểu để lần đọc yếu được tính là bằng chứng
Y_STRETCH = 1.7       # nhìn chéo: 1 px dọc ứng với nhiều mét hơn 1 px ngang


class CropStore:
    """Giữ crop cầu thủ mỗi `step` frame. Crop lớn hơn đầu vào của model thì thu nhỏ ngay để tiết kiệm RAM."""

    def __init__(self, fps, size=(128, 256)):
        """size: (rộng, cao) đầu vào của model."""
        self.step, self.size = max(1, round(STEP * fps / FPS)), size
        self.crops = {}                                  # (frame, track) -> ảnh BGR

    def add(self, idx, frame, boxes, ids):
        """Lưu crop của mọi cầu thủ, nếu tới lượt frame này."""
        if idx % self.step:
            return
        for box, track in zip(boxes, ids):
            image = crop(frame, np.maximum(box, 0))
            h, w = image.shape[:2]
            if w < 4 or h < 8:
                continue
            if h * w > self.size[0] * self.size[1]:
                image = cv2.resize(image, self.size, interpolation=cv2.INTER_LINEAR)
            else:
                image = image.copy()
            self.crops[(idx, int(track))] = image

    def megabytes(self):
        """RAM đang dùng."""
        return sum(c.nbytes for c in self.crops.values()) / 1e6


@dataclass
class _Segment:
    """Đoạn liên tục của 1 player_id."""
    pid: str
    team: int
    piece: int
    t: np.ndarray            # thời gian theo frame 25 fps
    xyh: np.ndarray          # chân x, y và chiều cao trong ảnh đã bù camera
    look: np.ndarray         # ngoại hình trung bình | None

    def velocity(self, at_start):
        """Vận tốc (px / frame) trong 15 frame ở đầu hoặc cuối đoạn."""
        t = self.t - (self.t[0] if at_start else self.t[-1])
        near = np.abs(t) <= 15
        if near.sum() < 6:
            return np.zeros(2)
        t = t[near] - t[near].mean()
        return t @ self.xyh[near, :2] / (t @ t)


@dataclass
class _Group:
    """Mọi box của 1 cầu thủ đã nối, dùng cho nối dài."""
    team: int
    look: np.ndarray
    n_looks: int
    frames: np.ndarray       # đã sắp, không trùng
    shots: np.ndarray        # shot của từng frame


def _motion_features(a, b):
    """7 đặc trưng chuyển động của cặp a -> b (đơn vị: chiều cao cầu thủ), None = không thể là 1 người."""
    gap = b.t[0] - a.t[-1]
    h1, h2 = a.xyh[-1, 2], b.xyh[0, 2]
    if min(h1, h2) < 1 or max(h1, h2) > 1.8 * min(h1, h2):
        return None
    shift = b.xyh[0, :2] - a.xyh[-1, :2]
    scale = np.array([1.0, Y_STRETCH]) / ((h1 + h2) / 2)
    distance = np.linalg.norm(shift * scale)
    if distance > 1.2 + gap * 0.22:
        return None
    va, vb = a.velocity(at_start=False), b.velocity(at_start=True)
    trajectory = np.linalg.norm((shift - (va + vb) * min(gap, 40) / 2) * scale)
    one_way = min(np.linalg.norm((shift - v * gap) * scale) for v in (va, vb))
    return [np.log1p(gap),
            np.log1p(distance / (0.4 + gap * 0.08)),
            np.log1p(trajectory / (0.25 + gap * 0.05)),
            abs(np.log(h2 / h1)),
            np.log1p(np.linalg.norm((va - vb) * scale) * 20),
            np.log1p(one_way / (0.3 + gap * 0.05)),
            np.log1p(min(len(a.t), len(b.t)))]


def _nearest_frames(a, b):
    """Vị trí 2 frame gần nhau nhất của 2 nhóm -> (vị trí trong a, vị trí trong b)."""
    pos = np.searchsorted(b.frames, a.frames)
    beside = np.stack([np.clip(pos + d, 0, len(b.frames) - 1) for d in (-1, 0)])
    distance = np.abs(b.frames[beside] - a.frames)
    side, i = np.unravel_index(distance.argmin(), distance.shape)
    return i, beside[side, i]


class ReIDMemory:
    """link(short_pairs()) -> link(long_pairs()) -> guesses(). owner: {player_id: player_id sau khi nối}."""

    def __init__(self, dets, pid, number, team, img, reads, emb, fps):
        """dets: [(frame, track, x1, y1, x2, y2, class, shot)] của mọi box người; pid / number / team:
        {(frame, track): ...}; img: kết quả camera.image_points; reads: [(frame, track, nhãn, xác suất)];
        emb: {(frame, track): ngoại hình} từ centre()."""
        self.scale = FPS / fps
        self.dets = [d for d in dets if pid.get(d[:2])]
        keys = [d[:2] for d in self.dets]
        self.frames = np.array([k[0] for k in keys], int)
        self.shots = np.array([d[7] for d in self.dets], int)
        self.t = self.frames * self.scale
        self.teams = np.array([team.get(k, -1) for k in keys], int)
        missing = (np.nan, np.nan, np.nan, -1)
        self.xyh = np.array([img.get(k, missing) for k in keys], float).reshape(-1, 4)
        self.emb = {i: emb[k] for i, k in enumerate(keys) if k in emb}
        self.rows = rows_by_pid([pid[k] for k in keys])
        self.own_number = {p: int(number[keys[rows[0]]]) for p, rows in self.rows.items()}
        self.reads = defaultdict(list)                   # player_id -> [(nhãn, xác suất)]
        for f, t, label, prob in reads:
            if pid.get((f, t)):
                self.reads[pid[(f, t)]].append((label, prob))
        # trạng thái nối, number và busy tra theo owner
        self.owner = {p: p for p in self.rows}
        self.number = dict(self.own_number)
        self.busy = {p: set(self.frames[rows].tolist()) for p, rows in self.rows.items()}

    def _is_player(self, rows):
        """Box đầu tiên là cầu thủ, không phải thủ môn."""
        return self.dets[rows[0]][6] == "player"

    def _members(self):
        """-> {owner: [các player_id gốc]}."""
        out = defaultdict(list)
        for pid, owner in self.owner.items():
            out[owner].append(pid)
        return out

    # ------------------------------------------------------------------ nối ngắn
    def _segments(self):
        """Yield các đoạn liên tục đủ dài, đội rõ ràng, không đổi mảnh camera."""
        for pid, rows in self.rows.items():
            team, share = main_team(self.teams[rows])
            if team < 0 or share < 0.9 or not self._is_player(rows):
                continue
            for part in np.split(rows, np.flatnonzero(np.diff(self.t[rows]) > SPLIT_GAP) + 1):
                points = self.xyh[part]
                same_piece = points[0, 3] == points[-1, 3]
                if len(part) >= MIN_LENGTH and same_piece and np.isfinite(points).all():
                    look, _ = mean_look(self.emb, part)
                    yield _Segment(pid, team, int(points[0, 3]), self.t[part], points[:, :3], look)

    def _can_follow(self, a, b):
        """Đoạn b có thể là a quay lại: cùng đội, cùng mảnh, không cùng có số áo, không cùng có mặt."""
        if a.pid == b.pid or a.team != b.team or a.piece != b.piece:
            return False
        if self.own_number[a.pid] > 0 and self.own_number[b.pid] > 0:
            return False
        return self.busy[a.pid].isdisjoint(self.busy[b.pid])

    def short_pairs(self):
        """[(player_id, player_id, đặc trưng)] cho các chỗ đứt ngắn."""
        segs = sorted(self._segments(), key=lambda s: s.t[0])
        starts = [s.t[0] for s in segs]
        found, costs = [], defaultdict(list)             # costs: 1 đầu đoạn -> chi phí của mọi cặp dùng nó
        for a in segs:
            first = bisect_left(starts, a.t[-1] + self.scale)
            last = bisect_right(starts, a.t[-1] + SHORT_GAP)
            for b in segs[first:last]:
                motion = _motion_features(a, b) if self._can_follow(a, b) else None
                if motion is None:
                    continue
                gap, _, trajectory, _, velocity, *_ = motion
                cost = trajectory + 0.15 * gap + 0.2 * velocity
                end, start = (a.pid, a.t[-1], "end"), (b.pid, b.t[0], "start")
                found.append((a, b, motion, cost, end, start))
                costs[end].append(cost)
                costs[start].append(cost)
        pairs = []
        for a, b, motion, cost, end, start in found:
            rivals = costs[end] + costs[start]
            rivals.remove(cost)                          # chính cặp này có mặt ở cả 2 đầu
            rivals.remove(cost)
            competition = float(np.clip(min(rivals, default=2.0) - cost, -1.0, 1.0))
            has_look = a.look is not None and b.look is not None
            pairs.append((a.pid, b.pid, [*motion, competition, cosine(a.look, b.look), float(has_look)]))
        return pairs

    # ------------------------------------------------------------------ nối dài
    def _groups(self):
        """-> {owner: _Group} cho các cầu thủ rõ đội và có >= 2 crop."""
        groups = {}
        for owner, pids in self._members().items():
            rows = np.concatenate([self.rows[p] for p in pids])
            team, _ = main_team(self.teams[rows])
            look, n_looks = mean_look(self.emb, rows)
            if team >= 0 and n_looks >= 2 and self._is_player(rows):
                frames, first = np.unique(self.frames[rows], return_index=True)
                groups[owner] = _Group(team, look, n_looks, frames, self.shots[rows[first]])
        return groups

    def _similarities(self, groups):
        """-> {(owner, owner): cosine} cho mọi cặp đồng đội có chung shot mà không cùng có mặt."""
        by_shot = defaultdict(set)
        for owner, g in groups.items():
            for shot in set(g.shots.tolist()):
                by_shot[(shot, g.team)].add(owner)
        close = {(a, b) for owners in by_shot.values() for a in owners for b in owners if a < b}
        return {(a, b): cosine(groups[a].look, groups[b].look) for a, b in sorted(close)
                if self.busy[a].isdisjoint(self.busy[b])}

    def long_pairs(self):
        """[(owner, owner, đặc trưng)] cho cầu thủ quay lại sau hơn SHORT_GAP frame trong cùng shot."""
        groups = self._groups()
        similarity = self._similarities(groups)
        rivals = defaultdict(dict)
        for (a, b), s in similarity.items():
            rivals[a][b] = rivals[b][a] = s
        pairs = []
        for (a, b), s in similarity.items():
            if self.number[a] > 0 and self.number[b] > 0:
                continue
            ga, gb = groups[a], groups[b]
            i, j = _nearest_frames(ga, gb)
            gap = abs(gb.frames[j] - ga.frames[i]) * self.scale
            if gap <= SHORT_GAP or ga.shots[i] != gb.shots[j]:
                continue
            others = [v for k, v in rivals[a].items() if k != b]
            others += [v for k, v in rivals[b].items() if k != a]
            margin = s - max(others, default=-1.0)
            pairs.append((a, b, [s, margin, np.log(gap), np.log(min(ga.n_looks, gb.n_looks))]))
        return pairs

    # ------------------------------------------------------------------ nối
    def link(self, pairs, model):
        """Nối tham lam từ điểm cao xuống; không gộp 2 người cùng có mặt hoặc cùng có số áo. -> số lần nối."""
        if not pairs:
            return 0
        probs = logistic([features for *_, features in pairs], model)
        ranked = [(float(prob), a, b) for prob, (a, b, _) in zip(probs, pairs) if prob >= model["threshold"]]
        n_links = 0
        for _, a, b in sorted(ranked, reverse=True):
            keep, drop = self.owner[a], self.owner[b]
            if keep == drop or not self.busy[keep].isdisjoint(self.busy[drop]):
                continue
            if self.number[keep] > 0 and self.number[drop] > 0:
                continue
            if self.number[drop] > 0:
                keep, drop = drop, keep
            self.busy[keep] |= self.busy[drop]
            for pid in self._members()[drop]:
                self.owner[pid] = keep
            n_links += 1
        return n_links

    def _guess_status(self, pid, number, pooled):
        """Độ tin của số suy ra cho pid, xem guesses()."""
        if pooled:
            return "pooled"
        _, weight, weights = vote(self.reads[pid])
        if weight < WEAK:
            return "inferred"
        return "confirmed" if max(weights, key=weights.get) == number else "unsure"

    def guesses(self):
        """{player_id gốc chưa có số: (số suy ra | -1, trạng thái)}. confirmed: lần đọc yếu của chính đoạn đó khớp;
        pooled: gộp lần đọc yếu của các đoạn đã nối thì đủ phiếu; inferred: chỉ nhờ liên kết; unsure: đọc yếu ra số khác."""
        out = {}
        for owner, pids in self._members().items():
            number = self.number[owner]
            pooled = number <= 0 and len(pids) > 1
            if pooled:
                number, _, _ = vote(read for p in pids for read in self.reads[p])
            if number <= 0:
                continue
            for pid in pids:
                if self.own_number[pid] <= 0:
                    status = self._guess_status(pid, number, pooled)
                    out[pid] = (-1 if status == "unsure" else number, status)
        return out


def player_table(roles, dets, pid, number, team, reads):
    """Bảng players cho tracks.json sau khi cắt / nối. roles: {player_id: vai trò} từ IdentityLinker."""
    dets_of, n_reads = defaultdict(list), Counter()
    for d in dets:
        if pid.get(d[:2]):
            dets_of[pid[d[:2]]].append(d)
    for f, t, _, _ in reads:
        n_reads[pid.get((f, t), "")] += 1
    table = {}
    for p, own in dets_of.items():
        keys = [d[:2] for d in own]
        n_breaks = sum(b[0] - a[0] > SPLIT_GAP or a[1] != b[1] for a, b in zip(keys, keys[1:]))
        original = p.split("~")[0]                       # mảnh bị cắt giữ vai trò của player_id gốc
        role = roles.get(p) or roles.get(original) or own[0][6]
        table[p] = {"team": main_team([team.get(k, -1) for k in keys])[0], "number": max(number[k] for k in keys),
                    "role": role, "tracks": sorted({t for _, t in keys}), "segments": 1 + n_breaks,
                    "n_frames": len(keys), "first_frame": keys[0][0], "last_frame": keys[-1][0],
                    "n_reads": n_reads[p]}
    return table


def refine(dets, ident, roles, team_of, reads, img, store, embedder, fps, prof):
    """Chạy cả 3 bước trên kết quả của IdentityLinker (ident, roles).
    -> (ident mới, {(frame, track): (số suy ra, trạng thái)}, bảng players, thống kê)."""
    old_pid = {k: pid for k, (pid, _, _) in ident.items()}
    number = {k: n for k, (_, n, _) in ident.items()}
    source = {k: s for k, (_, _, s) in ident.items()}
    cutter = SwapCutter(dets, old_pid, number, team_of, reads, fps)
    chosen = cutter.select(store.crops)
    with prof("5c. memory: OSNet", len(chosen)):
        vectors = embedder([store.crops[k] for k in chosen])
        emb = centre(dict(zip(chosen, vectors)), team_of)
    with prof("5d. memory: cắt + nối", len(dets)):
        pieces, new_number, n_cuts = cutter.cut(emb, MODEL["cut"])
        changed = [k for k, n in new_number.items() if n != number[k]]
        for k in changed:
            number[k] = new_number[k]
            source[k] = "read" if new_number[k] > 0 else ""
        memory = ReIDMemory(dets, pieces, new_number, team_of, img, reads, emb, fps)
        n_short = memory.link(memory.short_pairs(), MODEL["short"])
        n_long = memory.link(memory.long_pairs(), MODEL["long"])
        guess_of = memory.guesses()
        pid = {k: memory.owner[p] for k, p in pieces.items()}
        players = player_table(roles, dets, pid, number, team_of, reads)
    new_ident = {k: (pid[k], number[k], source[k]) for k in ident}
    guess = {k: guess_of[p] for k, p in pieces.items() if p in guess_of}
    stats = {"cuts": n_cuts, "dets_number_changed": len(changed), "links_short": n_short, "links_long": n_long,
             "players_before": len(roles), "players_after": len(players), "crops": len(store.crops),
             "crops_mb": round(store.megabytes(), 1), "embedded": len(chosen),
             "guesses": dict(Counter(status for _, status in guess_of.values()))}
    return new_ident, guess, players, stats
