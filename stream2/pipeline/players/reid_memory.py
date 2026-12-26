"""Sửa danh tính bằng ngoại hình sau IdentityLinker (--reid-memory): cắt chỗ lẫn người, rồi nối trong từng shot.

  0. cắt player_id ở chỗ 2 đồng đội chạm nhau rồi đổi người, bỏ phiếu số áo lại (pipeline/players/swap_cut.py);
  1. nối ngắn (cách <= 150 frame ở 25 fps): chuyển động đã bù camera + ngoại hình;
  2. bộ nhớ (cách > 150 frame): ngoại hình, độ bỏ xa đối thủ gần nhất, thời gian mất dấu.
Ngoại hình = OSNet SoccerNet-ReID trên tối đa 3 crop mỗi đoạn không chạm đồng đội (SwapCutter.select), dùng chung cho
cả 3 bước. Trong lúc phân tích video chỉ giữ crop (CropStore); model chỉ chạy 1 lần sau khi đã biết các đoạn.

Bước nối không đổi jersey_number. Số suy ra qua liên kết trả riêng (number_guess / guess_status): dùng nó làm số thật
thì thêm box đúng nhưng số cầu thủ đúng giảm. Hệ số trong reid_memory.json học từ 57 clip GSR train.
Nghiên cứu: ../dinov3_shared/REID_MEMORY.md, SWITCH_SPLIT.md. Số đo: experiments/swap_cut_2026-12-26/RESULTS.md.
"""
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from pipeline.jersey.aggregator import TrackletVoter
from pipeline.players.reid import OSNetEmbedder
from pipeline.players.swap_cut import unit as _unit

MODEL = json.loads(Path(__file__).with_suffix(".json").read_text())
FPS = 25.0            # mọi khoảng thời gian dưới đây tính theo frame ở 25 fps, như lúc học
STEP = 10             # giữ crop mỗi N frame
SPLIT_GAP = 5         # cách hơn N frame -> đoạn mới
MIN_LENGTH = 8        # số box tối thiểu của 1 đoạn
SHORT_GAP = 150       # ranh giới nối ngắn / bộ nhớ
WEAK = 0.3            # trọng số phiếu tối thiểu để lần đọc yếu được tính là bằng chứng


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


class Embedder:
    """OSNetEmbedder với chuẩn hoá ảnh trên GPU + fp16 (CPU: fp32), luôn chạy đúng 1 cỡ batch."""

    def __init__(self, weights, device, batch=64):
        base = OSNetEmbedder(weights, device, batch)
        self.device, self.batch, self.size = device, batch, base.SIZE
        self.dtype = torch.float32 if str(device) == "cpu" else torch.float16
        self.model = base.model.to(self.dtype)
        self.mean, self.std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (base.MEAN, base.STD))
        self([np.zeros((256, 128, 3), np.uint8)])              # biên dịch trước khi vào video

    @torch.no_grad()
    def __call__(self, crops):
        out = []
        for i in range(0, len(crops), self.batch):
            part = [cv2.resize(c, self.size, interpolation=cv2.INTER_LINEAR) for c in crops[i:i + self.batch]]
            x = torch.from_numpy(np.stack(part + [part[-1]] * (self.batch - len(part))))
            x = (x.to(self.device).flip(-1).permute(0, 3, 1, 2).float() - self.mean) / self.std
            f = torch.nn.functional.normalize(self.model(x.to(self.dtype)).float(), dim=1)
            out.append(f[:len(part)].cpu().numpy())
        return np.concatenate(out).astype(np.float64) if out else np.zeros((0, 512))


class CropStore:
    """Giữ crop cầu thủ mỗi `step` frame. Crop lớn hơn đầu vào của model thì thu nhỏ ngay để tiết kiệm RAM."""

    def __init__(self, fps=FPS, size=(128, 256)):
        self.step, self.size = max(1, round(STEP * fps / FPS)), size
        self.crops = {}

    def add(self, idx, frame, boxes, ids, use):
        if idx % self.step:
            return
        for b, t, ok in zip(boxes, ids, use):
            x1, y1, x2, y2 = (max(0, int(v)) for v in b)
            if not ok or x2 - x1 < 4 or y2 - y1 < 8:
                continue
            c = frame[y1:y2, x1:x2]
            if c.size:
                big = c.shape[0] * c.shape[1] > self.size[0] * self.size[1]
                self.crops[(idx, int(t))] = cv2.resize(c, self.size, interpolation=cv2.INTER_LINEAR) if big else c.copy()

    def megabytes(self):
        return sum(c.nbytes for c in self.crops.values()) / 1e6


@dataclass
class _Segment:
    pid: str
    side: int
    piece: int
    rows: np.ndarray
    t: np.ndarray            # thời gian theo frame 25 fps
    xyh: np.ndarray          # chân x, y và chiều cao trong ảnh đã bù camera

    def velocity(self, at_start):
        t = self.t - (self.t[0] if at_start else self.t[-1])
        mask = np.abs(t) <= 15
        if mask.sum() < 6:
            return np.zeros(2)
        t = t[mask] - t[mask].mean()
        return t @ self.xyh[mask, :2] / (t @ t)


def _motion(a, b):
    """7 đặc trưng chuyển động của cặp a -> b (đơn vị: chiều cao cầu thủ), None = không thể là 1 người."""
    gap = b.t[0] - a.t[-1]
    h1, h2 = a.xyh[-1, 2], b.xyh[0, 2]
    if min(h1, h2) < 1 or max(h1, h2) > 1.8 * min(h1, h2):
        return None
    diff = b.xyh[0, :2] - a.xyh[-1, :2]
    scale = np.array([1., 1.7]) / ((h1 + h2) / 2)
    dist = np.linalg.norm(diff * scale)
    if dist > 1.2 + gap * .22:
        return None
    va, vb = a.velocity(False), b.velocity(True)
    residual = np.linalg.norm((diff - (va + vb) * min(gap, 40) / 2) * scale)
    one_way = min(np.linalg.norm((diff - v * gap) * scale) for v in (va, vb))
    return [np.log1p(gap), np.log1p(dist / (.4 + gap * .08)), np.log1p(residual / (.25 + gap * .05)),
            abs(np.log(h2 / h1)), np.log1p(np.linalg.norm((va - vb) * scale) * 20),
            np.log1p(one_way / (.3 + gap * .05)), np.log1p(min(len(a.t), len(b.t)))]


class ReIDMemory:
    """dets: [(frame, track, x1, y1, x2, y2, class, shot)] của mọi box người; pid / number / team: {(frame, track): ...};
    img: {(frame, track): (x, y, h, mảnh)} từ pipeline.common.camera.image_points; reads: [(frame, track, label, prob)];
    emb: {(frame, track): ngoại hình} từ swap_cut.centre."""

    def __init__(self, dets, pid, number, team, img, reads, emb, voter_kw, fps=FPS):
        self.voter_kw = voter_kw
        self.scale = FPS / fps
        self.dets = [d for d in dets if pid.get(d[:2])]
        self.keys = [d[:2] for d in self.dets]
        self.frames = np.array([k[0] for k in self.keys], int)
        self.t = self.frames * self.scale
        self.teams = np.array([team.get(k, -1) for k in self.keys], int)
        self.xyh = np.array([img.get(k, (np.nan, np.nan, np.nan, -1)) for k in self.keys], float).reshape(-1, 4)
        groups = defaultdict(list)
        for i, k in enumerate(self.keys):
            groups[pid[k]].append(i)
        self.rows = {p: np.array(v) for p, v in groups.items()}
        self.own_number = {p: int(number[self.keys[v[0]]]) for p, v in self.rows.items()}
        self.reads = defaultdict(list)
        for f, t, label, prob in reads:
            if pid.get((f, t)):
                self.reads[pid[(f, t)]].append((label, prob))
        self.owner = {p: p for p in self.rows}
        self.number = dict(self.own_number)
        self.busy = {p: set(self.frames[v].tolist()) for p, v in self.rows.items()}
        self.emb = {i: emb[k] for i, k in enumerate(self.keys) if k in emb}

    def _parts(self, rows):
        return np.split(rows, np.flatnonzero(np.diff(self.t[rows]) > SPLIT_GAP) + 1)

    def _look(self, rows):
        e = [self.emb[i] for i in rows.tolist() if i in self.emb]
        return (_unit(np.mean(e, axis=0)) if e else None), len(e)

    # ------------------------------------------------------------------ ứng viên
    def _segments(self):
        for pid, rows in self.rows.items():
            known = self.teams[rows][self.teams[rows] >= 0]
            if not len(known) or self.dets[rows[0]][6] != "player":
                continue
            side, count = Counter(known.tolist()).most_common(1)[0]
            if count < .9 * len(known):
                continue
            for part in self._parts(rows):
                xy = self.xyh[part]
                if len(part) >= MIN_LENGTH and xy[0, 3] == xy[-1, 3] and np.isfinite(xy).all():
                    yield _Segment(pid, side, int(xy[0, 3]), part, self.t[part], xy[:, :3])

    def short_pairs(self):
        """[(đoạn, đoạn, đặc trưng)] cho các chỗ đứt ngắn."""
        segs = sorted(self._segments(), key=lambda s: s.t[0])
        starts = [s.t[0] for s in segs]
        pairs, rivals = [], defaultdict(list)
        for a in segs:
            for b in segs[bisect_left(starts, a.t[-1] + self.scale):bisect_right(starts, a.t[-1] + SHORT_GAP)]:
                if (a.pid == b.pid or a.side != b.side or a.piece != b.piece
                        or (self.own_number[a.pid] > 0 and self.own_number[b.pid] > 0)):
                    continue
                x = _motion(a, b)
                if x is not None and self.busy[a.pid].isdisjoint(self.busy[b.pid]):
                    cost = x[2] + .15 * x[0] + .2 * x[4]
                    pairs.append((a, b, x, cost))
                    rivals[(a.pid, a.t[-1], "end")].append(cost)
                    rivals[(b.pid, b.t[0], "start")].append(cost)
        look = {id(s): self._look(s.rows)[0] for s in segs}
        out = []
        for a, b, x, cost in pairs:
            other = rivals[(a.pid, a.t[-1], "end")] + rivals[(b.pid, b.t[0], "start")]
            other.remove(cost)
            other.remove(cost)
            ea, eb = look[id(a)], look[id(b)]
            seen = ea is not None and eb is not None
            out.append((a.pid, b.pid, x + [float(np.clip(min(other, default=2.) - cost, -1., 1.)),
                                           float(ea @ eb) if seen else 0., float(seen)]))
        return out

    def long_pairs(self):
        """[(nhóm, nhóm, đặc trưng)] cho cầu thủ quay lại sau hơn SHORT_GAP frame trong cùng shot."""
        info = {}
        for o, ps in self._members().items():
            rows = np.concatenate([self.rows[p] for p in ps])
            known = self.teams[rows][self.teams[rows] >= 0]
            look, n = self._look(rows)
            if len(known) and n >= 2 and self.dets[rows[0]][6] == "player":
                f, first = np.unique(self.frames[rows], return_index=True)
                info[o] = (Counter(known.tolist()).most_common(1)[0][0], look, f,
                           np.array([self.dets[i][7] for i in rows[first]]), n)
        by_shot = defaultdict(set)
        for o, v in info.items():
            for s in set(v[3].tolist()):
                by_shot[(s, v[0])].add(o)
        near = {(a, b) for os in by_shot.values() for a in os for b in os if a < b}
        cos, rivals = {}, defaultdict(dict)
        for a, b in sorted(near):
            if self.busy[a].isdisjoint(self.busy[b]):
                cos[a, b] = rivals[a][b] = rivals[b][a] = float(info[a][1] @ info[b][1])
        out = []
        for (a, b), s in cos.items():
            if self.number[a] > 0 and self.number[b] > 0:
                continue
            (_, _, fa, sa, na), (_, _, fb, sb, nb) = info[a], info[b]
            pos = np.searchsorted(fb, fa)
            ends = np.stack([np.clip(pos + d, 0, len(fb) - 1) for d in (-1, 0)])
            i, j = np.unravel_index(np.abs(fb[ends] - fa).argmin(), ends.shape)
            gap = abs(fb[ends[i, j]] - fa[j]) * self.scale
            if gap <= SHORT_GAP or sb[ends[i, j]] != sa[j]:
                continue
            other = [v for k, v in rivals[a].items() if k != b] + [v for k, v in rivals[b].items() if k != a]
            out.append((a, b, [s, s - max(other, default=-1.), np.log(gap), np.log(min(na, nb))]))
        return out

    # ------------------------------------------------------------------ nối
    def _members(self):
        out = defaultdict(list)
        for p, o in self.owner.items():
            out[o].append(p)
        return out

    def link(self, pairs, model):
        """Nối tham lam từ điểm cao xuống; không gộp 2 người cùng có mặt hoặc 2 số áo khác nhau."""
        if not pairs:
            return 0
        prob = _sigmoid(np.array([x for *_, x in pairs]) @ np.array(model["weights"]) + model["bias"])
        n = 0
        for p, a, b in sorted(((float(p), a, b) for p, (a, b, _) in zip(prob, pairs) if p >= model["threshold"]),
                              reverse=True):
            left, right = self.owner[a], self.owner[b]
            if left == right or not self.busy[left].isdisjoint(self.busy[right]):
                continue
            if self.number[left] > 0 and self.number[right] > 0:
                continue
            if self.number[right] > 0:
                left, right = right, left
            self.busy[left] |= self.busy[right]
            for q, o in self.owner.items():
                if o == right:
                    self.owner[q] = left
            n += 1
        return n

    def _vote(self, pids):
        v = TrackletVoter(**self.voter_kw)
        for p in pids:
            for label, prob in self.reads[p]:
                v.add(0, label, prob)
        w = v.weights(0)
        top = max(w, key=w.get) if w else -1
        return v.best(0)[0], top, w.get(top, 0.)

    def guesses(self):
        """{player_id gốc chưa có số: (số suy ra | -1, trạng thái)}. confirmed: lần đọc yếu của chính đoạn đó khớp;
        pooled: gộp lần đọc yếu của các đoạn đã nối thì đủ phiếu; inferred: chỉ nhờ liên kết; unsure: đọc yếu ra số khác."""
        out = {}
        for o, ps in self._members().items():
            number, pooled = self.number[o], False
            if number <= 0 and len(ps) > 1:
                number, pooled = self._vote(ps)[0], True
            if number <= 0:
                continue
            for p in ps:
                if self.own_number[p] <= 0:
                    _, top, weight = self._vote([p])
                    status = ("pooled" if pooled else "inferred" if weight < WEAK
                              else "confirmed" if top == number else "unsure")
                    out[p] = (-1 if status == "unsure" else number, status)
        return out


def player_table(old, dets, pid, number, team, reads):
    """Bảng players cho tracks.json sau khi cắt / nối. old: bảng của IdentityLinker, chỉ dùng để lấy vai trò."""
    rows, n_reads, role = defaultdict(list), Counter(), {}
    for d in dets:
        if pid.get(d[:2]):
            rows[pid[d[:2]]].append(d)
    for f, t, _, _ in reads:
        n_reads[pid.get((f, t), "")] += 1
    out = {}
    for p, ds in rows.items():
        keys = [d[:2] for d in ds]
        side = Counter(team.get(k, -1) for k in keys if team.get(k, -1) >= 0).most_common(1)
        out[p] = {"team": side[0][0] if side else -1, "number": max(number[k] for k in keys),
                  "role": old.get(p, old.get(p.split("~")[0], {})).get("role", ds[0][6]),
                  "tracks": sorted({k[1] for k in keys}),
                  "segments": 1 + sum(b[0] - a[0] > SPLIT_GAP or a[1] != b[1] for a, b in zip(keys, keys[1:])),
                  "n_frames": len(keys), "first_frame": keys[0][0], "last_frame": keys[-1][0], "n_reads": n_reads[p]}
    return out
