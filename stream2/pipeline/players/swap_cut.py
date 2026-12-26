"""Cắt player_id khi hai đồng đội chạm nhau rồi track nhảy sang người kia (bước đầu của --reid-memory).

Mỗi player_id được chia thành các đoạn sạch (không chạm đồng đội). Ở mỗi ranh giới giữa 2 đoạn sạch, hồi quy logistic
ước lượng xác suất đã đổi người từ ngoại hình trước / sau, độ che và thời gian. Xác suất >= ngưỡng -> cắt, mỗi mảnh bỏ
phiếu số áo lại từ lần đọc của chính nó. Khác bước nối, bước này CÓ đổi jersey_number.
Hệ số: mục "cut" trong reid_memory.json, học từ 57 clip GSR train. Nghiên cứu: ../dinov3_shared/SWITCH_SPLIT.md.
"""
from collections import Counter, defaultdict

import numpy as np

from pipeline.jersey.aggregator import TrackletVoter

FPS = 25.0           # các khoảng dưới đây tính theo frame ở 25 fps, như lúc học
TOUCH = 0.15         # phần box nhỏ hơn bị đè để coi là chạm nhau
MIN_RUN = 5          # đoạn sạch ít box hơn thì coi như vẫn đang chạm
SPLIT_GAP = 5
WINDOW = 50          # khoảng lấy ngoại hình ở mỗi bên ranh giới


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def centre(emb, team):
    """{khoá: embedding thô} -> đã trừ trung bình đồng đội (cùng màu áo), chuẩn hoá. Bỏ box chưa rõ đội."""
    out = {}
    for k in (0, 1):
        keys = [q for q in emb if team.get(q, -1) == k]
        if len(keys) >= 5:
            e = np.array([emb[q] for q in keys])
            out.update(zip(keys, unit(e - e.mean(0))))
    return out


class SwapCutter:
    """dets: [(frame, track, x1, y1, x2, y2, class, shot)] theo thứ tự frame; pid / number / team: {(frame, track): ...}."""

    def __init__(self, dets, pid, number, team, reads, voter_kw, fps=FPS):
        self.voter_kw = voter_kw
        self.keys = [d[:2] for d in dets]
        self.frame = np.array([d[0] for d in dets], int)
        self.t = self.frame * (FPS / fps)
        self.track = np.array([d[1] for d in dets], int)
        self.team = np.array([team.get(k, -1) for k in self.keys], int)
        self.pid = [pid.get(k, "") for k in self.keys]
        self.number = np.array([number.get(k, -1) for k in self.keys], int)
        self.emb = {}
        n = len(dets)
        self.cover, self.touch, self.partner = np.zeros(n), np.zeros(n), np.full(n, -1)
        box = np.array([d[2:6] for d in dets], float).reshape(-1, 4)
        person = np.array([d[6] != "ball" for d in dets], bool)
        for idx in np.split(np.arange(n), np.flatnonzero(np.diff(self.frame)) + 1):
            idx = idx[person[idx]]
            if len(idx) < 2:
                continue
            b, t = box[idx], self.team[idx]
            w = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
            h = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
            area = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1)
            c = w * h / np.minimum(area[:, None], area[None])
            np.fill_diagonal(c, 0)
            mate = np.where((t[:, None] == t[None]) | (t[:, None] < 0) | (t[None] < 0), c, 0)
            self.cover[idx], self.touch[idx] = c.max(1), mate.max(1)
            self.partner[idx] = np.where(mate.max(1) >= TOUCH, idx[mate.argmax(1)], -1)
        groups = defaultdict(list)
        for i, p in enumerate(self.pid):
            if p:
                groups[p].append(i)
        self.rows = {p: np.array(v) for p, v in groups.items()}
        self.runs = {p: self._clean(v) for p, v in self.rows.items() if dets[v[0]][6] == "player"}
        at = {k: i for i, k in enumerate(self.keys)}
        self.reads = defaultdict(list)
        for f, t, label, prob in reads:
            if (f, t) in at:
                self.reads[at[(f, t)]].append((label, prob))

    def _clean(self, rows):
        clean = self.touch[rows] < TOUCH
        new = ((np.diff(self.t[rows]) > SPLIT_GAP) | (np.diff(self.track[rows]) != 0) | (clean[1:] != clean[:-1]))
        parts = np.split(np.arange(len(rows)), np.flatnonzero(new) + 1)
        return [rows[p] for p in parts if clean[p[0]] and len(p) >= MIN_RUN]

    def select(self, available):
        """Khoá của các crop cần embed: mỗi đoạn sạch tối đa 3 box ít bị che nhất (đầu, cuối, giữa)."""
        out, t = set(), self.t
        best = lambda rows: out.add(min(rows, key=lambda i: round(self.cover[i], 1))) if rows else None  # noqa: E731
        for runs in self.runs.values():
            for r in runs:
                rows = [i for i in r.tolist() if self.keys[i] in available]
                head = [i for i in rows if t[i] - t[r[0]] <= WINDOW]
                tail = [i for i in rows if t[r[-1]] - t[i] <= WINDOW]
                best(head)
                best([i for i in tail if i not in out] or tail)
                best([i for i in rows if i not in head and i not in tail])
        return [self.keys[i] for i in sorted(out)]

    # ------------------------------------------------------------------ đặc trưng ở ranh giới
    def _look(self, rows, near=None):
        if near is not None:
            rows = rows[np.abs(self.t[rows] - near) <= WINDOW]
        e = [self.emb[self.keys[i]] for i in rows.tolist() if self.keys[i] in self.emb]
        return (unit(np.mean(e, axis=0)) if e else None), len(e)

    def _side(self, pid, when, before):
        rows = [r[self.t[r] <= when if before else self.t[r] >= when] for r in self.runs.get(pid, [])]
        return self._look(np.concatenate(rows), when)[0] if rows else None

    def boundaries(self):
        dot = lambda u, v: float(u @ v) if u is not None and v is not None else 0.  # noqa: E731
        for pid, runs in self.runs.items():
            whole = self.rows[pid]
            for k, (a, b) in enumerate(zip(runs, runs[1:])):
                ta, tb = self.t[a[-1]], self.t[b[0]]
                mid = whole[(self.t[whole] > ta) & (self.t[whole] < tb)]
                (ea, na), (eb, nb) = self._look(a, ta), self._look(b, tb)
                seen, swap, paired = ea is not None and eb is not None, 0., False
                mates = Counter(self.pid[j] for j in self.partner[mid] if j >= 0 and self.pid[j])
                if mates and seen:
                    other = max(mates, key=mates.get)
                    if other != pid:
                        pa, pb = self._side(other, ta, True), self._side(other, tb, False)
                        if pa is not None and pb is not None:
                            swap, paired = float(ea @ pb + pa @ eb - ea @ eb - pa @ pb), True
                yield pid, k, [dot(ea, eb), dot(self._look(a)[0], self._look(b)[0]),
                               dot(self._look(np.concatenate(runs[:k + 1]))[0], self._look(np.concatenate(runs[k + 1:]))[0]),
                               swap, float(seen), float(paired), np.log(tb - ta),
                               float(self.touch[mid].max()) if len(mid) else 0., np.log1p(len(mid)),
                               float(self.track[a[-1]] != self.track[b[0]]), np.log1p(min(na, nb))]

    # ------------------------------------------------------------------ cắt
    def _vote(self, rows):
        v = TrackletVoter(**self.voter_kw)
        for i in rows.tolist():
            for label, prob in self.reads.get(i, ()):
                v.add(0, label, prob)
        return v.best(0)[0], v.weights(0)

    def cut(self, emb, model):
        """emb: kết quả centre(). -> (pid mới, số áo mới, số lần cắt), 2 dict theo (frame, track) của mọi box có pid."""
        self.emb = emb
        found, cuts = list(self.boundaries()), defaultdict(list)
        if found:
            z = np.array([x for *_, x in found]) @ np.array(model["weights"]) + model["bias"]
            for (p, k, _), q in zip(found, 1 / (1 + np.exp(-z))):
                if q >= model["threshold"]:
                    cuts[p].append((self.t[self.runs[p][k][-1]] + self.t[self.runs[p][k + 1][0]]) / 2)
        pid, number = list(self.pid), self.number.copy()
        busy = {p: set(self.frame[r].tolist()) for p, r in self.rows.items() if p not in cuts}
        pieces = []
        for p, at in cuts.items():
            rows = self.rows[p]
            parts = np.split(rows, np.searchsorted(self.t[rows], sorted(at)))
            votes = [self._vote(part) for part in parts]
            got, old = [v[0] for v in votes], self.number[rows[0]]
            if old > 0 and old not in got:              # số cũ nhờ gộp phiếu nhiều mảnh: giữ ở mảnh ủng hộ nhất
                weight = [v[1].get(old, 0) for v in votes]
                if max(weight) > 0:
                    got[int(np.argmax(weight))] = int(old)
            pieces += [(p, k, part, n) for k, (part, n) in enumerate(zip(parts, got)) if len(part)]
        for p, k, part, n in sorted(pieces, key=lambda x: (x[3] <= 0, -len(x[2]))):
            t = self.team[part]
            side = Counter(t[t >= 0].tolist()).most_common(1)
            name = f"{'AB'[side[0][0]]}{n}" if n > 0 and side else f"{p}~{k}"   # cùng đội + số = 1 người
            times = set(self.frame[part].tolist())
            if name in busy and not busy[name].isdisjoint(times):
                name = f"{p}~{k}"
            busy.setdefault(name, set()).update(times)
            number[part] = n
            for i in part.tolist():
                pid[i] = name
        return ({k: p for k, p in zip(self.keys, pid) if p}, {k: int(n) for k, n, p in zip(self.keys, number, pid) if p},
                sum(map(len, cuts.values())))
