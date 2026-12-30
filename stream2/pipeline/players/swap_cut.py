"""Cắt player_id khi hai đồng đội chạm nhau rồi track nhảy sang người kia (bước đầu của memory).

Mỗi player_id được chia thành các đoạn sạch (không chạm đồng đội). Ở ranh giới giữa 2 đoạn sạch, hồi quy logistic ước
lượng xác suất đã đổi người từ ngoại hình trước / sau, độ che và thời gian. Vượt ngưỡng -> cắt, mỗi mảnh bỏ phiếu số áo
lại từ lần đọc của chính nó. Khác bước nối, bước này CÓ đổi jersey_number.
Hệ số: mục "cut" trong reid_memory.json, học từ 57 clip GSR train.
"""
from collections import Counter, defaultdict

import numpy as np

from pipeline.common.geometry import area, intersection
from pipeline.jersey.aggregator import vote
from pipeline.players.shared import FPS, SPLIT_GAP, cosine, logistic, main_team, mean_look, rows_by_pid

TOUCH = 0.15         # phần box nhỏ hơn bị đè để coi là chạm nhau
MIN_RUN = 5          # đoạn sạch ít box hơn thì coi như vẫn đang chạm
WINDOW = 50          # khoảng lấy ngoại hình ở mỗi bên ranh giới


class SwapCutter:
    """select() -> embed các crop được chọn -> cut(). Mỗi box là 1 hàng, theo thứ tự trong dets."""

    def __init__(self, dets, pid, number, team, reads, fps):
        """dets: [(frame, track, x1, y1, x2, y2, class, shot)] theo thứ tự frame; pid / number / team:
        {(frame, track): ...}; reads: [(frame, track, nhãn, xác suất)]."""
        self.keys = [d[:2] for d in dets]
        self.frame = np.array([d[0] for d in dets], int)
        self.t = self.frame * (FPS / fps)
        self.track = np.array([d[1] for d in dets], int)
        self.team = np.array([team.get(k, -1) for k in self.keys], int)
        self.pid = [pid.get(k, "") for k in self.keys]
        self.number = np.array([number.get(k, -1) for k in self.keys], int)
        self.emb = {}                                    # hàng -> ngoại hình
        self._measure_touch(np.array([d[2:6] for d in dets], float).reshape(-1, 4))
        self.rows = rows_by_pid(self.pid)
        self.runs = {p: self._clean_runs(rows) for p, rows in self.rows.items() if dets[rows[0]][6] == "player"}
        row_of = {k: i for i, k in enumerate(self.keys)}
        self.reads = defaultdict(list)                   # hàng -> [(nhãn, xác suất)]
        for f, t, label, prob in reads:
            if (f, t) in row_of:
                self.reads[row_of[(f, t)]].append((label, prob))

    def _measure_touch(self, boxes):
        """Với mỗi box: cover = bị ai đó đè, touch = bị đồng đội đè, partner = hàng của đồng đội đang chạm | -1."""
        n = len(boxes)
        self.cover, self.touch, self.partner = np.zeros(n), np.zeros(n), np.full(n, -1)
        for rows in np.split(np.arange(n), np.flatnonzero(np.diff(self.frame)) + 1):      # từng frame
            if len(rows) < 2:
                continue
            box, team = boxes[rows], self.team[rows]
            size = np.maximum(area(box), 1)
            cover = intersection(box, box) / np.minimum(size[:, None], size[None])
            np.fill_diagonal(cover, 0)
            unknown = (team[:, None] < 0) | (team[None] < 0)
            maybe_mates = (team[:, None] == team[None]) | unknown
            touch = np.where(maybe_mates, cover, 0)
            self.cover[rows] = cover.max(1)
            self.touch[rows] = touch.max(1)
            self.partner[rows] = np.where(touch.max(1) >= TOUCH, rows[touch.argmax(1)], -1)

    def _clean_runs(self, rows):
        """Các đoạn liên tục, cùng track, không chạm đồng đội."""
        clean = self.touch[rows] < TOUCH
        gap = np.diff(self.t[rows]) > SPLIT_GAP
        new_track = np.diff(self.track[rows]) != 0
        touch_changed = clean[1:] != clean[:-1]
        breaks = np.flatnonzero(gap | new_track | touch_changed) + 1
        parts = np.split(np.arange(len(rows)), breaks)
        return [rows[p] for p in parts if clean[p[0]] and len(p) >= MIN_RUN]

    # ------------------------------------------------------------------ chọn crop
    def _least_covered(self, rows):
        """Hàng ít bị che nhất, bằng nhau thì lấy hàng đầu."""
        return min(rows, key=lambda i: round(self.cover[i], 1))

    def _select_in_run(self, run, available):
        """Tối đa 3 hàng của 1 đoạn sạch: đầu, cuối, giữa."""
        start, end = self.t[run[0]], self.t[run[-1]]
        rows = [i for i in run.tolist() if self.keys[i] in available]
        head = [i for i in rows if self.t[i] - start <= WINDOW]
        tail = [i for i in rows if end - self.t[i] <= WINDOW]
        middle = [i for i in rows if i not in head and i not in tail]
        chosen = set()
        if head:
            chosen.add(self._least_covered(head))
        if tail:
            unused = [i for i in tail if i not in chosen]
            chosen.add(self._least_covered(unused or tail))
        if middle:
            chosen.add(self._least_covered(middle))
        return chosen

    def select(self, available):
        """Khoá của các crop cần embed, chọn trong available."""
        chosen = set()
        for runs in self.runs.values():
            for run in runs:
                chosen |= self._select_in_run(run, available)
        return [self.keys[i] for i in sorted(chosen)]

    # ------------------------------------------------------------------ đặc trưng ở ranh giới
    def _look(self, rows):
        """Ngoại hình trung bình của các hàng, hoặc None."""
        return mean_look(self.emb, rows)[0]

    def _near(self, rows, when):
        """Các hàng cách thời điểm when không quá WINDOW."""
        return rows[np.abs(self.t[rows] - when) <= WINDOW]

    def _look_beside(self, pid, when, before):
        """Ngoại hình của pid ngay trước hoặc ngay sau thời điểm when, hoặc None."""
        runs = self.runs.get(pid)
        if not runs:
            return None
        rows = np.concatenate(runs)
        side = self.t[rows] <= when if before else self.t[rows] >= when
        return self._look(self._near(rows[side], when))

    def _swap_score(self, pid, middle, look_a, look_b, end_a, start_b):
        """Đổi chéo với đồng đội hay chạm nhất thì khớp hơn bao nhiêu, None = không so được."""
        mates = Counter(self.pid[j] for j in self.partner[middle] if j >= 0 and self.pid[j])
        if not mates or look_a is None or look_b is None:
            return None
        mate = max(mates, key=mates.get)
        if mate == pid:
            return None
        mate_a = self._look_beside(mate, end_a, before=True)
        mate_b = self._look_beside(mate, start_b, before=False)
        if mate_a is None or mate_b is None:
            return None
        return float(look_a @ mate_b + mate_a @ look_b - look_a @ look_b - mate_a @ mate_b)

    def _features(self, pid, k):
        """Đặc trưng ở ranh giới giữa đoạn sạch k và k + 1, theo thứ tự của mục "cut" trong reid_memory.json."""
        runs, rows = self.runs[pid], self.rows[pid]
        a, b = runs[k], runs[k + 1]
        end_a, start_b = self.t[a[-1]], self.t[b[0]]
        middle = rows[(self.t[rows] > end_a) & (self.t[rows] < start_b)]
        look_a, n_a = mean_look(self.emb, self._near(a, end_a))
        look_b, n_b = mean_look(self.emb, self._near(b, start_b))
        before, after = np.concatenate(runs[:k + 1]), np.concatenate(runs[k + 1:])
        swap = self._swap_score(pid, middle, look_a, look_b, end_a, start_b)
        return [cosine(look_a, look_b),
                cosine(self._look(a), self._look(b)),
                cosine(self._look(before), self._look(after)),
                0.0 if swap is None else swap,
                float(look_a is not None and look_b is not None),
                float(swap is not None),
                np.log(start_b - end_a),
                float(self.touch[middle].max()) if len(middle) else 0.0,
                np.log1p(len(middle)),
                float(self.track[a[-1]] != self.track[b[0]]),
                np.log1p(min(n_a, n_b))]

    # ------------------------------------------------------------------ cắt
    def _cut_times(self, model):
        """-> {player_id: [thời điểm cắt]}."""
        places = [(pid, k) for pid, runs in self.runs.items() for k in range(len(runs) - 1)]
        cuts = defaultdict(list)
        if not places:
            return cuts
        probs = logistic([self._features(pid, k) for pid, k in places], model)
        for (pid, k), prob in zip(places, probs):
            if prob >= model["threshold"]:
                runs = self.runs[pid]
                cuts[pid].append((self.t[runs[k][-1]] + self.t[runs[k + 1][0]]) / 2)
        return cuts

    def _split_pid(self, pid, times):
        """Cắt 1 player_id, bỏ phiếu lại -> [(player_id cũ, thứ tự mảnh, các hàng, số áo)]."""
        rows = self.rows[pid]
        parts = np.split(rows, np.searchsorted(self.t[rows], sorted(times)))
        votes = [vote(read for i in part.tolist() for read in self.reads.get(i, ())) for part in parts]
        numbers = [number for number, _, _ in votes]
        old = int(self.number[rows[0]])
        if old > 0 and old not in numbers:              # số cũ nhờ gộp phiếu nhiều mảnh: giữ ở mảnh ủng hộ nhất
            support = [weights.get(old, 0) for _, _, weights in votes]
            if max(support) > 0:
                numbers[int(np.argmax(support))] = old
        return [(pid, k, part, numbers[k]) for k, part in enumerate(parts) if len(part)]

    def cut(self, emb, model):
        """emb: kết quả centre(). -> (pid mới, số áo mới, số lần cắt), 2 dict theo (frame, track) của mọi box có pid."""
        self.emb = {i: emb[k] for i, k in enumerate(self.keys) if k in emb}
        cuts = self._cut_times(model)
        pieces = []
        for pid, times in cuts.items():
            pieces += self._split_pid(pid, times)
        pieces.sort(key=lambda piece: (piece[3] <= 0, -len(piece[2])))      # mảnh có số, dài hơn được đặt tên trước

        pids, numbers = list(self.pid), self.number.copy()
        busy = {p: set(self.frame[rows].tolist()) for p, rows in self.rows.items() if p not in cuts}
        for old_pid, k, rows, number in pieces:
            frames = set(self.frame[rows].tolist())
            team, _ = main_team(self.team[rows])
            name = f"{old_pid}~{k}"
            if number > 0 and team >= 0:
                full_name = f"{'AB'[team]}{number}"                         # cùng đội + số = 1 người
                if busy.get(full_name, set()).isdisjoint(frames):
                    name = full_name
            busy.setdefault(name, set()).update(frames)
            numbers[rows] = number
            for i in rows.tolist():
                pids[i] = name

        new_pid = {k: p for k, p in zip(self.keys, pids) if p}
        new_number = {k: int(n) for k, n in zip(self.keys, numbers) if k in new_pid}
        return new_pid, new_number, sum(len(times) for times in cuts.values())
