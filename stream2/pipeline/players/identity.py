"""Nối các đoạn track đứt của cùng một cầu thủ, chạy 1 lần khi hết video.

  1. Đoạn = 1 track, tách thêm ở chỗ tracker nhảy sang người khác (đội đổi, hoặc số áo đổi rõ).
  2. Cặp ứng viên: B bắt đầu trong LINK_MAX_GAP_S giây sau khi A kết thúc, cùng đội, không mâu thuẫn số áo, và gần chỗ dự
     đoán = cuối A + vận tốc A x khoảng trống. Bỏ cặp có đồng đội khác cũng đứng gần đó (đám đông).
     Vị trí lấy trong ảnh đã bù chuyển động camera, đổi ra mét theo chiều cao người.
  3. Ghép tối ưu bằng Hungarian, bỏ cặp mập mờ. 2 chuỗi cùng có mặt trong 1 frame không bao giờ được nối.
  4. Chuỗi = 1 cầu thủ, số áo = bỏ phiếu mọi lần đọc trong chuỗi. player_id = đội + số áo (A10); chưa có số thì c<n>.

Nguồn số áo của mỗi box: 'read' = đoạn này tự đọc được số; 'linked' = nhờ đoạn khác trong chuỗi; 'uncertain' = không
đoạn nào đọc rõ, số có được nhờ gộp phiếu yếu.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy.optimize import linear_sum_assignment

import config
from pipeline.jersey.aggregator import TrackletVoter, split_track
from pipeline.players.shared import find_root

SAW = 0.5                  # đoạn "tự đọc được" số khi có >= N phiếu cho số đó (~1 lần đọc chắc)
SAME_NUMBER_BONUS = 0.5    # giảm chi phí khi 2 đoạn cùng số áo


class _Point(NamedTuple):
    """Vị trí 1 box trong ảnh đã bù camera."""
    frame: int
    x: float
    y: float
    h: float
    piece: int


class _Pair(NamedTuple):
    """Ứng viên nối: đoạn a rồi tới đoạn b."""
    cost: float
    a: int
    b: int
    same_number: bool


@dataclass
class _Segment:
    """Phần liên tục cùng đội của 1 track."""
    idx: int
    track: int                                       # track (ảo) chứa đoạn này
    role: str
    team: int = -1
    points: list = field(default_factory=list)       # [_Point]

    @property
    def start(self):
        """Điểm đầu đoạn."""
        return self.points[0]

    @property
    def end(self):
        """Điểm cuối đoạn."""
        return self.points[-1]


def _virtual_tracks(keys, team_of, roles, reads):
    """Tách track ở chỗ tracker nhảy sang người khác -> {(frame, track): số hiệu track ảo} cho các track bị tách."""
    frames_of, reads_of = defaultdict(list), defaultdict(list)
    for f, t in keys:
        frames_of[t].append(f)
    for f, t, label, prob in reads:
        reads_of[t].append((f, label, prob))
    virtual = {}
    new_id = max(frames_of, default=0) + 1
    for t, frames in frames_of.items():
        teams = [team_of.get((f, t), -1) for f in frames]
        by_team = roles[t] != "goalkeeper"           # áo thủ môn khác màu cả 2 đội nên nhãn đội hay lật
        parts = split_track(frames, teams, reads_of[t], by_team)
        new_ids = range(new_id, new_id + len(parts) - 1)
        new_id += len(new_ids)
        if new_ids:
            for (first, last), track in zip(parts, [t, *new_ids]):       # phần đầu giữ số hiệu cũ
                virtual.update({(f, t): track for f in frames if first <= f <= last})
    return virtual


def _end_state(points, fps, at_end):
    """points: [(frame, x, y)] theo mét -> (vị trí, vận tốc m/s) ở cuối hoặc đầu đoạn."""
    a = np.asarray(points, dtype=np.float64)
    frames, xy = a[:, 0], a[:, 1:]
    position = xy[-1] if at_end else xy[0]
    if len(a) < 3 or frames[-1] - frames[0] < 3:
        return position, np.zeros(2)
    t = (frames - frames[0]) / fps
    velocity = np.array([np.polyfit(t, xy[:, axis], 1)[0] for axis in (0, 1)])
    speed = np.linalg.norm(velocity)
    if speed > config.LINK_VMAX:
        velocity = velocity * (config.LINK_VMAX / speed)
    return position, velocity


def _components(pairs):
    """Chia các cặp thành nhóm không liên quan nhau (không chung đoạn đầu / cuối)."""
    parent = {}
    for p in pairs:
        parent[("out", p.a)] = ("out", p.a)
        parent[("in", p.b)] = ("in", p.b)
    for p in pairs:
        parent[find_root(parent, ("out", p.a))] = find_root(parent, ("in", p.b))
    groups = defaultdict(list)
    for p in pairs:
        groups[find_root(parent, ("out", p.a))].append(p)
    return groups.values()


def _best_match(gain):
    """Ghép có tổng lợi ích lớn nhất -> (tổng, [(hàng, cột)])."""
    rows, cols = linear_sum_assignment(gain, maximize=True)
    keep = gain[rows, cols] > 0
    rows, cols = rows[keep], cols[keep]
    return float(gain[rows, cols].sum()), list(zip(rows, cols))


def _solve_component(pairs):
    """Ghép trong 1 nhóm -> (các cặp được chọn, số cặp mập mờ). Mập mờ = bỏ cặp đó đi thì phương án tốt nhất còn lại chỉ
    kém < LINK_AMBIGUITY."""
    row_of = {a: i for i, a in enumerate(sorted({p.a for p in pairs}))}
    col_of = {b: i for i, b in enumerate(sorted({p.b for p in pairs}))}
    gain, pair_at = np.zeros((len(row_of), len(col_of))), {}
    for p in pairs:
        at = row_of[p.a], col_of[p.b]
        gain[at] = config.LINK_ACCEPT - p.cost
        pair_at[at] = p
    total, matched = _best_match(gain)
    chosen, n_ambiguous = [], 0
    for at in matched:
        pair = pair_at[at]
        if not pair.same_number and len(pairs) > 1:
            without = gain.copy()
            without[at] = 0
            if total - _best_match(without)[0] < config.LINK_AMBIGUITY:
                n_ambiguous += 1
                continue
        chosen.append(pair)
    return chosen, n_ambiguous


class IdentityLinker:
    """Dùng: IdentityLinker(...).run()."""

    def __init__(self, keys, team_of, roles, reads, img, fps):
        """keys: [(frame, track)] theo thứ tự frame; team_of: {(frame, track): đội}; roles: {track: vai trò};
        reads: [(frame, track, nhãn, xác suất)]; img: kết quả camera.image_points."""
        self.keys, self.team_of, self.img, self.fps = keys, team_of, img, fps
        self.virtual = _virtual_tracks(keys, team_of, roles, reads)
        self._build_segments(roles)
        self.voter = TrackletVoter()                             # phiếu theo từng đoạn
        for f, t, label, prob in reads:
            self.voter.add(self.seg_of[(f, t)].idx, label, prob)
        self._init_chains()
        self.stats = {"segments": len(self.segs), "split_tracks": len({t for _, t in self.virtual}), "links": 0,
                      "skipped_ambiguous": 0, "skipped_crowd": 0, "skipped_number_conflict": 0,
                      "skipped_same_frame": 0, "demoted_same_frame": 0}

    def _build_segments(self, roles):
        """Tạo segs và seg_of {(frame, track): đoạn}; đoạn mới khi đội đổi."""
        by_track = defaultdict(list)
        for k in self.keys:
            by_track[self.virtual.get(k, k[1])].append(k)
        self.segs, self.seg_of = [], {}
        for track, keys in by_track.items():
            cur = None
            for k in keys:
                team = self.team_of.get(k, -1)
                team_changed = cur is not None and team >= 0 and cur.team >= 0 and team != cur.team
                if cur is None or team_changed:
                    cur = _Segment(len(self.segs), track, roles[k[1]])
                    self.segs.append(cur)
                if team >= 0:
                    cur.team = team
                cur.points.append(_Point(k[0], *self.img[k]))
                self.seg_of[k] = cur

    def _init_chains(self):
        """Ban đầu mỗi đoạn là 1 chuỗi. Các list / dict dưới đây tra theo gốc chuỗi."""
        n = len(self.segs)
        self.parent = list(range(n))
        self.weights = [Counter(self.voter.weights(i)) for i in range(n)]
        self.sure = [self.voter.sure_counts(i) for i in range(n)]
        self.frames = {s.idx: {p.frame for p in s.points} for s in self.segs}

    # ------------------------------------------------------------------ ứng viên
    def _candidates(self):
        """-> [_Pair] đã sắp theo chi phí."""
        others = defaultdict(list)                               # frame -> mọi cầu thủ, để kiểm tra đám đông
        for k, (x, y, _, piece) in self.img.items():
            others[k[0]].append((self.virtual.get(k, k[1]), self.team_of.get(k, -1), x, y, piece))
        number = [self.voter.best(s.idx)[0] for s in self.segs]
        by_start = sorted(self.segs, key=lambda s: s.start.frame)
        starts = np.array([s.start.frame for s in by_start])
        pairs = []
        for a in self.segs:
            lo = np.searchsorted(starts, a.end.frame + 1)
            hi = np.searchsorted(starts, a.end.frame + config.LINK_MAX_GAP_S * self.fps, side="right")
            for b in by_start[lo:hi]:
                number_a, number_b = number[a.idx], number[b.idx]
                if not self._compatible(a, b, number_a, number_b):
                    continue
                same_number = number_a > 0 and number_a == number_b
                cost = self._cost(a, b, same_number, others[b.start.frame])
                if cost is not None:
                    pairs.append(_Pair(cost, a.idx, b.idx, same_number))
        return sorted(pairs)

    @staticmethod
    def _compatible(a, b, number_a, number_b):
        """Cùng vai trò, đội, mảnh camera, cỡ người gần nhau và không khác số áo."""
        if a.role != b.role or a.team != b.team or a.team < 0:
            return False
        if number_a > 0 and number_b > 0 and number_a != number_b:
            return False
        if a.end.piece != b.start.piece:
            return False
        ha, hb = a.end.h, b.start.h
        return max(ha, hb) <= config.LINK_MAX_HRATIO * min(ha, hb)

    def _cost(self, a, b, same_number, others):
        """Chi phí nối a -> b, None = không nối. others: mọi cầu thủ ở frame đầu của b."""
        piece = a.end.piece
        scale = config.LINK_PERSON_M / (0.5 * (a.end.h + b.start.h))           # px -> m

        def metres(x, y):
            """Toạ độ px -> mét."""
            return x * scale, y * scale * config.LINK_Y_STRETCH

        def state(points, at_end):
            """Vị trí và vận tốc ở 1 đầu đoạn."""
            points = [(p.frame, *metres(p.x, p.y)) for p in points if p.piece == piece]
            return _end_state(points, self.fps, at_end)

        end_a, velocity_a = state(a.points[-config.LINK_VEL_POINTS:], at_end=True)
        start_b, velocity_b = state(b.points[:config.LINK_VEL_POINTS], at_end=False)
        gap = (b.start.frame - a.end.frame) / self.fps
        predicted = end_a + velocity_a * min(gap, config.LINK_PREDICT_S)
        radius = min(config.LINK_R0 + config.LINK_SPREAD * gap, config.LINK_R_MAX)
        distance = float(np.linalg.norm(predicted - start_b))
        if distance > radius:
            return None

        if not same_number:
            for track, team, x, y, other_piece in others:
                if track == b.track or other_piece != piece or team not in (b.team, -1):
                    continue
                other_x, other_y = metres(x, y)
                if np.hypot(other_x - predicted[0], other_y - predicted[1]) <= distance + config.LINK_CROWD_MARGIN:
                    self.stats["skipped_crowd"] += 1
                    return None

        cost = distance / radius + config.LINK_PENALTY + self._velocity_cost(velocity_a, velocity_b)
        return cost - SAME_NUMBER_BONUS if same_number else cost

    @staticmethod
    def _velocity_cost(va, vb):
        """Phạt lệch hướng chạy và đổi vận tốc."""
        cost = 0.0
        speed_a, speed_b = np.linalg.norm(va), np.linalg.norm(vb)
        if min(speed_a, speed_b) > config.LINK_MOVING_MS:
            cos = float(va @ vb) / (speed_a * speed_b)
            cost += config.LINK_W_DIR * (1 - cos) / 2
        if min(speed_a, speed_b) > 0:
            change = float(np.linalg.norm(vb - va)) / config.LINK_VMAX
            cost += config.LINK_W_VEL * min(change, 1.0)
        return cost

    # ------------------------------------------------------------------ nối
    def _root(self, i):
        """Gốc chuỗi của đoạn i."""
        return find_root(self.parent, i)

    def _chain_number(self, root):
        """Số áo chốt được của chuỗi, hoặc -1."""
        weights = self.weights[root]
        if not weights:
            return -1
        number = max(weights, key=weights.get)
        return number if self.voter.accept(number, weights, self.sure[root]) else -1

    def _link(self, pairs):
        """Gộp chuỗi theo các cặp, bỏ cặp mâu thuẫn số áo hoặc cùng có mặt."""
        for p in pairs:
            a, b = self._root(p.a), self._root(p.b)
            number_a, number_b = self._chain_number(a), self._chain_number(b)
            if number_a > 0 and number_b > 0 and number_a != number_b:
                self.stats["skipped_number_conflict"] += 1
            elif not self.frames[a].isdisjoint(self.frames[b]):
                self.stats["skipped_same_frame"] += 1
            else:
                self.parent[b] = a
                self.frames[a] |= self.frames.pop(b)
                self.weights[a].update(self.weights[b])
                self.sure[a].update(self.sure[b])
                self.stats["links"] += 1

    def _chain_teams(self):
        """-> {gốc chuỗi: đội có nhiều frame nhất | -1}."""
        count = {root: np.zeros(2) for root in self.frames}
        for s in self.segs:
            if s.team >= 0:
                count[self._root(s.idx)][s.team] += len(s.points)
        return {root: int(c.argmax()) if c.any() else -1 for root, c in count.items()}

    def _chain_numbers(self, team):
        """-> {gốc chuỗi: số áo | -1}. 2 chuỗi cùng (đội, số) mà có mặt cùng lúc: chuỗi ít phiếu hơn mất số."""
        number = {root: self._chain_number(root) for root in self.frames}
        groups = defaultdict(list)
        for root in dict.fromkeys(self._root(s.idx) for s in self.segs):       # theo thứ tự đoạn
            if number[root] > 0:
                groups[(team[root], number[root])].append(root)
        for (_, n), roots in groups.items():
            kept = []
            for root in sorted(roots, key=lambda r: -self.weights[r][n]):
                if any(not self.frames[root].isdisjoint(self.frames[k]) for k in kept):
                    number[root] = -1
                    self.stats["demoted_same_frame"] += 1
                else:
                    kept.append(root)
        return number

    @staticmethod
    def _player_id(root, number, team, role):
        """A10, GK1, ?7, hoặc c<gốc chuỗi> khi chưa có số."""
        if number <= 0:
            return f"c{root}"
        if team >= 0:
            return f"{'AB'[team]}{number}"
        return f"GK{number}" if role == "goalkeeper" else f"?{number}"

    def run(self):
        """-> ({(frame, track): (player_id, số áo | -1, nguồn)}, {player_id: vai trò}, thống kê)."""
        chosen = []
        for group in _components(self._candidates()):
            pairs, n_ambiguous = _solve_component(group)
            chosen += pairs
            self.stats["skipped_ambiguous"] += n_ambiguous
        self._link(sorted(chosen))
        team = self._chain_teams()
        number = self._chain_numbers(team)

        self_read = set()                                        # đoạn tự đọc được số của chuỗi
        for s in self.segs:
            if self.voter.weights(s.idx).get(number[self._root(s.idx)], 0) >= SAW:
                self_read.add(s.idx)
        read_chains = {self._root(i) for i in self_read}

        identity, role_of = {}, {}                               # identity: đoạn -> (player_id, số áo, nguồn)
        for s in self.segs:
            root = self._root(s.idx)
            pid = self._player_id(root, number[root], team[root], s.role)
            if number[root] <= 0:
                source = ""
            elif s.idx in self_read:
                source = "read"
            else:
                source = "linked" if root in read_chains else "uncertain"
            identity[s.idx] = pid, number[root], source
            role_of.setdefault(pid, s.role)
        return {k: identity[s.idx] for k, s in self.seg_of.items()}, role_of, self.stats
