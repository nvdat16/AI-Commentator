"""Bỏ phiếu số áo, và tách track khi tracker nhảy sang người khác."""
from collections import Counter, defaultdict

import config


def is_valid_number(label):
    """Nhãn là số áo hợp lệ 1..99."""
    return label.isdigit() and len(label) <= 2 and int(label) > 0


def bias(number):
    """Trọng số phiếu: ưu tiên số 2 chữ số, vì số 1 chữ số hay là số 2 chữ số bị che."""
    return 0.61 if number > 9 else 0.39


class TrackletVoter:
    """Cộng xác suất theo từng số cho mỗi khoá (track hoặc đoạn)."""

    def __init__(self):
        """Chưa có lần đọc nào."""
        self.reads = defaultdict(list)                   # khoá -> [(số, xác suất)]

    def add(self, key, label, prob):
        """Thêm 1 lần đọc, bỏ nhãn không hợp lệ."""
        if is_valid_number(label):
            self.reads[key].append((int(label), prob))

    def weights(self, key):
        """-> {số: tổng phiếu}."""
        total = defaultdict(float)
        for number, prob in self.reads.get(key, []):
            if prob >= config.VOTE_MIN_PROB:
                total[number] += prob * bias(number)
        return dict(total)

    def sure_counts(self, key):
        """-> Counter số lần đọc rất chắc theo từng số."""
        return Counter(n for n, p in self.reads.get(key, []) if p >= config.VOTE_SURE_PROB)

    @staticmethod
    def accept(number, weights, sure):
        """Chốt số khi tổng phiếu > VOTE_SUM, hoặc có 1 lần đọc rất chắc và không có số nào khác."""
        if weights.get(number, 0.0) > config.VOTE_SUM:
            return True
        return sure.get(number, 0) > 0 and weights[number] >= sum(weights.values())

    def best(self, key):
        """-> (số | -1, tổng phiếu của số dẫn đầu)."""
        weights = self.weights(key)
        if not weights:
            return -1, 0.0
        number = max(weights, key=weights.get)
        weight = weights[number]
        if not self.accept(number, weights, self.sure_counts(key)):
            number = -1
        return number, weight


def vote(reads):
    """reads: [(nhãn, xác suất)] -> (số | -1, tổng phiếu của số dẫn đầu, {số: phiếu})."""
    voter = TrackletVoter()
    for label, prob in reads:
        voter.add(0, label, prob)
    number, weight = voter.best(0)
    return number, weight, voter.weights(0)


def digit_edit(a, b):
    """Khoảng cách Levenshtein giữa 2 số viết dạng chuỗi: 18 / 28 -> 1; 4 / 27 -> 2."""
    s, t = str(a), str(b)
    prev = list(range(len(t) + 1))
    for i, cs in enumerate(s, 1):
        cur = [i]
        for j, ct in enumerate(t, 1):
            delete, insert, replace = prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cs != ct)
            cur.append(min(delete, insert, replace))
        prev = cur
    return prev[-1]


def _team_cuts(frames, teams):
    """Frame mà đội đổi ổn định. Chỉ xét khối cùng đội dài >= SPLIT_TEAM_MIN_RUN box: khối ngắn và đội -1 là nhiễu."""
    runs = []                                            # [đội, frame đầu, số box]
    for frame, team in zip(frames, teams):
        if team < 0:
            continue
        if runs and runs[-1][0] == team:
            runs[-1][2] += 1
        else:
            runs.append([team, frame, 1])
    stable = [r for r in runs if r[2] >= config.SPLIT_TEAM_MIN_RUN]
    return [cur[1] for prev, cur in zip(stable, stable[1:]) if cur[0] != prev[0]]


def _number_share(reads):
    """reads: [(frame, nhãn, xác suất)] -> (số | -1, tỉ lệ phiếu của số dẫn đầu)."""
    number, weight, weights = vote([r[1:] for r in reads])
    share = weight / sum(weights.values()) if weights else 0.0
    return number, share


def _number_cut(reads):
    """Frame mà số áo đổi rõ, hoặc None. Hợp lệ khi mỗi bên chốt được số, số đó áp đảo, và 2 số khác nhau đủ nhiều chữ
    số. Chọn điểm 2 bên áp đảo nhất."""
    best_share, best_frame = 0.0, None
    for i in range(1, len(reads)):
        before, after = reads[i - 1][0], reads[i][0]
        if before == after:
            continue
        number_a, share_a = _number_share(reads[:i])
        number_b, share_b = _number_share(reads[i:])
        if number_a <= 0 or number_b <= 0 or digit_edit(number_a, number_b) < config.SPLIT_NUMBER_MIN_EDIT:
            continue
        share = min(share_a, share_b)
        if share >= config.SPLIT_NUMBER_SHARE and share > best_share:
            best_share, best_frame = share, (before + after + 1) // 2
    return best_frame


def _split_by_number(start, end, reads, max_cuts):
    """Cắt [start, end) ở chỗ số áo đổi rõ -> [(frame đầu, frame cuối)]."""
    parts, todo, n_cuts = [], [(start, end)], 0
    while todo:
        lo, hi = todo.pop()
        cut = None
        if n_cuts < max_cuts:
            cut = _number_cut([r for r in reads if lo <= r[0] < hi])
        if cut is None:
            parts.append((lo, hi - 1))
        else:
            n_cuts += 1
            todo += [(lo, cut), (cut, hi)]
    return parts


def split_track(frames, teams, reads, by_team=True, max_number_cuts=2):
    """Tách track ở chỗ đội đổi ổn định, rồi ở chỗ số áo đổi rõ. frames, teams: theo từng box, đã sắp theo frame;
    reads: [(frame, nhãn, xác suất)]. -> [(frame đầu, frame cuối)]."""
    cuts = _team_cuts(frames, teams) if by_team else []
    bounds = [frames[0], *cuts, frames[-1] + 1]
    reads = sorted(reads)
    parts = []
    for start, end in zip(bounds, bounds[1:]):
        parts += _split_by_number(start, end, reads, max_number_cuts)
    return sorted(parts)
