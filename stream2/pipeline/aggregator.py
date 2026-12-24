"""Gộp dự đoán số áo theo tracklet — giống helpers.find_best_prediction (repo gốc):
lọc xác suất thấp, cộng xác suất theo từng số (có bias ưu tiên số 2 chữ số), lấy argmax,
và chỉ chốt nếu tổng trọng số > SUM_THRESHOLD; ngược lại = -1 (không đọc được).
Luật phụ (min_agree > 0): chưa đủ tổng nhưng có >= min_agree lần đọc số thắng với prob >= agree_prob và số thắng chiếm
>= agree_share tổng trọng số -> vẫn chốt (số 1 chữ số đọc chắc 2 lần chỉ được 0.78 < 1.0).
"""
from collections import Counter, defaultdict


def is_valid_number(s: str) -> bool:
    return s.isdigit() and len(s) <= 2 and 0 < int(s) < 100


def bias(number: int) -> float:
    return 0.61 if number > 9 else 0.39


class TrackletVoter:
    def __init__(self, filter_threshold=0.2, sum_threshold=1.0, use_bias=True, min_agree=0, agree_prob=0.9,
                 agree_share=1.0):
        self.filter_threshold = filter_threshold
        self.sum_threshold = sum_threshold
        self.use_bias = use_bias
        self.min_agree, self.agree_prob, self.agree_share = min_agree, agree_prob, agree_share
        self.reads = defaultdict(list)          # track_id -> [(number, prob)]
        self.n_attempts = defaultdict(int)      # số lần đã thử đọc (kể cả illegible)

    def add(self, track_id: int, label: str, prob: float):
        if is_valid_number(label):
            self.reads[track_id].append((int(label), prob))

    def weights(self, track_id: int) -> dict:
        w = defaultdict(float)
        for number, prob in self.reads.get(track_id, []):
            if prob < self.filter_threshold:
                continue
            w[number] += prob * (bias(number) if self.use_bias else 1.0)
        return dict(w)

    def agree_counts(self, track_id: int) -> Counter:
        """Số lần đọc rất chắc (prob >= agree_prob) theo từng số."""
        return Counter(n for n, p in self.reads.get(track_id, []) if p >= self.agree_prob)

    def accept(self, number: int, weights: dict, agree: Counter) -> bool:
        """Luật chốt số từ phiếu đã cộng (dùng chung cho chuỗi nối của IdentityLinker)."""
        if weights.get(number, 0.0) > self.sum_threshold:
            return True
        return (self.min_agree > 0 and agree.get(number, 0) >= self.min_agree
                and weights[number] >= self.agree_share * sum(weights.values()))

    def best(self, track_id: int):
        """(number | -1, weight)."""
        w = self.weights(track_id)
        if not w:
            return -1, 0.0
        number, weight = max(w.items(), key=lambda kv: kv[1])
        return (number if self.accept(number, w, self.agree_counts(track_id)) else -1), weight


def _team_cuts(frames, teams, min_run):
    """Frame bắt đầu đoạn mới ở chỗ đội đổi VÀ giữ ổn định: chỉ xét các khối đội liên tiếp dài >= min_run detection
    (bỏ -1 và khối ngắn = nhiễu phân cụm màu áo), gộp khối cùng đội kề nhau; cắt ở frame đầu của khối khác đội."""
    runs = []                                         # [đội, frame đầu, số detection]
    for f, k in zip(frames, teams):
        if k < 0:
            continue
        if runs and runs[-1][0] == k:
            runs[-1][2] += 1
        else:
            runs.append([k, f, 1])
    cuts, cur = [], None
    for k, f, n in runs:
        if n < min_run:
            continue
        if cur is not None and k != cur:
            cuts.append(f)
        cur = k
    return cuts


def digit_edit(a: int, b: int) -> int:
    """Khoảng cách chỉnh sửa (Levenshtein) giữa 2 số áo viết dạng chuỗi: 18/28, 9/19, 17/11 -> 1; 4/27, 28/19 -> 2."""
    s, t = str(a), str(b)
    prev = list(range(len(t) + 1))
    for i, cs in enumerate(s, 1):
        cur = [i]
        for j, ct in enumerate(t, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cs != ct)))
        prev = cur
    return prev[-1]


def _number_cut(reads, voter_kw, min_share, min_edit=2):
    """reads [(frame, label, prob)] theo thứ tự frame -> frame cắt | None. Thử mọi điểm chia giữa 2 lần đọc liên tiếp:
    hợp lệ khi số thắng 2 bên khác nhau, mỗi bên tự chốt được số (trọng số > sum_threshold) và số thắng chiếm >= min_share
    tổng trọng số bên đó (PARSeq đọc nhiễu kiểu 10/11/10/11 thì không bên nào áp đảo -> không cắt). Hai số phải khác
    nhau >= min_edit chữ số: PARSeq hay đọc nhầm ỔN ĐỊNH 1 chữ số khi góc nhìn đổi (18↔28, 26↔36, 17↔27, 17↔11 trên
    video1, cùng 1 người), còn hoán ID thật thường là 2 số khác hẳn (4 -> 27). Chọn điểm có min(share trái, share phải)
    lớn nhất; cắt ở giữa 2 lần đọc."""
    best = None
    for i in range(1, len(reads)):
        if reads[i][0] == reads[i - 1][0]:
            continue
        sides = []
        for part in (reads[:i], reads[i:]):
            v = TrackletVoter(**voter_kw)
            for _, label, prob in part:
                v.add(0, label, prob)
            w = v.weights(0)
            num, top = v.best(0)
            sides.append((num, top / sum(w.values()) if w else 0.0))
        (na, sa), (nb, sb) = sides
        if na > 0 and nb > 0 and digit_edit(na, nb) >= min_edit and min(sa, sb) >= min_share:
            if best is None or min(sa, sb) > best[0]:
                best = (min(sa, sb), (reads[i - 1][0] + reads[i][0] + 1) // 2)
    return None if best is None else best[1]


def split_track(frames, teams, reads, voter_kw, team_min_run=10, number_share=0.7, max_number_cuts=2,
                number_min_edit=2):
    """Tách 1 track của tracker thành các đoạn có số áo riêng (ý tưởng 'split by jersey/team' của Constructor Tech,
    2504.06357): tracker hoán ID giữa 2 người -> một số cho cả track thì chắc chắn sai một phần.

    frames, teams: theo từng detection (đã sắp theo frame; đội -1 = chưa rõ); reads: [(frame, label, prob)].
    Cắt ở chỗ đội đổi ổn định (team_min_run <= 0: tắt; nên tắt với thủ môn — áo khác màu cả 2 đội nên nhãn đội hay
    lật), rồi trong mỗi phần cắt tiếp ở chỗ số áo đổi rõ ràng (number_share > 1: tắt), tối đa max_number_cuts lần mỗi
    phần. Trả [(frame đầu, frame cuối, số | -1, trọng số)]."""
    cuts = _team_cuts(frames, teams, team_min_run) if team_min_run > 0 else []
    bounds = [frames[0], *cuts, frames[-1] + 1]
    reads = sorted(reads)
    pieces = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        todo, n_cut = [(a, b)], 0
        while todo:
            lo, hi = todo.pop()
            rr = [r for r in reads if lo <= r[0] < hi]
            c = (_number_cut(rr, voter_kw, number_share, number_min_edit)
                 if number_share <= 1 and n_cut < max_number_cuts else None)
            if c is None:
                pieces.append((lo, hi, rr))
            else:
                n_cut += 1
                todo += [(lo, c), (c, hi)]
    out = []
    for lo, hi, rr in sorted(pieces):
        v = TrackletVoter(**voter_kw)
        for _, label, prob in rr:
            v.add(0, label, prob)
        num, w = v.best(0)
        out.append((lo, hi - 1, num, w))
    return out
