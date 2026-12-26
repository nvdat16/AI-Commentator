"""Ràng buộc đội hình (--roster): chỉ cho bỏ phiếu những lần đọc số có trong danh sách số áo của đội.

File JSON do người dùng nhập (danh sách đăng ký / đội hình ra sân của trận):
    {"teams": [{"name": "Liverpool", "numbers": [1, 4, 5, 11, ...]},
               {"name": "Man Utd",   "numbers": [1, 2, 8, 10, ...]}]}

Đội của pipeline (0 / 1, theo màu áo) được ghép tự động với 2 đội trong file: chọn cách ghép có nhiều lần đọc nằm
trong danh sách hơn (không cần biết màu áo của đội nào). Lần đọc của detection chưa rõ đội (-1, thường là thủ môn)
được so với hợp 2 danh sách. Lần đọc ngoài danh sách bị bỏ trước khi bỏ phiếu.

Đo 2026-12-11 trên GSR valid (tools/offline/roster_bench.py, experiments/roster_2026-12-11/RESULTS.md): 98% lần đọc bị bỏ là
đọc sai thật; ghép đội tự động đúng 58/58 clip. Danh sách cầu thủ thi đấu cả trận (~17 số/đội): precision box
78.6 -> 83.1%, cầu thủ đúng / sai 623 / 190 -> 642 / 159; danh sách theo hiệp (~14 số, gần "đang trên sân"):
85.2%, 654 / 144; danh sách đăng ký đầy đủ 23 số: ~82.7%, ~640 / ~162. Danh sách càng sát người đang trên sân càng tốt.
Không giúp khi 2 đội cùng dùng 1..26 và đọc sai ra số trong khoảng đó (giải quốc tế): chỉ loại được số > 26.
"""
import json
from pathlib import Path


def load_roster(path):
    """-> [{'name': str, 'numbers': set[int]}] (đúng 2 đội)."""
    d = json.loads(Path(path).read_text())
    teams = [{"name": str(t.get("name", f"team{i}")), "numbers": {int(n) for n in t["numbers"]}}
             for i, t in enumerate(d["teams"])]
    if len(teams) != 2:
        raise SystemExit(f"--roster {path}: cần đúng 2 đội trong 'teams', có {len(teams)}")
    return teams


def _number(label):
    return int(label) if str(label).isdigit() else None


def map_teams(reads, team_at, teams):
    """reads: [(frame, track, label, prob)]; team_at: {(frame, track): 0 | 1 | -1}.
    -> ({đội pipeline: chỉ số đội trong roster}, {cách ghép: số lần đọc khớp})."""
    scores = {}
    for m in ((0, 1), (1, 0)):
        s = 0
        for f, t, lb, _ in reads:
            k, n = team_at.get((f, t), -1), _number(lb)
            if k in (0, 1) and n is not None and n in teams[m[k]]["numbers"]:
                s += 1
        scores[m] = s
    best = max(scores, key=scores.get)
    return {0: best[0], 1: best[1]}, {f"0->{teams[m[0]]['name']}": v for m, v in scores.items()}


def filter_reads(reads, team_at, teams, mapping):
    """-> (giữ, bỏ): lần đọc ra số không có trong danh sách của đội (đội -1: hợp 2 danh sách) bị bỏ.
    Nhãn không phải số giữ nguyên (TrackletVoter tự bỏ qua)."""
    union = teams[0]["numbers"] | teams[1]["numbers"]
    keep, drop = [], []
    for r in reads:
        k, n = team_at.get((r[0], r[1]), -1), _number(r[2])
        allowed = teams[mapping[k]]["numbers"] if k in mapping else union
        (keep if n is None or n in allowed else drop).append(r)
    return keep, drop
