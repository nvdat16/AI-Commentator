"""Ràng buộc đội hình, đo offline trên GSR: chỉ cho bỏ phiếu những lần đọc số có trong danh sách số áo của đội.

    python tools/offline/roster_bench.py dataset/SoccerNetGS/valid outputs/gsr_valid --roster game --map reads --mode filter \
        --out outputs/gsr_roster_game
    python tools/score/gsr_eval.py dataset/SoccerNetGS/valid outputs/gsr_valid_split outputs/gsr_roster_game

Đầu vào là run KHÔNG tách track (outputs/gsr_valid: detections.csv + reads.csv). Lọc lần đọc rồi tách track + bỏ phiếu
đúng như tools/offline/resplit.py; --roster none tái tạo outputs/gsr_valid_split.

Danh sách số (lấy từ GT, mô phỏng danh sách đăng ký do người dùng nhập):
  clip   = số GT của đội trong chính clip (lạc quan nhất: chỉ những người có mặt);
  half   = hợp các clip cùng trận + cùng hiệp (gần với "đội hình đang trên sân": 11 người + người vào thay);
  game   = hợp các clip cùng trận. Bên trái/phải của GT đổi không nhất quán giữa các clip (vd SNGS-092), nên mỗi clip
           được ghép vào 2 đội của trận theo độ trùng số, không theo hiệp;
  game+N = game, thêm số ngẫu nhiên 1..--pad-max cho đủ N số mỗi đội (danh sách đăng ký đầy đủ; --pad, --seed);
  1-26   = mọi số 1..26 cho cả 2 đội (kiểu giải quốc tế: chỉ loại được số > 26).
Ghép đội pipeline (0/1 theo màu áo) với đội trong danh sách:
  gt    = theo đa số box ghép GT (trần);
  reads = cách ghép có nhiều lần đọc nằm trong danh sách hơn (không cần GT, dùng được khi chạy thật).
Đội -1 (thủ môn / chưa rõ đội): hợp danh sách 2 đội.
Mode: filter = bỏ lần đọc ngoài danh sách; snap = đổi sang số trong danh sách cách đúng 1 chữ số (Levenshtein) nếu chỉ
có 1 số như vậy, không thì bỏ.
In thêm chẩn đoán: trong các lần đọc bị bỏ / bị đổi, bao nhiêu % thật sự sai theo GT.
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "score"))
import config  # noqa: E402
from gsr_eval import iou_matrix, load_gt  # noqa: E402
from pipeline.jersey.aggregator import split_track  # noqa: E402
from pipeline.jersey.roster import filter_reads, map_teams  # noqa: E402


def lev1(a, b):
    """a, b cách nhau đúng 1 phép sửa (thay / thêm / bớt 1 ký tự)."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    s, t = (a, b) if len(a) < len(b) else (b, a)
    return any(t[:i] + t[i + 1:] == s for i in range(len(t)))


def gt_numbers(clip_dir):
    """-> (game_id, hiệp, {'left': số GT, 'right': số GT})."""
    d = json.loads((clip_dir / "Labels-GameState.json").read_text())
    per = defaultdict(set)
    for a in d["annotations"]:
        at = a.get("attributes") or {}
        j = at.get("jersey")
        if a.get("category_id") in (1, 2) and j not in (None, "") and str(j).isdigit() and at.get("team") in ("left", "right"):
            per[at["team"]].add(int(j))
    return d["info"]["game_id"], d["info"]["game_time_start"].split("-")[0].strip(), per


def build_rosters(gsr, clips, kind, pad, seed, pad_max=99):
    """-> {clip: {'left': set, 'right': set}}."""
    info = {c: gt_numbers(gsr / c) for c in clips}
    if kind == "clip":
        return {c: dict(info[c][2]) for c in clips}
    if kind == "1-26":
        full = set(range(1, 27))
        return {c: {"left": full, "right": full} for c in clips}
    # game: ghép bên của từng clip vào đội A/B của trận theo độ trùng số (clip nhiều số nhất làm mốc)
    by_game = defaultdict(list)
    for c in clips:
        by_game[info[c][0]].append(c)
    side_of = {}                                           # (clip, 'left'|'right') -> 'A'|'B'
    team = {}
    for g, cs in by_game.items():
        cs = sorted(cs, key=lambda c: -sum(len(v) for v in info[c][2].values()))
        A, B = set(info[cs[0]][2]["left"]), set(info[cs[0]][2]["right"])
        side_of[(cs[0], "left")], side_of[(cs[0], "right")] = "A", "B"
        for c in cs[1:]:
            L, R = info[c][2]["left"], info[c][2]["right"]
            keep = len(L & A) + len(R & B) >= len(L & B) + len(R & A)
            side_of[(c, "left")], side_of[(c, "right")] = ("A", "B") if keep else ("B", "A")
            (A if keep else B).update(L)
            (B if keep else A).update(R)
        team[(g, "A")], team[(g, "B")] = A, B
    if kind == "half":                                     # hợp theo (trận, hiệp): gần "đang trên sân" (11 + thay người)
        half = defaultdict(set)
        for c in clips:
            for side in ("left", "right"):
                half[(info[c][0], info[c][1], side_of[(c, side)])] |= info[c][2][side]
        return {c: {side: half[(info[c][0], info[c][1], side_of[(c, side)])] for side in ("left", "right")}
                for c in clips}
    rng = random.Random(seed)
    if kind == "game+pad":
        for k, s in sorted(team.items()):
            pool = [n for n in range(1, pad_max + 1) if n not in s]
            rng.shuffle(pool)
            s.update(pool[:max(0, pad - len(s))])
    return {c: {side: team[(info[c][0], side_of[(c, side)])] for side in ("left", "right")} for c in clips}


def load_run(run_dir):
    with open(run_dir / "detections.csv") as f:
        rows = list(csv.DictReader(f))
    reads = defaultdict(list)
    with open(run_dir / "reads.csv") as f:
        for r in csv.DictReader(f):
            reads[int(r["track_id"])].append((int(r["frame"]), r["label"], float(r["prob"])))
    return rows, reads


def gt_match(rows, gt_by_frame, iou_th=0.5):
    """-> {(frame, track): (số GT | None, bên GT)} cho detection ghép được box GT."""
    pred = defaultdict(list)
    for r in rows:
        if r["class"] != "ball":
            pred[int(r["frame"])].append((int(r["track_id"]), [float(r[k]) for k in ("x1", "y1", "x2", "y2")]))
    out = {}
    for f, g in gt_by_frame.items():
        p = pred.get(f)
        if not p:
            continue
        m = iou_matrix([x["box"] for x in g], [b for _, b in p])
        for i, j in zip(*linear_sum_assignment(-m)):
            if m[i, j] >= iou_th:
                out[(f, p[j][0])] = (g[i]["num"], g[i]["team"])
    return out


def team_map(rows, reads, roster, how, match):
    """-> {đội pipeline 0/1: 'left'|'right'}."""
    team_at = {(int(r["frame"]), int(r["track_id"])): int(r["team"]) for r in rows}
    if how == "gt":
        v = defaultdict(Counter)
        for (f, t), (_, side) in match.items():
            k = team_at.get((f, t), -1)
            if k >= 0 and side in ("left", "right"):
                v[k][side] += 1
        m = {k: c.most_common(1)[0][0] for k, c in v.items()}
        if len(set(m.values())) < len(m):                  # 2 đội pipeline cùng ra 1 bên -> giữ bên mạnh hơn
            k0 = max(m, key=lambda k: v[k][m[k]])
            m = {k: (m[k0] if k == k0 else {"left": "right", "right": "left"}[m[k0]]) for k in m}
        return m
    sides = ("left", "right")                                # cùng logic với run.py --roster (pipeline/jersey/roster.py)
    flat = [(f, t, lb, p) for t, rs in reads.items() for f, lb, p in rs]
    m, _ = map_teams(flat, team_at, [{"name": s_, "numbers": roster[s_]} for s_ in sides])
    return {k: sides[v] for k, v in m.items()}


def process_clip(rows, reads, roster, tmap, mode, match, diag):
    """Lọc như run.py --roster (pipeline/jersey/roster.filter_reads); mode snap: lần bị bỏ có đúng 1 số trong danh sách cách
    1 chữ số -> đổi sang số đó (chỉ có trong công cụ đo)."""
    team_at = {(int(r["frame"]), int(r["track_id"])): int(r["team"]) for r in rows}
    sides = ("left", "right")
    teams = [{"name": s_, "numbers": roster[s_]} for s_ in sides]
    keep, drop = filter_reads([(f, t, lb, p) for t, rs in reads.items() for f, lb, p in rs], team_at, teams,
                              {k: sides.index(v) for k, v in tmap.items()})
    new = defaultdict(list)
    for f, t, lb, p in keep:
        new[t].append((f, lb, p))
    diag["kept"] += len(keep)
    union = roster["left"] | roster["right"]
    for f, t, lb, p in drop:
        k = team_at.get((f, t), -1)
        allowed = roster[tmap[k]] if k in tmap else union
        g = match.get((f, t))
        truth = g[0] if g else None
        cand = [n for n in allowed if lev1(lb, str(n))] if mode == "snap" else []
        if len(cand) == 1:
            new[t].append((f, str(cand[0]), p))
            diag["snapped"] += 1
            if truth is not None:
                diag["snapped_right" if cand[0] == truth else "snapped_wrong"] += 1
        else:
            diag["dropped"] += 1
            if truth is not None:
                diag["dropped_was_wrong" if int(lb) != truth else "dropped_was_right"] += 1
    for t in new:
        new[t].sort(key=lambda r: r[0])                    # lần đọc được đổi số nằm lại đúng thứ tự frame
    return new


def revote(rows, reads, a):
    """Tách track + bỏ phiếu như tools/offline/resplit.py -> ghi jersey_number / number_source vào rows."""
    by_t, cls = defaultdict(list), defaultdict(Counter)
    for r in rows:
        by_t[int(r["track_id"])].append((int(r["frame"]), int(r["team"])))
        cls[int(r["track_id"])][r["class"]] += 1
    vkw = dict(filter_threshold=config.FILTER_THRESHOLD, sum_threshold=a.sum_th, use_bias=config.USE_BIAS)
    num_at = {}
    for t, ft in by_t.items():
        ft.sort()
        frames, teams = [f for f, _ in ft], [k for _, k in ft]
        gk = cls[t].most_common(1)[0][0] == "goalkeeper"
        segs = split_track(frames, teams, reads.get(t, []), vkw, 0 if gk else config.SPLIT_TEAM_MIN_RUN,
                           config.SPLIT_NUMBER_SHARE, number_min_edit=config.SPLIT_NUMBER_MIN_EDIT)
        for f in frames:
            num_at[(f, t)] = next(s[2] for s in segs if s[0] <= f <= s[1])
    for r in rows:
        n = num_at.get((int(r["frame"]), int(r["track_id"])), int(r["jersey_number"]))
        r["jersey_number"], r["number_source"] = n, ("read" if n > 0 else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gsr_dir")
    ap.add_argument("run", help="run KHÔNG tách track, có reads.csv (vd outputs/gsr_valid)")
    ap.add_argument("--roster", choices=["none", "clip", "half", "game", "game+pad", "1-26"], default="game")
    ap.add_argument("--pad", type=int, default=23, help="game+pad: số lượng mỗi đội")
    ap.add_argument("--pad-max", type=int, default=99, help="game+pad: số đệm lấy ngẫu nhiên trong 1..N")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--map", choices=["gt", "reads"], default="reads")
    ap.add_argument("--mode", choices=["filter", "snap"], default="filter")
    ap.add_argument("--sum-th", type=float, default=config.SUM_THRESHOLD)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    gsr, run, out = Path(a.gsr_dir), Path(a.run), Path(a.out)
    clips = sorted(p.name for p in run.iterdir() if (p / "reads.csv").exists())
    rosters = build_rosters(gsr, clips, a.roster, a.pad, a.seed, a.pad_max) if a.roster != "none" else {}
    diag, map_ok, sizes = Counter(), Counter(), []
    for c in clips:
        rows, reads = load_run(run / c)
        if a.roster != "none":
            match = gt_match(rows, load_gt(gsr / c)[0])
            ro = rosters[c]
            sizes += [len(ro["left"]), len(ro["right"])]
            tmap = team_map(rows, reads, ro, a.map, match)
            if a.map == "reads":                           # so với cách ghép theo GT để biết ghép tự động có đúng
                map_ok[tmap == team_map(rows, reads, ro, "gt", match)] += 1
            reads = process_clip(rows, reads, ro, tmap, a.mode, match, diag)
        revote(rows, reads, a)
        (out / c).mkdir(parents=True, exist_ok=True)
        with open(out / c / "detections.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    if a.roster == "none":
        print(f"{out}: {len(clips)} clip, không lọc")
        return
    n = diag["kept"] + diag["dropped"] + diag["snapped"]
    dk = diag["dropped_was_wrong"] + diag["dropped_was_right"]
    print(f"{out}: {len(clips)} clip | roster {a.roster} (TB {np.mean(sizes):.1f} số/đội), ghép đội {a.map}"
          + (f" (khớp GT {map_ok[True]}/{len(clips)} clip)" if a.map == "reads" else "") + f", mode {a.mode}")
    print(f"  lần đọc: {n} | giữ {diag['kept']} | bỏ {diag['dropped']} ({100 * diag['dropped'] / n:.1f}%; có GT: "
          f"{dk}, trong đó thật sự sai {diag['dropped_was_wrong']} = "
          f"{100 * diag['dropped_was_wrong'] / max(dk, 1):.1f}%)"
          + (f" | đổi số {diag['snapped']} (có GT: đúng sau khi đổi {diag['snapped_right']}, vẫn sai "
             f"{diag['snapped_wrong']})" if a.mode == "snap" else ""))


if __name__ == "__main__":
    main()
