"""Hoán ID giữa 2 cầu thủ CÙNG ĐỘI trong một đoạn track — đo offline trên GSR (nhãn thật).

    python tools/offline/switch_bench.py diag dataset/SoccerNetGS/valid outputs/gsr_valid
    python tools/offline/switch_bench.py apply dataset/SoccerNetGS/valid outputs/gsr_valid --strategy swap --out /tmp/sw
    python tools/score/gsr_eval.py dataset/SoccerNetGS/valid outputs/gsr_valid_split /tmp/sw

Đầu vào: run KHÔNG tách track (detections.csv + reads.csv). Đoạn = track tách bằng split_track như run.py / resplit.py.

Đáp án (chỉ để chấm): mỗi detection ghép box GT (Hungarian IoU >= 0.5) -> danh tính GT. Chủ đoạn = danh tính chiếm đa
số; frame "lạ" = ghép ra người khác. Lượt lạ = các frame lạ liên tiếp (bỏ qua frame không ghép được), >= --min-run.

Tín hiệu "gặp nhau": box của track chồng box của một track khác cùng đội pipeline trong cùng frame (IoU >= --iou).
Gặp nhau liên tiếp gộp thành 1 lần gặp (cách nhau <= --gap frame).

diag: (1) bao nhiêu lượt lạ bắt đầu gần (<= --win frame) một lần gặp cùng đội / bất kỳ đội -> tín hiệu bắt được bao
      nhiêu; (2) bao nhiêu lần gặp thật sự kéo theo đổi người -> báo động giả bao nhiêu; (3) phần sau lần gặp có lần đọc
      số không.
"""
import argparse
import csv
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

PERSON = ("player", "goalkeeper")


def load_run(d):
    with open(d / "detections.csv") as f:
        rows = list(csv.DictReader(f))
    reads = defaultdict(list)
    with open(d / "reads.csv") as f:
        for r in csv.DictReader(f):
            reads[int(r["track_id"])].append((int(r["frame"]), r["label"], float(r["prob"])))
    for v in reads.values():
        v.sort()
    return rows, reads


def gt_ids(rows, gsr_clip):
    gt, _ = load_gt(gsr_clip)
    boxes = defaultdict(list)
    for r in rows:
        if r["class"] in PERSON:
            boxes[int(r["frame"])].append((int(r["track_id"]), [float(r[c]) for c in ("x1", "y1", "x2", "y2")]))
    gid = {}
    for f, p in boxes.items():
        g = gt.get(f, [])
        if not g:
            continue
        m = iou_matrix([x["box"] for x in g], [b for _, b in p])
        for i, j in zip(*linear_sum_assignment(-m)):
            if m[i, j] >= 0.5:
                gid[(f, p[j][0])] = (g[i]["tid"], g[i]["num"])
    return gid


def segments(rows, reads):
    """-> {tid: [(lo, hi, số)]}, {tid: [frame]}, {(frame, tid): đội}, {tid: class}."""
    by_t, cls = defaultdict(list), defaultdict(Counter)
    team_at = {}
    for r in rows:
        if r["class"] not in PERSON:
            continue
        f, t = int(r["frame"]), int(r["track_id"])
        by_t[t].append((f, int(r["team"])))
        cls[t][r["class"]] += 1
        team_at[(f, t)] = int(r["team"])
    vkw = dict(filter_threshold=config.FILTER_THRESHOLD, sum_threshold=config.SUM_THRESHOLD, use_bias=config.USE_BIAS)
    segs, frames_of, role = {}, {}, {}
    for t, ft in by_t.items():
        ft.sort()
        frames, teams = [f for f, _ in ft], [k for _, k in ft]
        role[t] = cls[t].most_common(1)[0][0]
        segs[t] = [s[:3] for s in split_track(frames, teams, reads.get(t, []), vkw,
                                              0 if role[t] == "goalkeeper" else config.SPLIT_TEAM_MIN_RUN,
                                              config.SPLIT_NUMBER_SHARE, number_min_edit=config.SPLIT_NUMBER_MIN_EDIT)]
        frames_of[t] = frames
    return segs, frames_of, team_at, role


def encounters(rows, team_at, iou_th, same_team=True):
    """-> {tid: {frame: (track khác, IoU)}} các frame track chồng box track khác (cùng đội nếu same_team)."""
    boxes = defaultdict(list)
    for r in rows:
        if r["class"] in PERSON:
            boxes[int(r["frame"])].append((int(r["track_id"]), [float(r[c]) for c in ("x1", "y1", "x2", "y2")]))
    enc = defaultdict(dict)
    for f, p in boxes.items():
        if len(p) < 2:
            continue
        m = iou_matrix([b for _, b in p], [b for _, b in p])
        np.fill_diagonal(m, 0)
        for i, j in zip(*np.nonzero(m >= iou_th)):
            ti, tj = p[i][0], p[j][0]
            ki, kj = team_at.get((f, ti), -1), team_at.get((f, tj), -1)
            if same_team and not (ki >= 0 and ki == kj):
                continue
            if f not in enc[ti] or m[i, j] > enc[ti][f][1]:
                enc[ti][f] = (tj, float(m[i, j]))
    return enc


def runs(frames, gap):
    """frame tăng dần -> [(đầu, cuối)] gộp các frame cách nhau <= gap."""
    out = []
    for f in frames:
        if out and f - out[-1][1] <= gap:
            out[-1][1] = f
        else:
            out.append([f, f])
    return [tuple(x) for x in out]


def foreign_runs(t, frames, lo, hi, gid, min_run):
    """-> (chủ đoạn, [(đầu, cuối, danh tính lạ)]) theo GT."""
    ids = [(f, gid[(f, t)][0]) for f in frames if lo <= f <= hi and (f, t) in gid]
    if not ids:
        return None, []
    owner = Counter(g for _, g in ids).most_common(1)[0][0]
    out, cur = [], None
    for f, g in ids:
        if g != owner:
            if cur and cur[2] == g:
                cur[1] = f
            else:
                if cur:
                    out.append(cur)
                cur = [f, f, g]
        elif cur:
            out.append(cur)
            cur = None
    if cur:
        out.append(cur)
    frame_idx = {f: i for i, f in enumerate(frames)}
    return owner, [tuple(x) for x in out if frame_idx[x[1]] - frame_idx[x[0]] + 1 >= min_run]


def cmd_diag(a):
    gsr, run = Path(a.gsr_dir), Path(a.run)
    clips = sorted(p.name for p in run.iterdir() if (p / "reads.csv").exists())
    c = Counter()
    for clip in clips:
        rows, reads = load_run(run / clip)
        gid = gt_ids(rows, gsr / clip)
        segs, frames_of, team_at, role = segments(rows, reads)
        enc_same = encounters(rows, team_at, a.iou, True)
        enc_any = encounters(rows, team_at, a.iou, False)
        for t, ss in segs.items():
            fr = frames_of[t]
            for lo, hi, num in ss:
                c["seg"] += 1
                c["seg_numbered"] += num > 0
                owner, fruns = foreign_runs(t, fr, lo, hi, gid, a.min_run)
                ev = runs(sorted(f for f in enc_same.get(t, {}) if lo <= f <= hi), a.gap)
                ev_any = runs(sorted(f for f in enc_any.get(t, {}) if lo <= f <= hi), a.gap)
                c["enc"] += len(ev)
                c["seg_with_enc"] += bool(ev)
                for s0, s1, g in fruns:
                    c["frun"] += 1
                    c["frun_numbered_seg"] += num > 0
                    near = any(e0 - a.win <= s0 <= e1 + a.win for e0, e1 in ev)
                    near_any = any(e0 - a.win <= s0 <= e1 + a.win for e0, e1 in ev_any)
                    c["frun_near_enc_same"] += near
                    c["frun_near_enc_any"] += near_any
                    nlen = sum(1 for f in fr if s0 <= f <= s1)
                    c["frun_frames"] += nlen
                # lần gặp có kéo theo đổi người (một lượt lạ bắt đầu hoặc kết thúc trong cửa sổ quanh lần gặp)?
                for e0, e1 in ev:
                    hit = any(e0 - a.win <= s0 <= e1 + a.win or e0 - a.win <= s1 <= e1 + a.win for s0, s1, _ in fruns)
                    c["enc_switch"] += hit
                    after = [x for x in reads.get(t, []) if e1 < x[0] <= hi and x[1].isdigit()]
                    c["enc_reads_after"] += bool(after)
    print(f"{len(clips)} clip | IoU gặp nhau >= {a.iou}, cửa sổ ±{a.win} frame, lượt lạ >= {a.min_run} frame")
    print(f"  đoạn: {c['seg']} ({c['seg_numbered']} có số) | đoạn có lần gặp cùng đội: {c['seg_with_enc']}")
    print(f"  lượt lạ (đổi sang người khác trong đoạn, theo GT): {c['frun']} ({c['frun_numbered_seg']} trong đoạn có số; "
          f"{c['frun_frames']} frame)")
    print(f"    bắt đầu gần lần gặp CÙNG ĐỘI: {c['frun_near_enc_same']} ({100 * c['frun_near_enc_same'] / max(c['frun'], 1):.1f}%)"
          f" | gần lần gặp bất kỳ: {c['frun_near_enc_any']} ({100 * c['frun_near_enc_any'] / max(c['frun'], 1):.1f}%)")
    print(f"  lần gặp cùng đội: {c['enc']} | kéo theo đổi người: {c['enc_switch']} "
          f"({100 * c['enc_switch'] / max(c['enc'], 1):.1f}%) | có lần đọc số sau lần gặp: {c['enc_reads_after']} "
          f"({100 * c['enc_reads_after'] / max(c['enc'], 1):.1f}%)")

def side_ids(t, frames, a, b, gid):
    """Danh tính GT chiếm đa số trong các frame [a, b] của track t (None nếu không ghép được)."""
    ids = [gid[(f, t)][0] for f in frames if a <= f <= b and (f, t) in gid]
    return Counter(ids).most_common(1)[0][0] if ids else None


def med_box(boxes_t, frames, a, b):
    xs = [boxes_t[f] for f in frames if a <= f <= b and f in boxes_t]
    return np.median(np.array(xs), 0) if xs else None


def cmd_feat(a):
    """1 dòng mỗi lần gặp cùng đội (t gặp u) trong đoạn CÓ SỐ của t: đặc trưng + nhãn GT (t có đổi người không)."""
    import cv2
    gsr, run = Path(a.gsr_dir), Path(a.run)
    clips = sorted(p.name for p in run.iterdir() if (p / "reads.csv").exists())
    emb = None
    if a.weights:
        import torch
        from pipeline.players.reid import make_embedder
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        emb = make_embedder(a.weights, dev)
    out = []
    for ci, clip in enumerate(clips):
        rows, reads = load_run(run / clip)
        gid = gt_ids(rows, gsr / clip)
        segs, frames_of, team_at, role = segments(rows, reads)
        enc = encounters(rows, team_at, a.iou, True)
        boxes = defaultdict(dict)
        for r in rows:
            if r["class"] in PERSON:
                boxes[int(r["track_id"])][int(r["frame"])] = [float(r[c]) for c in ("x1", "y1", "x2", "y2")]
        items = []
        for t, ss in segs.items():
            fr = frames_of[t]
            for lo, hi, num in ss:
                if num <= 0:
                    continue
                ev = runs(sorted(f for f in enc.get(t, {}) if lo <= f <= hi), a.gap)
                for e0, e1 in ev:
                    u = Counter(enc[t][f][0] for f in range(e0, e1 + 1) if f in enc[t]).most_common(1)[0][0]
                    W = a.side
                    bt0, bt1 = med_box(boxes[t], fr, e0 - W, e0 - 1), med_box(boxes[t], fr, e1 + 1, e1 + W)
                    fu = frames_of.get(u, [])
                    bu0, bu1 = med_box(boxes[u], fu, e0 - W, e0 - 1), med_box(boxes[u], fu, e1 + 1, e1 + W)
                    if bt0 is None or bt1 is None:
                        continue
                    h = lambda b: b[3] - b[1]
                    it0, it1 = side_ids(t, fr, e0 - W, e0 - 1, gid), side_ids(t, fr, e1 + 1, e1 + W, gid)
                    iu0 = side_ids(u, fu, e0 - W, e0 - 1, gid)
                    rec = {"clip": clip, "t": t, "u": u, "e0": e0, "e1": e1, "lo": lo, "hi": hi, "num": num,
                           "dur": e1 - e0 + 1, "iou_max": max(enc[t][f][1] for f in range(e0, e1 + 1) if f in enc[t]),
                           "dh_t": abs(np.log(h(bt1) / h(bt0))),
                           "dh_tu": abs(np.log(h(bt0) / h(bu0))) if bu0 is not None else np.nan,
                           "u_ends": int(not fu or fu[-1] <= e1 + 2),
                           "label": (None if it0 is None or it1 is None else int(it0 != it1)),
                           "to_u": (None if it1 is None or iu0 is None else int(it1 == iu0)),
                           "reads_after": sum(1 for x in reads.get(t, []) if e1 < x[0] <= hi and x[1].isdigit())}
                    items.append((rec, bt0, bt1, bu0, bu1))
        if emb is not None and items:
            # ReID theo cặp: trung bình <= 5 crop keyframe mỗi phía (trước / sau lần gặp) cho t và u
            need = defaultdict(list)
            for k, (rec, *_ ) in enumerate(items):
                for who, tr in (("t", rec["t"]), ("u", rec["u"])):
                    for side, (x0, x1) in (("0", (rec["e0"] - a.side, rec["e0"] - 1)), ("1", (rec["e1"] + 1, rec["e1"] + a.side))):
                        fs = [f for f in frames_of.get(tr, []) if x0 <= f <= x1 and f % 3 == 0]
                        fs = fs[:: max(1, len(fs) // 5)][:5]
                        for f in fs:
                            need[f].append((k, who + side, boxes[tr][f]))
            vecs = defaultdict(list)
            crops, keys = [], []
            for f in sorted(need):
                img = cv2.imread(str(gsr / clip / "img1" / f"{f + 1:06d}.jpg"))
                H, Wd = img.shape[:2]
                for k, key, (x1, y1, x2, y2) in need[f]:
                    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(Wd, int(x2)), min(H, int(y2))
                    if x2 - x1 >= 4 and y2 - y1 >= 8:
                        crops.append(img[y1:y2, x1:x2])
                        keys.append((k, key))
            if crops:
                for (k, key), e in zip(keys, emb(crops).astype(np.float32)):
                    vecs[(k, key)].append(e)
            for k, (rec, *_ ) in enumerate(items):
                m = {key: (lambda v: v / max(np.linalg.norm(v), 1e-9))(np.mean(vecs[(k, key)], 0))
                     for key in ("t0", "t1", "u0", "u1") if vecs.get((k, key))}
                d = lambda x, y: 1 - float(m[x] @ m[y]) if x in m and y in m else np.nan
                rec["reid_keep"] = d("t1", "t0")            # t sau giống t trước
                rec["reid_cross"] = d("t1", "u0")           # t sau giống u trước
                rec["reid_pair"] = (d("t1", "t0") + d("u1", "u0")) - (d("t1", "u0") + d("u1", "t0"))
        out += [r for r, *_ in items]
        print(f"[{ci + 1}/{len(clips)}] {clip}: {len(items)} lần gặp trong đoạn có số", flush=True)
    keys = sorted({k for r in out for k in r})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    lab = [r for r in out if r["label"] is not None]
    print(f"{len(out)} lần gặp, {len(lab)} có nhãn, đổi người: {sum(r['label'] for r in lab)} -> {a.out}")


def cmd_apply(a):
    """Cắt đoạn tại các lần gặp bị gắn cờ (theo CSV của feat): [trước] | [lúc chồng nhau: không số] | [sau];
    mỗi phần tự bỏ phiếu bằng lần đọc của chính nó (không có lần đọc -> không số). Ghi <out>/<clip>/detections.csv."""
    from pipeline.jersey.aggregator import TrackletVoter
    run, out = Path(a.run), Path(a.out)
    flags = defaultdict(list)                                 # (clip, track) -> [(e0, e1)]
    n_flag = 0
    with open(a.feat) as f:
        for r in csv.DictReader(f):
            kp = float(r["reid_keep"]) if r.get("reid_keep") not in (None, "", "nan") else np.nan
            pr = float(r["reid_pair"]) if r.get("reid_pair") not in (None, "", "nan") else np.nan
            hit = (pr > a.pair) if (a.pair is not None and not np.isnan(pr)) else (kp > a.keep)
            if hit:
                flags[(r["clip"], int(r["t"]))].append((int(r["e0"]), int(r["e1"])))
                n_flag += 1
    vkw = dict(filter_threshold=config.FILTER_THRESHOLD, sum_threshold=config.SUM_THRESHOLD, use_bias=config.USE_BIAS)

    def vote(rs):
        v = TrackletVoter(**vkw)
        for _, lb, p in rs:
            v.add(0, lb, p)
        return v.best(0)[0]

    clips = sorted(p.name for p in run.iterdir() if (p / "reads.csv").exists())
    st = Counter()
    for clip in clips:
        rows, reads = load_run(run / clip)
        segs, frames_of, team_at, _ = segments(rows, reads)
        ovl = encounters(rows, team_at, a.blank_overlap, True) if a.blank_overlap is not None else {}
        num_at = {}
        for t, ss in segs.items():
            rr = reads.get(t, [])
            for lo, hi, num in ss:
                cuts = sorted(e for e in flags.get((clip, t), []) if lo <= e[0] <= hi)
                pieces, blank, start = [], [], lo
                for e0, e1 in cuts:
                    pieces.append((start, e0 - 1))
                    blank.append((e0, e1))
                    start = e1 + 1
                pieces.append((start, hi))
                st["cuts"] += len(cuts)
                for f in frames_of[t]:
                    if lo <= f <= hi:
                        num_at[(f, t)] = num
                if not cuts:
                    continue
                for p0, p1 in pieces:
                    n = vote([x for x in rr if p0 <= x[0] <= p1])
                    st["piece_numbered" if n > 0 else "piece_blank"] += 1
                    for f in frames_of[t]:
                        if p0 <= f <= p1:
                            num_at[(f, t)] = n
                for b0, b1 in blank:
                    for f in frames_of[t]:
                        if b0 <= f <= b1:
                            num_at[(f, t)] = -1
        for t, fs in ovl.items():                             # --blank-overlap: frame đang chồng đồng đội -> không số
            for f in fs:
                if num_at.get((f, t), -1) > 0:
                    num_at[(f, t)] = -1
                    st["blank_overlap"] += 1
        for r in rows:
            k = (int(r["frame"]), int(r["track_id"]))
            if k in num_at:
                n = num_at[k]
                r["jersey_number"], r["number_source"] = n, ("read" if n > 0 else "")
        (out / clip).mkdir(parents=True, exist_ok=True)
        with open(out / clip / "detections.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"{out}: gắn cờ {n_flag} lần gặp (keep > {a.keep}" + (f", pair > {a.pair} khi có" if a.pair is not None else "")
          + f") -> cắt {st['cuts']}; phần sau cắt có số {st['piece_numbered']}, không số {st['piece_blank']}"
          + (f"; bỏ số {st['blank_overlap']} detection đang chồng đồng đội (IoU >= {a.blank_overlap})"
             if a.blank_overlap is not None else ""))



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diag")
    d.add_argument("gsr_dir")
    d.add_argument("run")
    d.add_argument("--iou", type=float, default=0.1)
    d.add_argument("--win", type=int, default=15)
    d.add_argument("--gap", type=int, default=5)
    d.add_argument("--min-run", type=int, default=5)
    f = sub.add_parser("feat")
    f.add_argument("gsr_dir")
    f.add_argument("run")
    f.add_argument("--out", required=True, help="CSV đặc trưng")
    f.add_argument("--weights", help="ReID (vd models/osnet_x1_0_soccernet_reid.pt) -> thêm đặc trưng ReID theo cặp")
    f.add_argument("--iou", type=float, default=0.05)
    f.add_argument("--gap", type=int, default=5)
    f.add_argument("--side", type=int, default=20, help="số frame mỗi phía lần gặp để so trước / sau")
    p = sub.add_parser("apply")
    p.add_argument("gsr_dir")
    p.add_argument("run")
    p.add_argument("--feat", required=True, help="CSV của feat (có reid_keep / reid_pair)")
    p.add_argument("--keep", type=float, default=0.35, help="gắn cờ khi khoảng cách t sau / t trước > N")
    p.add_argument("--pair", type=float, default=None, help="nếu có reid_pair thì dùng nó: gắn cờ khi > N")
    p.add_argument("--blank-overlap", type=float, default=None,
                   help="thêm: frame có số mà box chồng box đồng đội IoU >= N -> không số")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"diag": cmd_diag, "feat": cmd_feat, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
