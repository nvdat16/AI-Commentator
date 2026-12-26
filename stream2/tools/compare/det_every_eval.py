"""So sánh run.py --det-every N (bbox dự đoán ở frame không detect) với bản detect mọi frame (cùng video, cùng tham số).

    python tools/compare/det_every_eval.py outputs/de/k1/<video> outputs/de/k3_kalman/<video> outputs/de/k3_flow/<video>

Trên các frame DỰ ĐOÁN của từng run (tracks.json 'pred_frames'), ghép box dự đoán với box detect của run gốc (Hungarian
theo IoU):
  recall@0.5 = box gốc có box dự đoán IoU >= 0.5;  IoU tb = IoU trung bình của các cặp ghép được (IoU > 0);
  thừa       = box dự đoán không ghép được với box gốc nào ở IoU >= 0.5.
Chia theo chiều cao box gốc: W < 120 px, M 120-250, CU >= 250 (box xa < 40 px tách riêng vì hay lệch nhất).
Toàn run: tốc độ, số track, % detection có số áo, số track có số áo.
ID (so với run gốc, trên MỌI frame): ghép box 2 run theo IoU >= 0.5 mỗi frame, rồi
  IDF1      = ghép 1-1 ID gốc <-> ID run thử sao cho nhiều box trùng nhất (như IDF1 của MOT, coi run gốc là nhãn);
  đổi ID    = số lần một track gốc được ghép sang ID khác của run thử so với lần ghép trước (ID switch / đứt);
  ID / track gốc = trung bình số ID run thử khác nhau phủ một track gốc (>= 1, càng gần 1 càng ít đứt).
--all-frames: so trên MỌI frame (vd. detector TensorRT FP16 so với PyTorch, cùng --det-every).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def load(run):
    run = Path(run)
    by_f = defaultdict(list)
    with open(run / "detections.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        by_f[int(r["frame"])].append([float(r[k]) for k in ("x1", "y1", "x2", "y2")] + [int(r["track_id"])])
    meta = json.loads((run / "tracks.json").read_text())
    timing = json.loads((run / "timing.json").read_text())
    return rows, {f: np.array(v) for f, v in by_f.items()}, meta, timing


def id_metrics(base, test):
    """IDF1, số lần đổi ID, số ID run thử / track gốc (coi run gốc là nhãn)."""
    co = defaultdict(int)
    last, switches, cover = {}, 0, defaultdict(set)
    n_b = sum(len(v) for v in base.values())
    n_t = sum(len(v) for v in test.values())
    for f in sorted(base):
        g, p = base[f], test.get(f)
        if p is None or not len(p):
            continue
        M = iou(g[:, :4], p[:, :4])
        for i, j in zip(*linear_sum_assignment(-M)):
            if M[i, j] < 0.5:
                continue
            gi, pj = int(g[i, 4]), int(p[j, 4])
            co[gi, pj] += 1
            cover[gi].add(pj)
            if gi in last and last[gi] != pj:
                switches += 1
            last[gi] = pj
    gids = sorted({k[0] for k in co})
    pids = sorted({k[1] for k in co})
    gi_, pi_ = {g: i for i, g in enumerate(gids)}, {p: i for i, p in enumerate(pids)}
    C = np.zeros((len(gids), len(pids)))
    for (g, p), c in co.items():
        C[gi_[g], pi_[p]] = c
    r, c = linear_sum_assignment(-C)
    idtp = C[r, c].sum()
    return 2 * idtp / max(n_b + n_t, 1), switches, np.mean([len(v) for v in cover.values()])


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def size(h):
    return "xa<40" if h < 40 else "W" if h < 120 else "M" if h < 250 else "CU"


def summary(rows, meta, timing):
    num = sum(1 for r in rows if r["jersey_number"] not in ("", "-1"))
    tr = meta.get("tracks", {})
    n_num = sum(1 for t in tr.values() if t.get("jersey_number", -1) not in (-1, None, "-1"))
    st = timing["steps"]
    det = next((v for k, v in st.items() if k.startswith("2. detect")), {})
    return (f"{timing['analyse_fps']:.2f} fps (detect+track {det.get('total_s', 0):.0f} s) | {len(tr)} track, "
            f"{n_num} track có số | detection có số {100 * num / max(len(rows), 1):.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--all-frames", action="store_true", help="so trên mọi frame thay vì chỉ frame dự đoán")
    a = ap.parse_args()
    b_rows, base, b_meta, b_tim = load(a.base)
    print(f"gốc  {Path(a.base).parent.name}: {summary(b_rows, b_meta, b_tim)}")
    for run in a.runs:
        rows, test, meta, tim = load(run)
        pf = sorted(set(base) | set(test)) if a.all_frames else meta.get("pred_frames", [])
        print(f"\n{Path(run).parent.name}: {summary(rows, meta, tim)} | frame so sánh {len(pf)}")
        idf1, sw, cov = id_metrics(base, test)
        print(f"  ID so với gốc: IDF1 {100 * idf1:.1f}% | đổi ID {sw} | ID / track gốc {cov:.2f}")
        st = defaultdict(lambda: [0, 0, 0.0, 0])            # size -> [n gốc, hit@0.5, tổng IoU ghép, n ghép]
        extra = n_pred = 0
        for f in pf:
            g = base.get(f, np.zeros((0, 5)))[:, :4]
            p = test.get(f, np.zeros((0, 5)))[:, :4]
            n_pred += len(p)
            M = iou(g, p) if len(g) and len(p) else np.zeros((len(g), len(p)))
            hit_p = set()
            got = {}
            if M.size:
                ri, ci = linear_sum_assignment(-M)
                for i, j in zip(ri, ci):
                    if M[i, j] > 0:
                        got[i] = M[i, j]
                    if M[i, j] >= 0.5:
                        hit_p.add(j)
            for i, box in enumerate(g):
                s = st[size(box[3] - box[1])]
                s[0] += 1
                if i in got:
                    s[1] += got[i] >= 0.5
                    s[2] += got[i]
                    s[3] += 1
            extra += len(p) - len(hit_p)
        print(f"  {'cỡ':6s} {'box gốc':>8s} {'recall@0.5':>11s} {'IoU tb':>7s}")
        tot = [0, 0, 0.0, 0]
        for k in ("xa<40", "W", "M", "CU"):
            s = st.get(k)
            if not s or not s[0]:
                continue
            tot = [x + y for x, y in zip(tot, s)]
            print(f"  {k:6s} {s[0]:8d} {100 * s[1] / s[0]:10.1f}% {s[2] / max(s[3], 1):7.3f}")
        if tot[0]:
            print(f"  {'tổng':6s} {tot[0]:8d} {100 * tot[1] / tot[0]:10.1f}% {tot[2] / max(tot[3], 1):7.3f} | "
                  f"box dự đoán thừa {100 * extra / max(n_pred, 1):.1f}%")


if __name__ == "__main__":
    main()
