"""Chấm giữ danh tính (tracking) của run.py trên GT SoccerNet GSR: IDF1, số lần đổi ID, số mảnh mỗi cầu thủ GT.

    python tools/score/gsr_track_eval.py dataset/SoccerNetGS/valid outputs/gsr_a [outputs/gsr_b ...] [--id track|player]

--id track : danh tính dự đoán = track_id của tracker (ByteTrack / BoT-SORT).
--id number: = (đội, số áo) nếu có số, không thì track_id (so run nối / không nối cùng thước đo).
--id player: = player_id sau khi nối (IdentityLinker, run có --link); dòng không có player_id dùng track_id.
Box dự đoán: mọi class trừ ball và referee (GT chỉ có player / goalkeeper). Ghép box mỗi frame như gsr_eval.py
(Hungarian trên IoU >= --iou).
IDF1 = 2·IDTP / (số box GT + số box dự đoán), IDTP = ghép 1-1 tối ưu giữa id GT và id dự đoán trên số frame trùng.
Đổi ID = số lần id dự đoán ghép với 1 cầu thủ GT khác lần ghép trước (bỏ qua frame không ghép được).
"""
import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gsr_eval import iou_matrix, load_gt  # noqa: E402


def load_pred(run_dir: Path, id_mode):
    by_frame = defaultdict(list)
    with open(run_dir / "detections.csv") as f:
        for r in csv.DictReader(f):
            if r["class"] in ("ball", "referee"):
                continue
            pid = r.get("player_id", "") if id_mode == "player" else ""
            if id_mode == "number" and int(r["jersey_number"]) > 0:
                pid = f"{r['team']}#{r['jersey_number']}"      # cùng (đội, số) = cùng người
            by_frame[int(r["frame"])].append({"box": tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2")),
                                             "id": pid or f"t{r['track_id']}"})
    return by_frame


def score_clip(gt, pred, iou_th):
    last = max(pred) if pred else -1
    co = Counter()                                    # (gt id, pred id) -> số frame ghép
    n_gt = n_pred = 0
    seq = defaultdict(list)                           # gt id -> [pred id theo frame]
    for f in sorted(set(gt) | set(pred)):
        if f > last:
            continue
        g, p = gt.get(f, []), pred.get(f, [])
        n_gt += len(g)
        n_pred += len(p)
        if not g or not p:
            continue
        m = iou_matrix([x["box"] for x in g], [x["box"] for x in p])
        for i, j in zip(*linear_sum_assignment(-m)):
            if m[i, j] >= iou_th:
                co[(g[i]["tid"], p[j]["id"])] += 1
                seq[g[i]["tid"]].append(p[j]["id"])
    gids = sorted({k[0] for k in co})
    pids = sorted({k[1] for k in co})
    idtp = 0
    if gids:
        gi, pi = {x: i for i, x in enumerate(gids)}, {x: i for i, x in enumerate(pids)}
        W = np.zeros((len(gids), len(pids)))
        for (a, b), n in co.items():
            W[gi[a], pi[b]] = n
        r, c = linear_sum_assignment(-W)
        idtp = int(W[r, c].sum())
    sw = sum(sum(1 for x, y in zip(s, s[1:]) if x != y) for s in seq.values())
    frag = [len(set(s)) for s in seq.values()]
    return dict(n_gt=n_gt, n_pred=n_pred, idtp=idtp, matched=sum(co.values()), switches=sw,
                frag_sum=sum(frag), n_gt_ids=len(frag))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gt_dir")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--id", choices=["track", "player", "number"], default="track",
                    help="number: (đội, số áo) khi có số, không thì track_id -> so được run có và không có --link")
    ap.add_argument("--iou", type=float, default=0.5)
    a = ap.parse_args()
    gt_dir = Path(a.gt_dir)
    clips = sorted(c.name for c in gt_dir.iterdir() if (c / "Labels-GameState.json").exists())
    gts = {c: load_gt(gt_dir / c)[0] for c in clips}
    print(f"{'run':45s} {'IDF1':>6s} {'đổi ID':>7s} {'mảnh/cầu thủ':>13s} {'recall box':>10s}")
    for run in a.runs:
        tot = Counter()
        for c in clips:
            if (Path(run) / c / "detections.csv").exists():
                tot.update(score_clip(gts[c], load_pred(Path(run) / c, a.id), a.iou))
        idf1 = 2 * tot["idtp"] / max(tot["n_gt"] + tot["n_pred"], 1)
        print(f"{run[-45:]:45s} {100 * idf1:6.1f} {tot['switches']:7d} {tot['frag_sum'] / max(tot['n_gt_ids'], 1):13.2f} "
              f"{100 * tot['matched'] / max(tot['n_gt'], 1):9.1f}%")


if __name__ == "__main__":
    main()
