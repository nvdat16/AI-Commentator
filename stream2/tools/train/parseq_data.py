"""Gán nhãn GT cho crop thân áo đã lưu bởi `run.py --save-crops` trên GSR -> manifest CSV để train / đánh giá PARSeq.

    python run.py --source dataset/SoccerNetGS/train --output outputs/gsr_train_crops --no-video --no-split-tracks --save-crops
    python tools/train/parseq_data.py dataset/SoccerNetGS/train outputs/gsr_train_crops --out data/parseq/gsr_train.csv

Crop = <run>/<clip>/torso_crops/t{tid:04d}_f{frame:06d}_{nhãn}_{prob}.jpg, đúng ảnh pipeline đã đưa vào PARSeq (sau
detector best.pt, legibility, crop thân áo hybrid), nên dữ liệu train khớp phân phối lúc chạy thật.
Nhãn: box (frame, track) ghép box GT (Hungarian IoU >= 0.5, như tools/score/gsr_eval.py) -> số áo GT của cầu thủ đó.
GSR gán 1 số cho cả track GT, kể cả frame quay lưng; rỗng nếu cả clip không thấy số (GT null) hoặc không ghép được.
Cột: path, split, clip, game, frame, track, box_h, gt, old_label, old_prob (nhãn / prob của PARSeq hiện tại).
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "score"))
from gsr_eval import iou_matrix, load_gt  # noqa: E402

PAT = re.compile(r"t(\d+)_f(\d+)_([^_]*)_([\d.]+)\.jpg$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gsr_dir", help="vd dataset/SoccerNetGS/train")
    ap.add_argument("run", help="output run.py --save-crops (<clip>/torso_crops, detections.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--iou", type=float, default=0.5)
    a = ap.parse_args()

    gsr, run = Path(a.gsr_dir), Path(a.run)
    split = gsr.name
    clips = sorted(p.name for p in run.iterdir() if (p / "torso_crops").is_dir() and (p / "detections.csv").exists())
    rows_out, n_lab = [], 0
    for c in clips:
        gt, _ = load_gt(gsr / c)
        game = json.loads((gsr / c / "Labels-GameState.json").read_text())["info"]["game_id"]
        pred = defaultdict(list)
        with open(run / c / "detections.csv") as f:
            for r in csv.DictReader(f):
                if r["class"] != "ball":
                    pred[int(r["frame"])].append((int(r["track_id"]), [float(r[k]) for k in ("x1", "y1", "x2", "y2")]))
        lab = {}                                             # (frame, track) -> (số GT | None, box_h)
        for fr, p in pred.items():
            g = gt.get(fr, [])
            for t, b in p:
                lab[(fr, t)] = (None, b[3] - b[1])
            if not g:
                continue
            m = iou_matrix([x["box"] for x in g], [b for _, b in p])
            for i, j in zip(*linear_sum_assignment(-m)):
                if m[i, j] >= a.iou:
                    lab[(fr, p[j][0])] = (g[i]["num"], p[j][1][3] - p[j][1][1])
        for f in sorted((run / c / "torso_crops").glob("*.jpg")):
            mt = PAT.search(f.name)
            if not mt:
                continue
            t, fr, old, prob = int(mt[1]), int(mt[2]), mt[3], float(mt[4])
            num, h = lab.get((fr, t), (None, 0.0))
            rows_out.append({"path": str(f.resolve()), "split": split, "clip": c, "game": f"{split}-{game}",
                             "frame": fr, "track": t, "box_h": round(h, 1), "gt": "" if num is None else num,
                             "old_label": "" if old == "x" else old, "old_prob": prob})
            n_lab += num is not None
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    lab_rows = [r for r in rows_out if r["gt"] != ""]
    acc = sum(str(r["gt"]) == r["old_label"] for r in lab_rows)
    print(f"{a.out}: {len(clips)} clip, {len(rows_out)} crop, có nhãn {n_lab} | PARSeq hiện tại đúng "
          f"{acc}/{len(lab_rows)} = {100 * acc / max(len(lab_rows), 1):.1f}% | "
          f"{len({r['game'] for r in rows_out})} trận, {len({(r['clip'], r['track']) for r in rows_out})} track")


if __name__ == "__main__":
    main()
