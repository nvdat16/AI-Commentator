"""Sai lệch vị trí minimap của run.py --minimap trên MỌI frame SoccerNet GSR (gồm frame nối bằng optical flow / EMA),
so với vị trí GT trên sân (bbox_pitch.bottom_middle). Khác tools/score/gsr_calib_eval.py (đo 1 lần calib, mỗi 50 frame).

    python tools/score/gsr_minimap_eval.py dataset/SoccerNetGS/valid outputs/gsr_a [outputs/gsr_b ...]

Ghép box dự đoán (detections.csv, trừ ball/referee) với box GT player/goalkeeper mỗi frame (Hungarian, IoU >= --iou),
rồi so (x_m, y_m) với GT. Báo:
  phủ   = % box GT ghép được VÀ có vị trí trên sân;
  lệch  = trung vị / p90 / % > 3 m / % > 10 m, theo nguồn H (h_status) và theo clip (clip tệ nhất).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from gsr_eval import iou_matrix

GT_CATS = {1, 2}


def load_gt(clip):
    d = json.loads((clip / "Labels-GameState.json").read_text())
    frame_of = {im["image_id"]: int(Path(im["file_name"]).stem) - 1 for im in d["images"]}
    by = defaultdict(list)
    for a in d["annotations"]:
        if a.get("category_id") not in GT_CATS or "bbox_image" not in a or not a.get("bbox_pitch"):
            continue
        b, p = a["bbox_image"], a["bbox_pitch"]
        by[frame_of[a["image_id"]]].append(((b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]),
                                            (p["x_bottom_middle"] + 52.5, p["y_bottom_middle"] + 34.0)))
    return by


def load_pred(run_clip):
    by = defaultdict(list)
    with open(run_clip / "detections.csv") as f:
        for r in csv.DictReader(f):
            if r["class"] in ("ball", "referee"):
                continue
            xy = (float(r["x_m"]), float(r["y_m"])) if r.get("x_m") not in (None, "") else None
            by[int(r["frame"])].append((tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2")), xy, r.get("h_status", "")))
    return by


def score(gsr, run, iou):
    errs, src, per_clip, n_gt, n_pos = [], [], defaultdict(list), 0, 0
    for clip in sorted(p for p in gsr.iterdir() if (p / "Labels-GameState.json").exists()):
        if not (run / clip.name / "detections.csv").exists():
            continue
        gt, pred = load_gt(clip), load_pred(run / clip.name)
        for f, g in gt.items():
            n_gt += len(g)
            p = pred.get(f, [])
            if not p:
                continue
            m = iou_matrix([b for b, _ in g], [b for b, _, _ in p])
            rr, cc = linear_sum_assignment(-m)
            for i, j in zip(rr, cc):
                if m[i, j] < iou or p[j][1] is None:
                    continue
                e = float(np.hypot(p[j][1][0] - g[i][1][0], p[j][1][1] - g[i][1][1]))
                errs.append(e)
                src.append(p[j][2])
                per_clip[clip.name].append(e)
                n_pos += 1
    return np.array(errs), np.array(src), per_clip, n_gt, n_pos


def fmt(e):
    if len(e) == 0:
        return "-"
    return (f"p50 {np.median(e):.2f} p90 {np.percentile(e, 90):.2f} tb {e.mean():.2f} m, "
            f">3 m {100 * (e > 3).mean():.1f}%, >10 m {100 * (e > 10).mean():.2f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gsr_dir")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--worst", type=int, default=5, help="in N clip có sai lệch trung vị lớn nhất")
    a = ap.parse_args()
    gsr = Path(a.gsr_dir)
    for run in a.runs:
        e, s, pc, n_gt, n_pos = score(gsr, Path(run), a.iou)
        print(f"{run}: phủ {100 * n_pos / max(n_gt, 1):.1f}% ({n_pos}/{n_gt} box GT) | {fmt(e)}")
        for k in sorted(set(s)):
            print(f"   {k or '?':>6}: {100 * (s == k).mean():5.1f}% | {fmt(e[s == k])}")
        worst = sorted(pc, key=lambda c: -np.median(pc[c]))[:a.worst]
        print("   clip tệ nhất:", ", ".join(f"{c[-3:]} {np.median(pc[c]):.2f} m" for c in worst))


if __name__ == "__main__":
    main()
