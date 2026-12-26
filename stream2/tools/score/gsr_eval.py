"""Chấm số áo của run.py trên SoccerNet Game State Reconstruction (GSR) — tập eval lớn (58 clip valid × 30 s).

    python run.py --source dataset/SoccerNetGS/valid --output outputs/gsr_valid --no-video
    python tools/score/gsr_eval.py dataset/SoccerNetGS/valid outputs/gsr_valid [outputs/gsr_valid_b ...] [--out x.json]

GT (Labels-GameState.json mỗi clip): box cầu thủ / thủ môn có track_id (danh tính trong clip), attributes.jersey
(chuỗi số hoặc null = không biết), team (left/right), role. Frame i của run.py = ảnh img1/{i+1:06d}.jpg.
Mỗi frame: ghép box dự đoán (mọi class người) với box GT bằng Hungarian trên IoU (>= --iou).

Mức detection (box GT có số):
  đúng / sai / không số (box khớp nhưng pipeline không gán số) / mất box;
  precision = đúng / (đúng + sai), recall = đúng / tổng.
Mức cầu thủ (track GT có số; = chỉ số của sản phẩm: cầu thủ nào được gọi đúng tên):
  số chiếm đa số trong các box khớp có số -> đúng / sai / không số. "Xa" = chiều cao box trung vị < --far-px.
Box GT jersey=null (không thấy số suốt clip) mà pipeline gán số: đếm riêng (không có nhãn để biết đúng/sai).
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

PERSON_GT = {1, 2}                                   # player, goalkeeper
SIZE_BINS = [(0, 80, "<80px"), (80, 150, "80-150px"), (150, 10 ** 6, ">=150px")]


def load_gt(clip_dir: Path):
    d = json.loads((clip_dir / "Labels-GameState.json").read_text())
    frame_of = {im["image_id"]: int(Path(im["file_name"]).stem) - 1 for im in d["images"]}
    by_frame = defaultdict(list)
    for a in d["annotations"]:
        if a.get("category_id") not in PERSON_GT or "bbox_image" not in a:
            continue
        b = a["bbox_image"]
        j = a["attributes"].get("jersey")
        by_frame[frame_of[a["image_id"]]].append({
            "tid": a["track_id"], "box": (b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]), "h": b["h"],
            "num": int(j) if j not in (None, "") and str(j).isdigit() else None,
            "team": a["attributes"].get("team"), "role": a["attributes"].get("role")})
    return by_frame, d["info"]


def load_pred(run_dir: Path):
    by_frame = defaultdict(list)
    with open(run_dir / "detections.csv") as f:
        for r in csv.DictReader(f):
            if r["class"] == "ball":
                continue
            by_frame[int(r["frame"])].append({"box": tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2")),
                                             "num": int(r["jersey_number"]), "team": int(r["team"]),
                                             "tid": int(r["track_id"])})
    return by_frame


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def size_bin(h):
    return next(name for lo, hi, name in SIZE_BINS if lo <= h < hi)


def score_clip(gt, pred, iou_th):
    """-> list kết quả theo box GT: (tid, num GT, h, kết quả, số dự đoán)."""
    out = []
    last = max(pred) if pred else -1                  # run.py --max-frames: chỉ chấm các frame đã chạy
    for f, g in gt.items():
        if f > last:
            continue
        p = pred.get(f, [])
        res = [None] * len(g)
        if p:
            m = iou_matrix([x["box"] for x in g], [x["box"] for x in p])
            rows, cols = linear_sum_assignment(-m)
            for i, j in zip(rows, cols):
                if m[i, j] >= iou_th:
                    res[i] = p[j]["num"]
        for x, n in zip(g, res):
            if n is None:
                r = "mất box"
            elif n < 0:
                r = "không số"
            elif x["num"] is None:
                r = "số khi GT null"
            else:
                r = "đúng" if n == x["num"] else "sai"
            out.append((x["tid"], x["num"], x["h"], r, n))
    return out


def summarise(per_clip, far_px):
    det, by_size = Counter(), defaultdict(Counter)
    tracks = Counter()
    far_tracks = Counter()
    errors = Counter()
    for clip, rows in per_clip.items():
        votes, hs, lab = defaultdict(Counter), defaultdict(list), {}
        for tid, num, h, r, n in rows:
            if num is None:
                det["gt_null"] += 1
                det["gt_null_numbered"] += r == "số khi GT null"
                continue
            det[r] += 1
            det["total"] += 1
            by_size[size_bin(h)][r] += 1
            by_size[size_bin(h)]["total"] += 1
            hs[tid].append(h)
            lab[tid] = num
            if r in ("đúng", "sai"):
                votes[tid][n] += 1
            if r == "sai":
                errors[(num, n)] += 1
        for tid, num in lab.items():
            v = votes[tid]
            res = "không số" if not v else "đúng" if v.most_common(1)[0][0] == num else "sai"
            tracks[res] += 1
            if np.median(hs[tid]) < far_px:
                far_tracks[res] += 1
    return {"det": det, "by_size": by_size, "tracks": tracks, "far_tracks": far_tracks, "errors": errors}


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "—"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gsr_dir", help="vd dataset/SoccerNetGS/valid (chứa SNGS-xxx/Labels-GameState.json)")
    ap.add_argument("runs", nargs="+", help="thư mục output run.py chứa SNGS-xxx/detections.csv")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--far-px", type=float, default=100.0, help="cầu thủ 'xa' = box trung vị thấp hơn N px")
    ap.add_argument("--clips", nargs="*", default=None, help="chỉ chấm các clip này (mặc định: mọi clip có output)")
    ap.add_argument("--errors", type=int, default=8)
    ap.add_argument("--out", help="ghi kết quả JSON")
    a = ap.parse_args()

    gsr = Path(a.gsr_dir)
    clips = a.clips or sorted(p.name for p in gsr.iterdir() if (p / "Labels-GameState.json").exists())
    gts = {}
    res_all = {}
    for run in a.runs:
        run = Path(run)
        have = [c for c in clips if (run / c / "detections.csv").exists()]
        per_clip = {}
        for c in have:
            if c not in gts:
                gts[c] = load_gt(gsr / c)[0]
            per_clip[c] = score_clip(gts[c], load_pred(run / c), a.iou)
        res_all[run.name] = (len(have), summarise(per_clip, a.far_px))

    common = set.intersection(*[set(c for c in clips if (Path(r) / c / "detections.csv").exists()) for r in a.runs])
    print(f"GSR {gsr} | {len(clips)} clip có nhãn, {len(common)} clip có output ở mọi run\n")
    print("| Run | Clip | Precision | Recall | Đúng | Sai | Không số | Mất box | Cầu thủ đúng / sai / không số "
          f"| Cầu thủ xa (<{a.far_px:g}px) đúng / sai / không số | Gán số khi GT null |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, (n, s) in res_all.items():
        d, t, ft = s["det"], s["tracks"], s["far_tracks"]
        nt, nf = sum(t.values()), sum(ft.values())
        print(f"| {name} | {n} | **{pct(d['đúng'], d['đúng'] + d['sai'])}** | **{pct(d['đúng'], d['total'])}** | "
              f"{d['đúng']} | {d['sai']} | {d['không số']} | {d['mất box']} | "
              f"{t['đúng']} / {t['sai']} / {t['không số']} ({pct(t['đúng'], nt)} đúng) | "
              f"{ft['đúng']} / {ft['sai']} / {ft['không số']} ({pct(ft['đúng'], nf)} đúng) | "
              f"{pct(d['gt_null_numbered'], d['gt_null'])} ({d['gt_null_numbered']}/{d['gt_null']}) |")
    print("\nTheo cỡ box GT (precision / recall, n):")
    for name, (n, s) in res_all.items():
        print(f"  {name}: " + " | ".join(f"{b}: {pct(c['đúng'], c['đúng'] + c['sai'])} / {pct(c['đúng'], c['total'])} "
                                       f"(n={c['total']})" for b, c in sorted(s["by_size"].items())))
        print(f"    lỗi hay gặp (GT -> đọc, số box): "
              + ", ".join(f"{g}->{p} ({k})" for (g, p), k in s["errors"].most_common(a.errors)))
    if a.out:
        Path(a.out).write_text(json.dumps({name: {"clips": n, **{k: (dict(v) if k != "by_size" else
                                                                     {b: dict(c) for b, c in v.items()})
                                                                  for k, v in s.items() if k != "errors"},
                                                  "errors": [[g, p, k] for (g, p), k in s["errors"].most_common()]}
                                           for name, (n, s) in res_all.items()}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
