"""So sánh 2 (hay nhiều) detector trên 1 video, CHỈ bước detect (không track, không đọc số).

    python tools/compare/det_compare.py --source ../video1.mp4 --models best.pt models/detect1280.pt \
        --out outputs/det_compare_video1 [--imgsz 1280 --conf 0.1 --video --max-frames 0]

Ghi ra <out>/:
  det_<model>.csv      frame,cls,conf,x1,y1,x2,y2 (tên class đã chuẩn hoá: player/goalkeeper/referee/ball/staff)
  stats.json + in bảng: số box / frame theo class, cỡ box, conf, tốc độ, và mức khớp giữa model đầu với từng model sau
                        (box người = player+goalkeeper+referee, ghép greedy IoU >= 0.5 trong cùng frame)
  side_by_side.mp4     (--video) các model đặt cạnh nhau, mỗi bên thu nhỏ còn 960 px
"""
import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

PERSON = ("player", "goalkeeper", "referee")
COLORS = {"player": (60, 200, 60), "goalkeeper": (0, 200, 255), "referee": (40, 40, 40), "ball": (255, 0, 255),
          "staff": (255, 160, 0)}
H_BINS = [(0, 40, "<40px"), (40, 80, "40-80px"), (80, 150, "80-150px"), (150, 250, "150-250px"), (250, 10 ** 6, ">=250px")]


def hbin(h):
    return next(n for lo, hi, n in H_BINS if lo <= h < hi)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def greedy_match(a, b, th=0.5):
    m = iou_matrix(a, b)
    pairs = []
    while m.size and m.max() >= th:
        i, j = np.unravel_index(m.argmax(), m.shape)
        pairs.append((i, j))
        m[i, :] = -1
        m[:, j] = -1
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    models = [YOLO(m) for m in a.models]
    tags = [Path(m).stem for m in a.models]
    cap = cv2.VideoCapture(a.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if a.max_frames:
        total = min(total, a.max_frames)
    writers = [csv.writer(open(out / f"det_{t}.csv", "w", newline="")) for t in tags]
    for w in writers:
        w.writerow(["frame", "cls", "conf", "x1", "y1", "x2", "y2"])
    vw = None
    ms = defaultdict(list)
    cls_n = {t: Counter() for t in tags}
    frames_with = {t: Counter() for t in tags}
    h_n = {t: defaultdict(Counter) for t in tags}
    conf_v = {t: defaultdict(list) for t in tags}
    agree = {t: Counter() for t in tags[1:]}
    agree_h = {t: defaultdict(Counter) for t in tags[1:]}
    cls_conf = {t: Counter() for t in tags[1:]}

    for idx in tqdm(range(total), desc="detect"):
        ok, frame = cap.read()
        if not ok:
            break
        dets = []
        for t, m, w in zip(tags, models, writers):
            t0 = time.perf_counter()
            r = m.predict(frame, imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False)[0]
            xyxy = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
            ms[t].append((time.perf_counter() - t0) * 1000)
            names = [str(m.names[int(c)]).lower() for c in (r.boxes.cls.cpu().numpy() if r.boxes is not None else [])]
            confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(0)
            for n, c, b in zip(names, confs, xyxy):
                w.writerow([idx, n, f"{c:.3f}", *[f"{v:.1f}" for v in b]])
                cls_n[t][n] += 1
                conf_v[t][n].append(float(c))
                if n in PERSON:
                    h_n[t][n][hbin(b[3] - b[1])] += 1
            for n in set(names):
                frames_with[t][n] += 1
            dets.append((names, confs, xyxy))

        # khớp box người giữa model đầu (tham chiếu) và từng model sau
        n0, _, b0 = dets[0]
        p0 = np.array([i for i, n in enumerate(n0) if n in PERSON], int)
        for t, (n1, _, b1) in zip(tags[1:], dets[1:]):
            p1 = np.array([i for i, n in enumerate(n1) if n in PERSON], int)
            pairs = greedy_match(b0[p0].reshape(-1, 4), b1[p1].reshape(-1, 4))
            mi, mj = {i for i, _ in pairs}, {j for _, j in pairs}
            agree[t]["both"] += len(pairs)
            agree[t][f"only_{tags[0]}"] += len(p0) - len(pairs)
            agree[t][f"only_{t}"] += len(p1) - len(pairs)
            for k, i in enumerate(p0):
                agree_h[t][hbin(b0[i][3] - b0[i][1])]["both" if k in mi else f"only_{tags[0]}"] += 1
            for k, j in enumerate(p1):
                if k not in mj:
                    agree_h[t][hbin(b1[j][3] - b1[j][1])][f"only_{t}"] += 1
            for i, j in pairs:
                cls_conf[t][(n0[p0[i]], n1[p1[j]])] += 1

        if a.video:
            panels = []
            for t, (names, confs, xyxy) in zip(tags, dets):
                im = frame.copy()
                for n, c, b in zip(names, confs, xyxy):
                    x1, y1, x2, y2 = map(int, b)
                    cv2.rectangle(im, (x1, y1), (x2, y2), COLORS.get(n, (0, 0, 255)), 2)
                    cv2.putText(im, f"{n[:2]} {c:.2f}", (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                                COLORS.get(n, (0, 0, 255)), 1)
                cv2.rectangle(im, (0, 0), (im.shape[1], 34), (0, 0, 0), -1)
                cv2.putText(im, f"{t}  f{idx}  n={sum(n in PERSON for n in names)}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                s = 960 / im.shape[1]
                panels.append(cv2.resize(im, (960, int(im.shape[0] * s))))
            panel = np.hstack(panels)
            if vw is None:
                vw = cv2.VideoWriter(str(out / "side_by_side.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (panel.shape[1], panel.shape[0]))
            vw.write(panel)
    if vw is not None:
        vw.release()

    n_frames = idx + 1
    stats = {"source": a.source, "frames": n_frames, "imgsz": a.imgsz, "conf": a.conf, "models": {}, "agreement": {}}
    for t in tags:
        stats["models"][t] = {
            "ms_per_frame_median": round(float(np.median(ms[t][10:] or ms[t])), 1),
            "boxes_per_frame": {n: round(v / n_frames, 2) for n, v in cls_n[t].items()},
            "pct_frames_with": {n: round(100 * v / n_frames, 1) for n, v in frames_with[t].items()},
            "conf_median": {n: round(float(np.median(v)), 3) for n, v in conf_v[t].items()},
            "person_height_bins": {n: dict(c) for n, c in h_n[t].items()},
        }
    for t in tags[1:]:
        stats["agreement"][t] = {"total": dict(agree[t]), "by_height": {k: dict(v) for k, v in agree_h[t].items()},
                                 "class_pairs_matched": {f"{x}->{y}": v for (x, y), v in cls_conf[t].most_common()}}
    (out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
