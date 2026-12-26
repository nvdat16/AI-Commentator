"""Crop thân áo kiểu pipeline từ SoccerNet Jersey 2023 (train) -> manifest cho tools/train/parseq_train.py.

    python tools/train/parseq_snjersey.py dataset/SNJersey/train --out-dir data/parseq/snjersey --out data/parseq/snjersey.csv

SN-Jersey: mỗi tracklet là chuỗi ảnh toàn thân 1 cầu thủ (box GT SoccerNet tracking), nhãn = số áo của cả tracklet
(-1 = không đọc được). Làm giống pipeline: legibility ResNet34 trên ảnh toàn thân (giữ prob > ngưỡng như run.py), rồi
crop thân áo theo tỉ lệ box (TORSO_BBOX_RATIO, cách pipeline cắt box < 200 px). Mỗi tracklet lấy tối đa --per-track
frame rải đều để tracklet dài không lấn át.
Mục đích: thêm nhiều trận / áo / font số hơn 3 trận của GSR train.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from pipeline.jersey.legibility import LegibilityModel  # noqa: E402
from pipeline.jersey.str_recognizer import JerseyNumberRecognizer  # noqa: E402
from pipeline.jersey.torso import torso_from_bbox  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("split_dir", help="vd dataset/SNJersey/train (images/<tracklet>/*.jpg + *_gt.json)")
    ap.add_argument("--out-dir", required=True, help="nơi ghi crop thân áo")
    ap.add_argument("--out", required=True, help="manifest CSV")
    ap.add_argument("--per-track", type=int, default=40)
    ap.add_argument("--leg-th", type=float, default=config.LEGIBILITY_THRESHOLD)
    ap.add_argument("--torso-ratio", type=float, nargs=4, default=list(config.TORSO_BBOX_RATIO),
                    help="tỉ lệ crop thân áo (box SN-Jersey ôm sát như detect1280 -> 0.22 0.14 0.78 0.52)")
    ap.add_argument("--device", default="auto", help="cpu khi GPU đang bận (MPS không chạy 2 việc cùng lúc được)")
    a = ap.parse_args()

    split = Path(a.split_dir)
    gt = json.loads(next(split.glob("*_gt.json")).read_text())
    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else
                                                "mps" if torch.backends.mps.is_available() else "cpu")
    leg = LegibilityModel(config.MODELS_DIR / config.LEGIBILITY_FILE, dev, a.leg_th)
    rec = JerseyNumberRecognizer(config.MODELS_DIR / config.STR_BASE_FILE, dev)      # old_label = PARSeq gốc
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, n_seen, n_leg = [], 0, 0
    tracks = sorted((p for p in (split / "images").iterdir() if p.is_dir()), key=lambda p: int(p.name))
    for k, td in enumerate(tracks):
        num = int(gt.get(td.name, -1))
        if num < 0 or num > 99:
            continue
        files = sorted(td.glob("*.jpg"))
        if len(files) > a.per_track:
            files = [files[i] for i in np.linspace(0, len(files) - 1, a.per_track).round().astype(int)]
        imgs = [cv2.imread(str(f)) for f in files]
        keep = [(f, im) for f, im in zip(files, imgs) if im is not None]
        if not keep:
            continue
        n_seen += len(keep)
        p = leg.predict([im for _, im in keep])
        crops = []
        for (f, im), q in zip(keep, p):
            if q <= a.leg_th:
                continue
            h, w = im.shape[:2]
            tb = torso_from_bbox((0, 0, w, h), im.shape, a.torso_ratio)
            if tb is None:
                continue
            x1, y1, x2, y2 = tb
            crops.append((f, im[y1:y2, x1:x2], h))
        n_leg += len(crops)
        if not crops:
            continue
        for (f, c, h), (lb, pr) in zip(crops, rec.predict([c for _, c, _ in crops])):
            dst = out_dir / f"{td.name}_{f.stem}.jpg"
            cv2.imwrite(str(dst), c)
            rows.append({"path": str(dst.resolve()), "split": "snjersey", "clip": f"snj{td.name}",
                         "game": "snjersey", "frame": f.stem, "track": td.name, "box_h": h, "gt": num,
                         "old_label": lb, "old_prob": round(pr, 3)})
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{len(tracks)} tracklet, {len(rows)} crop", flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    acc = sum(str(r["gt"]) == r["old_label"] for r in rows)
    print(f"{a.out}: {len({r['track'] for r in rows})} tracklet có số, ảnh xét {n_seen}, qua legibility {n_leg}, "
          f"crop {len(rows)} | PARSeq hiện tại đúng {100 * acc / max(len(rows), 1):.1f}%")


if __name__ == "__main__":
    main()
