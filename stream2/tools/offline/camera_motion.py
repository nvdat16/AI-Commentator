"""Tính lại chuyển động camera từng frame cho 1 run có sẵn (run cũ chưa lưu camera_motion.npz).

    python tools/offline/camera_motion.py outputs/<run>/<video> --video <video gốc>   # -> <run>/camera_motion.npz

Che box cầu thủ của chính frame đó (detections.csv), M = None ở frame đầu shot (shot_id đổi).
npz: frame (N,), M (N, 3, 3), ok (N,) bool, hd (N,) khoảng cách Bhattacharyya histogram HSV với frame trước
(như ShotDetector) -> phân biệt 'thiếu M vì ảnh nhoè' với 'cắt cảnh ShotDetector bỏ sót'.
"""
import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.common.camera import camera_motion, gray_small  # noqa: E402
from pipeline.common.shots import ShotDetector  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--video", required=True)
    a = ap.parse_args()
    run = Path(a.run_dir)
    boxes, shot = defaultdict(list), {}
    with open(run / "detections.csv") as f:
        for r in csv.DictReader(f):
            fr = int(r["frame"])
            boxes[fr].append(tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2")))
            if r.get("shot_id", "") != "":
                shot[fr] = int(r["shot_id"])
    last = max(boxes)
    cap = cv2.VideoCapture(a.video)
    frames, Ms, oks, hds, ph = [], [], [], [], None
    prev, prev_shot, t0 = None, None, time.time()
    for f in range(last + 1):
        ok, im = cap.read()
        if not ok:
            break
        gray, s = gray_small(im)
        hh = ShotDetector._hist(im)
        hds.append(0.0 if ph is None else cv2.compareHist(ph, hh, cv2.HISTCMP_BHATTACHARYYA))
        ph = hh
        sh = shot.get(f, prev_shot)
        M = None
        if prev is not None and sh == prev_shot:
            M = camera_motion(prev, gray, boxes.get(f, ()), s)
        frames.append(f)
        Ms.append(M if M is not None else np.eye(3))
        oks.append(M is not None)
        prev, prev_shot = gray, sh
        if f % 2000 == 0:
            print(f"  {f}/{last}  {f / max(time.time() - t0, 1e-6):.0f} fps", flush=True)
    np.savez_compressed(run / "camera_motion.npz", frame=np.array(frames), M=np.array(Ms), ok=np.array(oks),
                        hd=np.array(hds, np.float32))
    print(f"{len(frames)} frame, M ok {np.mean(oks):.1%} -> {run / 'camera_motion.npz'}")


if __name__ == "__main__":
    main()
