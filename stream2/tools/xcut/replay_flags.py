"""Đánh dấu frame REPLAY bằng việc bảng tỉ số biến mất (broadcast ẩn bảng tỉ số khi chiếu lại).

    python tools/xcut/replay_flags.py clips/v2_m10-15.mp4 outputs/<run>/<video>/replays.json [--roi 150 40 460 64]

So vùng `--roi` (x1 y1 x2 y2, phần tên đội của bảng tỉ số, KHÔNG gồm đồng hồ vì số chạy) của mỗi frame mẫu với
frame tham chiếu (`--ref`, phải là cảnh trực tiếp có bảng tỉ số) bằng tương quan; < `--th` = không có bảng tỉ số.
Ghi {"step":..., "replay_ranges": [[f0, f1], ...]} -> tools/offline/relink.py --replays dùng để không nối qua replay
(replay góc rộng có phép chiếu nhưng là thời điểm khác).
Kiểm tra trên 1_720p.mp4 phút 10-15 (2026-11-30): 3 đoạn không có bảng tỉ số đều là replay.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--roi", type=int, nargs=4, default=[150, 40, 460, 64], metavar=("X1", "Y1", "X2", "Y2"))
    ap.add_argument("--ref", type=int, default=0, help="frame tham chiếu (cảnh trực tiếp có bảng tỉ số)")
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--th", type=float, default=0.8)
    ap.add_argument("--min-len", type=int, default=15, help="bỏ đoạn replay ngắn hơn N frame (nhiễu)")
    a = ap.parse_args()

    x1, y1, x2, y2 = a.roi
    cap = cv2.VideoCapture(a.video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, a.ref)
    ok, ref = cap.read()
    refg = cv2.cvtColor(ref[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
    flags = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for f in range(n):
        ok = cap.grab()
        if not ok:
            break
        if f % a.step:
            continue
        _, im = cap.retrieve()
        g = cv2.cvtColor(im[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
        c = np.corrcoef(g, refg)[0, 1] if g.std() > 1e-3 else 0.0
        flags.append((f, bool(c < a.th)))
    ranges, cur = [], None
    for f, rep in flags:
        if rep and cur is None:
            cur = [f, f]
        elif rep:
            cur[1] = f
        elif cur is not None:
            ranges.append([cur[0], cur[1] + a.step - 1])
            cur = None
    if cur is not None:
        ranges.append([cur[0], cur[1] + a.step - 1])
    ranges = [r for r in ranges if r[1] - r[0] + 1 >= a.min_len]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump({"video": a.video, "roi": a.roi, "ref": a.ref, "step": a.step, "th": a.th,
                   "replay_ranges": ranges}, fh, indent=1)
    print(f"{len(ranges)} đoạn replay: " + ", ".join(f"{r[0]}-{r[1]}" for r in ranges) + f" -> {a.out}")


if __name__ == "__main__":
    main()
