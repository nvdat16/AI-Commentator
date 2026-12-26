"""Ảnh kiểm tra bằng mắt các lần nối định danh qua cắt cảnh (XCUT).

    python tools/offline/relink.py outputs/<run>/<video> --set XCUT=true --out outputs/<run>/<video>/relink_xcut
    python tools/xcut/xcut_review.py outputs/<run>/<video> outputs/<run>/<video>/relink_xcut --video <video.mp4> \\
        --base outputs/<run>/<video>/relink_base --out experiments/<...>/xcut_review

Mỗi dòng = 1 lần nối: [frame cuối A (shot trước) | crop A | crop B | frame đầu B (shot sau)].
Nhãn: số áo mỗi bên có TRƯỚC khi nối (lấy từ --base = relink không XCUT), khoảng trống, khoảng cách sau dời.
Đánh giá: cùng 1 người? (áo, tóc, giày, tất, vị trí so với đồng đội)
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


def load_boxes(run):
    boxes = {}
    with open(Path(run) / "detections.csv") as f:
        for r in csv.DictReader(f):
            boxes[(int(r["frame"]), int(r["track_id"]))] = (
                tuple(int(float(r[c])) for c in ("x1", "y1", "x2", "y2")), r["jersey_number"], r["team"])
    return boxes


def read_frame(cap, f):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, im = cap.read()
    return im if ok else None


def panel(im, box, color, label, w=480):
    im = im.copy()
    x1, y1, x2, y2 = box
    cv2.rectangle(im, (x1, y1), (x2, y2), color, 3)
    s = w / im.shape[1]
    small = cv2.resize(im, (w, int(im.shape[0] * s)))
    cv2.putText(small, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    h = max(y2 - y1, 1)
    pad = h // 3
    crop = im[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
    cs = small.shape[0] / max(crop.shape[0], 1)
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * cs)), small.shape[0]))
    crop = crop[:, :small.shape[0]] if crop.shape[1] > small.shape[0] else \
        np.pad(crop, ((0, 0), (0, small.shape[0] - crop.shape[1]), (0, 0)))
    return small, crop


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("relink_dir", help="thư mục relink có xcut_links.json")
    ap.add_argument("--video", required=True)
    ap.add_argument("--base", help="relink KHÔNG xcut -> số áo mỗi bên trước khi nối")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-sheet", type=int, default=6)
    a = ap.parse_args()

    links = json.loads((Path(a.relink_dir) / "xcut_links.json").read_text())["links"]
    boxes = load_boxes(a.run_dir)
    base = load_boxes(a.base) if a.base else boxes
    cap = cv2.VideoCapture(a.video)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, index = [], []
    for i, L in enumerate(links):
        ka, kb = (L["from_frame"], L["from_track"]), (L["to_frame"], L["to_track"])
        ia, ib = read_frame(cap, ka[0]), read_frame(cap, kb[0])
        if ia is None or ib is None or ka not in boxes or kb not in boxes:
            continue
        na, nb = base[ka][1], base[kb][1]
        fa, ca = panel(ia, boxes[ka][0], (0, 0, 255), f"#{i} A t{ka[1]} f{ka[0]} team{boxes[ka][2]} num {na}")
        fb, cb = panel(ib, boxes[kb][0], (0, 255, 0), f"B t{kb[1]} f{kb[0]} num {nb} | gap {L['gap_s']}s d {L['dist_m']}m")
        rows.append(np.hstack([fa, ca, cb, fb]))
        index.append({"i": i, **L, "num_before_a": na, "num_before_b": nb})
    for s in range(0, len(rows), a.per_sheet):
        cv2.imwrite(str(out / f"xcut_{s // a.per_sheet}.jpg"), np.vstack(rows[s:s + a.per_sheet]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    (out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"{len(rows)} lần nối -> {out}")


if __name__ == "__main__":
    main()
