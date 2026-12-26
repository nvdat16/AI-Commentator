"""Đọc lại crop thân áo đã lưu (run.py --save-crops) bằng 1 checkpoint PARSeq -> reads.csv mới, rồi bỏ phiếu lại.
Detection / track / legibility / crop giữ nguyên, chỉ đổi bộ đọc số -> so 2 checkpoint công bằng, không chạy lại video.

    python tools/train/parseq_eval.py outputs/gsr_valid_crops --ckpt models/parseq_gsr_ft.ckpt --out /tmp/rv_ft \
        [--manifest data/parseq/gsr_valid.csv]
    python tools/score/gsr_eval.py dataset/SoccerNetGS/valid outputs/gsr_valid_split /tmp/rv_ft

Ghi <out>/<clip>/reads.csv (frame, track_id, label, prob) + detections.csv đã tách track + bỏ phiếu lại (như
tools/offline/resplit.py, mặc định của pipeline). --manifest: in thêm độ đúng từng crop so với GT (crop có nhãn).
"""
import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

import cv2
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline.jersey.str_recognizer import JerseyNumberRecognizer  # noqa: E402

PAT = re.compile(r"t(\d+)_f(\d+)_([^_]*)_([\d.]+)\.jpg$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="output run.py --save-crops (thư mục chứa <clip>/torso_crops)")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", help="CSV của tools/train/parseq_data.py -> độ đúng từng crop")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else
                                                "mps" if torch.backends.mps.is_available() else "cpu")
    rec = JerseyNumberRecognizer(a.ckpt, dev)
    run, out = Path(a.run), Path(a.out)
    clips = sorted(p for p in run.iterdir() if (p / "torso_crops").is_dir())
    pred = {}                                                # đường dẫn crop -> (nhãn, prob)
    for c in clips:
        files = sorted((c / "torso_crops").glob("*.jpg"))
        reads = []
        for i in range(0, len(files), a.batch):
            chunk = files[i:i + a.batch]
            for f, (lb, p) in zip(chunk, rec.predict([cv2.imread(str(x)) for x in chunk])):
                m = PAT.search(f.name)
                reads.append((int(m[2]), int(m[1]), lb, p))
                pred[str(f.resolve())] = (lb, p)
        reads.sort()
        (out / c.name).mkdir(parents=True, exist_ok=True)
        with open(out / c.name / "reads.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "track_id", "label", "prob"])
            w.writerows((fr, t, lb, f"{p:.3f}") for fr, t, lb, p in reads)
        shutil.copy(c / "detections.csv", out / c.name / "detections.csv")
    print(f"{out}: đọc lại {len(pred)} crop / {len(clips)} clip bằng {Path(a.ckpt).name}")

    # tách track + bỏ phiếu lại đúng như pipeline mặc định
    import subprocess
    subprocess.run([sys.executable, str(ROOT / "tools" / "offline" / "roster_bench.py"), "-", str(out), "--roster", "none",
                    "--out", str(out)], check=True)

    if a.manifest:
        with open(a.manifest) as f:
            rows = [r for r in csv.DictReader(f) if r["gt"] != "" and r["path"] in pred]
        new = sum(pred[r["path"]][0] == r["gt"] for r in rows)
        old = sum(r["old_label"] == r["gt"] for r in rows)
        by = {}
        for r in rows:
            k = "<80px" if float(r["box_h"]) < 80 else "80-150px" if float(r["box_h"]) < 150 else ">=150px"
            b = by.setdefault(k, [0, 0, 0])
            b[0] += 1
            b[1] += r["old_label"] == r["gt"]
            b[2] += pred[r["path"]][0] == r["gt"]
        print(f"crop có nhãn: {len(rows)} | đúng: checkpoint gốc (tên file) {100 * old / max(len(rows), 1):.1f}% -> "
              f"{Path(a.ckpt).name} {100 * new / max(len(rows), 1):.1f}% | "
              + " | ".join(f"{k}: {100 * o / n:.1f} -> {100 * w / n:.1f}% (n={n})" for k, (n, o, w) in sorted(by.items())))


if __name__ == "__main__":
    main()
