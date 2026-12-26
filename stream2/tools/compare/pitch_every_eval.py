"""So vị trí trên sân giữa các lần chạy run.py --minimap khác --pitch-every (cùng video, cùng detector/tracker).

    python tools/compare/pitch_every_eval.py outputs/pe5/<video> outputs/pe10/<video> outputs/pe15/<video>

Run đầu là mốc. Ghép positions.csv theo (frame, track_id) (tracking không phụ thuộc --pitch-every nên id trùng nhau):
  phủ        = số vị trí so với mốc;
  lệch       = khoảng cách (m) giữa vị trí ở run này và ở mốc: trung vị, p90, % < 1 m, % > 3 m;
và tóm tắt minimap (frame có phép chiếu theo nguồn, % cầu thủ chiếu được) + tốc độ.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load(run):
    run = Path(run)
    with open(run / "positions.csv") as f:
        pos = {(int(r["frame"]), int(r["track_id"])): (float(r["x_m"]), float(r["y_m"])) for r in csv.DictReader(f)}
    mm = json.loads((run / "tracks.json").read_text()).get("minimap") or {}
    t = json.loads((run / "timing.json").read_text())
    calib = t["steps"].get("2b. pitch calib", {}).get("total_s", 0)
    return pos, mm, t, calib


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    b_pos, _, _, _ = load(a.base)
    print(f"{'run':16s} {'fps':>6s} {'calib s':>8s} {'H kp/flow/fill/none %':>24s} {'chiếu %':>8s} "
          f"{'phủ':>6s} {'lệch tb':>8s} {'p90':>6s} {'<1m':>6s} {'>3m':>6s}")
    for run in [a.base] + a.runs:
        pos, mm, t, calib = load(run)
        keys = b_pos.keys() & pos.keys()
        d = np.array([np.hypot(pos[k][0] - b_pos[k][0], pos[k][1] - b_pos[k][1]) for k in keys]) if keys else np.zeros(0)
        h = "/".join(f"{mm.get(k, 0):g}" for k in ("pct_kp", "pct_flow", "pct_fill", "pct_none"))
        print(f"{Path(run).parent.name:16s} {t['analyse_fps']:6.2f} {calib:8.1f} {h:>24s} {mm.get('pct_projected', 0):8.1f} "
              f"{len(pos) / max(len(b_pos), 1):6.1%} {np.median(d) if len(d) else 0:7.2f}m {np.percentile(d, 90) if len(d) else 0:5.2f}m "
              f"{(d < 1).mean() if len(d) else 0:6.1%} {(d > 3).mean() if len(d) else 0:6.1%}")


if __name__ == "__main__":
    main()
