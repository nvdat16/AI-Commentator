"""Gán lại số áo theo ĐOẠN track (aggregator.split_track) từ output của run.py — không cần GPU, không chạy lại video.

    python tools/offline/resplit.py outputs/video1_hybrid/video1 --out /tmp/rs
    python tools/offline/resplit.py outputs/video1_hybrid/video1 --team-min-run 0 --out /tmp/rs_num_only
    python tools/score/score_jerseys.py eval/video1 outputs/video1_hybrid/video1 /tmp/rs

Mặc định run.py gán 1 số cho cả track (TrackletVoter trên mọi lần đọc). Ở đây track được tách ở chỗ đội đổi ổn định
và chỗ số áo đổi rõ ràng, mỗi đoạn tự bỏ phiếu. Chỉ dùng cho lần chạy KHÔNG có --link (số theo track, cột
number_source = 'read' hoặc rỗng). Ghi <out>/detections.csv (cột jersey_number, number_source thay mới) + splits.json.
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from pipeline.jersey.aggregator import split_track  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="thư mục output run.py (detections.csv, reads.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--team-min-run", type=int, default=config.SPLIT_TEAM_MIN_RUN,
                    help="khối đội liên tiếp tối thiểu (detection) để coi là đổi đội; 0 = không tách theo đội")
    ap.add_argument("--number-share", type=float, default=config.SPLIT_NUMBER_SHARE,
                    help="tỉ lệ áp đảo tối thiểu của số thắng mỗi bên để tách theo số; > 1 = không tách theo số")
    ap.add_argument("--number-min-edit", type=int, default=config.SPLIT_NUMBER_MIN_EDIT,
                    help="2 số phải khác nhau >= N chữ số (Levenshtein) mới tách theo số; 1 = mọi số khác nhau")
    ap.add_argument("--gk-team-split", action="store_true", help="tách theo đội cả với track thủ môn (mặc định không)")
    ap.add_argument("--sum-th", type=float, default=config.SUM_THRESHOLD)
    a = ap.parse_args()

    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(run / "detections.csv") as f:
        rows = list(csv.DictReader(f))
    if any(r.get("player_id") for r in rows):
        raise SystemExit("lần chạy có --link (player_id) -> số theo chuỗi nối, công cụ này không áp dụng")
    reads = defaultdict(list)
    with open(run / "reads.csv") as f:
        for r in csv.DictReader(f):
            reads[int(r["track_id"])].append((int(r["frame"]), r["label"], float(r["prob"])))
    by_t, cls = defaultdict(list), defaultdict(Counter)
    for r in rows:
        by_t[int(r["track_id"])].append((int(r["frame"]), int(r["team"])))
        cls[int(r["track_id"])][r["class"]] += 1

    voter_kw = dict(filter_threshold=config.FILTER_THRESHOLD, sum_threshold=a.sum_th, use_bias=config.USE_BIAS)
    num_at, splits = {}, {}
    n_split = n_changed_tracks = 0
    for t, ft in by_t.items():
        ft.sort()
        frames, teams = [f for f, _ in ft], [k for _, k in ft]
        gk = cls[t].most_common(1)[0][0] == "goalkeeper"
        segs = split_track(frames, teams, reads.get(t, []), voter_kw,
                           0 if gk and not a.gk_team_split else a.team_min_run, a.number_share,
                           number_min_edit=a.number_min_edit)
        if len(segs) > 1:
            n_split += 1
            splits[t] = segs
        for f in frames:
            num_at[(f, t)] = next(s[2] for s in segs if s[0] <= f <= s[1])
    changed = 0
    for r in rows:
        k = (int(r["frame"]), int(r["track_id"]))
        new = num_at.get(k, int(r["jersey_number"]))
        if new != int(r["jersey_number"]):
            changed += 1
        r["jersey_number"], r["number_source"] = new, ("read" if new > 0 else "")
    n_changed_tracks = sum(1 for t, segs in splits.items() if len({s[2] for s in segs}) > 1 or segs[0][2] < 0)
    with open(out / "detections.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out / "splits.json", "w") as f:
        json.dump({"params": vars(a), "tracks": {str(t): s for t, s in splits.items()}}, f, indent=1)
    print(f"{len(by_t)} track, tách {n_split} track ({n_changed_tracks} có đoạn mang số khác/không số), "
          f"đổi số {changed}/{len(rows)} detection -> {out}")


if __name__ == "__main__":
    main()
