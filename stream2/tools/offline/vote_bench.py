"""Bỏ phiếu số áo lại OFFLINE với luật khác (TrackletVoter: sum_th, min_agree...) trên output run.py — không cần GPU.

    python tools/offline/vote_bench.py outputs/gsr_valid_now --out outputs/vote/agree2 --min-agree 2
    python tools/score/gsr_eval.py dataset/SoccerNetGS/valid outputs/gsr_valid_now outputs/vote/agree2

run = 1 video (có detections.csv) hoặc thư mục nhiều clip (SNGS-xxx/detections.csv). Mỗi track tách + bỏ phiếu đúng như
run.py (split_track, thủ môn không tách theo đội) rồi ghi <out>/<clip>/detections.csv với cột jersey_number mới.
Chỉ cho lần chạy KHÔNG có --link. --check: so với số trong detections.csv gốc (luật mặc định phải ra giống hệt).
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


def revote(run: Path, out: Path, voter_kw: dict, split: bool, ignore_link: bool = False):
    with open(run / "detections.csv") as f:
        rows = list(csv.DictReader(f))
    if any(r.get("player_id") for r in rows) and not ignore_link:
        raise SystemExit(f"{run}: lần chạy có --link -> không áp dụng")
    reads = defaultdict(list)
    with open(run / "reads.csv") as f:
        for r in csv.DictReader(f):
            reads[int(r["track_id"])].append((int(r["frame"]), r["label"], float(r["prob"])))
    roles = {}
    tj = run / "tracks.json"
    if tj.exists():
        roles = {int(k): v.get("role") for k, v in json.loads(tj.read_text()).get("tracks", {}).items()}
    by_t = defaultdict(list)
    for r in rows:
        if r["class"] != "ball":
            by_t[int(r["track_id"])].append((int(r["frame"]), int(r["team"]) if r["team"] != "" else -1))
    num_at = {}
    for t, ft in by_t.items():
        ft.sort()
        frames, teams = [f for f, _ in ft], [k for _, k in ft]
        team_run = 0 if roles.get(t) == "goalkeeper" else config.SPLIT_TEAM_MIN_RUN
        if split:
            segs = split_track(frames, teams, reads.get(t, []), voter_kw, team_run, config.SPLIT_NUMBER_SHARE,
                               number_min_edit=config.SPLIT_NUMBER_MIN_EDIT)
        else:
            segs = split_track(frames, teams, reads.get(t, []), voter_kw, 0, 2.0)
        for f in frames:
            num_at[(f, t)] = next(s[2] for s in segs if s[0] <= f <= s[1])
    diff = Counter()
    for r in rows:
        if r["class"] == "ball":
            continue
        new = num_at[(int(r["frame"]), int(r["track_id"]))]
        old = int(r["jersey_number"])
        diff["giống" if new == old else ("thêm số" if old < 0 else ("bỏ số" if new < 0 else "đổi số"))] += 1
        r["jersey_number"], r["number_source"] = new, ("read" if new > 0 else "")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "detections.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return diff


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sum-th", type=float, default=config.SUM_THRESHOLD)
    ap.add_argument("--min-agree", type=int, default=config.VOTE_MIN_AGREE)
    ap.add_argument("--agree-prob", type=float, default=config.VOTE_AGREE_PROB)
    ap.add_argument("--agree-share", type=float, default=config.VOTE_AGREE_SHARE)
    ap.add_argument("--no-bias", action="store_true")
    ap.add_argument("--no-split", action="store_true")
    ap.add_argument("--ignore-link", action="store_true",
                    help="run có --link: bỏ qua kết quả nối, bỏ phiếu lại theo từng track như khi không nối (= baseline "
                         "không nối trên CÙNG detection / reads)")
    a = ap.parse_args()
    vkw = dict(filter_threshold=config.FILTER_THRESHOLD, sum_threshold=a.sum_th, use_bias=not a.no_bias,
               min_agree=a.min_agree, agree_prob=a.agree_prob, agree_share=a.agree_share)
    run, out = Path(a.run), Path(a.out)
    clips = [run] if (run / "detections.csv").exists() else sorted(p for p in run.iterdir()
                                                                    if (p / "detections.csv").exists())
    tot = Counter()
    for c in clips:
        tot += revote(c, out if c == run else out / c.name, vkw, not a.no_split, a.ignore_link)
    print(f"{len(clips)} clip, detection: {dict(tot)} -> {out}")


if __name__ == "__main__":
    main()
