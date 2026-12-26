"""Tập đánh giá re-ID QUA CẮT CẢNH: cặp (track ở shot A, track ở shot B) là cùng / khác cầu thủ.

Danh tính được gán theo TRACK (đội, số áo), rồi cặp qua cắt cảnh được suy ra. Cách này cần gán số lần bằng số track,
không phải số cặp. Hai nguồn danh tính, nhãn người gán được ưu tiên:
  - human : nhãn từ tools/score/label_jerseys.py (labels.json), thắng pseudo nếu khác số. 'unknown' -> giữ pseudo
            (người không thấy số trên crop nhỏ không có nghĩa pseudo sai); 'not_player' hoặc có crop bị đánh dấu
            "người khác" (track bị hoán ID) -> loại track.
  - pseudo: số pipeline đọc được, chỉ khi chắc: phiếu số thắng >= --num-w và chiếm >= --num-share tổng phiếu.
Cùng đội + cùng số = cùng người (cặp dương); cùng đội + khác số = cặp âm; thiếu danh tính = chưa biết.

    R=outputs/v2_m05-08/v2_m05-08; E=eval/xcut/v2_m05-08
    # 1) chọn track cần gán nhãn -> gán bằng label_jerseys (gán mù, không hiện số pipeline)
    python tools/xcut/xcut_pairs.py select $R --out $E/tracks_to_label.json
    python tools/score/label_jerseys.py prepare $R --tracks $E/tracks_to_label.json --out $E
    python tools/score/label_jerseys.py serve $E
    # 2) sinh cặp (chạy lại sau mỗi đợt gán nhãn)
    python tools/xcut/xcut_pairs.py build $R --labels $E/labels.json --out $E/pairs.json

Hai shot được xét nếu shot sau bắt đầu trong vòng --max-gap giây sau khi shot trước kết thúc (không nhất thiết liền
nhau: wide -> close-up -> wide cũng sinh cặp wide/wide). Shot thuộc replay (replays.json của tools/xcut/replay_flags.py)
được đánh dấu, KHÔNG bị bỏ: danh tính vẫn đúng, nhưng khi nối thật thì không được nối qua replay.
Cỡ track theo chiều cao box trung vị: CU (cận) >= 250 px, M (trung) >= 120 px, W (xa) < 120 px.
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PERSON = {"player", "goalkeeper"}
SIZE_CU, SIZE_M = 250, 120


def size_class(h):
    return "CU" if h >= SIZE_CU else ("M" if h >= SIZE_M else "W")


def load_run(run_dir: Path, a):
    meta = json.loads((run_dir / "tracks.json").read_text())
    fps = meta.get("fps", 25.0)
    tr = {}
    with open(run_dir / "detections.csv") as f:
        for r in csv.DictReader(f):
            if r["class"] not in PERSON:
                continue
            t, fr = int(r["track_id"]), int(r["frame"])
            d = tr.setdefault(t, {"shot": int(r["shot_id"]), "f0": fr, "f1": fr, "h": [], "cls": Counter()})
            d["f0"], d["f1"] = min(d["f0"], fr), max(d["f1"], fr)
            d["h"].append(float(r["y2"]) - float(r["y1"]))
            d["cls"][r["class"]] += 1
    tracks = {}
    for t, d in tr.items():
        info = meta["tracks"].get(str(t), {})
        votes = info.get("votes") or {}
        num = None
        if votes:
            best = max(votes, key=votes.get)
            if votes[best] >= a.num_w and votes[best] / sum(votes.values()) >= a.num_share:
                num = int(best)
        h = float(np.median(d["h"]))
        tracks[t] = {"shot": d["shot"], "f0": d["f0"], "f1": d["f1"], "n_det": len(d["h"]), "h_med": round(h),
                     "size": size_class(h), "cls": d["cls"].most_common(1)[0][0], "team": info.get("team", -1),
                     "pseudo": num}
    shots = {}
    for t, d in tracks.items():
        s = shots.setdefault(d["shot"], {"f0": d["f0"], "f1": d["f1"], "tracks": []})
        s["f0"], s["f1"] = min(s["f0"], d["f0"]), max(s["f1"], d["f1"])
        s["tracks"].append(t)
    rp = Path(a.replays) if a.replays else run_dir.parent / "replays.json"
    ranges = json.loads(rp.read_text()).get("replay_ranges", []) if rp.exists() else []
    for s in shots.values():
        n = s["f1"] - s["f0"] + 1
        inside = sum(max(0, min(s["f1"], r1) - max(s["f0"], r0) + 1) for r0, r1 in ranges)
        s["replay"] = inside > n / 2
        s["size"] = size_class(float(np.median([tracks[t]["h_med"] for t in s["tracks"]])))
    return meta, fps, tracks, shots, (str(rp) if rp.exists() else None)


def shot_pairs(shots, fps, max_gap):
    order = sorted(shots, key=lambda k: shots[k]["f0"])
    for i, sa in enumerate(order):
        for sb in order[i + 1:]:
            gap = (shots[sb]["f0"] - shots[sa]["f1"]) / fps
            if gap > max_gap:
                break
            yield sa, sb, max(gap, 0.0)


def identities(tracks, labels):
    """track -> (team, số, nguồn) | None; tập track bị loại; số lần nhãn người gán khác số pseudo."""
    ident, dropped, disagree = {}, set(), []
    for t, d in tracks.items():
        lab = labels.get(str(t))
        if lab is not None:
            if lab["status"] == "not_player" or lab.get("excluded"):
                dropped.add(t)
                continue
            if lab["status"] == "number":
                ident[t] = (d["team"], int(lab["number"]), "human")
                if d["pseudo"] is not None and d["pseudo"] != int(lab["number"]):
                    disagree.append((t, d["pseudo"], int(lab["number"])))
                continue
        if d["pseudo"] is not None:                   # chưa gán, hoặc gán 'unknown'
            ident[t] = (d["team"], d["pseudo"], "pseudo")
    return ident, dropped, disagree


def eligible(d, a):
    return d["n_det"] >= a.min_det and d["h_med"] >= a.min_h


# --------------------------------------------------------------------------------------------------------- select
def select(a):
    run_dir = Path(a.run)
    _, fps, tracks, shots, _ = load_run(run_dir, a)
    ok = {t for t, d in tracks.items() if eligible(d, a)}
    partner = defaultdict(set)                        # shot -> các shot ghép được
    for sa, sb, _ in shot_pairs(shots, fps, a.max_gap):
        partner[sa].add(sb)
        partner[sb].add(sa)
    in_pair = set()
    for sa, sb, _ in shot_pairs(shots, fps, a.max_gap):
        key_b = defaultdict(list)
        for t in shots[sb]["tracks"]:
            if t in ok and tracks[t]["pseudo"] is not None:
                key_b[(tracks[t]["team"], tracks[t]["pseudo"])].append(t)
        for t in shots[sa]["tracks"]:
            if t in ok and tracks[t]["pseudo"] is not None and key_b.get((tracks[t]["team"], tracks[t]["pseudo"])):
                in_pair.add(t)
                in_pair.update(key_b[(tracks[t]["team"], tracks[t]["pseudo"])])
    with_partner = {t for t in ok if partner[tracks[t]["shot"]]}
    known = defaultdict(int)                          # (shot, đội) -> số track đã có danh tính pseudo
    for t in ok:
        if tracks[t]["pseudo"] is not None:
            known[(tracks[t]["shot"], tracks[t]["team"])] += 1

    def reach(t):                                     # gán được số cho t thì có thể sinh bao nhiêu cặp
        return sum(known[(s, tracks[t]["team"])] for s in partner[tracks[t]["shot"]])
    groups = {
        "pair_pseudo": sorted(in_pair),
        "big_no_number": sorted(t for t in with_partner if tracks[t]["pseudo"] is None and tracks[t]["size"] != "W"),
        "pseudo_other": sorted(t for t in with_partner if tracks[t]["pseudo"] is not None and t not in in_pair),
    }
    rng = random.Random(a.seed)
    picked = []
    for name, pool in groups.items():
        pool = list(pool)
        if name != "pair_pseudo":
            rng.shuffle(pool)
            pool.sort(key=reach, reverse=True)        # ưu tiên track có thể tạo cặp (sort ổn định: hoà -> ngẫu nhiên)
        for t in pool:
            if len(picked) >= a.n:
                break
            picked.append({"track_id": t, "stratum": name, "shot": tracks[t]["shot"], "size": tracks[t]["size"],
                           "reach": reach(t)})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(picked, indent=1))
    print(f"[select] {len(tracks)} track, {len(ok)} đủ dài/cao, {len(with_partner)} ở shot có shot ghép "
          f"(<= {a.max_gap:g} s) | ứng viên: { {k: len(v) for k, v in groups.items()} }")
    print(f"         chọn {len(picked)}: {dict(Counter(p['stratum'] for p in picked))}, "
          f"cỡ {dict(Counter(p['size'] for p in picked))}, "
          f"{sum(1 for p in picked if p['reach'] == 0)} track không thể tạo cặp với danh tính hiện có -> {out}")


# ---------------------------------------------------------------------------------------------------------- build
def build(a):
    run_dir = Path(a.run)
    meta, fps, tracks, shots, rp = load_run(run_dir, a)
    labels = json.loads(Path(a.labels).read_text()) if a.labels and Path(a.labels).exists() else {}
    ident, dropped, disagree = identities(tracks, labels)
    ok = {t for t, d in tracks.items() if eligible(d, a) and t not in dropped}

    cuts, n_pos, n_neg = [], Counter(), 0
    ids_seen = set()
    for sa, sb, gap in shot_pairs(shots, fps, a.max_gap):
        A = [t for t in shots[sa]["tracks"] if t in ok]
        B = [t for t in shots[sb]["tracks"] if t in ok]
        pos, neg = [], []
        for ta in A:
            for tb in B:
                ia, ib = ident.get(ta), ident.get(tb)
                if ia is None or ib is None or tracks[ta]["team"] != tracks[tb]["team"]:
                    continue
                src = "human" if ia[2] == ib[2] == "human" else ("pseudo" if ia[2] == ib[2] == "pseudo" else "mixed")
                if ia[1] == ib[1]:
                    pos.append([ta, tb, src])
                    n_pos[(tracks[ta]["size"] + ">" + tracks[tb]["size"], src)] += 1
                    ids_seen.add((sa, sb, ia[0], ia[1]))
                else:
                    neg.append([ta, tb])
        n_neg += len(neg)
        if pos or neg:
            cuts.append({"a": sa, "b": sb, "gap_s": round(gap, 2), "adjacent": sb == min(
                         (k for k in shots if shots[k]["f0"] > shots[sa]["f1"]), key=lambda k: shots[k]["f0"]),
                         "replay": shots[sa]["replay"] or shots[sb]["replay"], "pos": pos, "neg": neg})

    out = {"run": str(run_dir), "source": meta.get("source"), "fps": fps, "replays": rp,
           "params": {k: getattr(a, k) for k in ("max_gap", "num_w", "num_share", "min_det", "min_h")},
           "n_labels": len(labels), "label_disagree": disagree,
           "tracks": {str(t): {**d, "id": None if t not in ident else {"team": ident[t][0], "number": ident[t][1],
                                                                       "src": ident[t][2]},
                               "dropped": t in dropped} for t, d in tracks.items()},
           "shots": {str(k): {kk: v for kk, v in s.items() if kk != "tracks"} for k, s in shots.items()},
           "cuts": cuts}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))

    tot = sum(n_pos.values())
    print(f"[build] {len(labels)} nhãn người gán, {len(dropped)} track bị loại, "
          f"{sum(1 for v in ident.values() if v[2] == 'human')} danh tính human + "
          f"{sum(1 for v in ident.values() if v[2] == 'pseudo')} pseudo")
    if labels:
        checked = sum(1 for t in ident if ident[t][2] == "human" and tracks[t]["pseudo"] is not None)
        print(f"        pseudo bị nhãn người gán sửa: {len(disagree)}/{checked} {disagree[:10]}")
    print(f"        {len(cuts)} cặp shot có cặp track | {tot} cặp dương ({len(ids_seen)} cầu thủ x cặp shot), "
          f"{n_neg} cặp âm")
    by_type = defaultdict(Counter)
    for (ty, src), n in n_pos.items():
        by_type[ty][src] += n
    for ty in sorted(by_type, key=lambda k: -sum(by_type[k].values())):
        print(f"          {ty:6s} {sum(by_type[ty].values()):4d}  {dict(by_type[ty])}")
    print(f"        -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("select", "build"):
        p = sub.add_parser(name)
        p.add_argument("run", help="thư mục output của run.py (detections.csv có shot_id: cần --minimap hoặc --reset-on-cut)")
        p.add_argument("--out", required=True)
        p.add_argument("--max-gap", type=float, default=30.0, help="shot sau bắt đầu trong N giây sau shot trước")
        p.add_argument("--num-w", type=float, default=2.0, help="pseudo: phiếu của số thắng >= N")
        p.add_argument("--num-share", type=float, default=0.7, help="pseudo: số thắng chiếm >= tỉ lệ này")
        p.add_argument("--min-det", type=int, default=8, help="bỏ track ít hơn N detection")
        p.add_argument("--min-h", type=float, default=30, help="bỏ track có box trung vị thấp hơn N px")
        p.add_argument("--replays", help="replays.json (mặc định: <run>/../replays.json nếu có)")
        if name == "select":
            p.add_argument("--n", type=int, default=100, help="số track tối đa cần gán")
            p.add_argument("--seed", type=int, default=0)
        else:
            p.add_argument("--labels", help="labels.json của label_jerseys (không có -> chỉ dùng pseudo)")
    a = ap.parse_args()
    if not (Path(a.run) / "detections.csv").exists():
        sys.exit(f"Không thấy {a.run}/detections.csv")
    select(a) if a.cmd == "select" else build(a)


if __name__ == "__main__":
    main()
