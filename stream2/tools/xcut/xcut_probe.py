"""Re-ID có nhận ra cùng cầu thủ QUA CẮT CẢNH không? Đo trên tập cặp của tools/xcut/xcut_pairs.py build.

    python tools/xcut/xcut_probe.py eval/xcut/v2_m05-08/pairs.json eval/xcut/v2_m10-15/pairs.json \
        --weights models/osnet_x1_0_sportsmot_deepeiou.pt models/osnet_x1_0_soccernet_reid.pt models/osnet_ain_x1_0_msmt17.pt

Với mỗi cặp shot (A, B) và mỗi track q ở A có ít nhất 1 track cùng danh tính ở B (và ngược lại, q ở B, gallery ở A):
  query   = embedding trung bình --frames frame CUỐI của q (q ở A) hoặc ĐẦU (q ở B), tức sát chỗ cắt như khi nối thật;
  gallery = mọi track CÙNG ĐỘI ở shot kia, mỗi track lấy --frames frame sát chỗ cắt.
Đo trên gallery chỉ gồm track ĐÃ CÓ danh tính (dương + âm; track chưa biết bị bỏ vì có thể chính là người đó):
  rank-1       = track gần nhất là cùng người;
  ngẫu nhiên   = rank-1 kỳ vọng nếu đoán bừa (số dương / cỡ gallery) — để so;
  cho qua đúng = cùng người gần hơn mọi người khác ít nhất --margin (khoảng cách cosine);
  cho qua sai  = một người khác gần hơn mọi track còn lại ít nhất --margin.
Thêm '(full)': rank-1 khi gallery gồm cả track chưa biết; top-1 rơi vào track chưa biết được đếm riêng.
--down: thu nhỏ crop to về cỡ box trung vị của gallery trước khi tính embedding (cảnh cận -> cỡ cảnh rộng).
Cỡ: CU >= 250 px, M >= 120 px, W < 120 px (chiều cao box trung vị của track).
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load_boxes(run_dir, wanted):
    boxes = defaultdict(list)                        # track -> [(frame, box)]
    with open(Path(run_dir) / "detections.csv") as f:
        for r in csv.DictReader(f):
            t = int(r["track_id"])
            if t in wanted:
                boxes[t].append((int(r["frame"]), [int(float(r[k])) for k in ("x1", "y1", "x2", "y2")]))
    for v in boxes.values():
        v.sort()
    return boxes


def edge_frames(dets, k, at_end):
    """k detection sát chỗ cắt (cuối track nếu at_end, đầu track nếu không)."""
    return dets[-k:] if at_end else dets[:k]


def build_queries(P):
    """[(query track, query ở A?, gallery tracks, positives)] cho 1 file pairs."""
    T = P["tracks"]
    shots = defaultdict(list)
    for t, d in T.items():
        if not d["dropped"] and d["n_det"] >= P["params"]["min_det"] and d["h_med"] >= P["params"]["min_h"]:
            shots[d["shot"]].append(int(t))
    out = []
    for c in P["cuts"]:
        if not c["pos"]:
            continue
        for q_in_a, (sq, sg) in ((True, (c["a"], c["b"])), (False, (c["b"], c["a"]))):
            for q in {p[0] if q_in_a else p[1] for p in c["pos"]}:
                team = T[str(q)]["team"]
                gal = [g for g in shots[sg] if T[str(g)]["team"] == team]
                qid = T[str(q)]["id"]
                pos = {g for g in gal if T[str(g)]["id"] and T[str(g)]["id"]["number"] == qid["number"]}
                if pos:
                    out.append({"q": q, "q_in_a": q_in_a, "gal": gal, "pos": pos, "cut": (c["a"], c["b"]),
                                "replay": c["replay"], "gap": c["gap_s"]})
    return out


def crops_for(video, need):
    """need: frame -> [(key, box, target_h | None)] -> key -> list crop."""
    out = defaultdict(list)
    cap = cv2.VideoCapture(str(video))
    last, f = max(need), 0
    while f <= last:
        if f in need:
            ok, img = cap.read()
            if not ok:
                break
            H, W = img.shape[:2]
            for key, (x1, y1, x2, y2), th in need[f]:
                c = img[max(y1, 0):min(y2, H), max(x1, 0):min(x2, W)]
                if c.size == 0:
                    continue
                if th and c.shape[0] > th:          # thu nhỏ về cỡ gallery (mất chi tiết như ở cảnh rộng)
                    s = th / c.shape[0]
                    c = cv2.resize(c, (max(1, round(c.shape[1] * s)), int(th)), interpolation=cv2.INTER_AREA)
                out[key].append(c)
        elif not cap.grab():
            break
        f += 1
    cap.release()
    return out


def size_class(h):
    return "CU" if h >= 250 else ("M" if h >= 120 else "W")


def evaluate(items, emb, T, margin):
    rows = []
    for it in items:
        qe = emb.get(("q", it["idx"]))
        if qe is None:
            continue
        d = {}
        for g in it["gal"]:
            ge = emb.get(("g", it["idx"], g))
            if ge is not None:
                d[g] = 1 - float(qe @ ge)
        known = {g: v for g, v in d.items() if T[str(g)]["id"]}
        pos = [g for g in known if g in it["pos"]]
        if not pos or len(known) < 2:
            continue                                  # không có đối thủ đã biết -> không đo được
        order = sorted(known, key=known.get)
        best_pos = min(known[g] for g in pos)
        best_neg = min((v for g, v in known.items() if g not in it["pos"]), default=None)
        top_full = min(d, key=d.get)
        rows.append({
            "type": f"{T[str(it['q'])]['size']}>{T[str(next(iter(pos)))]['size']}",
            "r1": order[0] in it["pos"], "chance": len(pos) / len(known), "n_gal": len(known),
            "pass_ok": best_neg is None or best_pos + margin < best_neg,
            "pass_bad": best_neg is not None and best_neg + margin < best_pos and
                        all(best_neg + margin < v for g, v in known.items() if g not in it["pos"] and v != best_neg),
            "r1_full": top_full in it["pos"], "top_unknown": not T[str(top_full)]["id"],
            "player": (it["cut"], T[str(it["q"])]["team"], T[str(it["q"])]["id"]["number"])})
    return rows


def summarize(rows, title):
    def line(name, rs):
        n = len(rs)
        if not n:
            return
        m = lambda k: 100 * sum(r[k] for r in rs) / n  # noqa: E731
        print(f"  {name:8s} {n:4d} {len({r['player'] for r in rs}):5d} {np.mean([r['n_gal'] for r in rs]):5.1f} "
              f"{m('r1'):6.1f} {100 * np.mean([r['chance'] for r in rs]):6.1f} {m('pass_ok'):6.1f} {m('pass_bad'):6.1f}"
              f" {m('r1_full'):6.1f} {m('top_unknown'):6.1f}")
    print(f"\n== {title}")
    print("  loại     query  ctx  |gal|  rank1  ngẫu nhiên  qua✓  qua✗  rank1(full) top=chưa biết")
    line("tất cả", rows)
    groups = defaultdict(list)
    for r in rows:
        groups[r["type"]].append(r)
        groups["CU/M>W" if r["type"] in ("CU>W", "M>W") else "khác"].append(r)
    for k in sorted(groups, key=lambda k: -len(groups[k])):
        line(k, groups[k])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", nargs="+", help="pairs.json của tools/xcut/xcut_pairs.py build")
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--frames", type=int, default=10, help="số frame sát chỗ cắt dùng cho mỗi track")
    ap.add_argument("--margin", type=float, default=0.06)
    ap.add_argument("--video", nargs="*", help="video tương ứng từng file pairs (mặc định: source trong pairs.json)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", help="ghi kết quả chi tiết")
    a = ap.parse_args()

    from pipeline.common.device import pick_device
    from pipeline.players.reid import make_embedder
    dev = pick_device(a.device) if a.device else pick_device()
    models = [(Path(w).stem, make_embedder(w, dev)) for w in a.weights]

    results = {}
    all_rows = {(m, v): [] for m, _ in models for v in ("gốc", "thu nhỏ")}
    for i, pf in enumerate(a.pairs):
        P = json.loads(Path(pf).read_text())
        T = P["tracks"]
        video = Path(a.video[i]) if a.video else ROOT / P["source"]
        items = build_queries(P)
        for k, it in enumerate(items):
            it["idx"] = k
        wanted = {it["q"] for it in items} | {g for it in items for g in it["gal"]}
        boxes = load_boxes(P["run"], wanted)
        for variant in ("gốc", "thu nhỏ"):
            need = defaultdict(list)
            for it in items:
                gal_h = float(np.median([T[str(g)]["h_med"] for g in it["gal"]])) if variant == "thu nhỏ" else None
                for fr, b in edge_frames(boxes[it["q"]], a.frames, it["q_in_a"]):
                    need[fr].append((("q", it["idx"]), b, gal_h))
                for g in it["gal"]:
                    for fr, b in edge_frames(boxes[g], a.frames, not it["q_in_a"]):
                        need[fr].append((("g", it["idx"], g), b, None))
            crops = crops_for(video, need)
            for name, m in models:
                emb = {}
                for key, cs in crops.items():
                    if len(cs) >= 2:
                        e = m(cs).astype(np.float32).mean(0)
                        emb[key] = e / (np.linalg.norm(e) + 1e-9)
                rows = evaluate(items, emb, T, a.margin)
                all_rows[(name, variant)] += rows
                summarize(rows, f"{Path(pf).parent.name} | {name} | crop {variant}")
    for (name, variant), rows in all_rows.items():
        summarize(rows, f"GỘP | {name} | crop {variant}")
        results[f"{name}|{variant}"] = rows
    if a.json:
        Path(a.json).write_text(json.dumps(results, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
