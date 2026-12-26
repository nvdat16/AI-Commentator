"""Chấm số áo của 1 hay nhiều lần chạy run.py so với nhãn thật từ tools/score/label_jerseys.py.

    python tools/score/score_jerseys.py eval/video1 outputs/video1_old/video1 outputs/video1_best/video1 \\
        outputs/video1_hybrid/video1 [--out experiments/<...>/score.json]

Đơn vị chấm = detection của track được gán nhãn trong lần chạy THAM CHIẾU (lần chạy dùng để prepare), trừ các khoảng
thời gian có crop bị đánh dấu "người khác". Với mỗi lần chạy cần chấm: tìm box cùng frame có IoU lớn nhất (>= --iou)
rồi so cột jersey_number của box đó với nhãn:
  đúng        = số trùng nhãn;
  sai         = có số nhưng khác nhãn;
  không số    = box khớp nhưng không có số;
  mất box     = không có box nào khớp (detector bỏ sót / box lệch).
  precision = đúng / (đúng + sai)       recall = đúng / tổng detection có nhãn số
Track nhãn "không phải cầu thủ": đếm detection bị gán số (gán nhầm). Track "không xác định": không chấm.
Mức track: số áo chiếm đa số trong các box khớp của track đó -> đúng / sai / không số.
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

PERSON = {"player", "goalkeeper"}
SIZE_BINS = [(0, 80, "<80px"), (80, 150, "80-150px"), (150, 10 ** 6, ">=150px")]


def load_run(run_dir):
    by_frame, by_track = defaultdict(list), defaultdict(list)
    with open(Path(run_dir) / "detections.csv") as f:
        for r in csv.DictReader(f):
            if r["class"] not in PERSON:
                continue
            d = {"frame": int(r["frame"]), "tid": int(r["track_id"]),
                 "box": tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2")),
                 "num": int(r["jersey_number"]), "src": r.get("number_source", "")}
            by_frame[d["frame"]].append(d)
            by_track[d["tid"]].append(d)
    for v in by_track.values():
        v.sort(key=lambda d: d["frame"])
    return by_frame, by_track


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def size_bin(box):
    h = box[3] - box[1]
    return next(name for lo, hi, name in SIZE_BINS if lo <= h < hi)


def eval_units(manifest, labels, ref_tracks):
    """-> list of (unit dict) từ track tham chiếu; bỏ các bin bị loại."""
    k = manifest["params"]["crops"]
    units = []
    for it in manifest["items"]:
        lab = labels.get(str(it["track_id"]))
        if not lab or lab["status"] == "unknown":
            continue
        dets = ref_tracks.get(it["track_id"], [])
        excl = set(lab.get("excluded", []))
        # cùng cách chia bin như label_jerseys.sample_frames: crop j đại diện cho bin j
        bins = ([dets[j * len(dets) // k:(j + 1) * len(dets) // k] for j in range(k)] if len(dets) >= k
                else [[d] for d in dets])
        for j, seg in enumerate(bins):
            if j in excl:
                continue
            for d in seg:
                units.append({"tid": it["track_id"], "frame": d["frame"], "box": d["box"], "status": lab["status"],
                              "number": lab.get("number"), "visible": lab.get("visible", True),
                              "stratum": it["stratum"], "size": size_bin(d["box"])})
    return units


def score_run(units, by_frame, iou_th):
    c = Counter()
    groups = defaultdict(Counter)            # (nhóm, giá trị) -> Counter
    track_votes = defaultdict(Counter)
    track_lab = {}
    np_tracks = defaultdict(Counter)
    errors = Counter()                        # (tid, nhãn, đoán) -> số detection
    for u in units:
        best, bi = None, iou_th
        for d in by_frame.get(u["frame"], ()):
            v = iou(u["box"], d["box"])
            if v >= bi:
                best, bi = d, v
        if u["status"] == "not_player":
            c["np_total"] += 1
            if best is not None and best["num"] >= 0:
                c["np_numbered"] += 1
                np_tracks[u["tid"]][best["num"]] += 1
            continue
        if best is None:
            res = "mất box"
        elif best["num"] < 0:
            res = "không số"
        elif best["num"] == u["number"]:
            res = "đúng"
        else:
            res = "sai"
            errors[(u["tid"], u["number"], best["num"])] += 1
        c[res] += 1
        c["total"] += 1
        for g in (("box", u["size"]), ("nhãn", "thấy số" if u["visible"] else "không thấy số"),
                  ("nhóm chọn", u["stratum"])):
            groups[g][res] += 1
            groups[g]["total"] += 1
        if best is not None and best["num"] >= 0:
            groups[("nguồn số", best["src"] or "?")][res] += 1
        track_lab[u["tid"]] = u["number"]
        if best is not None:
            track_votes[u["tid"]][best["num"]] += 1
    tr = Counter()
    for tid, lab in track_lab.items():
        votes = Counter({n: v for n, v in track_votes[tid].items() if n >= 0})
        if not votes:
            tr["không số"] += 1
        elif votes.most_common(1)[0][0] == lab:
            tr["đúng"] += 1
        else:
            tr["sai"] += 1
    return {"det": c, "groups": groups, "tracks": tr, "np_tracks": np_tracks, "errors": errors}


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "—"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_dir")
    ap.add_argument("runs", nargs="+", help="thư mục output run.py (có detections.csv)")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--errors", type=int, default=8, help="in N lỗi sai nặng nhất mỗi run")
    ap.add_argument("--out", help="ghi kết quả JSON")
    a = ap.parse_args()

    ed = Path(a.eval_dir)
    manifest = json.loads((ed / "manifest.json").read_text())
    lp = ed / "labels.json"
    labels = json.loads(lp.read_text()) if lp.exists() else {}
    ids = {str(it["track_id"]) for it in manifest["items"]}
    labels = {k: v for k, v in labels.items() if k in ids}
    st = Counter(v["status"] for v in labels.values())
    if not labels:
        sys.exit(f"Chưa có nhãn trong {lp}. Gán nhãn trước: python tools/score/label_jerseys.py serve {ed}")
    _, ref_tracks = load_run(manifest["run"])
    units = eval_units(manifest, labels, ref_tracks)
    n_num = sum(1 for u in units if u["status"] == "number")
    print(f"Nhãn: {len(labels)}/{len(manifest['items'])} track ({dict(st)}) -> {n_num} detection có nhãn số, "
          f"{len(units) - n_num} detection 'không phải cầu thủ' | tham chiếu {manifest['run']}\n")

    names, results = [], {}
    for r in a.runs:
        name = Path(r).parent.name if Path(r).name == Path(manifest["video"]).stem else Path(r).name
        names.append(name)
        by_frame, _ = load_run(r)
        results[name] = score_run(units, by_frame, a.iou)

    print("| Lần chạy | Precision | Recall | Đúng | Sai | Không số | Mất box | Track đúng / sai / không số | "
          "Gán số cho không-phải-cầu-thủ |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in names:
        c, t = results[n]["det"], results[n]["tracks"]
        print(f"| {n} | **{pct(c['đúng'], c['đúng'] + c['sai'])}** | **{pct(c['đúng'], c['total'])}** | {c['đúng']} | "
              f"{c['sai']} | {c['không số']} | {c['mất box']} | {t['đúng']} / {t['sai']} / {t['không số']} | "
              f"{pct(c['np_numbered'], c['np_total'])} ({c['np_numbered']}/{c['np_total']}) |")

    keys = sorted({g for n in names for g in results[n]["groups"]}, key=lambda g: (g[0], g[1]))
    print("\nTheo nhóm (precision / recall, n = số detection):\n")
    print("| Nhóm | " + " | ".join(names) + " |")
    print("|---|" + "---|" * len(names))
    for g in keys:
        cells = []
        for n in names:
            c = results[n]["groups"].get(g, Counter())
            if g[0] == "nguồn số":
                cells.append(f"đúng {c['đúng']} / sai {c['sai']}")
            else:
                cells.append(f"{pct(c['đúng'], c['đúng'] + c['sai'])} / {pct(c['đúng'], c['total'])} (n={c['total']})")
        print(f"| {g[0]}: {g[1]} | " + " | ".join(cells) + " |")

    for n in names:
        errs = results[n]["errors"].most_common(a.errors)
        if errs:
            print(f"\n{n}: lỗi sai nhiều nhất (track tham chiếu: nhãn -> đọc thành, số detection): "
                  + ", ".join(f"t{t}: {l}->{p} ({k})" for (t, l, p), k in errs))
        np_ = results[n]["np_tracks"]
        if np_:
            print(f"{n}: gán số cho không-phải-cầu-thủ: "
                  + ", ".join(f"t{t}: {dict(v)}" for t, v in sorted(np_.items())))

    if a.out:
        out = {"eval_dir": str(ed), "labels": len(labels), "label_status": dict(st), "iou": a.iou, "runs": {}}
        for n in names:
            res = results[n]
            out["runs"][n] = {"det": dict(res["det"]), "tracks": dict(res["tracks"]),
                              "groups": {f"{g[0]}: {g[1]}": dict(c) for g, c in res["groups"].items()},
                              "errors": [{"track": t, "label": l, "pred": p, "n": k}
                                         for (t, l, p), k in res["errors"].most_common()]}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
