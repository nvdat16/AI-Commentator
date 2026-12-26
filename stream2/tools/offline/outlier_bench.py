"""Lọc outlier trong track bằng re-ID trước khi bỏ phiếu số áo (bước 'Gaussian outlier removal' của Koshkina & Elder,
jersey-number-pipeline/gaussian_outliers.py) — đo offline trên output run.py, không chạy lại video.

    # 1) embedding mọi detection (player/goalkeeper) của các track có lần đọc số — cần GPU/MPS, 1 lần mỗi model
    python tools/offline/outlier_bench.py embed outputs/video1_hybrid/video1 --source ../video1.mp4 \
        --weights models/osnet_x1_0_soccernet_reid.pt --cache experiments/reid_outlier_2026-12-11/emb_video1.npz
    python tools/offline/outlier_bench.py embed outputs/gsr_valid --source dataset/SoccerNetGS/valid --det-every 3 \
        --weights models/osnet_x1_0_soccernet_reid.pt --cache experiments/reid_outlier_2026-12-11/emb_gsr.npz
    # 2) lọc + tách track + bỏ phiếu lại (CPU) -> <out>/detections.csv, chấm bằng score_jerseys.py / gsr_eval.py
    python tools/offline/outlier_bench.py apply outputs/video1_hybrid/video1 --cache ... --k 2 --mode pre --out /tmp/o

Lọc (mỗi track, hoặc mỗi đoạn sau split_track với --mode post): E = embedding chuẩn hoá L2 của các detection có
embedding; giữ = tất cả; lặp --rounds vòng: mu = trung bình E[giữ], d = ||E - mu||, giữ = d <= mean(d[giữ]) +
k·std(d[giữ]). Detection ngoài 'giữ' = outlier: lần đọc số ở frame đó bị bỏ trước khi bỏ phiếu. Track/đoạn có ít hơn
--min-n embedding thì không lọc. Code gốc ghi `th = threshold * std` nhưng lại so (d - mean(d)) <= threshold (3.5, đơn
vị thô) — với embedding chuẩn hoá L2 (d <= 2) điều kiện đó không bao giờ loại gì, nên ở đây dùng mean + k·std.

  --mode pre : lọc trên cả track rồi mới split_track (thứ tự của paper: lọc trước mọi bước).
  --mode post: split_track trên mọi lần đọc trước (đội / số), rồi lọc trong từng đoạn và bỏ phiếu lại đoạn đó.
  --blank    : thêm: frame outlier không nhận số của track (coi là người khác).
  --k 0      : không lọc (phải tái tạo đúng tools/offline/resplit.py).
  --oracle-gsr dataset/SoccerNetGS/valid : bộ lọc hoàn hảo theo danh tính GT (trần của phương pháp).

    # chẩn đoán trên GSR: crop bị loại có đúng là người khác không (cả track / trong từng đoạn sau khi tách)
    python tools/offline/outlier_bench.py purity dataset/SoccerNetGS/valid outputs/gsr_valid --cache ... \
        [--split-run outputs/gsr_valid_split]
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from pipeline.jersey.aggregator import TrackletVoter, is_valid_number, split_track  # noqa: E402

PERSON = {"player", "goalkeeper"}


def clip_dirs(run: Path):
    """Thư mục 1 clip (có detections.csv) hoặc thư mục chứa nhiều clip."""
    if (run / "detections.csv").exists():
        return [run]
    return sorted(p for p in run.iterdir() if (p / "detections.csv").exists())


def load_run(d: Path):
    with open(d / "detections.csv") as f:
        rows = list(csv.DictReader(f))
    reads = defaultdict(list)
    with open(d / "reads.csv") as f:
        for r in csv.DictReader(f):
            reads[int(r["track_id"])].append((int(r["frame"]), r["label"], float(r["prob"])))
    return rows, reads


# ---------------------------------------------------------------- embed
def cmd_embed(a):
    import cv2
    import torch
    from pipeline.players.reid import make_embedder
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    emb = make_embedder(a.weights, dev)
    run, store = Path(a.run), {}
    dirs = clip_dirs(run)
    for ci, d in enumerate(dirs):
        rows, reads = load_run(d)
        need = defaultdict(list)                                  # frame -> [(tid, box)]
        for r in rows:
            t, f = int(r["track_id"]), int(r["frame"])
            if r["class"] in PERSON and t in reads and f % a.det_every == 0:
                need[f].append((t, [float(r[c]) for c in ("x1", "y1", "x2", "y2")]))
        src = Path(a.source)
        if src.is_dir():
            src = src / d.name / "img1" if (src / d.name / "img1").is_dir() else src
        cap = cv2.VideoCapture(str(src)) if src.is_file() else None
        crops, keys, cur = [], [], -1
        for f in sorted(need):
            if cap is None:
                img = cv2.imread(str(src / f"{f + 1:06d}.jpg"))
            else:
                while cur < f - 1:
                    cap.grab()
                    cur += 1
                ok, img = cap.read()
                cur += 1
                if not ok:
                    break
            H, W = img.shape[:2]
            for t, (x1, y1, x2, y2) in need[f]:
                x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2))
                if x2 - x1 < 4 or y2 - y1 < 8:
                    continue
                crops.append(img[y1:y2, x1:x2])
                keys.append((f, t))
            if len(crops) >= 4096:                                # embed theo lô, không giữ hết ảnh crop trong RAM
                store.setdefault(d.name, []).append((np.array(keys, np.int32), emb(crops)))
                crops, keys = [], []
        if crops:
            store.setdefault(d.name, []).append((np.array(keys, np.int32), emb(crops)))
        n = sum(len(k) for k, _ in store.get(d.name, []))
        print(f"[{ci + 1}/{len(dirs)}] {d.name}: {len(reads)} track có lần đọc, {n} crop", flush=True)
    out = {}
    for name, parts in store.items():
        out[f"{name}/key"] = np.concatenate([k for k, _ in parts])
        out[f"{name}/emb"] = np.concatenate([e for _, e in parts])
    Path(a.cache).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.cache, **out)
    print("cache:", a.cache)


# ---------------------------------------------------------------- lọc
def gaussian_keep(E, k, rounds, min_n):
    """E (n, d) float32 -> mask giữ (True = cùng người với đa số)."""
    keep = np.ones(len(E), bool)
    if k <= 0 or len(E) < min_n:
        return keep
    for _ in range(rounds):
        mu = E[keep].mean(0)
        dist = np.linalg.norm(E - mu, axis=1)
        th = dist[keep].mean() + k * dist[keep].std()
        new = dist <= th
        if new.sum() < 2 or (new == keep).all():
            break
        keep = new
    return keep


def outliers_in(frames_emb, E, lo, hi, a):
    """Tập frame outlier trong [lo, hi] (frames_emb, E: embedding của track theo frame)."""
    m = (frames_emb >= lo) & (frames_emb <= hi)
    if not m.any():
        return set()
    keep = gaussian_keep(E[m], a.k, a.rounds, a.min_n)
    return set(frames_emb[m][~keep].tolist())


def vote(reads, voter_kw):
    v = TrackletVoter(**voter_kw)
    for _, label, prob in reads:
        v.add(0, label, prob)
    return v.best(0)


def cmd_apply(a):
    z = np.load(a.cache)
    run, out = Path(a.run), Path(a.out)
    voter_kw = dict(filter_threshold=config.FILTER_THRESHOLD, sum_threshold=config.SUM_THRESHOLD,
                    use_bias=config.USE_BIAS)
    tot = Counter()
    dirs = clip_dirs(run)
    for d in dirs:
        rows, reads = load_run(d)
        if any(r.get("player_id") for r in rows):
            raise SystemExit("lần chạy có --link -> không áp dụng")
        emb_of = defaultdict(dict)                                # tid -> frame -> vector
        if f"{d.name}/key" in z.files:
            K, E = z[f"{d.name}/key"], z[f"{d.name}/emb"].astype(np.float32)
            for (f, t), e in zip(K, E):
                emb_of[int(t)][int(f)] = e
        gid = gt_ids(rows, Path(a.oracle_gsr) / d.name) if a.oracle_gsr else None
        by_t, cls = defaultdict(list), defaultdict(Counter)
        for r in rows:
            by_t[int(r["track_id"])].append((int(r["frame"]), int(r["team"])))
            cls[int(r["track_id"])][r["class"]] += 1
        num_at, info = {}, {}
        for t, ft in by_t.items():
            ft.sort()
            frames, teams = [f for f, _ in ft], [k for _, k in ft]
            gk = cls[t].most_common(1)[0][0] == "goalkeeper"
            team_run = 0 if gk else config.SPLIT_TEAM_MIN_RUN
            rr = sorted(reads.get(t, []))
            fe = np.array(sorted(emb_of.get(t, {})), np.int64)
            Et = np.stack([emb_of[t][f] for f in fe]) if len(fe) else np.zeros((0, 1), np.float32)
            find = ((lambda lo, hi: oracle_outliers(t, frames, lo, hi, gid)) if gid is not None
                    else (lambda lo, hi: outliers_in(fe, Et, lo, hi, a)))
            if a.mode == "pre":
                bad = find(frames[0], frames[-1])
                kept = [x for x in rr if x[0] not in bad]
                segs = split_track(frames, teams, kept, voter_kw, team_run, config.SPLIT_NUMBER_SHARE,
                                   number_min_edit=config.SPLIT_NUMBER_MIN_EDIT)
                seg_bad = [bad] * len(segs)
            else:
                segs = split_track(frames, teams, rr, voter_kw, team_run, config.SPLIT_NUMBER_SHARE,
                                   number_min_edit=config.SPLIT_NUMBER_MIN_EDIT)
                new, seg_bad = [], []
                for lo, hi, _, _ in segs:
                    bad = find(lo, hi)
                    num, w = vote([x for x in rr if lo <= x[0] <= hi and x[0] not in bad], voter_kw)
                    new.append((lo, hi, num, w))
                    seg_bad.append(bad)
                segs = new
            # thống kê: lần đọc bị bỏ có khớp số cuối cùng của đoạn không
            for (lo, hi, num, _), bad in zip(segs, seg_bad):
                for f, label, prob in rr:
                    if lo <= f <= hi and f in bad and is_valid_number(label):
                        tot["read_dropped"] += 1
                        tot["read_dropped_agree" if int(label) == num else "read_dropped_other"] += 1
                tot["emb_outlier"] += sum(1 for f in bad if lo <= f <= hi)
            tot["read_total"] += len(rr)
            tot["emb_total"] += len(fe)
            for f in frames:
                s = next(i for i, x in enumerate(segs) if x[0] <= f <= x[1])
                n = segs[s][2]
                if a.blank and f in seg_bad[s]:
                    n = -1
                num_at[(f, t)] = n
            info[t] = segs
        changed = 0
        for r in rows:
            n = num_at.get((int(r["frame"]), int(r["track_id"])), int(r["jersey_number"]))
            changed += n != int(r["jersey_number"])
            r["jersey_number"], r["number_source"] = n, ("read" if n > 0 else "")
        tot["det_changed_vs_run"] += changed
        od = out if len(dirs) == 1 and d == run else out / d.name
        od.mkdir(parents=True, exist_ok=True)
        with open(od / "detections.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        with open(od / "splits.json", "w") as f:
            json.dump({"params": {k: v for k, v in vars(a).items() if k != "func"},
                       "tracks": {str(t): s for t, s in info.items() if len(s) > 1}}, f, indent=1)
    pd = 100 * tot["read_dropped"] / max(1, tot["read_total"])
    po = 100 * tot["emb_outlier"] / max(1, tot["emb_total"])
    print(f"k={a.k} mode={a.mode} blank={a.blank}: outlier {tot['emb_outlier']}/{tot['emb_total']} crop ({po:.1f}%), "
          f"bỏ {tot['read_dropped']}/{tot['read_total']} lần đọc ({pd:.1f}%: {tot['read_dropped_agree']} cùng số "
          f"của đoạn, {tot['read_dropped_other']} số khác) -> {out}")


def gt_ids(rows, gsr_clip: Path):
    """(frame, tid) -> (gt tid, đội GT): Hungarian IoU >= 0.5 giữa box player/goalkeeper và box GT cùng frame."""
    from scipy.optimize import linear_sum_assignment
    sys.path.insert(0, str(ROOT / "tools" / "score"))
    from gsr_eval import iou_matrix, load_gt
    gt, _ = load_gt(gsr_clip)
    boxes = defaultdict(list)
    for r in rows:
        if r["class"] in PERSON:
            boxes[int(r["frame"])].append((int(r["track_id"]), [float(r[c]) for c in ("x1", "y1", "x2", "y2")]))
    gid = {}
    for f, p in boxes.items():
        g = gt.get(f, [])
        if not g:
            continue
        m = iou_matrix([x["box"] for x in g], [b for _, b in p])
        for i, j in zip(*linear_sum_assignment(-m)):
            if m[i, j] >= 0.5:
                gid[(f, p[j][0])] = (g[i]["tid"], g[i]["team"])
    return gid


def oracle_outliers(t, frames, lo, hi, gid):
    """Bộ lọc 'hoàn hảo' (trần của phương pháp): frame trong [lo, hi] ghép với danh tính GT khác chủ đoạn."""
    ids = [(f, gid[(f, t)][0]) for f in frames if lo <= f <= hi and (f, t) in gid]
    if not ids:
        return set()
    owner = Counter(g for _, g in ids).most_common(1)[0][0]
    return {f for f, g in ids if g != owner}


def cmd_purity(a):
    """GSR: bộ lọc có bắt đúng crop của NGƯỜI KHÁC không. Mỗi detection có embedding được ghép với box GT cùng frame
    (Hungarian IoU >= 0.5) -> danh tính GT. Chủ của track/đoạn = danh tính GT chiếm đa số; detection 'lạ' = ghép
    với danh tính khác (chia cùng đội / khác đội theo đội GT). Không ghép được -> bỏ qua."""
    z = np.load(a.cache)
    ks = [float(x) for x in a.ks.split(",")]
    st = {k: Counter() for k in ks}
    base = Counter()
    for d in clip_dirs(Path(a.run)):
        if f"{d.name}/key" not in z.files:
            continue
        rows, reads = load_run(d)
        gid = gt_ids(rows, Path(a.gsr_dir) / d.name)
        sp = Path(a.split_run) / d.name / "splits.json" if a.split_run else None
        segs_of = ({int(t): [(s[0], s[1]) for s in v] for t, v in json.loads(sp.read_text())["tracks"].items()}
                   if sp and sp.exists() else {})
        K, E = z[f"{d.name}/key"], z[f"{d.name}/emb"].astype(np.float32)
        by_t = defaultdict(list)
        for i, (f, t) in enumerate(K):
            by_t[int(t)].append(i)
        read_at = {(f, t) for t, rr in reads.items() for f, _, _ in rr}
        for t, idx in by_t.items():
            idx = np.array(sorted(idx, key=lambda i: K[i][0]))
            fr = K[idx, 0]
            for lo, hi in segs_of.get(t, [(fr[0], fr[-1])]):
                sel = idx[(fr >= lo) & (fr <= hi)]
                if len(sel) == 0:
                    continue
                own = Counter(gid[(int(K[i][0]), t)][0] for i in sel if (int(K[i][0]), t) in gid)
                if not own:
                    continue
                owner = own.most_common(1)[0][0]
                owner_team = next(gid[(int(K[i][0]), t)][1] for i in sel
                                  if gid.get((int(K[i][0]), t), (None,))[0] == owner)
                lab = []
                for i in sel:
                    g = gid.get((int(K[i][0]), t))
                    lab.append(None if g is None else "own" if g[0] == owner else
                               "same" if g[1] == owner_team else "other")
                isread = [(int(K[i][0]), t) in read_at for i in sel]
                for l, rd in zip(lab, isread):
                    if l:
                        base[l] += 1
                        if rd:
                            base["r_" + l] += 1
                for k in ks:
                    keep = gaussian_keep(E[sel], k, a.rounds, a.min_n)
                    for l, kp, rd in zip(lab, keep, isread):
                        if l is None:
                            continue
                        for pre in ("", "r_") if rd else ("",):
                            st[k][f"{pre}{l}_{'keep' if kp else 'drop'}"] += 1
    n = base["own"] + base["same"] + base["other"]
    nr = base["r_own"] + base["r_same"] + base["r_other"]
    print(f"Detection có embedding ghép được GT: {n}; lạ {pct(base['same'] + base['other'], n)} "
          f"(cùng đội {base['same']}, khác đội {base['other']}). Trong đó có lần đọc: {nr}; lạ "
          f"{pct(base['r_same'] + base['r_other'], nr)} (cùng đội {base['r_same']}, khác đội {base['r_other']})\n")
    print("| k | bị loại | precision (loại đúng người lạ) | recall lạ cùng đội | recall lạ khác đội | "
          "lần đọc bị loại | precision trên lần đọc | recall lần đọc lạ |")
    print("|---|---|---|---|---|---|---|---|")
    for k in ks:
        s = st[k]
        drop = s["own_drop"] + s["same_drop"] + s["other_drop"]
        rdrop = s["r_own_drop"] + s["r_same_drop"] + s["r_other_drop"]
        print(f"| {k:g} | {pct(drop, n)} | {pct(s['same_drop'] + s['other_drop'], drop)} | "
              f"{pct(s['same_drop'], base['same'])} | {pct(s['other_drop'], base['other'])} | {pct(rdrop, nr)} | "
              f"{pct(s['r_same_drop'] + s['r_other_drop'], rdrop)} | "
              f"{pct(s['r_same_drop'] + s['r_other_drop'], base['r_same'] + base['r_other'])} |")


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "—"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    q = sub.add_parser("purity", help="GSR: precision / recall của bộ lọc so với danh tính GT")
    q.add_argument("gsr_dir")
    q.add_argument("run", help="lần chạy KHÔNG tách (outputs/gsr_valid)")
    q.add_argument("--cache", required=True)
    q.add_argument("--split-run", help="lần chạy đã tách (có splits.json) -> đo trong từng đoạn thay vì cả track")
    q.add_argument("--ks", default="1,1.5,2,2.5,3")
    q.add_argument("--rounds", type=int, default=3)
    q.add_argument("--min-n", type=int, default=8)
    q.set_defaults(func=cmd_purity)
    e = sub.add_parser("embed")
    e.add_argument("run")
    e.add_argument("--source", required=True, help="video, hoặc thư mục GSR (<clip>/img1)")
    e.add_argument("--weights", default=str(ROOT / "models" / "osnet_x1_0_soccernet_reid.pt"))
    e.add_argument("--det-every", type=int, default=1, help="chỉ embed frame %% N == 0 (keyframe khi chạy --phi N)")
    e.add_argument("--cache", required=True)
    e.set_defaults(func=cmd_embed)
    p = sub.add_parser("apply")
    p.add_argument("run")
    p.add_argument("--cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--k", type=float, default=2.0, help="ngưỡng mean + k·std khoảng cách tới tâm; 0 = không lọc")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--min-n", type=int, default=8, help="ít hơn N embedding thì không lọc")
    p.add_argument("--mode", choices=["pre", "post"], default="pre")
    p.add_argument("--blank", action="store_true", help="frame outlier không nhận số")
    p.add_argument("--oracle-gsr", help="thư mục GSR: dùng danh tính GT thay ReID (trần của phương pháp)")
    p.set_defaults(func=cmd_apply)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
