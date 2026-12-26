"""Đo offline Tầng 3 (Global Identity Memory + ReID): tracklet CHƯA có số có nhận đúng số nhờ so với gallery không?

    # 1) embedding (cache, cần GPU/MPS) — 1 lần cho mỗi model
    python tools/offline/gallery_bench.py embed dataset/SoccerNetGS/valid outputs/gsr_valid_split \
        --weights models/osnet_x1_0_soccernet_reid.pt --cache experiments/gallery_2026-12-11/emb_snreid.npz
    # 2) chấm (CPU, nhanh); --cluster = phương án B

    python tools/offline/gallery_bench.py score dataset/SoccerNetGS/valid outputs/gsr_valid_split \
        --cache experiments/gallery_2026-12-11/emb_snreid.npz [--causal] [--cluster] [--write out_dir ...]
    # 3) video có cắt cảnh, không GT: giấu số nhãn giả rồi phân cụm lại
    python tools/offline/gallery_bench.py embed - outputs/v2_m00-20 --weights ... --cache emb_v2.npz
    python tools/offline/gallery_bench.py hidden outputs/v2_m00-20 --cache emb_v2.npz
    # 4) output của run.py --gallery: thử ngưỡng thấp hơn không cần chạy lại (0 = baseline cùng lần chạy)
    python tools/offline/gallery_bench.py retheta outputs/gsr_valid_gallery --theta 0.1 --out outputs/gsr_valid_gallery_t0.1

Tracklet = 1 track của run.py, tách theo splits.json (tools/offline/resplit.py / run.py --split-tracks) nếu có.
Memory (mỗi clip) = khoá (đội pipeline, số pipeline) -> mọi tracklet pipeline đã gán số đó (Tầng 1; số có thể sai
như thật). Query = tracklet player/goalkeeper pipeline CHƯA gán số. Cổng cứng trước ReID:
  - cùng đội (-1 chỉ khớp -1);
  - cannot-link (--gate): tracklet của khoá xuất hiện cùng frame với query (> --tol frame) -> không phải người đó;
    'key' bỏ cả khoá, 'member' chỉ bỏ tracklet đó (khoá có thể lẫn tracklet đọc nhầm số / track trùng).
Khoảng cách query -> khoá (cosine, embedding tracklet = trung bình chuẩn hoá của <= --k crop ở keyframe):
  proto = tới trung bình mọi crop của khoá;  nn = tracklet gần nhất của khoá.
Nhận khoá gần nhất khi (d2 - d1) >= margin (d2 = vô cùng nếu chỉ còn 1 khoá), d1 <= --max-dist, và (open-set,
--imp-margin) d(impostor gần nhất) - d1 >= imp_margin. Impostor của khoá = tracklet chưa có số cùng đội có mặt
cùng lúc với 1 thành viên của khoá (chắc chắn là người khác) và không cùng lúc với query: query gần impostor hơn
gần khoá -> nhiều khả năng là cầu thủ chưa từng đọc được số -> từ chối.
Đáp án: tracklet khớp box GT (Hungarian IoU >= 0.5 theo frame, đa số) -> số áo + đội GT. Khoá đúng = cùng số và
đội pipeline ánh xạ (đa số theo clip) sang cùng đội GT. Query có GT jersey=null không chấm được (đếm riêng).
--causal: memory chỉ gồm tracklet kết thúc trước khi query kết thúc (như chạy online, gán khi query đóng).
--cluster: phương án B — phân cụm agglomerative có ràng buộc mọi tracklet của đội (xem cluster_clip); cầu thủ chưa
từng đọc được số tự thành cụm riêng thay vì bị ép vào khoá gần nhất.
--write: ghi <out>/<clip>/detections.csv với số gán thêm (number_source='gallery') để chấm bằng tools/score/gsr_eval.py
(luật gallery hiện tại, hoặc phân cụm nếu có --cluster --theta).
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "score"))
from gsr_eval import iou_matrix, load_gt  # noqa: E402
from pipeline.players.gallery import merge_sequence  # noqa: E402

MARGINS = [0.0, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3]
IMP_MARGINS = [None, 0.0, 0.05, 0.1]
THETAS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
FAR_PX = 100


# ---------------------------------------------------------------- dữ liệu
def load_tracklets(run_dir: Path):
    """-> list tracklet {key=(track, đoạn), frames, boxes, cls, team, num, h, shot, reads=[(frame, số, prob)]}."""
    rows = defaultdict(list)                                    # tid -> [(frame, box, cls, team, num, shot)]
    with open(run_dir / "detections.csv") as f:
        for r in csv.DictReader(f):
            if r["class"] == "ball":
                continue
            rows[int(r["track_id"])].append((int(r["frame"]), tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2")),
                                             r["class"], int(r["team"]), int(r["jersey_number"]),
                                             int(r["shot_id"] or 0)))
    reads = defaultdict(list)
    if (run_dir / "reads.csv").exists():
        with open(run_dir / "reads.csv") as f:
            for r in csv.DictReader(f):
                reads[int(r["track_id"])].append((int(r["frame"]), int(r["label"]), float(r["prob"])))
    sp, tj = run_dir / "splits.json", run_dir / "tracks.json"
    if sp.exists():                                             # tools/offline/resplit.py
        splits = {k: [(a, b) for a, b, *_ in v] for k, v in json.loads(sp.read_text())["tracks"].items()}
    elif tj.exists():                                           # run.py --split-tracks
        splits = {k: [(a, b) for a, b, *_ in v["segments"]]
                  for k, v in json.loads(tj.read_text())["tracks"].items() if v.get("segments")}
    else:
        splits = {}
    out = []
    for tid in sorted(rows):
        dets = sorted(rows[tid])
        ranges = splits.get(str(tid), [(dets[0][0], dets[-1][0])])
        for k, (s0, s1) in enumerate(ranges):
            d = [x for x in dets if s0 <= x[0] <= s1]
            if not d:
                continue
            boxes = np.array([x[1] for x in d])
            out.append({"key": (tid, k), "frames": np.array([x[0] for x in d]), "boxes": boxes,
                        "cls": Counter(x[2] for x in d).most_common(1)[0][0],
                        "team": Counter(x[3] for x in d).most_common(1)[0][0],
                        "num": Counter(x[4] for x in d).most_common(1)[0][0],
                        "shot": Counter(x[5] for x in d).most_common(1)[0][0],
                        "h": float(np.median(boxes[:, 3] - boxes[:, 1])),
                        "reads": [x for x in reads.get(tid, ()) if s0 <= x[0] <= s1]})
    return out


def match_gt(tls, gt_by_frame, iou_th=0.5):
    """-> gt_of[i] = (gt tid, độ thuần) hoặc None; info[gt tid] = (số | None, đội GT, vai trò)."""
    pred = defaultdict(list)
    for i, t in enumerate(tls):
        for f, b in zip(t["frames"], t["boxes"]):
            pred[int(f)].append((i, b))
    votes = [Counter() for _ in tls]
    info = {}
    for f, g in gt_by_frame.items():
        for x in g:
            info[x["tid"]] = (x["num"], x["team"], x["role"])
        p = pred.get(f)
        if not p or not g:
            continue
        m = iou_matrix([x["box"] for x in g], [b for _, b in p])
        for r, c in zip(*linear_sum_assignment(-m)):
            if m[r, c] >= iou_th:
                votes[p[c][0]][g[r]["tid"]] += 1
    gt_of = []
    for i, v in enumerate(votes):
        if not v:
            gt_of.append(None)
            continue
        tid, n = v.most_common(1)[0]
        gt_of.append((tid, n / len(tls[i]["frames"])))
    return gt_of, info


def sample_frames(t, k, det_every):
    """<= k frame trải đều, ưu tiên keyframe (detector chạy thật, box tốt hơn box flow)."""
    idx = np.nonzero(t["frames"] % det_every == 0)[0]
    if len(idx) == 0:
        idx = np.arange(len(t["frames"]))
    if len(idx) > k:
        idx = idx[np.linspace(0, len(idx) - 1, k).round().astype(int)]
    return idx


# ---------------------------------------------------------------- embed
def cmd_embed(a):
    import cv2
    import torch
    from pipeline.players.reid import make_embedder
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    emb = make_embedder(a.weights, dev)
    run = Path(a.run)
    clips = a.clips or sorted(p.name for p in run.iterdir() if (p / "detections.csv").exists())
    store = {}
    for ci, c in enumerate(clips):
        tls = load_tracklets(run / c)
        src = json.loads((Path(a.raw_run or run) / c / "tracks.json").read_text())["source"] \
            if (Path(a.raw_run or run) / c / "tracks.json").exists() else str(Path(a.gsr_dir) / c / "img1")
        src = Path(src) if Path(src).is_absolute() else ROOT / src
        need = defaultdict(list)                                # frame -> [(tracklet, box)]
        for i, t in enumerate(tls):
            if t["cls"] == "referee":
                continue
            for j in sample_frames(t, a.k, a.det_every):
                need[int(t["frames"][j])].append((i, t["boxes"][j]))
        crops, owner = [], []
        cap = cv2.VideoCapture(str(src)) if src.is_file() else None
        cur = -1
        for f in sorted(need):
            if cap is None:
                img = cv2.imread(str(src / f"{f + 1:06d}.jpg"))
            else:                                               # video: đọc tuần tự, grab bỏ qua frame không cần
                while cur < f - 1:
                    cap.grab()
                    cur += 1
                ok, img = cap.read()
                cur += 1
                if not ok:
                    break
            H, W = img.shape[:2]
            for i, (x1, y1, x2, y2) in need[f]:
                x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2))
                if x2 - x1 < 4 or y2 - y1 < 8:
                    continue
                crops.append(img[y1:y2, x1:x2])
                owner.append(tls[i]["key"])
        e = emb(crops)
        store[f"{c}/emb"] = e
        store[f"{c}/owner"] = np.array(owner, np.int32).reshape(-1, 2)
        print(f"[{ci + 1}/{len(clips)}] {c}: {len(tls)} tracklet, {len(crops)} crop", flush=True)
    Path(a.cache).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.cache, **store)
    print("cache:", a.cache)


# ---------------------------------------------------------------- score
def norm(v):
    return v / max(np.linalg.norm(v), 1e-9)


def overlaps(tls):
    """ov[i, j] = số frame tracklet i và j cùng có mặt."""
    n = len(tls)
    ov = np.zeros((n, n), np.int32)
    lo = np.array([t["frames"][0] for t in tls])
    hi = np.array([t["frames"][-1] for t in tls])
    I, J = np.nonzero((lo[:, None] <= hi[None, :]) & (lo[None, :] <= hi[:, None]))
    for i, j in zip(I, J):
        if i < j:
            ov[i, j] = ov[j, i] = len(np.intersect1d(tls[i]["frames"], tls[j]["frames"], assume_unique=True))
    return ov


def gsr_truth(tls, gt_of, info):
    """-> truth(i) = (số GT | None, đội pipeline khớp đội GT?) cho tracklet i (GSR)."""
    tm = defaultdict(Counter)
    for t, g in zip(tls, gt_of):
        if g and t["team"] >= 0 and info[g[0]][1]:
            tm[t["team"]][info[g[0]][1]] += len(t["frames"])
    teammap = {p: c.most_common(1)[0][0] for p, c in tm.items()}

    def truth(i):
        g = gt_of[i]
        if g is None:
            return None, False
        return info[g[0]][0], tls[i]["team"] < 0 or teammap.get(tls[i]["team"]) == info[g[0]][1]
    return truth


def clip_records(tls, gt_of, info, E, O, causal, gate, tol):
    """1 record mỗi query: đáp án + khoá ứng viên sau cổng, khoảng cách proto/nn và tới impostor gần nhất.
    gate: 'none' | 'key' (1 thành viên chồng frame > tol -> bỏ cả khoá) | 'member' (chỉ bỏ thành viên đó).
    Impostor của khoá k = tracklet CHƯA có số, cùng đội, chồng frame (> tol) với 1 thành viên của k (=> chắc chắn
    không phải người k) và không chồng với query (=> có thể là chính người của query)."""
    feats = defaultdict(list)
    for e, (tid, k) in zip(E.astype(np.float32), O):
        feats[(int(tid), int(k))].append(e)
    tmean = {key: norm(np.mean(v, 0)) for key, v in feats.items()}
    ov = overlaps(tls)
    # ánh xạ đội pipeline -> đội GT (đa số theo số detection)
    tm = defaultdict(Counter)
    for t, g in zip(tls, gt_of):
        if g and t["team"] >= 0 and info[g[0]][1]:
            tm[t["team"]][info[g[0]][1]] += len(t["frames"])
    teammap = {p: c.most_common(1)[0][0] for p, c in tm.items()}

    keys = defaultdict(list)
    for i, t in enumerate(tls):
        if t["num"] >= 0 and t["cls"] != "referee" and t["key"] in tmean:
            keys[(t["team"], t["num"])].append(i)
    anon = [i for i, t in enumerate(tls) if t["num"] < 0 and t["cls"] != "referee" and t["key"] in tmean]

    def key_ok(key, g):
        num, side = info[g[0]][0], info[g[0]][1]
        return key[1] == num and (key[0] < 0 or teammap.get(key[0]) == side)

    recs = []
    for q in anon:
        t = tls[q]
        g = gt_of[q]
        gnum = None if g is None else info[g[0]][0]
        r = {"tkey": t["key"], "h": t["h"], "n": len(t["frames"]), "gt": gnum,
             "cands": [], "truth_in_mem": False, "truth_gated": False}
        qe = tmean[t["key"]]
        qend = t["frames"][-1]
        for key, mem in keys.items():
            if key[0] != t["team"]:
                continue
            if causal:
                mem = [m for m in mem if tls[m]["frames"][-1] < qend]
            if not mem:
                continue
            ok = gnum is not None and key_ok(key, g)
            r["truth_in_mem"] |= ok
            if gate == "key" and any(ov[q, m] > tol for m in mem):
                r["truth_gated"] |= ok
                continue
            if gate == "member":
                mem = [m for m in mem if ov[q, m] <= tol]
                if not mem:
                    r["truth_gated"] |= ok
                    continue
            allf = np.concatenate([feats[tls[m]["key"]] for m in mem])
            imp = [a for a in anon if a != q and tls[a]["team"] == t["team"] and ov[q, a] <= tol
                   and (not causal or tls[a]["frames"][0] <= qend) and any(ov[a, m] > tol for m in mem)]
            r["cands"].append({"key": key, "ok": ok,
                               "proto": 1 - float(qe @ norm(allf.mean(0))),
                               "nn": min(1 - float(qe @ tmean[tls[m]["key"]]) for m in mem),
                               "imp": min((1 - float(qe @ tmean[tls[a]["key"]]) for a in imp), default=np.inf)})
        recs.append(r)
    return recs


def decide(cands, metric, margin, max_dist=9.0, imp_margin=None):
    """Khoá gần nhất nếu: cách khoá thứ 2 >= margin, d1 <= max_dist, và (imp_margin) gần hơn impostor ít nhất
    imp_margin. Không qua -> None ('đội X, chưa rõ số')."""
    if not cands:
        return None
    s = sorted(cands, key=lambda c: c[metric])
    d1 = s[0][metric]
    d2 = s[1][metric] if len(s) > 1 else np.inf
    if d2 - d1 < margin or d1 > max_dist:
        return None
    if imp_margin is not None and s[0]["imp"] - d1 < imp_margin:
        return None
    return s[0]


def summarise(recs, sel=lambda r: True, **rule):
    c = Counter()
    for r in recs:
        if not sel(r):
            continue
        p = decide(r["cands"], **rule)
        if r["gt"] is None:
            c["null_q"] += 1
            c["null_assigned"] += p is not None
            continue
        c["q"] += 1
        if p is None:
            c["reject"] += 1
        elif p["ok"]:
            c["right"] += 1
        else:
            c["wrong"] += 1
            c["wrong_truth_absent"] += not any(x["ok"] for x in r["cands"])
    return c

# ---------------------------------------------------------------- phân cụm (phương án B)
def cluster_clip(tls, E, O, tol, truth, queries=None):
    """Phân cụm agglomerative (average linkage, cosine trên embedding tracklet) MỌI tracklet player/goalkeeper
    trong từng đội pipeline. Khởi đầu: tracklet cùng (đội, số) gộp sẵn (Tầng 1). Không gộp 2 cụm khi: có 2 tracklet
    chồng frame > tol (cannot-link) hoặc 2 cụm mang số khác nhau (D = vô cùng, Lance-Williams giữ vô cùng).
    Ghi chuỗi gộp + khoảng cách (đơn điệu tăng) -> ngưỡng theta = phát lại các lần gộp có khoảng cách < theta.
    truth(i) -> (số đáp án | None, đội đúng?). queries: tập tracklet được chấm (mặc định: mọi tracklet chưa có số).
    -> 1 record mỗi query."""
    feats = defaultdict(list)
    for e, (tid, k) in zip(E.astype(np.float32), O):
        feats[(int(tid), int(k))].append(e)
    tmean = {key: norm(np.mean(v, 0)) for key, v in feats.items()}
    ov = overlaps(tls)
    recs = []
    for team in sorted({t["team"] for t in tls}):
        idx = [i for i, t in enumerate(tls) if t["team"] == team and t["cls"] != "referee" and t["key"] in tmean]
        if not idx:
            continue
        groups = defaultdict(list)
        for k, i in enumerate(idx):
            groups[("n", tls[i]["num"]) if tls[i]["num"] >= 0 else ("t", i)].append(k)
        G = list(groups.values())
        C = [[idx[k] for k in g] for g in G]
        num = [tls[c[0]]["num"] for c in C]
        X = np.stack([tmean[tls[i]["key"]] for i in idx])
        merges = merge_sequence(X, G, num, ov[np.ix_(idx, idx)] > tol)
        init_num = list(num)
        shots = [set(tls[i]["shot"] for i in c) for c in C]
        for k, c in enumerate(C):
            if init_num[k] >= 0:
                continue
            q = c[0]
            if queries is not None and q not in queries:
                continue
            gnum, team_ok = truth(q)
            recs.append({"tkey": tls[q]["key"], "h": tls[q]["h"], "gt": gnum, "team_ok": team_ok, "start": k,
                         "shot": tls[q]["shot"], "init_num": init_num, "shots": shots, "merges": merges})
    return recs


def cluster_number(rec, theta, with_shot=False):
    """Số của cụm chứa query sau khi phát lại các lần gộp có khoảng cách < theta (union-find nhỏ).
    with_shot: trả thêm True nếu cụm số đó có tracklet ở CÙNG shot với query (không cần qua cắt cảnh)."""
    par = list(range(len(rec["init_num"])))

    def root(x):
        while par[x] != x:
            x = par[x]
        return x
    for d, a, b in rec["merges"]:
        if d >= theta:
            break
        par[root(b)] = root(a)
    r = root(rec["start"])
    ks = [k for k in range(len(par)) if rec["init_num"][k] >= 0 and root(k) == r]
    n = rec["init_num"][ks[0]] if len(ks) == 1 else -1
    if not with_shot:
        return n
    return n, any(rec["shot"] in rec["shots"][k] for k in ks)


def summarise_cluster(recs, theta, sel=lambda r: True):
    c = Counter()
    for r in recs:
        if not sel(r):
            continue
        n = cluster_number(r, theta)
        if r["gt"] is None:
            c["null_q"] += 1
            c["null_assigned"] += n >= 0
            continue
        c["q"] += 1
        if n < 0:
            c["reject"] += 1
        elif n == r["gt"] and r["team_ok"]:
            c["right"] += 1
        else:
            c["wrong"] += 1
    return c



def confident(t, min_votes=2, min_share=0.7):
    """Số pipeline của tracklet được nhiều lần đọc ủng hộ (dùng làm nhãn giả khi không có GT)."""
    if t["num"] < 0 or not t["reads"]:
        return False
    k = sum(lb == t["num"] for _, lb, _ in t["reads"])
    return k >= min_votes and k / len(t["reads"]) >= min_share


def cmd_hidden(a):
    """Không có GT (video broadcast có cắt cảnh): giấu số của --hide phần tracklet đọc số CHẮC (nhãn giả), phân cụm
    lại, xem có lấy lại đúng số không. Tách theo: cụm số có tracklet CÙNG shot với query hay chỉ ở shot KHÁC (= nối
    qua cắt cảnh). Chỉ đo được P và phủ trên cầu thủ đọc được số (thiên về cầu thủ gần / quay lưng); không đo được
    lỗi gán số cho người chưa từng đọc được (P* ở GSR)."""
    run = Path(a.run)
    Z = np.load(a.cache)
    clips = a.clips or sorted({k.split("/")[0] for k in Z.files})
    for c in clips:
        tls0 = load_tracklets(run / c)
        E, O = Z[f"{c}/emb"], Z[f"{c}/owner"]
        has = {(int(t), int(k)) for t, k in O}
        conf = [i for i, t in enumerate(tls0) if t["cls"] != "referee" and confident(t) and t["key"] in has]
        n_num = sum(t["num"] >= 0 and t["cls"] != "referee" for t in tls0)
        print(f"{c}: {len(tls0)} tracklet, {n_num} có số, {len(conf)} số chắc (>= 2 phiếu, >= 70%), "
              f"{len({t['shot'] for t in tls0})} shot | giấu {a.hide:.0%} x seed {a.seeds}")
        res = defaultdict(Counter)
        for seed in a.seeds:
            rng = np.random.default_rng(seed)
            H = set(rng.choice(conf, int(len(conf) * a.hide), replace=False).tolist())
            tls = [dict(t, num=-1) if i in H else t for i, t in enumerate(tls0)]
            recs = cluster_clip(tls, E, O, a.tol, lambda i: (tls0[i]["num"], True), queries=H)
            for th in a.thetas:
                for r in recs:
                    n, same = cluster_number(r, th, with_shot=True)
                    far = "xa" if r["h"] < FAR_PX else "gần"
                    res[th]["q"] += 1
                    res[th][far + "_q"] += 1
                    if n < 0:
                        continue
                    ok = "right" if n == r["gt"] else "wrong"
                    for k in (ok, f"{ok}_{'same' if same else 'xcut'}", f"{far}_{ok}"):
                        res[th][k] += 1
        print("| theta | P / phủ (đúng:sai) | cùng shot đúng:sai | chỉ shot khác đúng:sai (P) | xa <100px | gần |")
        print("|---|---|---|---|---|---|")
        for th in a.thetas:
            r = res[th]
            acc = r["right"] + r["wrong"]
            xc = r["right_xcut"] + r["wrong_xcut"]
            print(f"| {th} | {pct(r['right'], acc)} / {pct(acc, r['q'])} ({r['right']}:{r['wrong']}) | "
                  f"{r['right_same']}:{r['wrong_same']} | {r['right_xcut']}:{r['wrong_xcut']} ({pct(r['right_xcut'], xc)}) | "
                  + " | ".join(f"{pct(r[f'{z}_right'], r[f'{z}_right'] + r[f'{z}_wrong'])} / "
                               f"{pct(r[f'{z}_right'] + r[f'{z}_wrong'], r[f'{z}_q'])} (n={r[f'{z}_q']})"
                               for z in ("xa", "gần")) + " |")


def cmd_retheta(a):
    """Output run.py --gallery (tracks.json 'gallery' có dist của từng lần gán) -> bản chỉ giữ các gán có dist < theta
    (theta 0 = bỏ hết = baseline của chính lần chạy đó). Ghi <out>/<clip>/detections.csv để chấm bằng gsr_eval."""
    run, out = Path(a.run), Path(a.out)
    clips = [p for p in sorted(run.iterdir()) if (p / "tracks.json").exists()] if not (run / "tracks.json").exists() \
        else [run]
    n = Counter()
    for c in clips:
        g = json.loads((c / "tracks.json").read_text()).get("gallery") or {"assignments": []}
        drop = defaultdict(list)                                 # track -> [(first, last)] bỏ
        for x in g["assignments"]:
            if x["dist"] >= a.theta:
                drop[x["track"]].append((x["first_frame"], x["last_frame"]))
            n["kept" if x["dist"] < a.theta else "dropped"] += 1
        dst = out / c.name if len(clips) > 1 or c != run else out
        dst.mkdir(parents=True, exist_ok=True)
        with open(c / "detections.csv") as fi, open(dst / "detections.csv", "w", newline="") as fo:
            rd = csv.DictReader(fi)
            w = csv.DictWriter(fo, fieldnames=rd.fieldnames)
            w.writeheader()
            for r in rd:
                if r["number_source"] == "gallery" and any(s0 <= int(r["frame"]) <= s1
                                                            for s0, s1 in drop.get(int(r["track_id"]), ())):
                    r["jersey_number"], r["number_source"] = -1, ""
                w.writerow(r)
    print(f"{out}: giữ {n['kept']} / bỏ {n['dropped']} lần gán gallery (theta {a.theta})")


def pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "—"


def cell(s):
    """P = đúng/(đúng+sai) trên query có số GT; P* tính thêm lần gán cho query GT null / không khớp GT là sai."""
    acc = s["right"] + s["wrong"]
    return (f"{pct(s['right'], acc)} · P* {pct(s['right'], acc + s['null_assigned'])} / {pct(acc, s['q'])} "
            f"({s['right']}:{s['wrong']}:{s['null_assigned']})")


def cmd_score(a):
    run, gsr = Path(a.run), Path(a.gsr_dir)
    Z = np.load(a.cache)
    clips = a.clips or sorted({k.split("/")[0] for k in Z.files})
    allrecs, per_clip = [], {}
    for c in clips:
        tls = load_tracklets(run / c)
        gt_of, info = match_gt(tls, load_gt(gsr / c)[0])
        recs = clip_records(tls, gt_of, info, Z[f"{c}/emb"], Z[f"{c}/owner"], a.causal, a.gate, a.tol)
        allrecs += recs
        per_clip[c] = (tls, recs)

    scored = [r for r in allrecs if r["gt"] is not None]
    print(f"{len(clips)} clip | query (tracklet chưa có số, có embedding): {len(allrecs)} | có số GT: {len(scored)} "
          f"| GT null / không khớp GT: {len(allrecs) - len(scored)} | causal={a.causal} gate={a.gate} tol={a.tol}")
    tin = sum(r["truth_in_mem"] for r in scored)
    tg = sum(r["truth_gated"] for r in scored)
    tc = sum(any(x["ok"] for x in r["cands"]) for r in scored)
    nc = [len(r["cands"]) for r in scored if r["cands"]]
    print(f"  đáp án có trong memory: {tin} ({pct(tin, len(scored))}) | cổng loại nhầm: {tg} "
          f"| đáp án còn trong ứng viên: {tc} ({pct(tc, len(scored))}) | không còn ứng viên: "
          f"{sum(not r['cands'] for r in scored)} | ứng viên TB: {np.mean(nc):.2f}")
    rk = [r for r in scored if any(x["ok"] for x in r["cands"])]
    print("  rank-1 khi đáp án còn trong ứng viên: " + ", ".join(
        f"{m} {pct(sum(min(r['cands'], key=lambda x: x[m])['ok'] for r in rk), len(rk))}" for m in ("proto", "nn"))
        + f" (n={len(rk)}) | đoán bừa {pct(sum(1 / len(r['cands']) for r in rk), len(rk))}")
    s1 = summarise(allrecs, metric="proto", margin=np.inf)
    print(f"  chỉ dùng cổng (nhận khi còn đúng 1 khoá, không ReID): {cell(s1)}")

    print(f"\nÔ = P (đúng / nhận, query có số GT) · P* (tính cả gán cho query GT null) / phủ (nhận / {len(scored)}) "
          f"(đúng:sai:gán-cho-GT-null). "
          f"Hàng = biên impostor (— = không dùng).")
    for metric in ("proto", "nn"):
        print(f"\n### {metric}")
        print("| impostor | " + " | ".join(f"m={m}" for m in MARGINS) + " |")
        print("|---|" + "---|" * len(MARGINS))
        for im in IMP_MARGINS:
            print(f"| {'—' if im is None else im} | " + " | ".join(
                cell(summarise(allrecs, metric=metric, margin=m, imp_margin=im)) for m in MARGINS) + " |")
    rule = dict(metric=a.metric, margin=a.margin, max_dist=a.max_dist, imp_margin=a.imp_margin)
    print(f"\nLuật chọn {rule}:")
    for name, sel in (("tất cả", lambda r: True), ("xa <100px", lambda r: r["h"] < FAR_PX),
                      ("gần >=100px", lambda r: r["h"] >= FAR_PX)):
        s = summarise(allrecs, sel=sel, **rule)
        print(f"  {name}: {cell(s)} | sai khi đáp án vắng khỏi ứng viên: {s['wrong_truth_absent']} "
              f"| gán số cho query GT null: {s['null_assigned']}/{s['null_q']}")
    if a.cluster:
        crecs, cassign = [], defaultdict(dict)
        for c in clips:
            tls, _ = per_clip[c]
            gt_of, info = match_gt(tls, load_gt(gsr / c)[0])
            cr = cluster_clip(tls, Z[f"{c}/emb"], Z[f"{c}/owner"], a.tol, gsr_truth(tls, gt_of, info))
            crecs += cr
            if a.theta is not None:
                for r in cr:
                    nn_ = cluster_number(r, a.theta)
                    if nn_ >= 0:
                        cassign[c][r["tkey"]] = nn_
        print(f"\n### Phân cụm có ràng buộc (average linkage), {len(crecs)} query. Ô như trên.")
        print("| theta | tất cả | xa <100px | gần >=100px |")
        print("|---|---|---|---|")
        for th in a.thetas:
            print(f"| {th} | " + " | ".join(cell(summarise_cluster(crecs, th, sel)) for sel in
                                           (lambda r: True, lambda r: r["h"] < FAR_PX, lambda r: r["h"] >= FAR_PX)) + " |")
        if a.write and a.theta is not None:
            write_runs(a, per_clip, cassign, f"phân cụm theta {a.theta}")
    if a.json:
        Path(a.json).write_text(json.dumps({"args": vars(a), "records": allrecs}, default=str))
    if a.write and a.theta is None:
        assign = defaultdict(dict)
        for c, (_, recs) in per_clip.items():
            for r in recs:
                p = decide(r["cands"], **rule)
                if p is not None:
                    assign[c][r["tkey"]] = p["key"][1]
        write_runs(a, per_clip, assign, f"gallery {rule}")


def write_runs(a, per_clip, assign, desc):
    """assign: {clip: {tracklet key: số}} -> <out>/<clip>/detections.csv với number_source='gallery'."""
    out = Path(a.write)
    n = Counter()
    for c, (tls, _) in per_clip.items():
        seg_num = {}
        for t in tls:
            if t["key"] in assign.get(c, {}):
                for f in t["frames"].tolist():
                    seg_num[(t["key"][0], f)] = assign[c][t["key"]]
        (out / c).mkdir(parents=True, exist_ok=True)
        with open(Path(a.run) / c / "detections.csv") as fi, open(out / c / "detections.csv", "w", newline="") as fo:
            rd = csv.DictReader(fi)
            w = csv.DictWriter(fo, fieldnames=rd.fieldnames)
            w.writeheader()
            for r in rd:
                k = (int(r["track_id"]), int(r["frame"]))
                if r["class"] != "ball" and int(r["jersey_number"]) < 0 and k in seg_num:
                    r["jersey_number"], r["number_source"] = seg_num[k], "gallery"
                    n["det"] += 1
                w.writerow(r)
        n["tracklet"] += len(assign.get(c, {}))
    print(f"\nghi {out}: gán thêm {n['tracklet']} tracklet / {n['det']} detection ({desc})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("embed", "score", "hidden"):
        p = sub.add_parser(name)
        if name != "hidden":
            p.add_argument("gsr_dir", help="thư mục GSR (embed từ video: '-', không dùng)")
        p.add_argument("run", help="output run.py (<clip>/detections.csv [+ splits.json | tracks.json segments])")
        p.add_argument("--cache", required=True)
        p.add_argument("--clips", nargs="*", default=None, help="chỉ các clip này")
        p.add_argument("--thetas", type=float, nargs="+", default=THETAS, help="ngưỡng phân cụm để quét")
        p.add_argument("--tol", type=int, default=10, help="chồng frame <= N không tính (track cũ chạy flow vài frame)")
    e = sub.choices["embed"]
    e.add_argument("--weights", required=True)
    e.add_argument("--raw-run", help="run gốc có tracks.json (nguồn ảnh); mặc định = run")
    e.add_argument("--k", type=int, default=10, help="số crop mỗi tracklet")
    e.add_argument("--det-every", type=int, default=3, help="phi của run (keyframe = frame %% phi == 0)")
    s = sub.choices["score"]
    s.add_argument("--causal", action="store_true")
    s.add_argument("--gate", choices=["none", "key", "member"], default="member", help="cổng cannot-link")
    s.add_argument("--imp-margin", type=float, default=None, help="cần gần khoá hơn impostor ít nhất N")
    s.add_argument("--metric", choices=["proto", "nn"], default="proto")
    s.add_argument("--margin", type=float, default=0.1)
    s.add_argument("--max-dist", type=float, default=9.0)
    s.add_argument("--cluster", action="store_true", help="thêm phương án B: phân cụm có ràng buộc")
    s.add_argument("--theta", type=float, default=None, help="(--cluster --write) ghi số theo phân cụm ở ngưỡng này")
    s.add_argument("--json", help="ghi record từng query")
    s.add_argument("--write", help="ghi detections.csv đã gán số gallery (để chạy gsr_eval)")
    rt = sub.add_parser("retheta", help="giữ gán gallery của run.py --gallery có dist < theta (0 = baseline)")
    rt.add_argument("run", help="output run.py --gallery (thư mục 1 video hoặc thư mục chứa nhiều clip)")
    rt.add_argument("--theta", type=float, required=True)
    rt.add_argument("--out", required=True)
    h = sub.choices["hidden"]
    h.add_argument("--hide", type=float, default=0.3, help="tỉ lệ tracklet số chắc bị giấu số mỗi seed")
    h.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    {"embed": cmd_embed, "score": cmd_score, "hidden": cmd_hidden, "retheta": cmd_retheta}[a.cmd](a)


if __name__ == "__main__":
    main()
