"""Chỗ đứt của track ĐÃ CÓ số áo mà không được nối: chọn cặp ứng viên, dựng ảnh để gán nhãn, chấm bộ nối.

Ứng viên (luật đơn giản, chưa phải ground truth): chuỗi B chưa có số bắt đầu giữa shot (>= 5 frame sau đầu shot);
track A có số, cùng shot, cùng đội, kết thúc trong vòng --max-gap giây trước B; điểm chân đầu B cách điểm chân cuối A
< 3 lần chiều cao box A (toạ độ ảnh, không bù camera). Mỗi B lấy A gần nhất.

    python tools/offline/break_pairs.py select outputs/<run>/<video> --out experiments/<...>/pairs --n 50
    python tools/offline/break_pairs.py sheet  experiments/<...>/pairs --video <video gốc>
    python tools/offline/break_pairs.py serve  experiments/<...>/pairs --port 8766    # gán nhãn: cùng người / khác / không rõ
    python tools/offline/break_pairs.py score  experiments/<...>/pairs <run hoặc relink output> [...]

score: với cặp đã gán nhãn -> bộ nối có đưa B vào đúng cầu thủ của A không (B mang player_id của A); với mọi ứng
viên -> bao nhiêu chuỗi B giờ có số, và có số của A hay số khác.
"""
import argparse
import csv
import json
import os
import random
import threading
import time
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np


# --------------------------------------------------------------------------------------------------------- load
def load(run):
    tr, shot_rng, pid_dets = defaultdict(list), {}, Counter()
    with open(Path(run) / "detections.csv") as f:
        for r in csv.DictReader(f):
            if r["class"] == "referee" or r["player_id"] == "":     # "" = linker coi là trọng tài (vai sau chia đội)
                continue
            fr, s = int(r["frame"]), int(r["shot_id"])
            lo, hi = shot_rng.get(s, (fr, fr))
            shot_rng[s] = (min(lo, fr), max(hi, fr))
            pid_dets[r["player_id"]] += 1
            box = tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2"))
            xm = float(r["x_m"]) if r.get("x_m") else np.nan
            ym = float(r["y_m"]) if r.get("y_m") else np.nan
            tr[int(r["track_id"])].append((fr, s, int(r["team"]), r["player_id"], box, xm, ym))
    T = {}
    for t, L in tr.items():
        L.sort(key=lambda x: x[0])
        T[t] = dict(f0=L[0][0], f1=L[-1][0], shot=Counter(x[1] for x in L).most_common(1)[0][0],
                    team=Counter(x[2] for x in L).most_common(1)[0][0],
                    pid=Counter(x[3] for x in L).most_common(1)[0][0], dets=L)
    return T, shot_rng, pid_dets


def foot(box):
    return (box[0] + box[2]) / 2, box[3], box[3] - box[1]


def candidates(run, fps, max_gap=10.0, max_dist=3.0):
    T, shot_rng, pid_dets = load(run)
    chain_first = {}
    for t, a in sorted(T.items(), key=lambda kv: kv[1]["f0"]):
        if a["pid"].startswith("c") and a["pid"] not in chain_first:
            chain_first[a["pid"]] = t
    numbered = [t for t, a in T.items() if not a["pid"].startswith("c")]
    out = []
    for tb in chain_first.values():
        b = T[tb]
        if b["f0"] - shot_rng[b["shot"]][0] < 5:
            continue
        xb, yb, hb = foot(b["dets"][0][4])
        best = None
        for ta in numbered:
            a = T[ta]
            if a["shot"] != b["shot"] or not (b["f0"] - max_gap * fps <= a["f1"] < b["f0"]):
                continue
            if b["team"] >= 0 and a["team"] >= 0 and a["team"] != b["team"]:
                continue
            xa, ya, ha = foot(a["dets"][-1][4])
            dimg = float(np.hypot(xb - xa, yb - ya) / max(ha, 1))
            if dimg < max_dist and (best is None or dimg < best["dimg"]):
                la, fb0 = a["dets"][-1], b["dets"][0]
                best = dict(a=ta, b=tb, pid_a=a["pid"], pid_b=b["pid"], team=a["team"], shot=a["shot"],
                            a_f1=a["f1"], b_f0=b["f0"], gap_s=round((b["f0"] - a["f1"]) / fps, 2),
                            dimg=round(dimg, 2), h_b=round(hb), dets_b=pid_dets[b["pid"]],
                            dist_m=None if np.isnan(la[5]) or np.isnan(fb0[5]) else
                            round(float(np.hypot(fb0[5] - la[5], fb0[6] - la[6])), 1))
        if best:
            out.append(best)
    return out, T


def stratum(c):
    return ("pos" if c["dist_m"] is not None else "nopos") + ("_gap<=3" if c["gap_s"] <= 3 else "_gap>3")


# --------------------------------------------------------------------------------------------------------- select
def select(a):
    run = Path(a.run)
    meta = json.loads((run / "tracks.json").read_text())
    fps = meta.get("fps", 25.0)
    cands, T = candidates(run, fps, a.max_gap)
    cands = [c for c in cands if c["dets_b"] >= a.min_dets]
    by = defaultdict(list)
    for c in cands:
        by[stratum(c)].append(c)
    rng = random.Random(a.seed)
    k = len(by)
    pick = []
    for s, L in sorted(by.items()):                      # chia đều theo nhóm (có vị trí? / khoảng trống)
        rng.shuffle(L)
        pick += L[: max(a.n // k, 1)]
    rest = [c for c in cands if c not in pick]
    rng.shuffle(rest)
    pick += rest[: a.n - len(pick)]
    pick.sort(key=lambda c: c["b_f0"])
    for i, c in enumerate(pick):
        c["id"] = i
        c["stratum"] = stratum(c)
        # crop: 4 detection cuối của A (trải trên ~2 s cuối) và 4 đầu của B
        da = [x for x in T[c["a"]]["dets"] if x[0] >= c["a_f1"] - 2 * fps]
        db = [x for x in T[c["b"]]["dets"] if x[0] <= c["b_f0"] + 2 * fps]
        pickn = lambda L: [L[int(j)] for j in np.linspace(0, len(L) - 1, min(4, len(L)))]  # noqa: E731
        c["crops_a"] = [(x[0], x[4]) for x in pickn(da)]
        c["crops_b"] = [(x[0], x[4]) for x in pickn(db)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = meta.get("source", "")
    (out / "manifest.json").write_text(json.dumps({"run": str(run), "fps": fps, "source": src, "n_candidates": len(cands),
                                                   "strata": {s: len(L) for s, L in by.items()}, "items": pick},
                                                  indent=1))
    (out / "candidates.json").write_text(json.dumps(cands, indent=1))
    print(f"{len(cands)} ứng viên ({dict(Counter(stratum(c) for c in cands))}) -> chọn {len(pick)} "
          f"({dict(Counter(c['stratum'] for c in pick))}) -> {out}")


def from_links(a):
    """Mẫu các lần nối thật của 1 relink (links.json, lọc theo decision) -> cùng định dạng manifest để sheet / serve."""
    base, rl = Path(a.base), Path(a.relink)
    meta = json.loads((base / "tracks.json").read_text())
    fps = meta.get("fps", 25.0)
    T, _, _ = load(base)
    links = [l for l in json.loads((rl / "links.json").read_text()) if l.get("decision") in a.decision]
    random.Random(a.seed).shuffle(links)
    items = []
    for l in links:
        ta, tb, fa, fb = l["from_track"], l["to_track"], l["from_frame"], l["to_frame"]
        if ta not in T or tb not in T:
            continue
        da = [x for x in T[ta]["dets"] if fa - 2 * fps <= x[0] <= fa]
        db = [x for x in T[tb]["dets"] if fb <= x[0] <= fb + 2 * fps]
        if not da or not db:
            continue
        pickn = lambda L: [L[int(j)] for j in np.linspace(0, len(L) - 1, min(4, len(L)))]  # noqa: E731
        xa, ya, ha = foot(da[-1][4])
        xb, yb, _ = foot(db[0][4])
        items.append(dict(id=len(items), a=ta, b=tb, pid_a=T[ta]["pid"], pid_b=T[tb]["pid"], team=T[ta]["team"],
                          shot=T[ta]["shot"], a_f1=da[-1][0], b_f0=db[0][0], gap_s=l["gap_s"],
                          dimg=round(float(np.hypot(xb - xa, yb - ya) / max(ha, 1)), 2), h_b=round(foot(db[0][4])[2]),
                          dets_b=len(T[tb]["dets"]), dist_m=l.get("dist_m"), stratum=l.get("decision"),
                          crops_a=[(x[0], x[4]) for x in pickn(da)], crops_b=[(x[0], x[4]) for x in pickn(db)]))
        if len(items) >= a.n:
            break
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps({"run": str(base), "relink": str(rl), "fps": fps,
                                                   "source": meta.get("source", ""), "items": items}, indent=1))
    (out / "candidates.json").write_text("[]")
    print(f"{len(links)} lần nối {a.decision} -> mẫu {len(items)} -> {out}")


# --------------------------------------------------------------------------------------------------------- sheet
def crop(im, box, h=180, margin=0.15):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    X1, Y1 = int(max(x1 - margin * bw, 0)), int(max(y1 - margin * bh, 0))
    X2, Y2 = int(min(x2 + margin * bw, im.shape[1])), int(min(y2 + margin * bh, im.shape[0]))
    c = im[Y1:Y2, X1:X2]
    if c.size == 0:
        return np.zeros((h, h // 2, 3), np.uint8)
    return cv2.resize(c, (max(int(c.shape[1] * h / c.shape[0]), 1), h), interpolation=cv2.INTER_CUBIC)


def context(im, box, color, label, w=640):
    im = im.copy()
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(im, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), color, 3)
    s = w / im.shape[1]
    im = cv2.resize(im, (w, int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
    cv2.putText(im, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(im, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return im


def hstack(ims, h, pad=6):
    ims = [cv2.resize(i, (int(i.shape[1] * h / i.shape[0]), h)) for i in ims]
    bar = np.full((h, pad, 3), 40, np.uint8)
    out = []
    for i in ims:
        out += [i, bar]
    return np.hstack(out[:-1])


def sheet(a):
    d = Path(a.dir)
    m = json.loads((d / "manifest.json").read_text())
    video = a.video or m["source"]
    need = defaultdict(list)                              # frame -> [(item, kind, box)]
    for c in m["items"]:
        need[c["a_f1"]].append(c)
        need[c["b_f0"]].append(c)
        for f, _ in c["crops_a"] + c["crops_b"]:
            need[f].append(c)
    frames = {}
    cap = cv2.VideoCapture(video)
    last = max(need)
    for f in range(last + 1):                             # đọc tuần tự (seek mkv không chính xác)
        ok, im = cap.read()
        if not ok:
            break
        if f in need:
            frames[f] = im
    (d / "img").mkdir(exist_ok=True)
    YA, YB = (0, 230, 255), (255, 160, 0)
    for c in m["items"]:
        la = [b for f, b in c["crops_a"] if f == c["a_f1"]] or [c["crops_a"][-1][1]]
        lb = [b for f, b in c["crops_b"] if f == c["b_f0"]] or [c["crops_b"][0][1]]
        top = hstack([context(frames[c["a_f1"]], la[0], YA, f"A {c['pid_a']}  f{c['a_f1']} (cuoi)"),
                      context(frames[c["b_f0"]], lb[0], YB, f"B ?  f{c['b_f0']} (dau)  +{c['gap_s']}s")], 360)
        crops = [crop(frames[f], b) for f, b in c["crops_a"]] + [np.full((180, 30, 3), 255, np.uint8)] + \
                [crop(frames[f], b) for f, b in c["crops_b"]]
        bot = hstack(crops, 180)
        # vùng quanh điểm cuối A (cùng toạ độ ảnh ở cả 2 frame) -> xem vị trí so với đồng đội khi cầu thủ ở xa
        x1, y1, x2, y2 = la[0]
        cx, cy, h = (x1 + x2) / 2, (y1 + y2) / 2, max(y2 - y1, 20)
        R = (cx - 5 * h, cy - 2.5 * h, cx + 5 * h, cy + 2.5 * h)
        zoom = []
        for f, b, col in ((c["a_f1"], la[0], YA), (c["b_f0"], lb[0], YB)):
            im = frames[f].copy()
            cv2.rectangle(im, (int(b[0]) - 2, int(b[1]) - 2), (int(b[2]) + 2, int(b[3]) + 2), col, 2)
            zoom.append(crop(im, R, h=240, margin=0))
        mid = hstack(zoom, 240)
        W = max(top.shape[1], mid.shape[1], bot.shape[1])
        padw = lambda im: np.hstack([im, np.full((im.shape[0], W - im.shape[1], 3), 25, np.uint8)])  # noqa: E731
        cv2.imwrite(str(d / "img" / f"{c['id']:03d}.jpg"), np.vstack([padw(top), padw(mid), padw(bot)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{len(m['items'])} ảnh -> {d / 'img'}  | tiếp: python tools/offline/break_pairs.py serve {d}")


# --------------------------------------------------------------------------------------------------------- serve
PAGE = """<!doctype html><meta charset=utf-8><title>Gán nhãn chỗ đứt track</title>
<style>body{font:14px sans-serif;background:#111;color:#eee;margin:0;padding:12px}
img{max-width:100%;border:1px solid #333}.bar{position:sticky;top:0;background:#111;padding:8px 0;z-index:2}
button{font-size:16px;padding:8px 16px;margin-right:8px;border-radius:6px;border:0;cursor:pointer}
.y{background:#2e7d32;color:#fff}.n{background:#c62828;color:#fff}.u{background:#666;color:#fff}
.sel{outline:3px solid #fff}.meta{color:#aaa;margin:6px 0}</style>
<div class=bar><b id=pos></b> &nbsp; <span id=done></span> &nbsp;
<button class=y onclick="lab('same')">1 · Cùng người</button><button class=n onclick="lab('diff')">2 · Khác người</button>
<button class=u onclick="lab('unsure')">3 · Không rõ</button>
<button onclick="go(-1)">← trước</button><button onclick="go(1)">sau →</button>
<button onclick="next()">chưa gán tiếp theo</button></div>
<div class=meta id=meta></div><img id=im>
<p class=meta>Trên: frame cuối của A (khung vàng) | frame đầu của B (khung xanh). Giữa: phóng to cùng 1 vùng ảnh quanh A ở 2 frame đó. Dưới: 4 crop cuối của A | 4 crop đầu
của B. Câu hỏi: B có phải cùng cầu thủ với A không (áo, tóc, giày, tất, vị trí so với đồng đội)?
Phím: 1/2/3 gán, ←/→ chuyển.</p>
<script>
let D,i=0;
async function load(){D=await (await fetch('/api/data')).json();show()}
function show(){const c=D.items[i],l=D.labels[c.id];
document.getElementById('im').src='/img/'+String(c.id).padStart(3,'0')+'.jpg';
document.getElementById('pos').textContent=`Cặp ${i+1}/${D.items.length}`;
document.getElementById('done').textContent=`đã gán ${Object.keys(D.labels).length}`+(l?` · cặp này: ${l.label}`:'');
document.getElementById('meta').textContent=`A track ${c.a} (${c.pid_a}) → B track ${c.b}; khoảng trống ${c.gap_s}s; `+
`cách ${c.dimg} lần chiều cao người`+(c.dist_m!=null?`, ${c.dist_m} m trên sân`:', không có vị trí trên sân')+`; B dài ${c.dets_b} det`;
document.querySelectorAll('button').forEach(b=>b.classList.remove('sel'));
if(l)document.querySelector('.'+{same:'y',diff:'n',unsure:'u'}[l.label]).classList.add('sel')}
async function lab(v){const c=D.items[i];D.labels[c.id]={label:v};
await fetch('/api/label',{method:'POST',body:JSON.stringify({id:c.id,label:v})});next()}
function go(k){i=Math.min(Math.max(i+k,0),D.items.length-1);show()}
function next(){for(let k=1;k<=D.items.length;k++){const j=(i+k)%D.items.length;if(!D.labels[D.items[j].id]){i=j;return show()}}show()}
document.onkeydown=e=>{if(e.key=='1')lab('same');if(e.key=='2')lab('diff');if(e.key=='3')lab('unsure');
if(e.key=='ArrowLeft')go(-1);if(e.key=='ArrowRight')go(1)};load();
</script>"""


def serve(a):
    d = Path(a.dir)
    m = json.loads((d / "manifest.json").read_text())
    lp = d / "labels.json"
    labels = json.loads(lp.read_text()) if lp.exists() else {}
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def send(self, code, body, ctype="application/json; charset=utf-8"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = urlparse(self.path).path
            if p in ("/", "/index.html"):
                return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            if p == "/api/data":
                return self.send(200, json.dumps({"items": m["items"], "labels": labels}).encode())
            if p.startswith("/img/"):
                f = d / "img" / Path(p).name
                if f.exists():
                    return self.send(200, f.read_bytes(), "image/jpeg")
            self.send(404, b"{}")

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            with lock:
                labels[str(req["id"])] = {"label": req["label"], "t": time.strftime("%Y-%m-%d %H:%M:%S")}
                tmp = lp.with_suffix(".tmp")
                tmp.write_text(json.dumps(labels, indent=1))
                os.replace(tmp, lp)
            self.send(200, b'{"ok":true}')

    print(f"[serve] {len(m['items'])} cặp, đã gán {len(labels)} | http://127.0.0.1:{a.port} | nhãn -> {lp}")
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


# --------------------------------------------------------------------------------------------------------- score
def track_pid(run):
    v = defaultdict(Counter)
    with open(Path(run) / "detections.csv") as f:
        for r in csv.DictReader(f):
            v[int(r["track_id"])][r["player_id"]] += 1
    return {t: c.most_common(1)[0][0] for t, c in v.items()}


def score(a):
    d = Path(a.dir)
    m = json.loads((d / "manifest.json").read_text())
    cands = json.loads((d / "candidates.json").read_text())
    lp = d / "labels.json"
    labels = json.loads(lp.read_text()) if lp.exists() else {}
    for run in a.runs:
        pid = track_pid(run)
        num = lambda p: not str(p).startswith("c")  # noqa: E731
        res = Counter()
        for c in m["items"]:
            lab = labels.get(str(c["id"]), {}).get("label", "unlabelled")
            pb = pid.get(c["b"], "")
            res[(lab, "->A" if pb == pid.get(c["a"]) and num(pb) else ("->khác số" if num(pb) else "trống"))] += 1
        allc = Counter("->A" if pid.get(c["b"]) == pid.get(c["a"]) and num(pid.get(c["b"])) else
                       ("->khác số" if num(pid.get(c["b"], "c")) else "trống") for c in cands)
        dets = sum(c["dets_b"] for c in cands if pid.get(c["b"]) == pid.get(c["a"]) and num(pid.get(c["b"])))
        print(f"[{run}]")
        for lab in ("same", "diff", "unsure", "unlabelled"):
            row = {k: res[(lab, k)] for k in ("->A", "->khác số", "trống")}
            if sum(row.values()):
                print(f"  nhãn {lab:10s} {row}")
        if any(lab == "same" for lab, _ in res):
            same = sum(res[("same", k)] for k in ("->A", "->khác số", "trống"))
            print(f"  => recall cặp 'cùng người' = {res[('same', '->A')]}/{same}; nối sai cặp 'khác người' = "
                  f"{res[('diff', '->A')]}/{sum(res[('diff', k)] for k in ('->A', '->khác số', 'trống'))}")
        print(f"  mọi ứng viên ({len(cands)}): {dict(allc)}; detection của B nhận số A: {dets}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select")
    p.add_argument("run")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-gap", type=float, default=10.0)
    p.add_argument("--min-dets", type=int, default=5, help="bỏ chuỗi B ngắn hơn N detection")
    p = sub.add_parser("links", help="mẫu các lần nối thật (links.json) để kiểm tra bằng mắt")
    p.add_argument("base", help="run gốc (detections.csv có box)")
    p.add_argument("relink", help="thư mục relink có links.json")
    p.add_argument("--out", required=True)
    p.add_argument("--decision", nargs="*", default=["img"])
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p = sub.add_parser("sheet")
    p.add_argument("dir")
    p.add_argument("--video", default=None)
    p = sub.add_parser("serve")
    p.add_argument("dir")
    p.add_argument("--port", type=int, default=8766)
    p = sub.add_parser("score")
    p.add_argument("dir")
    p.add_argument("runs", nargs="+")
    a = ap.parse_args()
    {"select": select, "links": from_links, "sheet": sheet, "serve": serve, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
