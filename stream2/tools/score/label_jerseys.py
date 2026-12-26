"""Gán nhãn số áo THẬT cho một tập track -> tập đánh giá cho tools/score/score_jerseys.py.

    # 1) chọn track từ 1 lần chạy tham chiếu, cắt crop từ video gốc (~1 phút cho video1)
    python tools/score/label_jerseys.py prepare outputs/video1_hybrid/video1 --video ../video1.mp4 --out eval/video1 --n 100
    # 2) mở trang gán nhãn ở http://localhost:8765 (nhãn tự lưu vào eval/video1/labels.json sau mỗi lần gán)
    python tools/score/label_jerseys.py serve eval/video1

Chọn track (seed cố định, track >= --min-frames detection, chỉ player/goalkeeper):
  ~40% track mà pipeline tham chiếu ĐÃ gán số   -> đo đọc sai;
  ~40% track box to (>= --big-h px) mà pipeline KHÔNG gán số -> đo bỏ sót;
  ~20% ngẫu nhiên trong các track còn lại (thường ở xa).
Mỗi track lấy --crops crop: chia track thành các khoảng thời gian bằng nhau, mỗi khoảng lấy frame có box to nhất.
`--tracks FILE` thay cách chọn trên bằng danh sách cho sẵn (tools/xcut/xcut_pairs.py select).
Trang KHÔNG hiện số pipeline đọc được (gán nhãn mù, tránh bị dẫn dắt).

Nhãn mỗi track: status = number (+ visible: số có nhìn thấy trên ảnh không) | unknown (không xác định được) |
not_player (trọng tài, logo, khán giả, ...); excluded = các crop là NGƯỜI KHÁC (track bị hoán ID) -> không chấm.
"""
import argparse
import csv
import json
import os
import random
import sys
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2

PERSON = {"player", "goalkeeper"}


# ------------------------------------------------------------------------------------------------------- prepare
def load_tracks(run_dir):
    tracks = defaultdict(list)
    with open(run_dir / "detections.csv") as f:
        for r in csv.DictReader(f):
            if r["class"] not in PERSON:
                continue
            x1, y1, x2, y2 = (float(r[c]) for c in ("x1", "y1", "x2", "y2"))
            tracks[int(r["track_id"])].append({"frame": int(r["frame"]), "box": [x1, y1, x2, y2],
                                               "num": int(r["jersey_number"]), "cls": r["class"]})
    for v in tracks.values():
        v.sort(key=lambda d: d["frame"])
    return tracks


def pick_tracks(tracks, n, min_frames, big_h, seed):
    rng = random.Random(seed)
    ok = {t: v for t, v in tracks.items() if len(v) >= min_frames}
    hmax = {t: max(d["box"][3] - d["box"][1] for d in v) for t, v in ok.items()}
    has_num = {t for t, v in ok.items() if any(d["num"] >= 0 for d in v)}
    numbered = sorted(has_num)
    big_miss = sorted(t for t in ok if t not in has_num and hmax[t] >= big_h)
    rest = sorted(t for t in ok if t not in has_num and hmax[t] < big_h)
    want = {"numbered": round(n * 0.4), "big_no_number": round(n * 0.4)}
    want["random_rest"] = n - want["numbered"] - want["big_no_number"]
    picked = {}
    pools = {"numbered": numbered, "big_no_number": big_miss, "random_rest": rest}
    for name in ("numbered", "big_no_number", "random_rest"):
        pool = [t for t in pools[name] if t not in picked]
        for t in rng.sample(pool, min(want[name], len(pool))):
            picked[t] = name
    # thiếu ở nhóm nào thì bù bằng nhóm khác
    spare = [t for name in ("big_no_number", "numbered", "random_rest") for t in pools[name] if t not in picked]
    rng.shuffle(spare)
    while len(picked) < n and spare:
        t = spare.pop()
        picked[t] = "random_rest"
    order = list(picked)
    rng.shuffle(order)
    return [(t, picked[t]) for t in order], {k: len(v) for k, v in pools.items()}


def sample_frames(dets, k):
    """Chia track thành k khoảng thời gian, mỗi khoảng lấy detection có box cao nhất."""
    if len(dets) <= k:
        return list(dets)
    out = []
    for i in range(k):
        seg = dets[i * len(dets) // k:(i + 1) * len(dets) // k]
        out.append(max(seg, key=lambda d: d["box"][3] - d["box"][1]))
    return out


def crop(frame, box, out_h, margin=0.12):
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    mw, mh = (x2 - x1) * margin, (y2 - y1) * margin
    x1, y1 = max(0, int(x1 - mw)), max(0, int(y1 - mh))
    x2, y2 = min(W, int(x2 + mw)), min(H, int(y2 + mh))
    im = frame[y1:y2, x1:x2]
    if im.size == 0:
        return None
    s = out_h / im.shape[0]
    interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    return cv2.resize(im, (max(1, round(im.shape[1] * s)), out_h), interpolation=interp)


def prepare(a):
    run_dir, out = Path(a.run), Path(a.out)
    meta = json.loads((run_dir / "tracks.json").read_text())
    fps = meta.get("fps", 25.0)
    video = a.video or str((run_dir / meta["source"]).resolve() if not Path(meta["source"]).is_absolute()
                           else meta["source"])
    if not Path(video).exists():
        sys.exit(f"Không thấy video {video} -> truyền --video")
    tracks = load_tracks(run_dir)
    if a.tracks:                                 # danh sách chỉ định sẵn (vd. tools/xcut/xcut_pairs.py select)
        want = json.loads(Path(a.tracks).read_text())
        picked = [(int(w["track_id"]), w.get("stratum", "given")) for w in want if int(w["track_id"]) in tracks]
        pools = {"given": len(want), "missing": len(want) - len(picked)}
    else:
        picked, pools = pick_tracks(tracks, a.n, a.min_frames, a.big_h, a.seed)
    print(f"[prepare] {len(tracks)} track người | ứng viên: {pools} | chọn {len(picked)}")

    items, need = [], defaultdict(list)          # frame -> [(item idx, crop idx, box)]
    for t, stratum in picked:
        dets = tracks[t]
        samples = sample_frames(dets, a.crops)
        hs = [d["box"][3] - d["box"][1] for d in dets]
        it = {"track_id": t, "stratum": stratum, "cls": dets[0]["cls"], "first_frame": dets[0]["frame"],
              "last_frame": dets[-1]["frame"], "n_det": len(dets), "h_max": round(max(hs)),
              "crops": [{"bin": j, "frame": d["frame"], "box": [round(v, 1) for v in d["box"]]}
                        for j, d in enumerate(samples)]}
        for j, d in enumerate(samples):
            need[d["frame"]].append((len(items), j, d["box"]))
        items.append(it)

    (out / "crops").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video)
    last, f, t0, done = max(need), 0, time.time(), 0
    while f <= last:
        if f in need:
            ok, frame = cap.read()
            if not ok:
                break
            for i, j, box in need[f]:
                im = crop(frame, box, a.crop_h)
                name = f"{items[i]['track_id']}_{j}.jpg"
                if im is not None:
                    cv2.imwrite(str(out / "crops" / name), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
                items[i]["crops"][j]["file"] = name if im is not None else None
                done += 1
        elif not cap.grab():
            break
        f += 1
    cap.release()
    for it in items:
        it["crops"] = [c for c in it["crops"] if c.get("file")]
    manifest = {"run": str(run_dir), "video": str(Path(video).resolve()), "fps": fps, "seed": a.seed,
                "created": time.strftime("%Y-%m-%d %H:%M"), "params": {k: getattr(a, k) for k in
                ("n", "crops", "min_frames", "big_h", "crop_h", "tracks")}, "pools": pools, "items": items}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(f"[prepare] {done} crop trong {time.time() - t0:.0f}s -> {out}/manifest.json")
    print(f"           tiếp theo: python tools/score/label_jerseys.py serve {out}")


# --------------------------------------------------------------------------------------------------------- serve
class State:
    def __init__(self, d):
        self.dir = d
        self.manifest = json.loads((d / "manifest.json").read_text())
        self.labels_path = d / "labels.json"
        self.labels = json.loads(self.labels_path.read_text()) if self.labels_path.exists() else {}
        self.lock = threading.Lock()
        self.cap = None

    def save(self, tid, lab):
        with self.lock:
            if lab is None:
                self.labels.pop(str(tid), None)
            else:
                lab["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
                self.labels[str(tid)] = lab
            tmp = self.labels_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.labels, indent=1, ensure_ascii=False))
            os.replace(tmp, self.labels_path)

    def context(self, frame, box):
        """Toàn frame (thu nhỏ) với box của track — xem ngữ cảnh khi crop khó nhìn."""
        with self.lock:
            if self.cap is None:
                self.cap = cv2.VideoCapture(self.manifest["video"])
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, im = self.cap.read()
        if not ok:
            return None
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 230, 255), 3)
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else None


def make_handler(st):
    page = (Path(__file__).with_name("label_jerseys.html")).read_bytes()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json; charset=utf-8", cache=False):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400" if cache else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                return self.send(200, page, "text/html; charset=utf-8")
            if u.path == "/api/data":
                m = st.manifest
                body = {"items": m["items"], "fps": m["fps"], "run": m["run"], "labels": st.labels,
                        "dir": str(st.dir)}
                return self.send(200, json.dumps(body, ensure_ascii=False).encode())
            if u.path.startswith("/crops/"):
                p = (st.dir / "crops" / Path(u.path).name)
                if p.exists():
                    return self.send(200, p.read_bytes(), "image/jpeg", cache=True)
            if u.path == "/api/context":
                q = parse_qs(u.query)
                img = st.context(int(q["frame"][0]), [float(v) for v in q["box"][0].split(",")])
                if img:
                    return self.send(200, img, "image/jpeg", cache=True)
            self.send(404, b'{"error":"not found"}')

        def do_POST(self):
            if urlparse(self.path).path != "/api/label":
                return self.send(404, b"{}")
            n = int(self.headers.get("Content-Length", 0))
            try:
                req = json.loads(self.rfile.read(n))
                st.save(int(req["track_id"]), req.get("label"))
            except (ValueError, KeyError) as e:
                return self.send(400, json.dumps({"error": str(e)}).encode())
            self.send(200, json.dumps({"ok": True, "n_labels": len(st.labels)}).encode())

    return H


def serve(a):
    st = State(Path(a.dir))
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(st))
    n = len(st.manifest["items"])
    print(f"[serve] {n} track, đã gán {len(st.labels)} | http://{a.host}:{a.port} | nhãn -> {st.labels_path}")
    print("        Ctrl+C để dừng (nhãn đã được lưu sau mỗi lần gán)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="chọn track + cắt crop")
    p.add_argument("run", help="thư mục output của run.py (có detections.csv, tracks.json)")
    p.add_argument("--video", help="video gốc (mặc định: source trong tracks.json)")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=100, help="số track")
    p.add_argument("--crops", type=int, default=8, help="số crop mỗi track")
    p.add_argument("--min-frames", type=int, default=15, help="bỏ track ngắn hơn N detection")
    p.add_argument("--big-h", type=int, default=120, help="box cao >= N px = 'to' (đáng lẽ đọc được)")
    p.add_argument("--crop-h", type=int, default=260, help="chiều cao crop lưu ra (px)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tracks", help="file JSON [{track_id, stratum}] -> gán nhãn đúng các track này (bỏ qua --n/--seed)")
    s = sub.add_parser("serve", help="mở trang gán nhãn")
    s.add_argument("dir")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    if a.cmd == "prepare":
        if Path(a.out, "labels.json").exists():
            sys.exit(f"{a.out}/labels.json đã có nhãn -> chọn --out khác (prepare lại sẽ đổi tập track)")
        prepare(a)
    else:
        serve(a)


if __name__ == "__main__":
    main()
