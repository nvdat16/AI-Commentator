"""Train đầu chấm độ rõ số áo (pipeline/jersey/leg_head.py) cho run.py --leg-head. Nhãn = xác suất của ResNet34 legibility.

    python tools/train/train_leg_head.py extract --part gsr --out DIR      # GSR train (3 trận), box của detector
    python tools/train/train_leg_head.py extract --part calib --out DIR    # ảnh SN-Calibration (nhiều trận, 960x540)
    python tools/train/train_leg_head.py extract --part video --video X.mp4 --out DIR
    python tools/train/train_leg_head.py cv --cache DIR                    # bỏ ra từng trận GSR train -> ngưỡng
    python tools/train/train_leg_head.py fit --cache DIR --threshold T     # -> models/leg_head_d1280.pt

Đặc trưng lấy qua đúng đường chạy của pipeline (KeyDetector). Ngưỡng chọn bằng cv trên GSR train, không dùng valid.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from pipeline.detect.batch_detect import KeyDetector  # noqa: E402
from pipeline.common.device import pick_device  # noqa: E402
from pipeline.jersey.leg_head import LAYERS, LegHead, pool  # noqa: E402
from pipeline.jersey.legibility import LegibilityModel  # noqa: E402

BATCH = 3


def sources(a):
    """-> (nhóm trận, ảnh, chiều cao box tối thiểu)."""
    rnd = random.Random(0)
    if a.part == "gsr":
        for clip in sorted(Path("dataset/SoccerNetGS/train").iterdir()):
            lab = clip / "Labels-GameState.json"
            if not lab.exists():
                continue
            game = "gsr" + json.loads(lab.read_text())["info"]["game_id"]
            for f in sorted(rnd.sample(sorted((clip / "img1").glob("*.jpg")), a.per_clip)):
                yield game, cv2.imread(str(f)), config.MIN_BOX_HEIGHT
    elif a.part == "calib":
        for f in rnd.sample(sorted(Path("data/pitch_pose/images/train").glob("[!S]*.jpg")), a.n):
            im = cv2.imread(str(f))
            yield "calib", im, config.MIN_BOX_HEIGHT * im.shape[0] / 1080
    else:
        cap = cv2.VideoCapture(a.video)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for i in sorted(rnd.sample(range(n), a.n)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, im = cap.read()
            if ok:
                yield "video", im, config.MIN_BOX_HEIGHT


def extract(a):
    dev = pick_device("auto")
    leg = LegibilityModel(config.MODELS_DIR / config.LEGIBILITY_FILE, dev)
    det = KeyDetector(config.DET_MODEL, dict(conf=0.3, imgsz=config.DET_IMGSZ, classes=[0, 1], device=dev,
                                             verbose=False), feat_layers=LAYERS)
    X, Y, H, G, t0 = [[], [], []], [], [], [], time.time()

    def flush(buf):
        if not buf:
            return
        for (game, im, mh), d in zip(buf, det([b[1] for b in buf])):
            b = d.boxes[d.boxes[:, 3] - d.boxes[:, 1] >= mh].astype(int)
            b = b[(b[:, 2] - b[:, 0]) >= 4]
            if not len(b):
                continue
            Y.append(leg.predict([im[y1:y2, x1:x2] for x1, y1, x2, y2 in b]))
            for x, p in zip(X, pool(d.feats, b, im.shape)):
                x.append(p.half().cpu())
            H.append((b[:, 3] - b[:, 1]) * 1080 / im.shape[0])
            G.extend([game] * len(b))

    buf = []
    for s in sources(a):
        if buf and buf[0][1].shape != s[1].shape:           # lô phải cùng cỡ ảnh
            flush(buf)
            buf = []
        buf.append(s)
        if len(buf) == BATCH:
            flush(buf)
            buf = []
    flush(buf)
    y = torch.tensor(np.concatenate(Y))
    a.out.mkdir(parents=True, exist_ok=True)
    torch.save({"x": [torch.cat(x) for x in X], "y": y, "h": torch.tensor(np.concatenate(H)), "g": G},
               a.out / f"{a.part}.pt")
    print(f"{a.part}: {len(y)} crop, rõ số {float((y > .5).float().mean()):.3f}, {time.time() - t0:.0f} s")


def auc(y, p):
    from scipy.stats import rankdata
    r, n = rankdata(p), y.sum()
    return (r[y].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def train(X, y, dev, epochs, bs=256, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = LegHead([x.shape[1] for x in X]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=0.02)
    steps = len(y) // bs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=epochs * steps)
    for _ in range(epochs):
        m.train()
        for idx in np.array_split(rng.permutation(len(y)), steps):
            x = [v[idx].to(dev).float() for v in X]
            if rng.random() < 0.5:
                x = [v.flip(-1) for v in x]
            loss = F.binary_cross_entropy_with_logits(m(x), y[idx].to(dev).float())
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
    return m.eval()


@torch.no_grad()
def predict(m, X, dev):
    return torch.cat([torch.sigmoid(m([v[i:i + 1024].to(dev).float() for v in X])).cpu()
                      for i in range(0, len(X[0]), 1024)]).numpy()


def load(cache):
    ds = [torch.load(p, weights_only=True) for p in sorted(cache.glob("*.pt"))]
    X = [torch.cat([d["x"][k] for d in ds]) for k in range(3)]
    return (X, torch.cat([d["y"] for d in ds]), torch.cat([d["h"].float() for d in ds]).numpy(),
            np.array(sum((d["g"] for d in ds), [])))


def report(y, p, h, keeps=(0.95, 0.97, 0.98, 0.99)):
    leg, far = y > 0.5, h < 100
    print(f"  AUC {auc(leg, p):.4f} | xa {auc(leg[far], p[far]):.4f} | n {len(y)}")
    for k in keeps:
        th = float(np.quantile(p[leg], 1 - k))
        s = p >= th
        print(f"  giữ {k:.2f} crop rõ số: ngưỡng {th:.4f}, qua ResNet34 {s.mean():.3f}, xa giữ {s[leg & far].mean():.3f}")


def cv(a):
    dev = pick_device("auto")
    X, y, h, g = load(a.cache)
    print({k: int((g == k).sum()) for k in np.unique(g)})
    for only_gsr in ([True, False] if a.compare else [False]):
        P, I = [], []
        for game in [k for k in np.unique(g) if k.startswith("gsr")]:
            tr = np.flatnonzero((g != game) & (np.char.startswith(g, "gsr") | (not only_gsr)))
            te = np.flatnonzero(g == game)
            m = train([x[tr] for x in X], y[tr], dev, a.epochs)
            P.append(predict(m, [x[te] for x in X], dev))
            I.append(te)
            print(f"  bỏ {game}: AUC {auc(y[te].numpy() > .5, P[-1]):.4f}", flush=True)
        i, p = np.concatenate(I), np.concatenate(P)
        print("chỉ GSR train" if only_gsr else "mọi nguồn")
        report(y[i].numpy(), p, h[i])


def fit(a):
    dev = pick_device("auto")
    X, y, _, g = load(a.cache)
    m = train(X, y, dev, a.epochs)
    torch.save({"state": {k: v.cpu() for k, v in m.state_dict().items()}, "channels": [x.shape[1] for x in X],
                "threshold": a.threshold, "det_model": Path(config.DET_MODEL).name, "n_crops": len(y)}, a.weights)
    print("->", a.weights)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["extract", "cv", "fit"])
    ap.add_argument("--part", choices=["gsr", "calib", "video"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--video")
    ap.add_argument("--n", type=int, default=2000, help="số ảnh (calib / video)")
    ap.add_argument("--per-clip", type=int, default=36)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--compare", action="store_true", help="cv: so thêm bản chỉ train trên GSR")
    ap.add_argument("--threshold", type=float)
    ap.add_argument("--weights", type=Path, default=config.MODELS_DIR / config.LEG_HEAD_FILE)
    a = ap.parse_args()
    {"extract": extract, "cv": cv, "fit": fit}[a.cmd](a)
