"""Crop thân áo kiểu pipeline từ SoccerNet-v3 (ảnh sự kiện + replay, nhãn số áo theo từng box) -> manifest cho
tools/train/parseq_train.py. Xử lý cuốn chiếu từng trận: tải Frames-v3.zip -> cắt crop -> xoá zip (đĩa chỉ tốn ~1 zip).

    python tools/train/parseq_sn3.py --labels-root dataset/SoccerNetV3 --split train --out-dir data/parseq/sn3 \
        --out data/parseq/sn3.csv [--max-games N]

Nhãn: SoccerNet-v3 Labels-v3.json; box player / goalkeeper có "ID" là số = số áo (chữ cái = chưa biết người -> bỏ).
ID nối cùng 1 người giữa ảnh sự kiện và replay, nên số có thể không thấy ở đúng ảnh đó -> lưu prob legibility để lọc.
Mỗi ảnh làm như pipeline (run.py, --torso-mode hybrid):
  detector best.pt (imgsz 1280, conf 0.1) -> ghép box detector với box GT có số (Hungarian, IoU >= 0.5; dùng box
  DETECTOR để cắt, đúng như lúc chạy thật) -> legibility ResNet34 trên crop toàn thân -> thân áo: box < 200 px và
  không chạm đáy ảnh = tỉ lệ box; box to / chạm đáy = keypoint vai-hông (yolo26n-pose) như torso_box_closeup.
Cột manifest: path, split, clip, game, frame, track, box_h, gt, old_label, old_prob, leg, kind (action|replay).
Chạy lại thì bỏ qua các trận đã xong (<out>.done). Thứ tự trận xáo trộn (--seed) để dừng giữa chừng vẫn đa dạng.
Mặc định bỏ trận của Liverpool / Manchester United (--exclude-teams) để tập chấm video1 (Liverpool - Man Utd) không
bị rò rỉ cầu thủ / áo.
"""
import argparse
import csv
import glob
import hashlib
import json
import random
import shutil
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools" / "score"))
import config  # noqa: E402
from gsr_eval import iou_matrix  # noqa: E402
from pipeline.jersey.legibility import LegibilityModel  # noqa: E402
from pipeline.jersey.str_recognizer import JerseyNumberRecognizer  # noqa: E402
from pipeline.jersey.torso import match_pose_to_box, torso_box_closeup, torso_from_bbox, touches_bottom  # noqa: E402

PLAYER = {"Player team left", "Player team right", "Goal keeper team left", "Goal keeper team right"}
FIELDS = ["path", "split", "clip", "game", "frame", "track", "box_h", "gt", "old_label", "old_prob", "leg", "kind"]


def game_items(labels_file):
    """-> (localpath, set, [(tên ảnh, kind, W, H, [(box, số)])]) cho các ảnh có box player/GK mang số áo."""
    d = json.loads(Path(labels_file).read_text())
    items, lp, sp = [], None, None
    for kind, sec in (("action", "actions"), ("replay", "replays")):
        for name, im in d[sec].items():
            m = im["imageMetadata"]
            lp, sp = m["localpath"], m["set"]
            gts = []
            for b in im["bboxes"]:
                sid = b.get("ID") or ""
                if b["class"] in PLAYER and sid.isdigit() and 0 < int(sid) < 100:
                    p = b["points"]
                    gts.append(((p["x1"], p["y1"], p["x2"], p["y2"]), int(sid)))
            if gts:
                items.append((name, kind, m["width"], m["height"], gts))
    return lp, sp, items


def fetch(localpath, tmp):
    from huggingface_hub import hf_hub_download
    return hf_hub_download("SoccerNet/SoccerNet_raw_HQ", f"{localpath}/Frames-v3.zip", repo_type="dataset",
                           revision="frames-v3", local_dir=str(tmp))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels-root", default="dataset/SoccerNetV3")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-games", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tmp", default="dataset/SoccerNetV3/_tmp_frames")
    ap.add_argument("--prefetch", type=int, default=4, help="số trận tải song song trước")
    ap.add_argument("--det-model", default=config.DET_MODEL, help="detector cắt box (vd detect1280.pt)")
    ap.add_argument("--torso-ratio", type=float, nargs=4, default=None,
                    help="tỉ lệ crop thân áo cho box < 200 px; mặc định theo --det-model (config.torso_ratio_for)")
    ap.add_argument("--exclude-teams", nargs="*", default=["Liverpool", "Manchester United"],
                    help="bỏ trận có tên đội này (giữ tập chấm video1 Liverpool - Man Utd sạch)")
    a = ap.parse_args()
    if a.torso_ratio is None:
        a.torso_ratio = list(config.torso_ratio_for(a.det_model))

    from ultralytics import YOLO
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    det = YOLO(a.det_model)
    cls_ids = [i for i, n in det.names.items() if n in ("player", "goalkeeper")]
    pose = YOLO(config.POSE_MODEL)
    leg = LegibilityModel(config.MODELS_DIR / config.LEGIBILITY_FILE, dev, config.LEGIBILITY_THRESHOLD)
    rec = JerseyNumberRecognizer(config.MODELS_DIR / config.STR_BASE_FILE, dev)      # old_label = PARSeq gốc

    games = []
    for f in sorted(glob.glob(f"{a.labels_root}/**/Labels-v3.json", recursive=True)):
        lp, sp, items = game_items(f)
        if sp == a.split and items and not any(t.lower() in lp.split("/")[-1].lower() for t in a.exclude_teams):
            games.append((lp, items))
    random.Random(a.seed).shuffle(games)
    done_file = Path(a.out + ".done")
    done = set(done_file.read_text().splitlines()) if done_file.exists() else set()
    todo = [g for g in games if g[0] not in done][: a.max_games or None]
    print(f"{len(games)} trận split {a.split} có nhãn số, đã xong {len(done)}, làm {len(todo)}", flush=True)

    out_dir, tmp = Path(a.out_dir), Path(a.tmp)
    out_dir.mkdir(parents=True, exist_ok=True)
    new_csv = not Path(a.out).exists()
    fcsv = open(a.out, "a", newline="")
    w = csv.DictWriter(fcsv, fieldnames=FIELDS)
    if new_csv:
        w.writeheader()
    pool = ThreadPoolExecutor(max_workers=a.prefetch)       # tải trước N trận trong lúc xử lý trận hiện tại
    futs = {k: pool.submit(fetch, todo[k][0], tmp) for k in range(min(a.prefetch, len(todo)))}
    for gi, (lp, items) in enumerate(todo):
        try:
            zpath = futs.pop(gi).result()
        except Exception as e:                               # noqa: BLE001
            print(f"[{gi + 1}/{len(todo)}] {lp}: lỗi tải ({type(e).__name__}), bỏ qua", flush=True)
            continue
        if gi + a.prefetch < len(todo):
            futs[gi + a.prefetch] = pool.submit(fetch, todo[gi + a.prefetch][0], tmp)
        gid = "sn3-" + hashlib.md5(lp.encode()).hexdigest()[:8]
        n_crop = n_match = n_gt = 0
        with zipfile.ZipFile(zpath) as zf:
            by_name = {Path(i.filename).name: i.filename for i in zf.infolist()}
            for name, kind, W, H, gts in items:
                if name not in by_name:
                    continue
                img = cv2.imdecode(np.frombuffer(zf.read(by_name[name]), np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                sx, sy = img.shape[1] / W, img.shape[0] / H         # nhãn theo kích thước metadata
                gboxes = [(x1 * sx, y1 * sy, x2 * sx, y2 * sy) for (x1, y1, x2, y2), _ in gts]
                n_gt += len(gts)
                r = det.predict(img, imgsz=config.DET_IMGSZ, conf=config.DET_CONF, classes=cls_ids, device=dev,
                                verbose=False)[0]
                boxes = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
                if not len(boxes):
                    continue
                m = iou_matrix(gboxes, boxes)
                pairs = [(i, j) for i, j in zip(*linear_sum_assignment(-m)) if m[i, j] >= 0.5]
                if not pairs:
                    continue
                n_match += len(pairs)
                big = {j for _, j in pairs if boxes[j][3] - boxes[j][1] >= config.TORSO_POSE_MIN_H
                       or touches_bottom(boxes[j], img.shape)}
                p_boxes, p_kpts = np.zeros((0, 4)), None
                if big:
                    pr = pose(img, imgsz=config.POSE_IMGSZ, device=dev, verbose=False)[0]
                    p_boxes = pr.boxes.xyxy.cpu().numpy() if pr.boxes is not None else p_boxes
                    p_kpts = pr.keypoints.data.cpu().numpy() if pr.keypoints is not None else None
                full = [img[int(boxes[j][1]):int(boxes[j][3]), int(boxes[j][0]):int(boxes[j][2])] for _, j in pairs]
                lp_ = leg.predict(full)
                crops, meta = [], []
                for (i, j), q in zip(pairs, lp_):
                    b = boxes[j]
                    if j in big:
                        k = match_pose_to_box(b, p_boxes)
                        kp = p_kpts[k] if k >= 0 and p_kpts is not None else None
                        tb = torso_box_closeup(kp, b, img.shape, config.KPT_CONF, config.TORSO_PADDING) \
                            if kp is not None else None
                        if tb is None and not touches_bottom(b, img.shape):
                            tb = torso_from_bbox(b, img.shape, a.torso_ratio)
                    else:
                        tb = torso_from_bbox(b, img.shape, a.torso_ratio)
                    if tb is None:
                        continue
                    x1, y1, x2, y2 = tb
                    crops.append(img[y1:y2, x1:x2])
                    meta.append((i, float(b[3] - b[1]), float(q)))
                for c, (i, h, q), (lb, p) in zip(crops, meta, rec.predict(crops)):
                    dst = out_dir / f"{gid}_{Path(name).stem}_{i}.jpg"
                    cv2.imwrite(str(dst), c)
                    w.writerow({"path": str(dst.resolve()), "split": "sn3", "clip": lp.split("/")[-1], "game": gid,
                                "frame": name, "track": i, "box_h": round(h, 1), "gt": gts[i][1],
                                "old_label": lb, "old_prob": round(p, 3), "leg": round(q, 3), "kind": kind})
                    n_crop += 1
        fcsv.flush()
        Path(zpath).unlink(missing_ok=True)
        with open(done_file, "a") as f:
            f.write(lp + "\n")
        print(f"[{gi + 1}/{len(todo)}] {lp.split('/')[-1][:50]}: {len(items)} ảnh, box GT có số {n_gt}, "
              f"ghép detector {n_match}, crop {n_crop}", flush=True)
    fcsv.close()
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
