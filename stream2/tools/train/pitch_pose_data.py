"""Nhãn vạch sân SoccerNet -> dataset YOLO-pose 32 điểm mốc (cùng thứ tự với pipeline.field.pitch.PitchConfig.vertices, tức
backend `--calib roboflow`). Hướng dẫn train: docs/train_pitch_pose.md.

    # SoccerNet calibration-2023 (mỗi ảnh NNNNN.jpg + NNNNN.json = {tên vạch: [{x, y} chuẩn hoá]})
    python tools/train/pitch_pose_data.py sncalib data/sn_calib/train --out data/pitch_pose --split train
    python tools/train/pitch_pose_data.py sncalib data/sn_calib/valid --out data/pitch_pose --split val
    # SoccerNet GSR (Labels-GameState.json, annotation supercategory "pitch" -> "lines"), lấy 1 frame mỗi N frame
    python tools/train/pitch_pose_data.py gsr dataset/SoccerNetGS/train --every 25 --out data/pitch_pose --split train

Mỗi ảnh:
  1. điểm trên các vạch thẳng của mặt sân (bỏ khung thành 3D, "unknown") + 3 đường tròn (vòng giữa sân, 2 cung phạt đền);
  2. khởi tạo homography G (ảnh px -> sân m, gốc ở góc sân, y = 0 là "Side line top" như PnLCalib) từ giao điểm các
     cặp vạch (>= 4 giao điểm); thiếu thì (--pnl-init) lấy H của PnLCalib trên chính ảnh đó;
  3. tinh chỉnh G bằng least squares: mọi điểm trên vạch phải nằm trên vạch (khoảng cách tới đường thẳng, mét), mọi
     điểm trên đường tròn cách tâm đúng bán kính; loss soft-L1;
  4. bỏ ảnh nếu sai số trung vị > --max-res (m) hoặc G không hợp lệ;
  5. chiếu 32 điểm mốc ra ảnh (điểm ngoài ảnh / sau camera: v = 0), box "pitch" = vùng sân nhìn thấy.
Ghi <out>/images/<split>/, <out>/labels/<split>/, <out>/pitch32.yaml, <out>/<split>_<fmt>_stats.csv; --sheet N: ảnh kiểm
tra <out>/<split>_<fmt>_sheet.jpg.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipeline.field.pitch import PitchConfig, pitch_lines, project  # noqa: E402

L, W = 105.0, 68.0
# vạch thẳng mặt sân theo SoccerNet (gốc ở góc sân, = utils_calib.line_world_coords_3D của PnLCalib, bỏ khung thành)
LINES = {
    "Side line top": ((0, 0), (L, 0)), "Side line bottom": ((0, W), (L, W)),
    "Side line left": ((0, 0), (0, W)), "Side line right": ((L, 0), (L, W)), "Middle line": ((L / 2, 0), (L / 2, W)),
    "Big rect. left top": ((0, 13.84), (16.5, 13.84)), "Big rect. left main": ((16.5, 13.84), (16.5, 54.16)),
    "Big rect. left bottom": ((0, 54.16), (16.5, 54.16)),
    "Big rect. right top": ((88.5, 13.84), (L, 13.84)), "Big rect. right main": ((88.5, 13.84), (88.5, 54.16)),
    "Big rect. right bottom": ((88.5, 54.16), (L, 54.16)),
    "Small rect. left top": ((0, 24.84), (5.5, 24.84)), "Small rect. left main": ((5.5, 24.84), (5.5, 43.16)),
    "Small rect. left bottom": ((0, 43.16), (5.5, 43.16)),
    "Small rect. right top": ((99.5, 24.84), (L, 24.84)), "Small rect. right main": ((99.5, 24.84), (99.5, 43.16)),
    "Small rect. right bottom": ((99.5, 43.16), (L, 43.16)),
}
CIRCLES = {"Circle central": ((L / 2, W / 2), 9.15), "Circle left": ((11.0, W / 2), 9.15),
           "Circle right": ((L - 11.0, W / 2), 9.15)}
# lật ảnh ngang = x -> L - x: điểm mốc i đổi chỗ với FLIP_IDX[i] (cho ultralytics flip_idx)
FLIP_IDX = [24, 25, 26, 27, 28, 29, 22, 23, 21, 17, 18, 19, 20, 13, 14, 15, 16, 9, 10, 11, 12, 8, 6, 7,
            0, 1, 2, 3, 4, 5, 31, 30]
VERTS = PitchConfig().vertices.astype(np.float64)


def _wline(name):
    """Đường thẳng thế giới dạng (a, b, c), a^2 + b^2 = 1."""
    (x1, y1), (x2, y2) = LINES[name]
    a, b = y2 - y1, x1 - x2
    n = np.hypot(a, b)
    return np.array([a, b, -(a * x1 + b * y1)]) / n


def _fit_line(pts):
    """Đường thẳng ảnh qua các điểm (total least squares) -> (a, b, c) chuẩn hoá."""
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c)
    n = vt[1]
    return np.array([n[0], n[1], -n @ c])


def correspondences(lines_px, shape, margin=0.25):
    """Giao điểm các cặp vạch (ảnh) <-> điểm thế giới, chỉ giữ giao điểm cách khung hình <= margin x kích thước."""
    h, w = shape[:2]
    names = [n for n in lines_px if n in LINES and len(lines_px[n]) >= 2]
    img, wld = [], []
    for i, n1 in enumerate(names):
        for n2 in names[i + 1:]:
            pw = np.cross(_wline(n1), _wline(n2))
            if abs(pw[2]) < 1e-9:                          # song song trên sân
                continue
            pi = np.cross(_fit_line(lines_px[n1]), _fit_line(lines_px[n2]))
            if abs(pi[2]) < 1e-9:
                continue
            pi, pw = pi[:2] / pi[2], pw[:2] / pw[2]
            if -margin * w <= pi[0] <= (1 + margin) * w and -margin * h <= pi[1] <= (1 + margin) * h:
                img.append(pi)
                wld.append(pw)
    return np.array(img).reshape(-1, 2), np.array(wld).reshape(-1, 2)


def residuals(g, lines_px, circles_px):
    G = np.append(g, 1.0).reshape(3, 3)
    r = []
    for n, p in lines_px.items():
        q, _ = project(G, p)
        a = _wline(n)
        r.append(q @ a[:2] + a[2])
    for n, p in circles_px.items():
        q, _ = project(G, p)
        (cx, cy), R = CIRCLES[n]
        r.append(np.hypot(q[:, 0] - cx, q[:, 1] - cy) - R)
    return np.concatenate(r) if r else np.zeros(1)


def solve(lines, shape, pnl=None, frame=None):
    """lines: {tên: [{x, y}] chuẩn hoá} -> (G ảnh px -> sân m | None, info)."""
    h, w = shape[:2]
    lp = {n: np.array([[p["x"] * w, p["y"] * h] for p in v], np.float64) for n, v in lines.items()}
    lines_px = {n: p for n, p in lp.items() if n in LINES and len(p) >= 2}
    circles_px = {n: p for n, p in lp.items() if n in CIRCLES and len(p) >= 3}
    info = {"n_lines": len(lines_px), "n_circles": len(circles_px), "init": ""}
    allp = [*lines_px.values(), *circles_px.values()]
    if allp:
        info["ref_px"] = np.concatenate(allp).mean(0)          # điểm chắc chắn nằm trên mặt sân trong ảnh (để định dấu)
    n_pts = sum(map(len, lines_px.values())) + sum(map(len, circles_px.values()))
    if n_pts < 8:
        return None, info
    img, wld = correspondences(lines_px, shape)
    info["n_inter"] = len(img)
    G0 = None
    if len(img) >= 4:
        G0, _ = cv2.findHomography(img, wld, cv2.RANSAC, 2.0)
        info["init"] = "inter" if G0 is not None else ""
    if G0 is None:                                          # giao điểm xa khung hình: kém chính xác nhưng đủ để khởi tạo
        img2, wld2 = correspondences(lines_px, shape, margin=4.0)
        if len(img2) >= 4:
            G0, _ = cv2.findHomography(img2, wld2, cv2.RANSAC, 3.0)
            info["init"] = "inter_far" if G0 is not None else ""
    if G0 is None and pnl is not None and frame is not None:
        G0, _ = pnl.estimate(frame)
        info["init"] = "pnl" if G0 is not None else ""
    if G0 is None:
        return None, info
    G0 = G0 / G0[2, 2]
    sol = least_squares(residuals, G0.ravel()[:8], args=(lines_px, circles_px), loss="soft_l1", f_scale=0.3,
                        x_scale="jac", max_nfev=200)
    G = np.append(sol.x, 1.0).reshape(3, 3)
    res = np.abs(residuals(sol.x, lines_px, circles_px))
    info["res_med"], info["res_p90"] = float(np.median(res)), float(np.percentile(res, 90))
    if not np.isfinite(G).all() or abs(np.linalg.det(G)) < 1e-12:
        return None, info
    return G, info


def keypoints(G, shape, ref_px):
    """(32, 3) [x, y, v] pixel của 32 điểm mốc + box (x1, y1, x2, y2) vùng sân nhìn thấy | None.
    ref_px: 1 điểm ảnh nằm trên mặt sân -> định dấu của P = G^-1 sao cho điểm trước camera có w > 0."""
    h, w = shape[:2]
    P = np.linalg.inv(G)
    pw, _ = project(G, np.asarray(ref_px, np.float64).reshape(1, 2))
    if (P @ np.r_[pw[0], 1.0])[2] < 0:
        P = -P
    xy, s = project(P, VERTS)
    vis = (s > 0) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    kp = np.zeros((32, 3))
    kp[vis, :2], kp[vis, 2] = xy[vis], 2
    gx, gy = np.meshgrid(np.linspace(0, L, 106), np.linspace(0, W, 69))
    q, s = project(P, np.c_[gx.ravel(), gy.ravel()])
    ins = (s > 0) & (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    if ins.sum() < 20:
        return kp, None
    q = q[ins]
    return kp, (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max())


def iter_sncalib(root):
    for j in sorted(Path(root).glob("*.json")):
        im = j.with_suffix(".jpg")
        if im.exists() and j.name != "match_info.json":
            yield f"sncalib_{Path(root).name}_{j.stem}", im, json.loads(j.read_text())


def iter_gsr(root, every):
    for clip in sorted(p for p in Path(root).iterdir() if (p / "Labels-GameState.json").exists()):
        d = json.loads((clip / "Labels-GameState.json").read_text())
        ims = {im["image_id"]: im for im in d["images"]}
        for an in d["annotations"]:
            if an.get("supercategory") != "pitch" or not an.get("lines"):
                continue
            im = ims[an["image_id"]]
            f = int(Path(im["file_name"]).stem) - 1
            if f % every == 0:
                yield f"{clip.name}_{f:06d}", clip / "img1" / im["file_name"], an["lines"]


def draw(img, G, kp, ref_px):
    P = np.linalg.inv(G)
    pw, _ = project(G, np.asarray(ref_px, np.float64).reshape(1, 2))
    if (P @ np.r_[pw[0], 1.0])[2] < 0:
        P = -P
    out = img.copy()
    lines, _ = pitch_lines(PitchConfig())
    for ln in lines:
        q, s = project(P, np.linspace(ln[:-1], ln[1:], 12).transpose(1, 0, 2).reshape(-1, 2))
        q = q[s > 0]
        if len(q) > 1:
            cv2.polylines(out, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], False, (255, 0, 255), 2)
    for i, (x, y, v) in enumerate(kp):
        if v:
            cv2.circle(out, (int(x), int(y)), 6, (0, 255, 255), -1)
            cv2.putText(out, str(i), (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fmt", choices=["sncalib", "gsr"])
    ap.add_argument("src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--every", type=int, default=25, help="gsr: lấy 1 frame mỗi N frame")
    ap.add_argument("--max-res", type=float, default=0.5, help="bỏ ảnh có sai số trung vị nhãn > N mét")
    ap.add_argument("--min-kp", type=int, default=4, help="bỏ ảnh có ít hơn N điểm mốc nhìn thấy")
    ap.add_argument("--max-w", type=int, default=1280, help="thu nhỏ ảnh rộng hơn N px khi ghi")
    ap.add_argument("--pnl-init", action="store_true", help="ảnh thiếu giao điểm: khởi tạo bằng PnLCalib (cần GPU cho nhanh)")
    ap.add_argument("--sheet", type=int, default=0, help="ghi N ảnh kiểm tra (vạch sân + điểm mốc chiếu từ nhãn)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    pnl = None
    if a.pnl_init:
        import torch
        import config
        from pipeline.field.calib_pnl import PnLCalibModel
        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        pnl = PnLCalibModel(config.MODELS_DIR / config.PNL_KP_FILE, config.MODELS_DIR / config.PNL_LINE_FILE, dev)
    out = Path(a.out)
    (out / "images" / a.split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / a.split).mkdir(parents=True, exist_ok=True)
    it = iter_sncalib(a.src) if a.fmt == "sncalib" else iter_gsr(a.src, a.every)
    rows, sheet = [], []
    for k, (name, im_path, lines) in enumerate(it):
        if a.limit and k >= a.limit:
            break
        img = cv2.imread(str(im_path))
        if img is None:
            continue
        G, info = solve(lines, img.shape, pnl, img if pnl is not None else None)
        r = {"name": name, "ok": 0, **{x: info.get(x, "") for x in ("init", "n_lines", "n_circles", "n_inter")},
             "res_med": round(info.get("res_med", np.nan), 3), "res_p90": round(info.get("res_p90", np.nan), 3), "n_kp": 0}
        if G is not None and info["res_med"] <= a.max_res:
            kp, box = keypoints(G, img.shape, info["ref_px"])
            r["n_kp"] = int((kp[:, 2] > 0).sum())
            if box is not None and r["n_kp"] >= a.min_kp:
                r["ok"] = 1
                h, w = img.shape[:2]
                s = min(1.0, a.max_w / w)
                cv2.imwrite(str(out / "images" / a.split / f"{name}.jpg"),
                            cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                x1, y1, x2, y2 = box
                vals = [0, (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
                for x, y, v in kp:
                    vals += [x / w if v else 0, y / h if v else 0, int(v)]
                (out / "labels" / a.split / f"{name}.txt").write_text(
                    " ".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in vals) + "\n")
                if len(sheet) < a.sheet:
                    sheet.append(cv2.resize(draw(img, G, kp, info["ref_px"]), (640, 360)))
        rows.append(r)
        if (k + 1) % 200 == 0:
            print(f"\r{k + 1} ảnh, giữ {sum(x['ok'] for x in rows)}", end="", flush=True)
    print()
    with open(out / f"{a.split}_{a.fmt}_stats.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    (out / "pitch32.yaml").write_text(
        "# không có 'path': ultralytics lấy thư mục chứa file yaml làm gốc dataset (giải nén ở đâu cũng chạy)\n"
        "train: images/train\nval: images/val\n"
        f"kpt_shape: [32, 3]\nflip_idx: {FLIP_IDX}\nnames:\n  0: pitch\n")
    if sheet:
        while len(sheet) % 4:
            sheet.append(np.zeros_like(sheet[0]))
        cv2.imwrite(str(out / f"{a.split}_{a.fmt}_sheet.jpg"), np.vstack([np.hstack(sheet[i:i + 4]) for i in range(0, len(sheet), 4)]))
    ok = [x for x in rows if x["ok"]]
    res = np.array([x["res_med"] for x in ok]) if ok else np.zeros(1)
    print(f"{len(rows)} ảnh -> giữ {len(ok)} ({100 * len(ok) / max(len(rows), 1):.1f}%), khởi tạo: "
          f"{sum(x['init'] == 'inter' for x in rows)} giao điểm, {sum(x['init'] == 'inter_far' for x in rows)} giao điểm xa, "
          f"{sum(x['init'] == 'pnl' for x in rows)} PnLCalib, "
          f"{sum(x['init'] == '' for x in rows)} không khởi tạo được | sai số nhãn trung vị {np.median(res):.3f} m | "
          f"điểm mốc / ảnh TB {np.mean([x['n_kp'] for x in ok]) if ok else 0:.1f} -> {out}")


if __name__ == "__main__":
    main()
