"""So sánh nhiều backend calibration trên các frame mẫu của 1 hay nhiều video.

    python tools/compare/calib_compare.py clips/v2_m10-15.mp4 clips/v2_m05-08.mp4 --every 30 \\
        --backends MV SV models/football-pitch-detection.pt --out experiments/calib_<date>

Backend: `SV` / `MV` = PnLCalib với models/pnlcalib_<tag>_{kp,lines}.pth; đường dẫn `.pt` = YOLO-pose 32 điểm theo
thứ tự Roboflow sports (vd football-pitch-detection.pt). Backend ĐẦU TIÊN là mốc so sánh.

Mỗi frame mẫu: chạy PitchCalibrator.measure (keypoints -> H + lọc reprojection + lật gương + kiểm tra hợp lý) với
từng backend. Ghi results.csv (frame, có H?, lỗi, lật gương, ms), in tỉ lệ có H, độ lệch so với mốc khi cả 2 cùng
có H (trung vị khoảng cách 9 điểm phần dưới frame chiếu lên sân, mét), và vẽ ảnh kiểm tra (vạch sân chiếu ngược lên
frame, mỗi backend 1 ô) cho các frame mà các backend không đồng ý: chỉ một số có H, hoặc lệch mốc > --disagree-m.

Mỗi H còn được giải ra tham số camera (pipeline.field.pitch.camera_from_H: chiều cao, vị trí, tilt, roll, FOV) -> cột
<tag>_height, _camx, ... và LUÔN đo với camera gate TẮT (để chọn ngưỡng gate offline). --thumbs lưu ảnh vạch sân
chiếu ngược của backend mốc cho MỌI frame có H (để gán nhãn đúng/sai). --start/--end (giây) lấy mẫu 1 đoạn video dài.
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from pipeline.field.calib_pnl import PnLCalibModel  # noqa: E402
from pipeline.field.pitch import PitchCalibrator, PitchConfig, _view_rows, camera_from_H, pitch_lines, project  # noqa: E402

CAM_KEYS = ("height", "cam_x", "cam_y", "tilt_deg", "roll_deg", "fov_deg")

COLORS = [(0, 255, 0), (0, 0, 255), (255, 128, 0), (255, 0, 255), (0, 255, 255)]


def overlay(frame, H, color):
    im = frame.copy()
    if H is None:
        return im
    Hinv = np.linalg.inv(H)
    lines, _ = pitch_lines(PitchConfig())
    for ln in lines:
        p, w = project(Hinv, ln)
        ok = (w > 0) & np.all(np.isfinite(p), 1) & (np.abs(p) < 1e5).all(1)
        pts = p[ok].astype(np.int32)
        if len(pts) > 1:
            cv2.polylines(im, [pts], False, color, 2, cv2.LINE_AA)
    return im


def make_calibrator(spec, dev, cfg, kpt_conf):
    """(tên ngắn, PitchCalibrator) cho 1 backend."""
    common = dict(max_reproj_px=config.PNL_MAX_REPROJ_PX, mirror=config.PITCH_MIRROR, camera_gate=None)
    if spec.endswith(".pt"):
        p = Path(spec)
        name = p.stem if p.stem not in ("best", "last") else "_".join(p.parts[-4:-2])[-24:]
        return name, PitchCalibrator(p, dev, cfg, imgsz=config.PITCH_IMGSZ, det_conf=config.PITCH_DET_CONF,
                                     kpt_conf=kpt_conf, ransac_m=config.PITCH_RANSAC_M,
                                     max_reproj_m=config.PITCH_MAX_REPROJ_M, **common)
    md = Path(config.MODELS_DIR)
    pnl = PnLCalibModel(md / f"pnlcalib_{spec}_kp.pth", md / f"pnlcalib_{spec}_lines.pth", dev)
    return spec, PitchCalibrator(None, dev, cfg, pnl=pnl, **common)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--backends", nargs="+", default=["SV", "MV"],
                    help="SV | MV | đường dẫn .pt (YOLO-pose 32 điểm). Cái đầu tiên là mốc.")
    ap.add_argument("--names", nargs="*", default=None, help="tên hiển thị cho từng backend (cùng thứ tự)")
    ap.add_argument("--kpt-conf", type=float, default=config.PITCH_KPT_CONF, help="(backend .pt) ngưỡng conf điểm")
    ap.add_argument("--every", type=int, default=30)
    ap.add_argument("--disagree-m", type=float, default=5.0)
    ap.add_argument("--max-sheets", type=int, default=60)
    ap.add_argument("--start", type=float, default=0.0, help="giây bắt đầu lấy mẫu (mỗi video)")
    ap.add_argument("--end", type=float, default=None, help="giây kết thúc lấy mẫu (mặc định hết video)")
    ap.add_argument("--thumbs", action="store_true", help="lưu thumbs/<video>_f<frame>.jpg cho mọi frame mốc có H")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    out = Path(a.out)
    (out / "sheets").mkdir(parents=True, exist_ok=True)
    if a.thumbs:
        (out / "thumbs").mkdir(exist_ok=True)
    cfg = PitchConfig()
    cals = {}
    for i, spec in enumerate(a.backends):
        name, cal = make_calibrator(spec, dev, cfg, a.kpt_conf)
        cals[a.names[i] if a.names and i < len(a.names) else name] = cal
    tags = list(cals)
    ref = tags[0]
    print(f"backends: {tags} (mốc: {ref}), device {dev}")
    rows, n_sheet = [], 0
    for vp in a.videos:
        cap = cv2.VideoCapture(vp)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        f0 = int(round(a.start * fps))
        n = min(n, int(round(a.end * fps))) if a.end is not None else n
        for f in range(f0, n, a.every):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, im = cap.read()
            if not ok:
                break
            Hs, r = {}, {"video": Path(vp).stem, "frame": f}
            for tag, cal in cals.items():
                m0 = cal.n_mirror
                t0 = time.perf_counter()
                H, info = cal.measure(im)
                if dev == "mps":
                    torch.mps.synchronize()
                r[f"{tag}_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                Hs[tag] = H
                r[f"{tag}_ok"] = int(H is not None)
                r[f"{tag}_err"] = round(float(info.get("rep_err_px", info.get("err_m", np.nan))), 2)
                r[f"{tag}_nkp"] = int(info.get("n_kp", 0))
                r[f"{tag}_mirror"] = cal.n_mirror - m0
                cam = camera_from_H(H, im.shape) if H is not None else None
                r[f"{tag}_cam_ok"] = int(cam is not None)
                for k in CAM_KEYS:
                    r[f"{tag}_{k}"] = round(cam[k], 2) if cam else np.nan
            if a.thumbs and Hs[ref] is not None:
                x = cv2.resize(overlay(im, Hs[ref], COLORS[0]), (480, 270))
                cv2.putText(x, f"{r['video']} f{f}", (6, 262), 0, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
                cv2.imwrite(str(out / "thumbs" / f"{r['video']}_f{f:06d}.jpg"), x, [cv2.IMWRITE_JPEG_QUALITY, 85])
            g = _view_rows(im.shape)
            pref = project(Hs[ref], g)[0] if Hs[ref] is not None else None
            disagree = len({Hs[t] is None for t in tags}) > 1
            for tag in tags[1:]:
                d = np.nan
                if pref is not None and Hs[tag] is not None:
                    d = float(np.median(np.linalg.norm(project(Hs[tag], g)[0] - pref, axis=1)))
                r[f"{tag}_diff_m"] = round(d, 2)
                disagree |= bool(np.isfinite(d) and d > a.disagree_m)
            rows.append(r)
            if disagree and n_sheet < a.max_sheets:
                tiles = []
                for k, tag in enumerate(tags):
                    x = cv2.resize(overlay(im, Hs[tag], COLORS[k % len(COLORS)]), (640, 360))
                    d = r.get(f"{tag}_diff_m", np.nan)
                    cv2.putText(x, f"{r['video']} f{f} {tag}: {'H' if Hs[tag] is not None else 'none'}"
                                + (f" diff {d:.1f}m" if np.isfinite(d) else ""), (8, 350), 0, 0.6, (0, 255, 255), 2)
                    tiles.append(x)
                cv2.imwrite(str(out / "sheets" / f"{r['video']}_f{f:05d}.jpg"), np.hstack(tiles),
                            [cv2.IMWRITE_JPEG_QUALITY, 80])
                n_sheet += 1
            print(f"\r{r['video']} {f}/{n}", end="", flush=True)
    print()
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    for vid in sorted({r["video"] for r in rows}) + ["TỔNG"]:
        rr = [r for r in rows if vid == "TỔNG" or r["video"] == vid]
        print(f"{vid}: {len(rr)} frame mẫu")
        for tag in tags:
            ms = np.median([r[f"{tag}_ms"] for r in rr[1:]] or [np.nan])   # bỏ frame đầu (warm-up)
            s = (f"  {tag:>24}: có H {sum(r[f'{tag}_ok'] for r in rr):4d} | lật gương "
                 f"{sum(r[f'{tag}_mirror'] for r in rr):3d} | {ms:6.0f} ms/frame")
            if tag != ref:
                both = [r for r in rr if r[f"{ref}_ok"] and r[f"{tag}_ok"]]
                diffs = np.array([r[f"{tag}_diff_m"] for r in both])
                s += (f" | cả 2 {len(both)}, chỉ {ref} {sum(r[f'{ref}_ok'] and not r[f'{tag}_ok'] for r in rr)}"
                      f", chỉ {tag} {sum(r[f'{tag}_ok'] and not r[f'{ref}_ok'] for r in rr)}")
                if len(diffs):
                    s += (f" | lệch trung vị {np.median(diffs):.2f} m, > {a.disagree_m:g} m: "
                          f"{int((diffs > a.disagree_m).sum())}")
            print(s)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
