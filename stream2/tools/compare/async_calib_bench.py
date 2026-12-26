"""Đo `--async-calib` (calibration minimap trên luồng riêng) so với chạy tuần tự, có minimap, không render.

    # Mac (mốc): clip phút 5–8 có sẵn
    python tools/compare/async_calib_bench.py --source clips/v2_m05-08.mp4 --out experiments/async_calib_<ngày>/mac
    # Kaggle: cắt phút 5:00 của 1_720p.mp4 (100 s = 3000 frame, giống clips/v2_m05-08), so với số Mac
    python tools/compare/async_calib_bench.py --source /kaggle/input/.../1_720p.mp4 --start-s 300 \\
        --out /kaggle/working/async_calib --mac experiments/async_calib_2026-12-07/mac/results.json

Các cấu hình (đều --minimap --det-model best.pt --no-video, pitch-every mặc định):
  phi1            detect mọi frame, tuần tự (cấu hình cũ)
  phi3            --phi 3, tuần tự
  phi3_acalib     --phi 3 --async-calib
  phi3_acalib_ocr --phi 3 --async-calib --async-ocr
Tham số sau `--` được truyền thêm cho mọi lần chạy run.py (vd `-- --imgsz 736`).

Kiểm tra: detections/positions/reads của 3 cấu hình phi3 phải giống hệt nhau (luồng riêng không được đổi kết quả).
Ghi results.json + RESULTS.md vào --out.
"""
import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = [("phi1", ["--phi", "1"]),
           ("phi3", ["--phi", "3"]),
           ("phi3_acalib", ["--phi", "3", "--async-calib"]),
           ("phi3_acalib_ocr", ["--phi", "3", "--async-calib", "--async-ocr"])]
STEPS = {"detect+track": "2. detect+track", "pitch calib": "2b. pitch calib", "legibility": "3. legibility",
         "PARSeq": "6. STR (PARSeq)", "chờ hàng đợi calib": "2r. chờ hàng đợi calib",
         "chờ calib xong": "2r. chờ calib xong", "chờ hàng đợi OCR": "2q. chờ hàng đợi OCR"}


def cut_clip(src, start_s, n_frames, dst):
    import cv2
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.release()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", str(start_s), "-i", str(src),
                    "-t", f"{n_frames / fps + 1:.2f}", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                    str(dst)], check=True)


def run(clip, out, frames, extra, log):
    cmd = [sys.executable, str(ROOT / "run.py"), "--source", str(clip), "--det-model", "best.pt", "--minimap",
           "--no-video", "--max-frames", str(frames), "--output", str(out), *extra]
    with open(log, "w") as fh:
        r = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"run.py lỗi (exit {r.returncode}), xem {log}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--start-s", type=float, default=None, help="cắt clip từ giây này (bỏ trống = dùng nguyên --source)")
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--configs", nargs="*", default=[c for c, _ in CONFIGS])
    ap.add_argument("--mac", default=None, help="results.json của lần đo trên Mac để so sánh")
    ap.add_argument("--out", required=True)
    ap.add_argument("extra", nargs=argparse.REMAINDER, help="sau `--`: tham số thêm cho run.py")
    a = ap.parse_args()
    extra = a.extra[1:] if a.extra[:1] == ["--"] else a.extra
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    clip = Path(a.source).resolve()
    if a.start_s is not None:
        clip = out / f"clip_{int(a.start_s)}s.mp4"
        if not clip.exists():
            print(f"cắt {a.source} từ {a.start_s:g} s, {a.frames} frame -> {clip}")
            cut_clip(a.source, a.start_s, a.frames, clip)

    print("warm-up (nạp model, cuDNN / MPS) ...", flush=True)
    run(clip, out / "_warmup", 150, ["--phi", "3", *extra], out / "_warmup.log")

    rows, cfg = [], dict(CONFIGS)
    for name in a.configs:
        print(f"chạy {name} ({' '.join(cfg[name] + extra)}) ...", flush=True)
        run(clip, out / name, a.frames, cfg[name] + extra, out / f"{name}.log")
        t = json.load(open(out / name / clip.stem / "timing.json"))
        st = t["steps"]
        rows.append({"config": name, "wall_s": t["wall_s"], "fps": t["analyse_fps"], "device": t["device"],
                     "pitch_every": t["config"].get("pitch_every"),
                     **{k: st.get(v, {}).get("total_s", 0.0) for k, v in STEPS.items()}})
        print(f"   {t['wall_s']} s, {t['analyse_fps']} fps", flush=True)

    # luồng riêng không được làm đổi kết quả: so với bản tuần tự cùng --phi
    same = {}
    base = out / "phi3" / clip.stem
    for name in a.configs:
        if name.startswith("phi3_") and base.exists():
            d = out / name / clip.stem
            same[name] = {f: (base / f).read_bytes() == (d / f).read_bytes()
                          for f in ("detections.csv", "positions.csv", "reads.csv")}

    mac = {r["config"]: r for r in json.load(open(a.mac))["rows"]} if a.mac and Path(a.mac).exists() else {}
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor() or platform.machine()
    except ImportError:
        gpu = platform.machine()
    res = {"source": str(a.source), "start_s": a.start_s, "frames": a.frames, "extra": extra, "gpu": gpu,
           "rows": rows, "identical_vs_phi3": same}
    json.dump(res, open(out / "results.json", "w"), indent=2, ensure_ascii=False)

    cols = ["wall_s", "fps", "detect+track", "pitch calib", "legibility", "PARSeq", "chờ hàng đợi calib"]
    lines = [f"# --async-calib, {a.frames} frame, có minimap, không render ({gpu})", "",
             f"Nguồn `{a.source}`" + (f" từ {a.start_s:g} s" if a.start_s is not None else "")
             + (f", thêm `{' '.join(extra)}`" if extra else ""), "",
             "| cấu hình | " + " | ".join(cols) + (" | Mac: wall_s | Mac: fps |" if mac else " |"),
             "|---" * (len(cols) + 1 + (2 if mac else 0)) + "|"]
    for r in rows:
        m = mac.get(r["config"], {})
        lines.append(f"| {r['config']} | " + " | ".join(f"{r[c]:g}" for c in cols)
                     + (f" | {m.get('wall_s', '')} | {m.get('fps', '')} |" if mac else " |"))
    lines += ["", "Thời gian từng bước tính bằng giây. Khi có luồng riêng, các bước chạy chồng lên nhau và tranh GPU, "
              "nên cộng lại có thể lớn hơn wall_s.", "",
              "Kết quả giống hệt bản `phi3` tuần tự: "
              + ("; ".join(f"{n}: " + ", ".join(f"{f} {'✓' if ok else '✗ KHÁC'}" for f, ok in v.items())
                           for n, v in same.items()) or "chưa so")]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
