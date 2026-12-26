"""Đo tốc độ toàn pipeline trên đoạn video dài 1 s, 5 s, 10 s (hoặc tuỳ chọn) — trả lời "xử lý N giây video mất bao lâu".

    python tools/compare/benchmark.py --source ../video1.mp4 --start-frame 3400 --durations 1 5 10 \\
        --out experiments/benchmark_<ngày>/jersey -- --det-model best.pt
    python tools/compare/benchmark.py ... --out .../minimap -- --det-model best.pt --minimap

Mọi tham số sau `--` được truyền nguyên cho run.py. Cắt các đoạn bắt đầu từ --start-frame (nên chọn đoạn đang đá,
không phải intro), rồi đo:
  - import:  thời gian import torch/ultralytics/run.py (1 lần / tiến trình);
  - init:    nạp model (legibility, PARSeq, pose, pitch...) trong PlayerJerseyPipeline.__init__ (1 lần);
  - cold:    lần xử lý ĐẦU TIÊN (đoạn ngắn nhất) — gồm warm-up GPU/MPS, nạp detector;
  - warm:    mỗi độ dài chạy --repeats lần sau warm-up, lấy trung vị; tách analyse (pass 1) / tổng hợp+nối / render.
  "1 lần chạy run.py trên clip N s" ~= import + init + cold(N);  pipeline đã nạp sẵn (service) ~= warm(N).
Ghi results.json + RESULTS.md vào --out.
"""
import time

T_IMPORT0 = time.perf_counter()
import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import cv2  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import run  # noqa: E402

T_IMPORT = time.perf_counter() - T_IMPORT0

# gom các bước của StepTimer thành nhóm dễ đọc
GROUPS = {
    "detect+track": ["2. detect+track"],
    "detect (--det-batch)": ["2d. detect (luồng riêng)"],
    "pitch calib (minimap)": ["2b. pitch calib"],
    "shot detect": ["2a. shot detect"],
    "ball": ["2c. ball detect"],
    "leg-head": ["3a. leg-head"],
    "legibility": ["3. legibility"],
    "pose": ["4. pose (model riêng)"],
    "PARSeq": ["6. STR (PARSeq)"],
    "jersey YOLO (digits)": ["6. STR (YOLO digits)"],
    "team": ["5b. team color sample", "7c. team clustering"],
    "re-ID": ["5c. re-ID embed"],
    "decode": ["1. decode frame"],
    "fill H + smooth + link": ["7a. fill homography gaps", "7b. smooth positions", "7d. link identities"],
    "reid-memory": ["5e. reid-memory: giữ crop", "7g. reid-memory: chọn crop", "7h. reid-memory: OSNet",
                    "7i. reid-memory: cắt", "7j. reid-memory: nối"],
    "render + encode": ["9. render video", "10. ffmpeg -> H.264"],
}


def cut_clip(src, start, n, dst):
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    w, h = int(cap.get(3)), int(cap.get(4))
    wr = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    k = 0
    for k in range(n):
        ok, f = cap.read()
        if not ok:
            break
        wr.write(f)
    wr.release()
    return fps, k + 1, (w, h)


def one_run(pipe, clip, out_root, quiet):
    sink = io.StringIO()
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(sink) if quiet else contextlib.nullcontext():
        pipe.process_video(clip, out_root)
    wall = time.perf_counter() - t0
    timing = json.loads((out_root / clip.stem / "timing.json").read_text())
    steps = timing["steps"]
    groups = {g: round(sum(steps[s]["total_s"] for s in ss if s in steps), 3) for g, ss in GROUPS.items()}
    groups = {g: v for g, v in groups.items() if v > 0}
    analyse = timing["frames"] / timing["analyse_fps"] if timing.get("analyse_fps") else None
    render = groups.get("render + encode", 0.0)
    return {"wall_s": round(wall, 3), "analyse_s": round(analyse, 3) if analyse else None,
            "post_s": round(wall - (analyse or 0) - render, 3), "render_s": round(render, 3), "groups": groups,
            "frames": timing["frames"]}


def main():
    argv = sys.argv[1:]
    pipe_argv = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--start-frame", type=int, default=0)
    ap.add_argument("--durations", type=float, nargs="+", default=[1, 5, 10])
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verbose", action="store_true", help="in log của run.py")
    a = ap.parse_args(own)

    out = Path(a.out)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    clips = []
    for d in a.durations:
        cap = cv2.VideoCapture(a.source)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        cap.release()
        n = int(round(d * fps))
        p = out / "clips" / f"clip_{d:g}s.mp4"
        _, n_got, size = cut_clip(a.source, a.start_frame, n, p)
        clips.append((d, p, n_got))
    print(f"[bench] import {T_IMPORT:.1f}s | clips: {[(d, n) for d, _, n in clips]} | run.py {' '.join(pipe_argv)}")

    t0 = time.perf_counter()
    args = run.parse_args(["--source", str(clips[0][1]), "--output", str(out / "runs"), *pipe_argv])
    with contextlib.redirect_stdout(io.StringIO()) if not a.verbose else contextlib.nullcontext():
        pipe = run.PlayerJerseyPipeline(args)
    t_init = time.perf_counter() - t0
    print(f"[bench] init (nạp model) {t_init:.1f}s, device={pipe.device}")

    cold = one_run(pipe, clips[0][1], out / "runs" / "cold", not a.verbose)
    print(f"[bench] cold {clips[0][0]:g}s: {cold['wall_s']:.1f}s")

    rows = []
    for d, clip, n in clips:
        reps = [one_run(pipe, clip, out / "runs" / f"r{i}", not a.verbose) for i in range(a.repeats)]
        med = sorted(reps, key=lambda r: r["wall_s"])[len(reps) // 2]
        row = {"video_s": d, "frames": n, "wall_s_runs": [r["wall_s"] for r in reps],
               "wall_s": round(statistics.median(r["wall_s"] for r in reps), 3),
               "analyse_s": med["analyse_s"], "post_s": med["post_s"], "render_s": med["render_s"],
               "groups": med["groups"]}
        row["x_realtime"] = round(row["wall_s"] / d, 2)
        row["fps"] = round(n / row["wall_s"], 2)
        rows.append(row)
        print(f"[bench] {d:g}s ({n} frame): {row['wall_s']:.1f}s (x{row['x_realtime']} realtime, {row['fps']} fps) "
              f"= analyse {row['analyse_s']}s + tổng hợp/nối {row['post_s']}s + render {row['render_s']}s")

    # 1 lần chạy run.py trên clip N s = import + init + warm-up lần đầu (cold - warm của cùng clip) + xử lý warm
    warmup = max(0.0, cold["wall_s"] - rows[0]["wall_s"])
    for r in rows:
        r["one_shot_s"] = round(T_IMPORT + t_init + warmup + r["wall_s"], 1)
    res = {"source": a.source, "start_frame": a.start_frame, "run_args": pipe_argv, "device": pipe.device,
           "machine": f"{platform.machine()} {platform.platform()}", "import_s": round(T_IMPORT, 2),
           "init_s": round(t_init, 2), "warmup_s": round(warmup, 2), "cold": cold, "warm": rows,
           "ffmpeg": bool(run.shutil.which("ffmpeg")), "encoder": run.pick_encoder(args.encoder)}
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))

    md = [f"# Benchmark: `run.py {' '.join(pipe_argv)}`", "",
          f"- Nguồn: `{a.source}` từ frame {a.start_frame}; device `{pipe.device}` ({res['machine']}); "
          f"encoder video: `{res['encoder']}`" + ("" if res["ffmpeg"] else " (không có ffmpeg)"),
          f"- Import thư viện: {res['import_s']} s; nạp model (init): {res['init_s']} s; "
          f"lần chạy đầu ({clips[0][0]:g} s video): {cold['wall_s']} s (warm-up GPU ~{res['warmup_s']} s)", "",
          "| Video | Frame | Xử lý (warm) | x realtime | FPS | Analyse | Tổng hợp/nối | Render | 1 lần `run.py` (import+init+xử lý) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['video_s']:g} s | {r['frames']} | {r['wall_s']:.1f} s | {r['x_realtime']} | {r['fps']} | "
                  f"{r['analyse_s']} s | {r['post_s']} s | {r['render_s']} s | ~{r['one_shot_s']} s |")
    md += ["", "Thời gian theo nhóm bước (giây, lần chạy trung vị):", "",
           "| Bước | " + " | ".join(f"{r['video_s']:g} s" for r in rows) + " |",
           "|---|" + "---|" * len(rows)]
    for g in GROUPS:
        if any(g in r["groups"] for r in rows):
            md.append(f"| {g} | " + " | ".join(f"{r['groups'].get(g, 0):.2f}" for r in rows) + " |")
    (out / "RESULTS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
