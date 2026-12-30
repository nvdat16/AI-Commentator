"""Chạy thử stream 1 với hai stream nhận giả: python -m stream1 --source video1.mp4 --seconds 10"""
import argparse
import logging
import threading
import time

import numpy as np

from stream1 import FrameReader


def parse_args():
    """Tham số dòng lệnh."""
    ap = argparse.ArgumentParser(prog="python -m stream1", description="Kiểm tra nguồn video và queue frame.")
    ap.add_argument("--source", required=True, help="file video, thư mục ảnh, link rtsp / rtmp / m3u8, số camera")
    ap.add_argument("--seconds", type=float, default=10, help="0 = tới hết")
    ap.add_argument("--no-realtime", action="store_true", help="đọc file nhanh hết mức thay vì phát đúng fps")
    ap.add_argument("--maxsize", type=int, default=50, help="số frame tối đa trong queue stream 2")
    ap.add_argument("--stream3-fps", type=float, default=2)
    return ap.parse_args()


def consume(q, ages, shapes):
    """Đọc hết queue, ghi độ trễ (ms) và cỡ ảnh của từng frame."""
    for frame in q:
        ages.append(frame.age * 1000)
        shapes.add(frame.image.shape)


def main():
    """Đọc nguồn, in tốc độ, số frame bị bỏ và độ trễ."""
    args = parse_args()
    logging.basicConfig(format="[%(name)s] %(message)s")
    reader = FrameReader(args.source, realtime=not args.no_realtime)
    reader.max_frames = round(args.seconds * reader.fps)
    pace = "đúng nhịp live" if reader.realtime else "nhanh hết mức"
    print(f"Nguồn: {reader.kind}, {reader.fps:.2f} fps, {pace}")

    queues = [reader.subscribe("stream2", args.maxsize), reader.subscribe("stream3", fps=args.stream3_fps)]
    ages = {q.name: [] for q in queues}
    shapes = set()
    threads = [threading.Thread(target=consume, args=(q, ages[q.name], shapes)) for q in queues]
    t0 = time.monotonic()
    with reader:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    seconds = time.monotonic() - t0
    if not reader.frames_read:
        raise SystemExit("Nguồn mở được nhưng không đọc được frame nào.")

    h, w = shapes.pop()[:2]
    print(f"Ảnh {w}x{h}, đọc {reader.frames_read} frame trong {seconds:.1f} giây "
          f"({reader.frames_read / seconds:.1f} fps), kết thúc: {reader.ended}")
    for q in queues:
        p50, p95 = np.percentile(ages[q.name], [50, 95])
        print(f"  {q.name}: nhận {len(ages[q.name])}, bỏ {q.dropped}, trễ trong queue p50 {p50:.1f} ms, p95 {p95:.1f} ms")


if __name__ == "__main__":
    main()
