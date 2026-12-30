"""Stream 2: track cầu thủ, chia đội và nhận dạng số áo trong video bóng đá (chạy offline trên file video).

    python run.py --source match.mp4 --output outputs/
"""
import argparse
from pathlib import Path

import config
from pipeline.common.profiler import print_table
from pipeline.common.video import collect_sources, source_name
from pipeline.output import print_summary
from pipeline.player_jersey import PlayerJerseyPipeline


def parse_args():
    """Tham số dòng lệnh."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True,
                    help="video, thư mục chuỗi ảnh (000001.jpg, ...), hoặc thư mục chứa nhiều video / clip")
    ap.add_argument("--output", type=Path, default=Path("outputs"))
    ap.add_argument("--models-dir", default=config.MODELS_DIR)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--max-frames", type=int, default=0, help="chỉ chạy N frame đầu, 0 = cả video")
    ap.add_argument("--no-video", action="store_true", help="không render video kết quả")
    return ap.parse_args()


def main():
    """Xử lý lần lượt từng video."""
    args = parse_args()
    sources = collect_sources(args.source)
    pipe = PlayerJerseyPipeline(args.models_dir, args.device)
    for src in sources:
        name = source_name(src)
        an, res, timing = pipe.process_video(src, args.output, args.max_frames, video=not args.no_video)
        print_summary(name, an, res, timing)
        print_table(timing)
        print(f"  kết quả: {args.output / name}")


if __name__ == "__main__":
    main()
