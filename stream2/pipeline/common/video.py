"""Đọc nguồn video và ghi video kết quả."""
import functools
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

import config

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SEQ_FPS = 25.0             # chuỗi ảnh không mang fps; SoccerNet GSR = 25


def seq_images(folder):
    """Ảnh đã sắp của thư mục chỉ gồm ảnh tên là số (000001.jpg, ...), None nếu không phải chuỗi ảnh."""
    if not folder.is_dir():
        return None
    images = [f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTS]
    if not images or not all(f.stem.isdigit() for f in images):
        return None
    return sorted(images, key=lambda f: int(f.stem))


def collect_sources(source):
    """1 video, 1 chuỗi ảnh, hoặc thư mục chứa nhiều video / clip (<clip>/img1/ hay <clip>/) -> list đường dẫn."""
    root = Path(source)
    if root.is_file() or seq_images(root):
        return [root]
    if not root.is_dir():
        raise SystemExit(f"Không tìm thấy video trong {source}")
    entries = sorted(root.iterdir())
    found = [f for f in entries if f.suffix.lower() in VIDEO_EXTS]
    for folder in entries:
        if seq_images(folder / "img1"):
            found.append(folder / "img1")
        elif seq_images(folder):
            found.append(folder)
    if not found:
        raise SystemExit(f"Không tìm thấy video trong {source}")
    return found


def source_name(src):
    """Tên thư mục output: tên video, hoặc tên clip của chuỗi ảnh (SNGS-021/img1 -> SNGS-021)."""
    if not src.is_dir():
        return src.stem
    return src.parent.name if src.name == "img1" else src.name


def video_info(src):
    """-> (fps, số frame | None, (rộng, cao))."""
    if src.is_dir():
        images = seq_images(src)
        h, w = cv2.imread(str(images[0])).shape[:2]
        return SEQ_FPS, len(images), (w, h)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"Không mở được video {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or SEQ_FPS
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, n_frames, size


def read_frames(src, max_frames=0):
    """Yield (số frame từ 0, ảnh BGR). max_frames = 0: cả video."""
    if src.is_dir():
        for idx, f in enumerate(seq_images(src)[:max_frames or None]):
            yield idx, cv2.imread(str(f))
        return
    cap = cv2.VideoCapture(str(src))
    idx = 0
    while not max_frames or idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        yield idx, frame
        idx += 1
    cap.release()


def _encoder_works(args):
    """Encode thử 1 clip nhỏ: h264_nvenc có trong bản build chưa chắc chạy được."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=256x144:r=25:d=0.2",
           *args, "-pix_fmt", "yuv420p", "-f", "null", "-"]
    try:
        run = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
    except subprocess.TimeoutExpired:
        return False
    return run.returncode == 0


@functools.lru_cache(maxsize=None)
def pick_encoder():
    """Encoder ffmpeg đầu tiên chạy được, hoặc 'mp4v' (OpenCV)."""
    if shutil.which("ffmpeg"):
        for name, args in config.VIDEO_ENCODERS.items():
            if _encoder_works(args):
                return name
    print("[video] không có ffmpeg H.264 -> ghi mp4v (trình duyệt không xem được)")
    return "mp4v"


class VideoSink:
    """Ghi frame BGR thẳng vào ffmpeg qua stdin, encode song song với vòng vẽ. Không có ffmpeg -> mp4v (OpenCV)."""

    def __init__(self, dst, fps, size):
        """size = (rộng, cao)."""
        self.dst = Path(dst)
        self.size = tuple(int(v) for v in size)
        self.encoder = pick_encoder()
        self.proc = self.writer = None
        if self.encoder == "mp4v":
            self.writer = cv2.VideoWriter(str(self.dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, self.size)
        else:
            self._start_ffmpeg(fps)

    def _start_ffmpeg(self, fps):
        """Mở tiến trình ffmpeg nhận frame thô."""
        w, h = self.size
        pad = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"] if w % 2 or h % 2 else []   # yuv420p cần cạnh chẵn
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-",
               *pad, *config.VIDEO_ENCODERS[self.encoder], "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(self.dst)]
        self._err = tempfile.TemporaryFile()           # stderr ra file: không bao giờ nghẽn pipe
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._err)

    def write(self, frame):
        """Ghi 1 frame."""
        if self.writer is not None:
            self.writer.write(frame)
            return
        if (frame.shape[1], frame.shape[0]) != self.size or frame.dtype != np.uint8:
            self._fail(f"frame {frame.shape} {frame.dtype} không khớp kích thước khai báo {self.size}")
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame).data)
        except BrokenPipeError:
            self._fail("ffmpeg dừng giữa chừng")

    def close(self):
        """Chờ encode xong rồi đóng file."""
        if self.writer is not None:
            self.writer.release()
            return
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        if self.proc.wait() != 0:
            self._fail(f"ffmpeg thoát với mã {self.proc.returncode}")
        self._err.close()

    def _fail(self, why):
        """Dừng ffmpeg và ném lỗi kèm stderr của nó."""
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self._err.seek(0)
        stderr = self._err.read().decode(errors="replace").strip()[-2000:]
        raise RuntimeError(f"Ghi video {self.dst} ({self.encoder}) lỗi: {why}\n{stderr}")
