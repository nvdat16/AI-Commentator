"""Mở nguồn video. Mỗi nguồn có .fps và .read() -> ảnh BGR, hoặc None khi hết / mất kết nối.

  file      video.mp4, hoặc link http tới một file video
  images    thư mục ảnh tên là số (img1/ của SoccerNet GSR), 25 fps
  hls       link .m3u8: live, nhưng server gửi từng cụm vài giây nên stream 1 phải phát lại đúng nhịp
  live      rtsp / rtmp / udp / srt, hoặc số thứ tự camera: frame tới lúc nào nhận lúc đó
"""
from pathlib import Path
from urllib.parse import urlparse

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
DEFAULT_FPS = 25.0
TIMEOUT_MS = 5000          # mở / đọc link quá lâu thì coi như mất kết nối


def kind_of(source):
    """Loại nguồn: file | images | hls | live."""
    s = str(source)
    if s.isdigit():
        return "live"
    if "://" in s:
        url = urlparse(s)
        if url.path.lower().endswith(".m3u8"):
            return "hls"
        return "file" if url.scheme in ("http", "https", "file") else "live"
    return "images" if Path(s).is_dir() else "file"


def open_source(source):
    """Mở nguồn theo loại, lỗi ngay nếu không mở được."""
    if kind_of(source) == "images":
        return ImageFolder(source)
    return Capture(source)


def _open_capture(source):
    """Tạo cv2.VideoCapture cho camera, link hoặc file."""
    if source.isdigit():
        return cv2.VideoCapture(int(source))
    if "://" in source:
        timeouts = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, TIMEOUT_MS, cv2.CAP_PROP_READ_TIMEOUT_MSEC, TIMEOUT_MS]
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG, timeouts)
    if not Path(source).is_file():
        raise FileNotFoundError(f"không thấy video: {source}")
    return cv2.VideoCapture(source)


class Capture:
    """Nguồn đọc bằng OpenCV: file, link, camera."""

    def __init__(self, source):
        """Mở nguồn và lấy fps."""
        self.cap = _open_capture(str(source))
        if not self.cap.isOpened():
            raise ConnectionError(f"không mở được nguồn: {source}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 240 else DEFAULT_FPS     # link live hay báo 0 hoặc 90000

    def read(self):
        """Ảnh kế tiếp | None."""
        ok, image = self.cap.read()
        return image if ok else None

    def close(self):
        """Đóng nguồn."""
        self.cap.release()


class ImageFolder:
    """Nguồn là thư mục ảnh tên là số."""
    fps = DEFAULT_FPS

    def __init__(self, source):
        """Sắp ảnh theo số trong tên."""
        files = [f for f in Path(source).iterdir() if f.suffix.lower() in IMAGE_EXTS]
        if not files or not all(f.stem.isdigit() for f in files):
            raise ValueError(f"thư mục phải chỉ gồm ảnh tên là số (000001.jpg, ...): {source}")
        self.files = iter(sorted(files, key=lambda f: int(f.stem)))

    def read(self):
        """Ảnh kế tiếp | None."""
        f = next(self.files, None)
        if f is None:
            return None
        image = cv2.imread(str(f))
        if image is None:
            raise ValueError(f"ảnh hỏng: {f}")
        return image

    def close(self):
        """Không có gì để đóng."""
