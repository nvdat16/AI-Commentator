"""Stream 1: đọc video (file, thư mục ảnh, link live, camera) và phát frame vào queue cho stream 2, stream 3."""
from stream1.frame_queue import Frame, FrameQueue
from stream1.reader import FrameReader

__all__ = ["Frame", "FrameQueue", "FrameReader"]
