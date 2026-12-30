"""Luồng đọc frame của stream 1: một nguồn, nhiều queue nhận."""
import logging
import threading
import time

from stream1.frame_queue import Frame, FrameQueue
from stream1.sources import kind_of, open_source

log = logging.getLogger("stream1")


class FrameReader:
    """
        reader = FrameReader("video1.mp4")               # file được phát đúng fps như đang live
        q2 = reader.subscribe("stream2")                 # mọi frame
        q3 = reader.subscribe("stream3", fps=2)          # 2 frame mỗi giây
        with reader:
            for frame in q2: ...                         # mỗi queue đọc ở một luồng riêng

    Sau khi kết thúc, .ended = "eof" (hết video) | "lost" (mất kết nối) | "stopped" (gọi stop) | "error".
    """

    def __init__(self, source, realtime=True, reconnect=30.0, fps=None, max_frames=0):
        """realtime: chỉ có tác dụng với file / thư mục ảnh. True = phát đúng fps, stream nhận chậm thì mất frame, giống
        live; False = đọc nhanh hết mức, không mất frame.
        reconnect: nguồn live mất kết nối thì thử nối lại tối đa bấy nhiêu giây.
        fps: ghi đè khi nguồn báo sai. max_frames: 0 = tới hết."""
        self.source, self.kind = source, kind_of(source)
        self.live = self.kind in ("live", "hls")
        self.realtime = realtime or self.live
        self.reconnect, self.max_frames = reconnect, max_frames
        self._src = open_source(source)                    # mở ngay để sai đường dẫn thì báo lỗi tại đây
        self.fps = fps or self._src.fps
        self.queues = []
        self.frames_read = 0
        self.ended = None
        self._stop = threading.Event()
        self._thread = None

    def subscribe(self, name, maxsize=50, fps=None, drop=None):
        """Thêm một queue nhận, xem FrameQueue. drop mặc định: bỏ frame cũ khi chạy đúng nhịp, chờ khi đọc nhanh hết mức."""
        if self._thread is not None:
            raise RuntimeError("phải subscribe trước khi start, nếu không queue sẽ thiếu các frame đầu")
        if drop is None:
            drop = self.realtime
        q = FrameQueue(name, maxsize, drop, fps)
        self.queues.append(q)
        return q

    def start(self):
        """Bắt đầu đọc ở luồng riêng."""
        if self._thread is not None:
            raise RuntimeError("FrameReader chỉ start được một lần")
        self._thread = threading.Thread(target=self._run, name="stream1", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        """Dừng đọc. Frame đã nằm trong queue vẫn lấy ra được."""
        self._stop.set()
        self._end_queues()                                 # gỡ luồng đọc nếu nó đang chờ queue đầy
        if self._thread is None:
            self._src.close()
        else:
            self._thread.join(timeout=10)

    __enter__ = start

    def __exit__(self, *_):
        """Ra khỏi with thì dừng."""
        self.stop()

    def _end_queues(self, error=None):
        """Báo mọi queue là nguồn đã hết."""
        for q in self.queues:
            q._end(error)

    def _run(self):
        """Thân của luồng đọc."""
        error = None
        try:
            self.ended = self._read_all()
        except Exception as e:                             # noqa: BLE001 - chuyển lỗi sang luồng của stream nhận
            log.exception("stream 1 lỗi")
            self.ended, error = "error", e
        finally:
            self._src.close()
            self._end_queues(error)

    def _read_all(self):
        """Đọc và phát từng frame -> lý do kết thúc."""
        self._start = self._opened = time.monotonic()      # lúc bắt đầu, lúc mở nguồn gần nhất
        self._base, self._since_open = 0.0, 0              # pts lúc mở nguồn, số frame từ lúc đó
        while not self._stop.is_set():
            image = self._src.read()
            if image is None:
                if not self.live:
                    return "eof"
                if not self._reopen():
                    return "stopped" if self._stop.is_set() else "lost"
                continue
            times = self._frame_times()
            if times is None:
                return "stopped"
            image.flags.writeable = False
            frame = Frame(self.frames_read, *times, image)
            self.frames_read += 1
            self._since_open += 1
            for q in self.queues:
                q._put(frame)
            if self.max_frames and self.frames_read >= self.max_frames:
                return "eof"
        return "stopped"

    def _frame_times(self):
        """-> (pts, captured) của frame vừa đọc, chờ tới đúng nhịp nếu cần. None = bị dừng trong lúc chờ."""
        now = time.monotonic()
        if self.kind == "live":                            # rtsp / camera đã tự có nhịp
            if self.frames_read == 0:
                self._start = now
            return now - self._start, now

        offset = self._since_open / self.fps
        pts = self._base + offset
        if not self.realtime:
            return pts, now
        if self._since_open == 0:
            self._opened = now                             # tính nhịp từ frame đầu, không tính thời gian mở nguồn
        due = self._opened + offset
        if due > now and self._stop.wait(due - now):
            return None
        if self.kind == "hls":
            return pts, max(due, now)
        return pts, due                                    # file giả lập live: giải mã chậm cũng tính vào độ trễ

    def _reopen(self):
        """Nối lại nguồn live -> True nếu được."""
        self._src.close()
        log.warning("mất kết nối sau frame %d, thử nối lại trong %.0f giây", self.frames_read - 1, self.reconnect)
        deadline = time.monotonic() + self.reconnect
        while time.monotonic() < deadline and not self._stop.is_set():
            try:
                self._src = open_source(self.source)
            except OSError:                                # gồm cả ConnectionError
                self._stop.wait(1.0)
                continue
            log.warning("đã nối lại")
            self._opened, self._since_open = time.monotonic(), 0
            self._base = self._opened - self._start
            return True
        return False
