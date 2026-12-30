"""python -m unittest stream1.tests.test_stream1 (chạy ở thư mục gốc repo)"""
import queue
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from stream1 import FrameReader
from stream1.sources import kind_of

N = 50


def picture(i):
    return np.full((72, 128, 3), 4 * i, np.uint8)


class FakeCapture:
    """Nguồn live giả: mỗi lần mở cho vài frame rồi mất kết nối."""
    plan = []                      # số frame của từng lần mở; "down" = mở không được

    def __init__(self, _source):
        step = self.plan.pop(0) if self.plan else "down"
        if step == "down":
            raise ConnectionError("down")
        self.left, self.fps = step, 25.0

    def read(self):
        if self.left == 0:
            return None
        self.left -= 1
        time.sleep(0.005)
        return picture(1)

    def close(self):
        pass


class Stream1Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = str(Path(cls.tmp.name) / "v.mp4")
        w = cv2.VideoWriter(cls.video, cv2.VideoWriter_fourcc(*"mp4v"), 25, (128, 72))
        for i in range(N):
            w.write(picture(i))
        w.release()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def folder(self, names):
        d = Path(tempfile.mkdtemp(dir=self.tmp.name))
        for i, name in enumerate(names):
            cv2.imwrite(str(d / name), picture(i))
        return d

    def test_reads_every_frame_in_order(self):
        reader = FrameReader(self.video, realtime=False)
        q = reader.subscribe("a", maxsize=4)               # queue nhỏ + nhận chậm: vẫn không được mất frame
        got = []
        with reader:
            for f in q:
                got.append(f)
                time.sleep(0.001)
        cap = cv2.VideoCapture(self.video)
        self.assertEqual([f.index for f in got], list(range(N)))
        for f in got:
            self.assertTrue(np.array_equal(f.image, cap.read()[1]))
        self.assertEqual((reader.ended, q.dropped, q.accepted), ("eof", 0, N))

    def test_low_fps_queue(self):
        reader = FrameReader(self.video, realtime=False)
        q = reader.subscribe("s3", fps=2)
        with reader:
            self.assertEqual([f.index for f in q], [0, 13, 25, 38])       # 0 / 0,5 / 1 / 1,5 giây ở 25 fps

    def test_realtime_pace(self):
        reader = FrameReader(self.video, max_frames=26)
        q = reader.subscribe("a")
        t0 = time.monotonic()
        with reader:
            for f in q:
                self.assertGreaterEqual(time.monotonic() - t0, f.pts - 1e-3)      # không frame nào tới trước giờ
        self.assertAlmostEqual(time.monotonic() - t0, 1.0, delta=0.3)

    def test_slow_consumer_drops_oldest_and_spares_others(self):
        reader = FrameReader(self.video)
        slow, fast = reader.subscribe("slow", maxsize=3), reader.subscribe("fast")
        got = {"slow": [], "fast": []}

        def consume(q, wait):
            for f in q:
                got[q.name].append((f.index, f.age))
                time.sleep(wait)
        threads = [threading.Thread(target=consume, args=a) for a in ((slow, 0.1), (fast, 0))]
        with reader:
            [t.start() for t in threads]
            [t.join() for t in threads]
        idx = [i for i, _ in got["slow"]]
        self.assertEqual([i for i, _ in got["fast"]], list(range(N)))
        self.assertGreater(slow.dropped, 0)
        self.assertEqual(len(idx) + slow.dropped, N)
        self.assertEqual(idx, sorted(set(idx)))
        self.assertEqual(idx[-1], N - 1)                   # frame mới nhất không bị bỏ
        self.assertLess(max(age for _, age in got["slow"]), 0.6)     # trễ bị chặn bởi maxsize, không cộng dồn

    def test_closed_queue_does_not_block_reader(self):
        reader = FrameReader(self.video, realtime=False)
        quit_early, stay = reader.subscribe("a", maxsize=2), reader.subscribe("b", maxsize=N)
        with reader:
            quit_early.get(timeout=2)
            quit_early.close()
            self.assertEqual(sum(1 for _ in stay), N)
        self.assertIsNone(quit_early.get(timeout=1))

    def test_stop_while_reader_waits_on_full_queue(self):
        reader = FrameReader(self.video, realtime=False)
        q = reader.subscribe("a", maxsize=2)
        reader.start()
        time.sleep(0.2)
        t0 = time.monotonic()
        reader.stop()
        self.assertLess(time.monotonic() - t0, 1)
        self.assertEqual([f.index for f in q], [0, 1])
        self.assertEqual(reader.ended, "stopped")

    def test_get_timeout(self):
        q = FrameReader(self.video).subscribe("a")
        with self.assertRaises(queue.Empty):
            q.get(timeout=0.05)

    def test_image_is_read_only_and_shared(self):
        reader = FrameReader(self.video, realtime=False, max_frames=1)
        a, b = reader.subscribe("a"), reader.subscribe("b")
        with reader:
            fa, fb = a.get(2), b.get(2)
        self.assertIs(fa.image, fb.image)
        with self.assertRaises(ValueError):
            fa.image[0, 0] = 0

    def test_bad_sources_fail_at_once(self):
        with self.assertRaises(FileNotFoundError):
            FrameReader("khong_co.mp4")
        bad = Path(self.tmp.name) / "bad.mp4"
        bad.write_bytes(b"not a video")
        with self.assertRaises(ConnectionError):
            FrameReader(bad)
        with self.assertRaises(ValueError):
            FrameReader(self.folder(["a.jpg"]))

    def test_image_folder_sorted_by_number(self):
        reader = FrameReader(self.folder(["1.png", "2.png", "10.png"]), realtime=False)
        q = reader.subscribe("a")
        with reader:
            self.assertEqual([int(f.image[0, 0, 0]) for f in q], [0, 4, 8])

    def test_error_reaches_consumer_after_good_frames(self):
        d = self.folder(["1.png", "2.png"])
        (d / "3.png").write_bytes(b"broken")
        reader = FrameReader(d, realtime=False)
        q = reader.subscribe("a")
        with self.assertLogs("stream1", "ERROR"), reader:
            self.assertEqual([q.get(2).index, q.get(2).index], [0, 1])
            with self.assertRaisesRegex(RuntimeError, "3.png"):
                q.get(2)
        self.assertEqual(reader.ended, "error")

    def test_live_reconnects_then_gives_up(self):
        FakeCapture.plan = [3, "down", 4]
        with patch("stream1.reader.open_source", FakeCapture), self.assertLogs("stream1", "WARNING"):
            reader = FrameReader("rtsp://x/y", reconnect=1.5)
            q = reader.subscribe("a")
            with reader:
                got = list(q)
        self.assertEqual([f.index for f in got], list(range(7)))
        pts = [f.pts for f in got]
        self.assertEqual(pts, sorted(pts))
        self.assertGreater(pts[3] - pts[2], 0.9)           # khoảng mất kết nối vẫn nằm trong pts
        self.assertEqual(reader.ended, "lost")

    def test_kind_of(self):
        for source, kind in (("0", "live"), (0, "live"), ("rtsp://h/s", "live"), ("https://h/a.m3u8?t=1", "hls"),
                             ("https://h/a.mp4", "file"), ("a.mp4", "file"), (self.tmp.name, "images")):
            self.assertEqual(kind_of(source), kind, source)


if __name__ == "__main__":
    unittest.main()
