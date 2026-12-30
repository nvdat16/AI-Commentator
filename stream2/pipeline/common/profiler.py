"""Đo thời gian từng bước. Các luồng chạy chồng nhau và không synchronize GPU nên từng bước chỉ gần đúng, không cộng lại
được; tổng thời gian (wall) thì đúng."""
import threading
import time
from collections import defaultdict
from contextlib import contextmanager

import numpy as np


class StepTimer:
    """Dùng: `with timer("tên bước", số item): ...`"""

    def __init__(self):
        """Bộ đếm rỗng, dùng được từ nhiều luồng."""
        self._lock = threading.Lock()
        self.calls = defaultdict(list)    # bước -> [ms mỗi lần gọi]
        self.items = defaultdict(int)     # bước -> tổng số item (crop / frame)

    @contextmanager
    def __call__(self, step, n_items=1):
        """Đo khối lệnh trong with."""
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(step, (time.perf_counter() - t0) * 1000, n_items)

    def add(self, step, ms, n_items=1):
        """Ghi 1 lần đo."""
        with self._lock:
            self.calls[step].append(ms)
            self.items[step] += n_items

    def timed(self, step, iterable):
        """Yield lại iterable, đo thời gian lấy từng phần tử."""
        it = iter(iterable)
        while True:
            t0 = time.perf_counter()
            item = next(it, None)
            if item is None:
                return
            self.add(step, (time.perf_counter() - t0) * 1000)
            yield item

    def summary(self, n_frames, wall_s):
        """Bảng thống kê dạng dict, ghi ra timing.json."""
        steps = {}
        for step, ms in sorted(self.calls.items()):
            steps[step] = {"calls": len(ms), "items": self.items[step], "total_s": round(sum(ms) / 1000, 3),
                           "ms_per_call_p50": round(float(np.median(ms)), 2),
                           "ms_per_frame": round(sum(ms) / max(n_frames, 1), 2)}
        fps = n_frames / max(wall_s, 1e-9)
        return {"frames": n_frames, "wall_s": round(wall_s, 2), "fps": round(fps, 2), "steps": steps}


def print_table(summary):
    """In kết quả StepTimer.summary()."""
    print(f"\n  {'bước':<26}{'lần gọi':>9}{'item':>8}{'tổng s':>9}{'ms/lần p50':>12}{'ms/frame':>10}")
    for step, r in summary["steps"].items():
        print(f"  {step:<26}{r['calls']:>9}{r['items']:>8}{r['total_s']:>9.2f}{r['ms_per_call_p50']:>12.1f}"
              f"{r['ms_per_frame']:>10.2f}")
