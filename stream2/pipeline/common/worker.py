"""Luồng nền xử lý job theo đúng thứ tự gửi vào, nên kết quả giống hệt chạy trên 1 luồng."""
import queue
import threading

import torch

_STOP = object()


class AsyncWorker:
    """Hàng đợi có giới hạn: luồng nền chậm thì submit() chờ. Lỗi của luồng nền được ném lại ở submit() / close() kế tiếp."""

    def __init__(self, fn, maxsize, device, name):
        """fn(job) chạy trên luồng nền; maxsize: số job chờ tối đa."""
        self.fn, self.device, self.name = fn, device, name
        self.queue = queue.Queue(maxsize=maxsize)
        self.error = None
        self.thread = threading.Thread(target=self._run, name=name, daemon=True)
        self.thread.start()

    def _run(self):
        """Vòng lặp của luồng nền."""
        stream = torch.cuda.Stream() if self.device == "cuda" else None      # CUDA: luồng nền có stream riêng
        while (job := self.queue.get()) is not _STOP:
            if self.error is not None:
                continue                                  # đã lỗi: bỏ phần còn lại, chờ luồng gọi dừng
            try:
                self._run_job(job, stream)
            except BaseException as e:                    # noqa: BLE001 - chuyển lỗi sang luồng gọi
                self.error = e

    def _run_job(self, job, stream):
        """Chạy 1 job, trong stream CUDA riêng nếu có."""
        if stream is None:
            self.fn(job)
            return
        with torch.cuda.stream(stream):
            self.fn(job)
        stream.synchronize()

    def _raise(self):
        """Ném lại lỗi của luồng nền, nếu có."""
        if self.error is not None:
            raise RuntimeError(f"luồng {self.name} lỗi") from self.error

    def submit(self, job):
        """Gửi 1 job, chờ nếu hàng đợi đầy."""
        self._raise()
        self.queue.put(job)

    def close(self):
        """Chờ xử lý hết hàng đợi rồi dừng luồng."""
        self.queue.put(_STOP)
        self.thread.join()
        self._raise()
