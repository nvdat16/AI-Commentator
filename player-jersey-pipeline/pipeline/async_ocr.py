"""Luồng OCR riêng (run.py --async-ocr): luồng chính detect + track rồi đẩy (frame, box, id, ...) vào hàng đợi;
luồng này lấy ra đọc số áo (legibility -> pose -> PARSeq -> phiếu bầu), nên detect frame sau không phải chờ OCR.

- Hàng đợi có giới hạn (--ocr-queue): OCR chậm hơn detect thì luồng chính chờ ở submit(), bộ nhớ không phình.
- Một luồng OCR duy nhất, xử lý đúng thứ tự frame -> kết quả giống hệt chạy tuần tự.
- CUDA: luồng OCR dùng stream riêng để kernel của nó chạy chồng với kernel của detector. MPS không có stream riêng
  (chỉ chồng được phần việc CPU: cắt ảnh, tiền xử lý, NMS, tracker).
- Lỗi trong luồng OCR được ném lại ở luồng chính (lần submit() / close() kế tiếp).

`AsyncWorker` dùng chung cho các luồng khác cùng kiểu (vd luồng calibration minimap, run.py --async-calib).
"""
import queue
import threading

import torch

_STOP = object()


class AsyncWorker:
    """1 luồng nền xử lý tuần tự các job theo đúng thứ tự submit."""

    def __init__(self, fn, maxsize=16, device="cpu", name="ocr"):
        self.fn = fn
        self.name = name
        self.q = queue.Queue(maxsize=max(1, maxsize))
        self.err = None
        self.device = device
        self.n_done = 0
        self.t = threading.Thread(target=self._run, name=name, daemon=True)
        self.t.start()

    def _run(self):
        stream = torch.cuda.Stream() if self.device == "cuda" and torch.cuda.is_available() else None
        while True:
            job = self.q.get()
            if job is _STOP:
                break
            if self.err is not None:
                continue                                  # đã lỗi: bỏ qua phần còn lại, chờ luồng chính dừng
            try:
                if stream is not None:
                    with torch.cuda.stream(stream):
                        self.fn(job)
                    stream.synchronize()
                else:
                    self.fn(job)
                self.n_done += 1
            except BaseException as e:                    # noqa: BLE001 - chuyển lỗi sang luồng chính
                self.err = e

    def _raise(self):
        if self.err is not None:
            raise RuntimeError(f"luồng {self.name} lỗi") from self.err

    def submit(self, job):
        self._raise()
        self.q.put(job)

    def close(self):
        """Chờ xử lý hết hàng đợi rồi dừng luồng."""
        self.q.put(_STOP)
        self.t.join()
        self._raise()


OcrWorker = AsyncWorker
