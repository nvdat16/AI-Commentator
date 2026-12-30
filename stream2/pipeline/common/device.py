"""Chọn thiết bị chạy model."""
import torch


def pick_device(requested="auto"):
    """'auto' -> cuda, mps (Apple Silicon) hoặc cpu, theo thứ tự ưu tiên."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
