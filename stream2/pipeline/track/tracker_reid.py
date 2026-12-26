"""BoT-SORT (ultralytics) + ReID từ OSNet riêng (pipeline/players/reid.py, vd SoccerNet-ReID) thay cho feature của YOLO.

Bật bằng file yaml tracker có `with_reid: True` và `model: <đường dẫn checkpoint OSNet .pt>` (tên file chứa "osnet"),
vd trackers/botsort_snreid_soccer.yaml. install() thay build_encoder của ultralytics: model OSNet -> OSNetEncoder,
còn lại giữ nguyên ('auto', .onnx, ...).

Lưu ý: BoT-SORT của ultralytics chỉ dùng ngoại hình cho cặp (track, box) đã gần nhau (IoU >= proximity_thresh) ->
ReID giúp phân định trong đám đông (hoán ID), không nối lại track đã mất dấu ở xa.
Với --det-every > 1, frame flow không tính embedding (propagate.feed_tracker tắt with_reid tạm thời).
"""
from pathlib import Path

import numpy as np

_installed = False


class OSNetEncoder:
    MIN_H = 8                                           # px; box nhỏ hơn -> không embedding (None)

    def __init__(self, weights, device):
        from pipeline.players.reid import OSNetEmbedder
        self.emb = OSNetEmbedder(weights, device)

    def __call__(self, img, dets):
        """img: ảnh BGR; dets: (N, >=4) xywh (tâm) -> list embedding float32 | None."""
        out = [None] * len(dets)
        crops, idx = [], []
        H, W = img.shape[:2]
        for i, (cx, cy, w, h) in enumerate(np.asarray(dets)[:, :4]):
            x1, y1 = int(max(cx - w / 2, 0)), int(max(cy - h / 2, 0))
            x2, y2 = int(min(cx + w / 2, W)), int(min(cy + h / 2, H))
            if y2 - y1 >= self.MIN_H and x2 - x1 >= 2:
                crops.append(img[y1:y2, x1:x2])
                idx.append(i)
        if crops:
            for i, f in zip(idx, self.emb(crops)):
                out[i] = f.astype(np.float32)
        return out


def install(device):
    """Gọi 1 lần trước khi tạo tracker."""
    global _installed
    if _installed:
        return
    import ultralytics.trackers.bot_sort as bs
    orig = bs.build_encoder

    def build(with_reid, model, dev=None):
        if with_reid and model and "osnet" in Path(str(model)).name.lower():
            return OSNetEncoder(model, device)
        return orig(with_reid, model, dev)

    bs.build_encoder = build
    _installed = True
