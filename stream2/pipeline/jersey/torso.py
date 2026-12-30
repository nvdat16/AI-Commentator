"""Cắt vùng thân áo: theo tỉ lệ box (cầu thủ nhỏ) hoặc theo keypoint vai / hông (cầu thủ lớn, bị cắt ở mép dưới)."""
import numpy as np

from pipeline.common.geometry import iou

SHOULDERS, HIPS = [5, 6], [11, 12]         # chỉ số keypoint COCO


def torso_from_bbox(box, frame_shape, ratio):
    """Cắt theo tỉ lệ (x1, y1, x2, y2) của box -> box thân áo, None nếu quá nhỏ."""
    h_img, w_img = frame_shape[:2]
    left, top, right, bottom = (float(v) for v in box[:4])
    w, h = right - left, bottom - top
    x1 = max(0, int(left + ratio[0] * w))
    y1 = max(0, int(top + ratio[1] * h))
    x2 = min(w_img - 1, int(left + ratio[2] * w))
    y2 = min(h_img - 1, int(top + ratio[3] * h))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return x1, y1, x2, y2


def match_pose_to_box(box, pose_boxes):
    """Vị trí pose có IoU lớn nhất với box cầu thủ, -1 nếu không có cái nào > 0.5."""
    if not len(pose_boxes):
        return -1
    overlap = iou(np.asarray(box)[None], pose_boxes)[0]
    best = int(overlap.argmax())
    return best if overlap[best] > 0.5 else -1


def touches_bottom(box, frame_shape, margin=3):
    """Box chạm mép dưới frame = người bị cắt ngang, tỉ lệ box không còn đúng."""
    return float(box[3]) >= frame_shape[0] - margin


def torso_box_closeup(kpts, box, frame_shape, kpt_conf, padding):
    """Cắt theo keypoint -> box thân áo, None nếu không rõ 2 vai hoặc quá nhỏ. Không thấy hông thì kéo xuống 1.4 lần độ
    rộng vai. Không quá đáy box."""
    if kpts is None or len(kpts) < 13:
        return None
    shoulders, hips = kpts[SHOULDERS], kpts[HIPS]
    if np.any(shoulders[:, 2] < kpt_conf):
        return None
    hips = hips[hips[:, 2] >= kpt_conf]
    h, w = frame_shape[:2]

    box_width = float(box[2]) - float(box[0])
    shoulder_width = float(abs(shoulders[0, 0] - shoulders[1, 0]))
    width = max(shoulder_width, 0.25 * box_width)                    # quay nghiêng: 2 vai sát nhau
    cx = float(shoulders[:, 0].mean())
    top = float(shoulders[:, 1].min())
    bottom = float(hips[:, 1].max()) if len(hips) else top + 1.4 * width
    bottom = min(bottom, float(box[3]))

    xs = [*shoulders[:, 0], *hips[:, 0]]
    x1 = max(0, int(min(*xs, cx - width / 2) - padding))
    x2 = min(w - 1, int(max(*xs, cx + width / 2) + padding))
    y1 = max(0, int(top - padding))
    y2 = min(h - 1, int(bottom))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return x1, y1, x2, y2
