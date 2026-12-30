"""Đọc số áo ở các keyframe, chạy trên 1 luồng riêng, đúng thứ tự frame.

  1. leg-head bỏ nhanh crop chắc chắn không rõ số, ResNet34 chấm phần còn lại (đúng LEG_BATCH crop mỗi lần gọi);
  2. crop rõ số được cắt thân áo, dồn đủ STR_BATCH thì PARSeq đọc 1 lần;
  3. track đã chắc số bị "khoá": chỉ đọc lại thưa hơn, đọc chắc ra số khác thì mở khoá.
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
from ultralytics import YOLO

import config
from pipeline.common.geometry import crop
from pipeline.jersey.aggregator import TrackletVoter
from pipeline.jersey.leg_head import LegHeadScorer
from pipeline.jersey.legibility import LegibilityModel
from pipeline.jersey.str_recognizer import JerseyNumberRecognizer
from pipeline.jersey.torso import match_pose_to_box, torso_box_closeup, torso_from_bbox, touches_bottom


@dataclass
class _Lock:
    """Khoá đọc số của 1 track."""
    sure: Counter = field(default_factory=Counter)       # nhãn -> số lần đọc chắc
    label: str = None                                    # số đang khoá
    since: int = 0                                       # số keyframe từ lúc khoá

    def skip(self):
        """True nếu keyframe này không cần đọc."""
        if self.label is None:
            return False
        self.since += 1
        return self.since % config.READ_LOCK_EVERY != 0

    def update(self, label):
        """Thêm 1 lần đọc chắc: khoá, hoặc mở khoá nếu ra số khác."""
        self.sure[label] += 1
        if self.label is not None:
            if label != self.label:
                self.label, self.since = None, 0
            return
        top, n = self.sure.most_common(1)[0]
        if n >= config.READ_LOCK_K and n / sum(self.sure.values()) >= config.READ_LOCK_SHARE:
            self.label, self.since = top, 0


@dataclass
class _Pending:
    """1 keyframe chờ điểm rõ số."""
    idx: int
    frame: np.ndarray
    boxes: np.ndarray
    ids: np.ndarray
    left: int                                            # số crop chưa có điểm
    legible: list = field(default_factory=list)          # vị trí các box rõ số


class JerseyReader:
    """start(prof) -> read(job) mỗi keyframe -> finish(). Kết quả: voter, reads, stats."""

    def __init__(self, models_dir, device):
        """Nạp 4 model đọc số."""
        self.device = device
        self.leg_head = LegHeadScorer(models_dir / config.LEG_HEAD_FILE, device, config.DET_MODEL.name)
        self.legibility = LegibilityModel(models_dir / config.LEGIBILITY_FILE, device)
        self.recognizer = JerseyNumberRecognizer(models_dir / config.STR_FILE, device)
        self.pose = YOLO(config.POSE_MODEL)

    def start(self, prof):
        """Bắt đầu 1 video mới."""
        self.prof = prof
        self.voter = TrackletVoter()
        self.reads = []                 # [(frame, track, nhãn, xác suất)] mọi lần PARSeq đọc
        self.stats = defaultdict(lambda: {"attempts": 0, "legible": 0, "no_pose": 0})
        self._locks = defaultdict(_Lock)
        self._frames = deque()          # các _Pending theo thứ tự frame
        self._leg_crops = []            # [(_Pending, vị trí box, crop người)] chờ ResNet34
        self._torsos = []               # [(số frame, track, crop thân áo)] chờ PARSeq

    def read(self, job):
        """job = (số frame, ảnh, boxes, ids, đặc trưng detector) của 1 keyframe."""
        idx, frame, boxes, ids, feats = job
        check = [i for i in range(len(boxes)) if self._should_read(boxes[i], int(ids[i]))]
        if not check:
            return
        for i in check:
            self.stats[int(ids[i])]["attempts"] += 1
        with self.prof("3a. leg-head", len(check)):
            scores = self.leg_head(feats, boxes[check], frame.shape)
        send = [i for i, score in zip(check, scores) if score >= self.leg_head.threshold]
        if not send:
            return
        pending = _Pending(idx, frame, boxes, ids, left=len(send))
        self._frames.append(pending)
        self._leg_crops += [(pending, i, crop(frame, boxes[i])) for i in send]
        self._run_legibility()

    def finish(self):
        """Hết video: xử lý nốt các crop còn chờ."""
        self._run_legibility(final=True)
        self._run_parseq()

    def _should_read(self, box, track):
        """Cầu thủ đủ lớn, chưa hết lượt đọc và không bị khoá."""
        if box[3] - box[1] < config.MIN_BOX_HEIGHT:
            return False
        if self.stats[track]["attempts"] >= config.MAX_READS_PER_TRACK:
            return False
        return not self._locks[track].skip()

    def _run_legibility(self, final=False):
        """Chấm điểm rõ số khi đủ batch (final: chấm hết), rồi cắt thân áo các frame đã đủ điểm."""
        n = config.LEG_BATCH
        while len(self._leg_crops) >= n or (final and self._leg_crops):
            batch, self._leg_crops = self._leg_crops[:n], self._leg_crops[n:]
            with self.prof("3b. độ rõ (ResNet34)", len(batch)):
                probs = self.legibility.predict([image for *_, image in batch])
            for (pending, i, _), prob in zip(batch, probs):
                pending.left -= 1
                if prob > config.LEGIBILITY_THRESHOLD:
                    pending.legible.append(i)
        while self._frames and self._frames[0].left == 0:
            self._cut_torsos(self._frames.popleft())

    def _cut_torsos(self, pending):
        """Cắt thân áo các box rõ số của 1 frame, đủ batch thì đọc."""
        frame, boxes = pending.frame, pending.boxes
        big = [i for i in pending.legible if self._needs_pose(boxes[i], frame.shape)]
        pose = self._run_pose(frame) if big else None
        for i in pending.legible:
            track = int(pending.ids[i])
            self.stats[track]["legible"] += 1
            torso = self._torso(boxes[i], frame.shape, pose if i in big else None)
            if torso is None:
                self.stats[track]["no_pose"] += 1
            else:
                self._torsos.append((pending.idx, track, crop(frame, torso)))
        if len(self._torsos) >= config.STR_BATCH:
            self._run_parseq()

    @staticmethod
    def _needs_pose(box, shape):
        """Cầu thủ lớn hoặc bị cắt ở mép dưới thì cắt thân áo theo keypoint."""
        return box[3] - box[1] >= config.TORSO_POSE_MIN_H or touches_bottom(box, shape)

    def _run_pose(self, frame):
        """-> (box của các pose, keypoint)."""
        with self.prof("3c. pose"):
            result = self.pose(frame, imgsz=config.POSE_IMGSZ, device=self.device, verbose=False)[0]
            return result.boxes.xyxy.cpu().numpy(), result.keypoints.data.cpu().numpy()

    @staticmethod
    def _torso(box, shape, pose):
        """Box thân áo, theo keypoint nếu có pose, không được thì theo tỉ lệ. None = bỏ."""
        if pose is not None:
            pose_boxes, keypoints = pose
            match = match_pose_to_box(box, pose_boxes)
            if match >= 0:
                torso = torso_box_closeup(keypoints[match], box, shape, config.KPT_CONF, config.TORSO_PADDING)
                if torso is not None:
                    return torso
            if touches_bottom(box, shape):               # box bị cắt ngang: tỉ lệ sai
                return None
        return torso_from_bbox(box, shape, config.TORSO_RATIO)

    def _run_parseq(self):
        """Đọc mọi crop thân áo đang chờ, cộng phiếu và cập nhật khoá."""
        batch, self._torsos = self._torsos, []
        if not batch:
            return
        with self.prof("3d. đọc số (PARSeq)", len(batch)):
            results = self.recognizer.predict([image for *_, image in batch])
        for (idx, track, _), (label, prob) in zip(batch, results):
            self.voter.add(track, label, prob)
            self.reads.append((idx, track, label, prob))
            if label and prob >= config.READ_LOCK_PROB:
                self._locks[track].update(label)
