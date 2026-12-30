"""Phần chạy trong lúc đọc video: detect, track, đọc số áo, lấy mẫu màu áo, giữ crop."""
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from tqdm import tqdm

import config
from pipeline.common.camera import MotionTracker
from pipeline.common.geometry import crop
from pipeline.common.shots import ShotDetector
from pipeline.common.worker import AsyncWorker
from pipeline.detect.detector import KeyframeStream
from pipeline.jersey.torso import torso_from_bbox
from pipeline.players.reid_memory import CropStore
from pipeline.players.team import TeamClassifier
from pipeline.track.propagate import BoxPropagator
from pipeline.track.tracker import Tracker


class Box(NamedTuple):
    """1 cầu thủ ở 1 frame."""
    frame: int
    track: int
    x1: int
    y1: int
    x2: int
    y2: int
    conf: float
    role: str                     # class của detector ở frame đó: player | goalkeeper
    shot: int

    @property
    def key(self):
        """Khoá (frame, track) dùng ở mọi bước sau."""
        return self.frame, self.track


@dataclass
class Analysis:
    """Kết quả phần chạy trong video."""
    teams: TeamClassifier
    crops: CropStore
    voter: object = None                                 # TrackletVoter: phiếu số áo theo track
    reads: list = None                                   # [(frame, track, nhãn, xác suất)]
    read_stats: dict = None
    boxes: list = field(default_factory=list)            # [Box] theo thứ tự frame
    ball: dict = field(default_factory=dict)             # keyframe -> (cx, cy, w, conf)
    motion: dict = field(default_factory=dict)           # frame -> homography frame trước -> này | None
    hist_diff: dict = field(default_factory=dict)        # frame -> khoảng cách histogram với frame trước
    flow_frames: list = field(default_factory=list)      # frame không chạy detector
    n_frames: int = 0
    n_shots: int = 0
    n_dup: int = 0


class _FrameInfo(NamedTuple):
    """Thông tin luồng đọc tính sẵn cho luồng chính."""
    small: tuple                  # MotionTracker.small()
    is_cut: bool
    hist_diff: float
    shot: int


class VideoAnalyser:
    """Trạng thái khi xử lý 1 video. Dùng: VideoAnalyser(...).run(frames, total)."""

    def __init__(self, detector, reader, device, fps, prof):
        """detector: KeyDetector; reader: JerseyReader; prof: StepTimer."""
        self.detector, self.reader, self.device, self.prof = detector, reader, device, prof
        self.result = Analysis(teams=TeamClassifier(), crops=CropStore(fps))
        self.shots, self.camera = ShotDetector(), MotionTracker()
        self.tracker, self.propagator = Tracker(), BoxPropagator()
        self.last_key = 0
        reader.start(prof)
        self.ocr = AsyncWorker(reader.read, config.OCR_QUEUE, device, "ocr")

    def run(self, frames, total=None):
        """frames: iterator (số frame, ảnh BGR), số frame tăng dần liên tục từ 0. -> Analysis."""
        res, prof = self.result, self.prof
        boxes = np.zeros((0, 4), np.float32)             # của frame trước: che cầu thủ khi tính chuyển động camera
        stream = KeyframeStream(prof.timed("1a. giải mã", frames), self._plan, self._detect, self.device)
        for idx, frame, info, future in tqdm(stream, total=total, desc="analyse"):
            self._update_camera(idx, info, boxes)
            if future is None:
                boxes, tracks = self._track_flow(idx, frame)
                detection = None
            else:
                with prof("2b. chờ detect"):
                    detection = future.result()
                boxes, tracks = self._track_detection(idx, frame, detection)
            ids = tracks[:, 4].astype(int)
            self._save_boxes(idx, info.shot, boxes, tracks)
            res.crops.add(idx, frame, boxes, ids)
            if detection is not None and len(boxes):
                self._sample_colors(idx, frame, boxes, ids)
                with prof("2f. chờ đọc số"):
                    self.ocr.submit((idx, frame, boxes, ids, detection.feats))
        with prof("2f. chờ đọc số"):
            self.ocr.close()
        self.reader.finish()
        res.voter, res.reads, res.read_stats = self.reader.voter, self.reader.reads, self.reader.stats
        return res

    def _plan(self, idx, frame):
        """Chạy trên luồng đọc: tìm cắt cảnh, chọn keyframe. -> (_FrameInfo, là keyframe?)."""
        with self.prof("1b. cắt cảnh"):
            small = self.camera.small(frame)
            is_cut = self.shots.update(small[0])
        is_key = is_cut or idx == 0 or idx - self.last_key >= config.DET_EVERY
        if is_key:
            self.last_key = idx
        return _FrameInfo(small, is_cut, self.shots.last_diff, self.shots.shot_id), is_key

    def _detect(self, images):
        """Chạy trên luồng detect."""
        with self.prof("1c. detect", len(images)):
            return self.detector(images)

    def _update_camera(self, idx, info, boxes):
        """Tính chuyển động camera và báo cho tracker."""
        with self.prof("2a. chuyển động camera"):
            homography, affine = self.camera.update(info.small, info.is_cut, boxes)
        self.result.motion[idx] = homography
        self.result.hist_diff[idx] = info.hist_diff
        self.tracker.set_camera_motion(affine)

    def _track_detection(self, idx, frame, detection):
        """Keyframe: cập nhật tracker bằng box của detector -> (boxes, mảng của Tracker.update)."""
        self.result.n_dup += detection.n_dup
        if detection.ball is not None:
            self.result.ball[idx] = detection.ball
        with self.prof("2c. track"):
            tracks = self.tracker.update(detection.boxes, detection.conf, detection.cls, frame)
        with self.prof("2d. optical flow"):
            self.propagator.seed(frame, self.tracker.live())
        return tracks[:, :4], tracks

    def _track_flow(self, idx, frame):
        """Frame không detect: cập nhật tracker bằng box dời theo optical flow -> như _track_detection()."""
        self.result.flow_frames.append(idx)
        with self.prof("2d. optical flow"):
            flow, conf, cls = self.propagator.step(frame)
        with self.prof("2c. track"):
            tracks = self.tracker.update_from_flow(flow, conf, cls, frame)
        with self.prof("2d. optical flow"):
            self.propagator.seed(frame, self.tracker.live(), flow)
        return flow[tracks[:, 7].astype(int)], tracks

    def _save_boxes(self, idx, shot, boxes, tracks):
        """Ghi box của frame này vào kết quả."""
        for box, row in zip(boxes, tracks):
            x1, y1, x2, y2 = (int(v) for v in box)
            track, conf, cls = int(row[4]), float(row[5]), int(row[6])
            self.result.boxes.append(Box(idx, track, x1, y1, x2, y2, conf, self.detector.names[cls], shot))
        self.result.n_frames += 1
        self.result.n_shots = shot + 1

    def _sample_colors(self, idx, frame, boxes, ids):
        """Lấy mẫu màu áo để chia đội."""
        with self.prof("2e. mẫu màu áo", len(boxes)):
            for box, track in zip(boxes, ids):
                if box[3] - box[1] < config.TEAM_MIN_BOX_HEIGHT:
                    continue
                area = torso_from_bbox(box, frame.shape, config.TEAM_BBOX_RATIO)
                if area is not None:
                    self.result.teams.add(int(track), idx, crop(frame, area))
