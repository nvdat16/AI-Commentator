"""Pipeline: detect + track cầu thủ (YOLO + ByteTrack) -> nhận dạng số áo theo tracklet.

    python run.py --source video.mp4 --output outputs/

Các bước, mỗi frame:
  1. YOLO detect người và ByteTrack gán track id.
  2. Mỗi FRAME_STRIDE frame, với từng cầu thủ đủ lớn:
     a. Legibility classifier (ResNet34) trên crop cầu thủ: có thấy số áo không?
     b. Lấy keypoints vai/hông (từ YOLO-pose) rồi cắt vùng thân áo.
     c. PARSeq đọc số trên crop thân áo.
  3. Hết video: gộp các lần đọc theo track (bỏ phiếu có trọng số) để ra 1 số áo / track.
  4. Chia đội (--teams, mặc định bật): histogram màu thân áo lấy mẫu trong lúc chạy -> KMeans 2 cụm.
  5. Render video kết quả và xuất JSON/CSV.

Với --minimap, thêm mỗi frame: phát hiện cắt cảnh (reset tracker + phép chiếu), pitch keypoints ->
homography ảnh->sân, chiếu chân cầu thủ lên sân (mét); cuối cùng làm mượt vị trí và vẽ minimap.
"""
import argparse
import csv
import functools
import json
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

import config
from pipeline.jersey.aggregator import TrackletVoter, split_track
from pipeline.detect.ball import BallDetector, add_ball_callback, ball_at, bridges as ball_bridges
from pipeline.detect.dedup import add_dedup_callback
from pipeline.players.gallery import assign_numbers
from pipeline.jersey.roster import filter_reads, load_roster, map_teams
from pipeline.common.device import pick_device
from pipeline.players.identity import IdentityLinker, presplit, remap
from pipeline.players.reid_memory import MODEL as MEMORY_MODEL, CropStore, ReIDMemory, player_table
from pipeline.players.swap_cut import SwapCutter, centre
from pipeline.jersey.legibility import LegibilityModel
from pipeline.field.minimap import MinimapRenderer, draw_debug, overlay, smooth_positions
from pipeline.field.pitch import PitchCalibrator, PitchConfig, project
from pipeline.common.profiler import StepTimer
from pipeline.common.async_ocr import AsyncWorker, OcrWorker
from pipeline.detect.batch_detect import KeyDetector, lookahead
from pipeline.jersey.leg_head import LAYERS as LEG_HEAD_LAYERS, LegHeadScorer
from pipeline.track.propagate import BoxPropagator, feed_tracker
from pipeline.common.camera import MotionTracker, image_points
from pipeline.track.tracker_gmc import attach, wants_external
from pipeline.common.shots import ShotDetector
from pipeline.jersey.str_recognizer import JerseyNumberRecognizer
from pipeline.jersey.digit_reader import DigitJerseyReader
from pipeline.detect.tiling import OwnTracker, tiled_detect
from pipeline.players.team import TeamClassifier, text_ink
from pipeline.jersey.torso import match_pose_to_box, torso_box, torso_box_closeup, torso_from_bbox, touches_bottom

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="video, ảnh, hoặc folder chứa video/ảnh")
    ap.add_argument("--output", default="outputs")
    ap.add_argument("--models-dir", default=str(config.MODELS_DIR))
    ap.add_argument("--det-model", default=config.DET_MODEL)
    ap.add_argument("--pose-model", default=config.POSE_MODEL)
    ap.add_argument("--classes", nargs="+", default=None,
                    help="class của cầu thủ, theo id hoặc tên (vd: '1 2' hoặc 'player goalkeeper'). "
                         f"Mặc định: tự chọn các class có tên trong {config.PLAYER_CLASS_NAMES}")
    ap.add_argument("--tracker", default=config.TRACKER,
                    help="file yaml của tracker (mặc định trackers/botsort_soccer_ext.yaml); "
                         "trackers/botsort_soccer.yaml (thêm GMC) | bytetrack.yaml | botsort.yaml")
    ap.add_argument("--conf", type=float, default=config.DET_CONF)
    ap.add_argument("--imgsz", type=int, default=config.DET_IMGSZ)
    ap.add_argument("--dedup-iou", type=float, default=config.DEDUP_IOU,
                    help="bỏ box trùng khác class (gk/player/ref) trên cùng người khi IoU > ngưỡng; 0 = tắt")
    ap.add_argument("--tile", action=argparse.BooleanOptionalAction, default=config.TILE,
                    help=f"detect thêm trên lưới tile {config.TILE_GRID} ở vùng xa camera {config.TILE_REGION} "
                         "để bắt cầu thủ nhỏ (chậm hơn; đo trước bằng tools/compare/far_report.py --video)")
    ap.add_argument("--stride", type=int, default=config.FRAME_STRIDE)
    ap.add_argument("--min-box-height", type=int, default=config.MIN_BOX_HEIGHT)
    ap.add_argument("--legibility-th", type=float, default=config.LEGIBILITY_THRESHOLD)
    ap.add_argument("--no-legibility", action="store_true",
                    help="bỏ qua legibility classifier, đọc số trên mọi cầu thủ (chậm hơn, nhiều nhiễu hơn)")
    ap.add_argument("--str-model", default=config.STR_FILE,
                    help="checkpoint PARSeq (đường dẫn, hoặc tên file trong --models-dir). Mặc định parseq_ft_v3.ckpt (fine-tune); "
                         "checkpoint gốc: config.STR_BASE_FILE")
    ap.add_argument("--reader", choices=["parseq", "yolo"], default=config.READER,
                    help="parseq: legibility -> torso -> PARSeq; yolo: detector chữ số trên crop toàn thân (--jersey-model)")
    ap.add_argument("--jersey-model", default=None, help=f"(--reader yolo) mặc định <models-dir>/{config.JERSEY_DET_FILE}")
    ap.add_argument("--jersey-imgsz", type=int, default=config.JERSEY_DET_IMGSZ)
    ap.add_argument("--jersey-conf", type=float, default=config.JERSEY_DET_CONF)
    ap.add_argument("--jersey-crop", type=float, nargs=4, default=list(config.JERSEY_CROP), metavar=("X1", "Y1", "X2", "Y2"),
                    help="(--reader yolo) vùng crop theo tỉ lệ bbox đưa vào detector chữ số; 0 0 1 1 = toàn thân")
    ap.add_argument("--torso-mode", choices=["hybrid", "pose", "bbox"], default=config.TORSO_MODE,
                    help="hybrid: box nhỏ theo tỉ lệ bbox, box lớn/bị cắt mép dưới theo keypoint vai/hông; "
                         "pose: mọi box theo keypoint; bbox: theo tỉ lệ bbox, bỏ hẳn model pose")
    ap.add_argument("--torso-pose-min-h", type=int, default=config.TORSO_POSE_MIN_H,
                    help="--torso-mode hybrid: box cao >= N px (hoặc chạm mép dưới frame) cắt torso theo pose")
    ap.add_argument("--small-pose", action=argparse.BooleanOptionalAction, default=config.TORSO_SMALL_POSE,
                    help="--torso-mode hybrid: box nhỏ cũng cắt theo keypoint vai-hông (pose imgsz POSE_IMGSZ_SMALL), "
                         "thiếu keypoint thì dự phòng tỉ lệ bbox")
    ap.add_argument("--leg-bypass-h", type=int, default=config.LEG_BYPASS_H,
                    help="box cao >= N px bỏ qua legibility, chỉ nhận lần đọc PARSeq có prob >= --str-min-prob; 0 = tắt")
    ap.add_argument("--str-min-prob", type=float, default=config.STR_MIN_PROB_BYPASS)
    ap.add_argument("--torso-ratio", type=float, nargs=4, default=None,
                    metavar=("X1", "Y1", "X2", "Y2"),
                    help="tỉ lệ thân áo trong bbox (box nhỏ của hybrid, hoặc --torso-mode bbox). Mặc định theo "
                         f"--det-model: {config.TORSO_BBOX_RATIO_BY_DET}, detector khác {config.TORSO_BBOX_RATIO}")
    ap.add_argument("--kpt-conf", type=float, default=config.KPT_CONF)
    ap.add_argument("--max-reads", type=int, default=config.MAX_READS_PER_TRACK)
    ap.add_argument("--read-lock", type=int, default=config.READ_LOCK_K, metavar="K",
                    help="track đã có K lần đọc chắc (prob >= READ_LOCK_PROB, số dẫn đầu >= READ_LOCK_SHARE) thì chỉ "
                         "đọc lại mỗi --read-lock-every frame detect; đọc chắc ra số khác -> mở khoá. 0 = tắt")
    ap.add_argument("--read-lock-every", type=int, default=config.READ_LOCK_EVERY)
    ap.add_argument("--str-batch", type=int, default=config.STR_BATCH,
                    help="dồn torso crop của nhiều frame detect, đủ N crop mới gọi PARSeq 1 lần (1 = đọc ngay từng frame)")
    ap.add_argument("--sum-th", type=float, default=config.SUM_THRESHOLD)
    ap.add_argument("--vote-agree", type=int, default=config.VOTE_MIN_AGREE,
                    help="chưa đủ --sum-th nhưng có >= N lần đọc cùng số với prob >= --vote-agree-prob (và số đó chiếm "
                         ">= VOTE_AGREE_SHARE tổng phiếu) thì vẫn chốt; 0 = tắt")
    ap.add_argument("--vote-agree-prob", type=float, default=config.VOTE_AGREE_PROB)
    ap.add_argument("--split-tracks", action=argparse.BooleanOptionalAction, default=config.SPLIT_TRACKS,
                    help="(không có --link) tách track ở chỗ đội đổi ổn định / số áo đổi rõ (tracker hoán ID), mỗi đoạn "
                         "bỏ phiếu số riêng thay vì 1 số cho cả track")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = toàn bộ video")
    ap.add_argument("--det-every", "--phi", dest="det_every", type=int, default=config.DET_EVERY,
                    help="chạy detector + tracker mỗi N frame (luôn chạy ở frame cắt cảnh); frame ở giữa: box dời theo "
                         "optical flow rồi đưa vào tracker (flow-track), không đọc số áo. 1 = mọi frame")
    ap.add_argument("--flow-width", type=int, default=config.FLOW_WIDTH, metavar="PX",
                    help="dời box ở frame giữa bằng optical flow trên ảnh rộng tối đa PX, ảnh xám mỗi frame tính 1 lần. "
                         "1920: kết quả giống hệt bản gốc ở 1080p; 960: nhanh hơn chút nhưng GSR cầu thủ sai 65 -> 74, "
                         "IDF1 -1.0. 0 = bản gốc")
    ap.add_argument("--det-batch", type=int, default=config.DET_BATCH, metavar="N",
                    help="đọc frame trước và gom N keyframe detect 1 lô trên luồng riêng (vd 3); kết quả trễ ~N x phi "
                         "frame. 1 = chỉ tách luồng, không gom lô; 0 = tắt")
    ap.add_argument("--leg-head", action=argparse.BooleanOptionalAction, default=config.LEG_HEAD,
                    help="đầu nhỏ trên đặc trưng detector bỏ bớt crop chắc chắn không rõ số trước ResNet34 "
                         f"(cần <models-dir>/{config.LEG_HEAD_FILE})")
    ap.add_argument("--leg-batch", type=int, default=config.LEG_BATCH, metavar="N",
                    help="dồn crop của nhiều frame detect, mỗi lần gọi ResNet34 (legibility) đúng N crop (nên dùng 32); "
                         "0 = gọi ngay từng frame")
    ap.add_argument("--async-ocr", action=argparse.BooleanOptionalAction, default=config.ASYNC_OCR,
                    help="đọc số áo (legibility + pose + PARSeq) trên luồng riêng, detect + track không phải chờ")
    ap.add_argument("--ocr-queue", type=int, default=config.OCR_QUEUE,
                    help="số frame tối đa chờ trong hàng đợi OCR (đầy -> luồng detect chờ)")
    ap.add_argument("--async-calib", action=argparse.BooleanOptionalAction, default=config.ASYNC_CALIB,
                    help="(--minimap) calibration sân (PnLCalib + optical flow camera + chiếu chân cầu thủ) trên luồng "
                         "riêng, detect + track không phải chờ. Kết quả giống hệt chạy tuần tự")
    ap.add_argument("--calib-queue", type=int, default=config.CALIB_QUEUE,
                    help="số frame tối đa chờ trong hàng đợi calib (đầy -> luồng detect chờ)")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--no-video", action="store_true", help="không render video kết quả")
    ap.add_argument("--encoder", choices=["auto", "h264_nvenc", "libx264", "mp4v"], default=config.VIDEO_ENCODER,
                    help="encoder video kết quả (auto: h264_nvenc nếu GPU NVIDIA hỗ trợ, không thì libx264)")
    ap.add_argument("--save-crops", action="store_true", help="lưu crop thân áo + số đọc được (debug)")
    ap.add_argument("--link", action=argparse.BooleanOptionalAction, default=True,
                    help="nối các đoạn track thành 1 cầu thủ theo vị trí/vận tốc/hướng (trên sân khi có --minimap, "
                         "trong ảnh đã bù chuyển động camera khi có --img-link), truyền số áo đọc rõ sang đoạn chưa đọc được")
    ap.add_argument("--img-link", action=argparse.BooleanOptionalAction, default=config.LINK_IMAGE,
                    help="(--link) nối theo toạ độ ảnh đã bù chuyển động camera khi không có vị trí trên sân; không có "
                         "--minimap thì đây là cách nối duy nhất (bật ShotDetector + tính chuyển động camera mỗi frame)")
    ap.add_argument("--enc-split", action=argparse.BooleanOptionalAction, default=config.ENC_SPLIT,
                    help="(--link) cắt track khi 2 đồng đội gặp nhau (< ENC_R m), quyết định lại ai là ai bằng "
                         "chuyển động; số áo chỉ có nhờ nối qua lần gặp được đánh dấu 'uncertain'")
    ap.add_argument("--link-solver", choices=["global", "greedy"], default=config.LINK_SOLVER,
                    help="(--link) global: ghép Hungarian tối ưu toàn cục; greedy: tham lam theo chi phí (bản cũ)")
    ap.add_argument("--ball", action=argparse.BooleanOptionalAction, default=config.BALL,
                    help="(--minimap --link) detect bóng, nối định danh qua cắt cảnh bằng người giữ bóng trước/sau "
                         "khi cắt -> số áo đọc ở close-up gắn sang cầu thủ trên minimap")
    ap.add_argument("--xcut", action=argparse.BooleanOptionalAction, default=config.XCUT,
                    help="(--minimap --link) nối định danh qua cắt cảnh giữa 2 shot rộng liên tiếp theo vị trí trên "
                         "sân (chỉ cho broadcast liên tục, không cho video highlight)")
    ap.add_argument("--ball-model", default=config.BALL_MODEL, help="detector dùng cho bóng (class 'ball')")
    ap.add_argument("--detect-ball", action=argparse.BooleanOptionalAction, default=config.DETECT_BALL,
                    help="lấy bóng từ chính lượt detect (class 'ball' của --det-model, không thêm model) -> ball.csv + "
                         "vẽ trên video; frame không detect (--phi) được nội suy")
    ap.add_argument("--labels", choices=["number", "full"], default=config.LABELS,
                    help="nhãn trên video: number = chỉ '#số'; full = thêm đội A/B, id track, GK, ref (debug)")
    ap.add_argument("--reid", action=argparse.BooleanOptionalAction, default=config.REID,
                    help="(--link) embedding ngoại hình OSNet để phân định cặp nối trong đám đông "
                         f"(cần <models-dir>/{config.REID_FILE}); số áo truyền qua đó = 'uncertain'")
    ap.add_argument("--roster", default=None, metavar="JSON",
                    help='ràng buộc đội hình: {"teams": [{"name": ..., "numbers": [...]}, {...}]}; lần đọc ra số '
                         "không có trong danh sách của đội bị bỏ trước khi bỏ phiếu (đội tự ghép theo lần đọc)")
    ap.add_argument("--gallery", action=argparse.BooleanOptionalAction, default=config.GALLERY,
                    help="Tầng 3: tracklet chưa đọc được số nhận số của đồng đội đã biết số TRONG CÙNG SHOT khi phân "
                         "cụm ngoại hình (SoccerNet-ReID) gộp chung -> number_source 'gallery' (không dùng cùng --link)")
    ap.add_argument("--gallery-theta", type=float, default=config.GALLERY_THETA,
                    help="ngưỡng gộp (khoảng cách cosine); nhỏ hơn = gán ít hơn nhưng đúng hơn")
    ap.add_argument("--reid-memory", action=argparse.BooleanOptionalAction, default=config.REID_MEMORY,
                    help="(--link --img-link) sửa danh tính bằng ngoại hình: cắt player_id ở chỗ lẫn 2 đồng đội (số áo bỏ "
                         "phiếu lại), rồi nối thêm trong cùng shot, kể cả khi mất dấu lâu; thêm cột number_guess / "
                         f"guess_status (cần <models-dir>/{config.GALLERY_REID_FILE})")
    ap.add_argument("--teams", action=argparse.BooleanOptionalAction, default=True,
                    help="chia 2 đội theo màu áo (histogram HSV + KMeans), tô màu bbox/minimap theo đội")

    mm = ap.add_argument_group("minimap")
    mm.add_argument("--minimap", action=argparse.BooleanOptionalAction, default=False,
                    help="dựng minimap 2D: vị trí (mét) của cầu thủ trên sân, vẽ ở góc video + positions.csv")
    mm.add_argument("--calib", choices=["yolo", "pnlcalib", "roboflow"], default=config.CALIB_BACKEND,
                    help=f"yolo (mặc định): YOLO-pose 32 điểm tự train <models-dir>/{config.PITCH_FILE} + RANSAC "
                         "(GSR 0.57 m, nhanh; thiếu file -> bản cũ PITCH_FILE_PREV, rồi pnlcalib); pnlcalib: HRNet điểm + vạch có tên "
                         "(0.57 m, chậm ~20x); roboflow = tên cũ của yolo")
    mm.add_argument("--pnl-refine", action=argparse.BooleanOptionalAction, default=config.PNL_REFINE,
                    help="PnLCalib: tinh chỉnh homography theo các vạch sân")
    mm.add_argument("--pitch-model", default=None, help=f"(--calib yolo) mặc định <models-dir>/{config.PITCH_FILE}")
    mm.add_argument("--pitch-imgsz", type=int, default=config.PITCH_IMGSZ,
                    help="(--calib yolo) imgsz khi chạy model điểm mốc (= imgsz lúc train)")
    mm.add_argument("--pitch-size", type=float, nargs=2, default=list(config.PITCH_SIZE),
                    metavar=("LENGTH", "WIDTH"), help="kích thước sân (m)")
    mm.add_argument("--pitch-kpt-conf", type=float, default=config.PITCH_KPT_CONF,
                    help="(--calib yolo) chỉ dùng điểm mốc có conf >= ngưỡng này")
    mm.add_argument("--pitch-every", type=int, default=None,
                    help=f"chạy calibration mỗi N frame, giữa các lần nối bằng optical flow "
                         f"(mặc định {config.PITCH_EVERY})")
    mm.add_argument("--pitch-debug", action="store_true",
                    help="vẽ vạch sân chiếu ngược + keypoints lên video (kiểm tra homography)")
    mm.add_argument("--reset-on-cut", action=argparse.BooleanOptionalAction, default=None,
                    help="reset tracker ở mỗi cắt cảnh (mặc định: bật khi --minimap)")
    mm.add_argument("--minimap-video", action="store_true", help="xuất thêm video chỉ có minimap")
    mm.add_argument("--minimap-pos", default=config.MINIMAP_POS)
    a = ap.parse_args(argv)
    if a.roster:
        load_roster(a.roster)                          # báo lỗi định dạng ngay, không đợi hết video
    if a.reset_on_cut is None:
        a.reset_on_cut = a.minimap
    if a.calib == "roboflow":                          # tên cũ của backend yolo
        a.calib = "yolo"
    prev = Path(a.models_dir) / config.PITCH_FILE_PREV
    if a.minimap and a.calib == "yolo" and not a.pitch_model and not (Path(a.models_dir) / config.PITCH_FILE).exists() \
            and prev.exists():
        print(f"[warn] không có {Path(a.models_dir) / config.PITCH_FILE} -> minimap dùng bản trước {prev} "
              f"(GSR 0.70 m thay vì 0.57 m). Copy file mới vào --models-dir.")
        a.pitch_model = str(prev)
    if a.minimap and a.calib == "yolo" and not a.pitch_model and not (Path(a.models_dir) / config.PITCH_FILE).exists():
        print(f"[warn] không có {Path(a.models_dir) / config.PITCH_FILE} (model điểm mốc tự train, không có URL tải) "
              f"-> minimap dùng PnLCalib (chậm ~20x). Copy file vào --models-dir để dùng --calib yolo.")
        a.calib = "pnlcalib"
    if a.pitch_every is None:
        a.pitch_every = config.PITCH_EVERY[a.calib]
    a.det_every = max(1, a.det_every)
    if a.reid_memory and not (a.link and a.img_link and a.teams):
        ap.error("--reid-memory cần --link --img-link --teams (đều bật mặc định)")
    if a.tile and (a.det_batch or a.leg_head):
        ap.error("--tile không dùng cùng --det-batch / --leg-head")
    if a.leg_head and (a.reader != "parseq" or a.no_legibility):
        ap.error("--leg-head chỉ dùng khi có bước legibility (--reader parseq, không --no-legibility)")
    if a.leg_batch > 1 and (a.reader != "parseq" or a.no_legibility):
        ap.error("--leg-batch chỉ dùng khi có bước legibility (--reader parseq, không --no-legibility)")
    return a


def voter_kw(a) -> dict:
    """Tham số bỏ phiếu số áo (TrackletVoter) — dùng chung cho track, đoạn tách và chuỗi nối."""
    return dict(filter_threshold=config.FILTER_THRESHOLD, sum_threshold=a.sum_th, use_bias=config.USE_BIAS,
                min_agree=a.vote_agree, agree_prob=a.vote_agree_prob, agree_share=config.VOTE_AGREE_SHARE)


def role_of(name: str) -> str:
    n = str(name).lower()
    if n in ("goalkeeper", "goalie"):
        return "goalkeeper"
    if n in config.REFEREE_CLASS_NAMES:
        return "referee"
    return "player"


def reset_tracker(detector):
    """Xoá mọi track đang có (sau cắt cảnh, vị trí bbox cũ không còn liên quan).
    Một số bản ultralytics đặt lại ID về 1 khi reset -> run.py tự cộng offset để ID không trùng."""
    for t in getattr(getattr(detector, "predictor", None), "trackers", None) or []:
        t.reset()


class PlayerJerseyPipeline:
    def __init__(self, args):
        self.args = args
        if args.torso_ratio is None:                   # tỉ lệ thân áo theo detector (box detect1280 ôm sát đầu hơn)
            args.torso_ratio = list(config.torso_ratio_for(args.det_model))
        self.device = pick_device(args.device)
        models_dir = Path(args.models_dir)
        print(f"[init] device={self.device}")
        if args.reader == "yolo":
            jm = (Path(args.jersey_model) if args.jersey_model else
                  next((p for p in (models_dir / config.JERSEY_DET_FILE, config.ROOT / config.JERSEY_DET_FILE) if p.exists()),
                       models_dir / config.JERSEY_DET_FILE))
            if not jm.exists():
                raise SystemExit(f"Không có model số áo {jm}")
            self.legibility = None
            self.recognizer = DigitJerseyReader(jm, self.device, args.jersey_imgsz, args.jersey_conf)
            print(f"[init] reader=yolo: {jm.name} trên crop {tuple(args.jersey_crop)} của bbox (imgsz {args.jersey_imgsz}, "
                  f"conf {args.jersey_conf}), không legibility / pose")
        else:
            self.legibility = LegibilityModel(models_dir / config.LEGIBILITY_FILE, self.device, args.legibility_th)
            sm = Path(args.str_model)
            sm = sm if sm.exists() else models_dir / sm
            if not sm.exists() and args.str_model == config.STR_FILE:
                print(f"[CẢNH BÁO] không có PARSeq mặc định {sm} (file tự train, không tải được) -> dùng checkpoint "
                      f"gốc {config.STR_BASE_FILE}, số áo sai nhiều hơn hẳn. Copy models/{config.STR_FILE} vào "
                      f"{models_dir} để dùng bản fine-tune.")
                sm = models_dir / config.STR_BASE_FILE
                args.str_model = config.STR_BASE_FILE
            self.recognizer = JerseyNumberRecognizer(sm, self.device)
        det = YOLO(args.det_model)
        self.det_is_pose = det.task == "pose"
        self.class_names = det.names
        args.classes = resolve_classes(det.names, args.classes)
        self.read_classes = set(args.classes)          # chỉ đọc số áo các class này
        if args.minimap:                               # minimap vẽ cả trọng tài (không đọc số)
            args.classes = sorted(set(args.classes) | {i for i, n in det.names.items()
                                                       if str(n).lower() in config.REFEREE_CLASS_NAMES})
        print(f"[init] detector={args.det_model} (task={det.task}) -> track classes "
              f"{ {i: det.names[i] for i in args.classes} }")
        if self.det_is_pose and (args.det_batch or args.leg_head):
            raise SystemExit("--det-batch / --leg-head chưa hỗ trợ detector dạng pose")
        self.leg_head = None
        if args.leg_head:
            lh = models_dir / config.LEG_HEAD_FILE
            if not lh.exists():
                raise SystemExit(f"Không có {lh} cho --leg-head. Train bằng tools/train/train_leg_head.py.")
            self.leg_head = LegHeadScorer(lh, self.device, Path(args.det_model).name)
            print(f"[init] leg-head: {lh.name}, ngưỡng {self.leg_head.threshold:.3f}, lọc trước ResNet34")
        self.pitch_cfg = PitchConfig(length=args.pitch_size[0], width=args.pitch_size[1])
        self.calib = None
        if args.minimap:
            pm, pnl = None, None
            if args.calib == "pnlcalib":
                from pipeline.field.calib_pnl import PnLCalibModel
                if tuple(args.pitch_size) != (105.0, 68.0):
                    print("[warn] PnLCalib dùng sân 105x68 cố định (theo SoccerNet) -> bỏ qua --pitch-size")
                    self.pitch_cfg = PitchConfig()
                kp_w, ln_w = models_dir / config.PNL_KP_FILE, models_dir / config.PNL_LINE_FILE
                missing = [str(p) for p in (kp_w, ln_w) if not p.exists()]
                if missing:
                    raise SystemExit(f"Không có weights PnLCalib {missing}. Chạy `python download_models.py`.")
                pnl = PnLCalibModel(kp_w, ln_w, self.device, refine_lines=args.pnl_refine)
                desc = f"PnLCalib ({kp_w.name}, {ln_w.name}, refine={args.pnl_refine})"
            else:
                pm = Path(args.pitch_model) if args.pitch_model else models_dir / config.PITCH_FILE
                if not pm.exists():
                    raise SystemExit(f"Không có model pitch {pm}. Chạy `python download_models.py` "
                                     f"hoặc truyền --pitch-model.")
                desc = f"YOLO-pose 32 điểm ({pm.name}, imgsz {args.pitch_imgsz}, kpt_conf {args.pitch_kpt_conf})"
            self.calib = PitchCalibrator(
                pm, self.device, self.pitch_cfg, imgsz=args.pitch_imgsz, det_conf=config.PITCH_DET_CONF,
                kpt_conf=args.pitch_kpt_conf, ransac_m=config.PITCH_RANSAC_M,
                max_reproj_m=config.PITCH_MAX_REPROJ_M, max_jump_m=config.PITCH_MAX_JUMP_M,
                ema=config.PITCH_EMA, max_flow_frames=config.PITCH_MAX_FLOW_FRAMES,
                # switch_after tính theo số lần đo -> quy đổi để luôn ~PITCH_SWITCH_AFTER frame
                switch_after=max(3, -(-config.PITCH_SWITCH_AFTER // max(args.pitch_every, 1))),
                mirror=getattr(config, "PITCH_MIRROR", "flip"),
                camera_gate=getattr(config, "PITCH_CAMERA_GATE", None),
                pnl=pnl, max_reproj_px=config.PNL_MAX_REPROJ_PX)
            print(f"[init] minimap: {desc}, sân {self.pitch_cfg.length:g}x{self.pitch_cfg.width:g} m, "
                  f"mỗi {args.pitch_every} frame, reset tracker ở cắt cảnh={args.reset_on_cut}")
        self.ball = None
        if args.ball and args.minimap and args.link:
            self.ball = BallDetector(args.ball_model, self.device, config.BALL_IMGSZ, config.BALL_CONF)
            print(f"[init] ball: {args.ball_model} (class {self.ball.cls}), nối qua cắt cảnh bằng người giữ bóng")
        self.reid = None
        if args.reid and args.minimap and args.link:
            from pipeline.players.reid import OSNetEmbedder
            rw = models_dir / config.REID_FILE
            if not rw.exists():
                raise SystemExit(f"Không có weights re-ID {rw}. Chạy `python download_models.py`.")
            self.reid = OSNetEmbedder(rw, self.device)
            print(f"[init] re-ID: {self.reid.arch} ({rw.name}), box >= {config.REID_MIN_BOX_HEIGHT}px, mỗi {args.stride} frame")
        self.memory_reid = None
        self.crop_fps = SEQ_FPS                            # process_video đặt lại theo fps của video
        if args.reid_memory:
            from pipeline.players.reid_memory import Embedder
            mw = Path(args.models_dir) / config.GALLERY_REID_FILE
            if not mw.exists():
                raise SystemExit(f"Không có weights re-ID {mw} cho --reid-memory.")
            self.memory_reid = Embedder(mw, self.device)
            print(f"[init] reid-memory: {mw.name}, cắt chỗ lẫn đồng đội + nối thêm player_id trong từng shot")
        self.gallery_reid = None
        if args.gallery and args.minimap and args.link:
            print("[init] --gallery chưa hỗ trợ cùng --minimap --link (IdentityLinker tự gán số theo chuỗi): bỏ qua")
        elif args.gallery:
            from pipeline.players.reid import make_embedder
            gw = models_dir / config.GALLERY_REID_FILE
            if not gw.exists():
                raise SystemExit(f"Không có weights re-ID {gw} cho --gallery.")
            self.gallery_reid = make_embedder(gw, self.device)
            print(f"[init] gallery (Tầng 3): {gw.name}, theta {args.gallery_theta}, chỉ trong từng shot "
                  f"(bật ShotDetector, không reset tracker trừ khi --reset-on-cut)")
        if args.tile and self.det_is_pose and args.torso_mode == "pose":
            raise SystemExit("--tile chưa hỗ trợ lấy keypoint từ detector pose: dùng --torso-mode bbox")
        if args.tile:
            print(f"[init] tile: lưới {config.TILE_GRID}, vùng {config.TILE_REGION}, phóng to x{config.TILE_UPSCALE}, "
                  f"chỉ thêm box < {config.TILE_MAX_H}px")
        if args.reader == "yolo":
            self.pose = None
        elif args.torso_mode == "bbox":
            self.pose = None
            print(f"[init] torso-mode=bbox (không dùng pose), ratio={tuple(args.torso_ratio)}")
        elif args.torso_mode == "hybrid" and not self.det_is_pose:
            self.pose = YOLO(args.pose_model)
            print(f"[init] torso-mode=hybrid: box < {args.torso_pose_min_h}px theo "
                  + (f"pose vai-hông (imgsz {config.POSE_IMGSZ_SMALL}), thiếu keypoint thì tỉ lệ "
                     if args.small_pose else "tỉ lệ ")
                  + f"{tuple(args.torso_ratio)}, box lớn/chạm mép dưới theo pose ({args.pose_model})")
        elif self.det_is_pose:
            self.pose = None
        else:
            self.pose = YOLO(args.pose_model)
            print(f"[init] pose model={args.pose_model}")

    # ------------------------------------------------------------------ pass 1
    def analyse(self, frames, total, prof: StepTimer, crops_dir=None):
        a = self.args
        split_det = a.det_batch > 0 or self.leg_head is not None   # detect tách khỏi tracker (KeyDetector + OwnTracker)
        detector = None if split_det else YOLO(a.det_model)  # model mới cho mỗi video -> reset tracker
        dedup = {"removed": 0}
        if a.dedup_iou > 0:
            person = {i for i, n in self.class_names.items()
                      if str(n).lower() in config.PLAYER_CLASS_NAMES + config.REFEREE_CLASS_NAMES}
            if not split_det:
                add_dedup_callback(detector, person, a.dedup_iou, dedup)
        yolo_kw = dict(conf=a.conf, imgsz=a.imgsz, classes=a.classes, device=self.device, verbose=False)
        ball_box = None                                    # --detect-ball: bóng của frame detect hiện tại
        ball_cls = next((i for i, n in self.class_names.items() if str(n).lower() in ("ball", "sports ball")), None)
        if a.detect_ball and self.ball is None and ball_cls is not None:
            ball_box = {}
            if not split_det:
                add_ball_callback(detector, ball_cls, config.BALL_CONF, ball_box, config.BALL_MAX_W)
            yolo_kw["classes"] = sorted(set(a.classes) | {ball_cls})
        key_det = KeyDetector(a.det_model, yolo_kw,
                              ball=(ball_cls, config.BALL_CONF, config.BALL_MAX_W) if ball_box is not None else None,
                              dedup=(person, a.dedup_iou, dedup) if a.dedup_iou > 0 else None,
                              feat_layers=LEG_HEAD_LAYERS if self.leg_head is not None else ()) if split_det else None
        self._head_skips = 0
        voter = TrackletVoter(**voter_kw(a))
        teamer = TeamClassifier(config.TEAM_FIT_SAMPLES, config.TEAM_MIN_SAMPLES, config.TEAM_OUTLIER_MAD,
                                config.TEAM_SMOOTH) if a.teams else None
        # [(frame_idx, track_id, x1, y1, x2, y2, det_conf, cls, shot_id, x_m, y_m, h_status)]
        frame_log = []
        read_log = []             # [(frame_idx, track_id, label, prob)] mọi lần PARSeq đọc
        span = {}                 # track_id -> [first_frame, last_frame]
        stats = defaultdict(lambda: {"attempts": 0, "legible": 0, "no_pose": 0, "bypass": 0, "bypass_ok": 0})
        # --read-lock: trạng thái khoá từng track (để riêng, vì stats được ghi ra tracks.json)
        self._lock = defaultdict(lambda: {"conf": Counter(), "label": None, "since": 0})
        self._lock_skips = 0
        self._leg_jobs = deque()  # --leg-batch: frame chờ đủ điểm legibility, theo thứ tự frame
        self._leg_crops = []      # --leg-batch: [(job, vị trí trong to_check, crop người)] chờ ResNet34
        self._str_buf = []        # --str-batch: [(frame_idx, track_id, bypass, torso crop)] chờ PARSeq
        img_only = a.link and a.img_link and not a.minimap  # nối chỉ theo ảnh (không có vị trí trên sân)
        shots = ShotDetector() if (a.minimap or a.reset_on_cut or self.gallery_reid is not None or img_only) else None
        ext_gmc = wants_external(a.tracker)               # BoT-SORT dùng chuyển động camera của pipeline (gmc_external)
        # chuyển động camera 320 px: cho nối theo ảnh (không minimap; có --minimap thì PitchCalibrator tự tính cho
        # bước nối) và / hoặc cho GMC của BoT-SORT
        mtrack = MotionTracker() if (img_only or ext_gmc) else None
        prev_boxes = ()                                    # box frame trước: che cầu thủ khi tính chuyển động camera
        if self.calib is not None:
            self.calib.reset()
        geo = {"homs": {}, "shots": 0, "status": defaultdict(int), "err_m": [], "err_px": [],
               "projected": 0, "outside": 0, "cut_off": 0, "players": 0,
               "motion": {}, "shot_of": {}, "shape": None, "emb": {}, "gemb": {}, "hd": {},
               "n_mirror0": self.calib.n_mirror if self.calib is not None else 0}
        shot_id, shot_start, id_offset, max_id = 0, 0, 0, 0
        if "with_reid: true" in Path(a.tracker).read_text().lower():
            from pipeline.track.tracker_reid import install
            install(self.device)                           # BoT-SORT + OSNet riêng (model: models/osnet_*.pt)
        own = OwnTracker(a.tracker) if a.tile or split_det else None   # tự gọi tracker (detection gộp tile / detect tách riêng)
        geo["tile_extra"] = 0
        geo["dedup"] = dedup
        geo["ball"] = {}                                   # frame -> (cx, cy, w, conf)
        K = max(1, a.det_every)
        geo["pred_frames"] = []                            # frame có bbox dự đoán (không chạy detector)
        prop = BoxPropagator(a.flow_width) if K > 1 else None
        ocr = (OcrWorker(lambda job: self._read_numbers(job, prof, voter, read_log, stats, crops_dir),
                         a.ocr_queue, self.device) if a.async_ocr else None)
        # --async-calib: calibration minimap (PnLCalib + optical flow camera + chiếu chân) trên luồng riêng. Luồng
        # calib xử lý mọi frame đúng thứ tự -> kết quả giống hệt tuần tự; nó chỉ ghi geo[...] minimap và điền vị
        # trí vào các dòng frame_log của chính frame đó (luồng chính không đọc lại các dòng này trong vòng lặp).
        calib_q = (AsyncWorker(lambda job: self._calib_frame(job, prof, geo, frame_log), a.calib_queue,
                               self.device, name="calib") if self.calib is not None and a.async_calib else None)
        last_key = 0
        store = CropStore(self.crop_fps) if self.memory_reid is not None else None    # --reid-memory: crop cho OSNet
        geo["crops"] = store
        gcount = defaultdict(int)                          # --gallery: số keyframe đã thấy của mỗi track
        gbuf = []                                          # --gallery: [((frame, track), crop)] chờ embed theo lô

        def plan(idx, frame):
            """Cắt cảnh + lịch keyframe: chỉ phụ thuộc ảnh, chạy được trước tracker (luồng đọc của --det-batch).
            Frame detect: đầu video, cắt cảnh, hoặc đã K frame kể từ lần detect trước."""
            nonlocal last_key
            is_cut, hd, shot = False, None, 0
            small = mtrack.small(frame) if mtrack is not None else None
            if shots is not None:
                with prof("2a. shot detect", n_items=1):
                    is_cut = shots.update(frame, None if small is None else small[0])
                hd, shot = shots.last_diff, shots.shot_id
            is_key = prop is None or is_cut or idx == 0 or idx - last_key >= K
            if is_key:
                last_key = idx
            return (small, is_cut, hd, shot), is_key

        src = timed_frames(frames, prof)
        if a.det_batch > 0:
            def detect_batch(ims):
                with prof("2d. detect (luồng riêng)", n_items=len(ims)):
                    return key_det(ims)
            stream = lookahead(src, plan, detect_batch, a.det_batch, K, self.device)
        else:
            stream = ((i, f, *plan(i, f), None) for i, f in src)

        for idx, frame, (small, is_cut, hd, shot), is_key, fut in tqdm(stream, total=total, desc="analyse"):
            feats = None                                   # --leg-head: đặc trưng detector của keyframe này
            if shots is not None:
                geo["hd"][idx] = hd                      # khoảng cách histogram với frame trước (nối theo ảnh)
                shot_id = shot
                if is_cut:
                    shot_start = idx
                    if a.reset_on_cut and idx > 0:
                        if own is not None:
                            own.reset()
                        else:
                            reset_tracker(detector)
                        id_offset = max_id
            if mtrack is not None:
                # TRƯỚC khi cập nhật tracker (GMC cần M của frame này); che cầu thủ bằng box frame trước (mặt nạ áp
                # lên ảnh frame trước)
                with prof("2m. camera motion", n_items=1):
                    M = mtrack.update(small, is_cut, prev_boxes)
                if self.calib is None:
                    geo["motion"][idx], geo["shot_of"][idx] = M, shot_id
                if ext_gmc:
                    trk = own.tracker if own is not None else (getattr(detector.predictor, "trackers", None) or [None])[0]
                    if trk is not None:
                        attach(trk).set_affine(mtrack.affine)
            tile_ms = 0.0
            if not is_key:
                with prof("2p. propagate bbox", n_items=1):
                    trk = own.tracker if own is not None else (getattr(detector.predictor, "trackers", None) or [None])[0]
                    boxes, ids, confs, clss = prop.step(frame)
                    if trk is not None:                    # flow-track: box flow vào tracker như detection giả
                        out = feed_tracker(trk, frame, boxes, confs, clss)
                        prop.seed_from_tracker(frame, trk, boxes)
                        boxes = boxes[out[:, 7].astype(int)]
                        ids = out[:, 4].astype(int) + id_offset
                        confs, clss = out[:, 5].copy(), out[:, 6].astype(int)
                        if len(ids):
                            max_id = max(max_id, int(ids.max()))
                kpts = None
                geo["pred_frames"].append(idx)
            if is_key:
                with prof("2. detect+track", n_items=1):
                    t0 = time.perf_counter()
                    if ball_box is not None:
                        ball_box.clear()
                    if own is None:
                        r = detector.track(frame, persist=True, tracker=a.tracker, **yolo_kw)[0]
                    elif split_det:
                        if fut is not None:
                            with prof("   ├ chờ detect", n_items=1):
                                r = fut.result()
                        else:
                            r = key_det([frame])[0]
                        if ball_box is not None and r.ball is not None:
                            ball_box["ball"] = r.ball
                        feats = r.feats
                        t1 = time.perf_counter()
                        tracks_arr = own.update(r.boxes, r.conf, r.cls, frame)
                        track_ms = (time.perf_counter() - t1) * 1000
                    else:
                        r = detector.predict(frame, **yolo_kw)[0]
                        full = ((r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy())
                                if r.boxes is not None else (np.zeros((0, 4)), np.zeros(0), np.zeros(0)))
                        t1 = time.perf_counter()
                        tb, tc, tk, n_extra = tiled_detect(
                            detector, frame, None, a.conf, a.classes, self.device, grid=config.TILE_GRID,
                            overlap=config.TILE_OVERLAP, region=config.TILE_REGION, full=full, ios_th=config.TILE_IOS,
                            max_h=config.TILE_MAX_H, upscale=config.TILE_UPSCALE)
                        tile_ms = (time.perf_counter() - t1) * 1000
                        geo["tile_extra"] += n_extra
                        tracks_arr = own.update(tb, tc, tk, frame)
                    total_ms = (time.perf_counter() - t0) * 1000
                sp = r.speed  # ms, ultralytics tự đo
                prof.add("   ├ yolo preprocess", sp.get("preprocess", 0))
                prof.add("   ├ yolo inference", sp.get("inference", 0))
                prof.add("   ├ yolo postprocess", sp.get("postprocess", 0))
                if a.tile:
                    prof.add("   ├ tile detect", tile_ms)
                prof.add("   └ tracker", track_ms if split_det else max(0.0, total_ms - tile_ms - sum(sp.get(k, 0) for k in
                                                                         ("preprocess", "inference", "postprocess"))))
                if own is not None:
                    if len(tracks_arr):
                        boxes = tracks_arr[:, :4].astype(np.float32)
                        ids = tracks_arr[:, 4].astype(int) + id_offset
                        confs = tracks_arr[:, 5].astype(np.float32)
                        clss = tracks_arr[:, 6].astype(int)
                        max_id = max(max_id, int(ids.max()))
                    else:
                        boxes, ids, confs, clss = np.zeros((0, 4)), np.zeros(0, int), np.zeros(0), np.zeros(0, int)
                    kpts = None
                elif r.boxes is not None and r.boxes.id is not None:
                    boxes = r.boxes.xyxy.cpu().numpy()
                    ids = r.boxes.id.int().cpu().numpy() + id_offset
                    confs = r.boxes.conf.cpu().numpy()
                    clss = r.boxes.cls.int().cpu().numpy()
                    kpts = r.keypoints.data.cpu().numpy() if self.det_is_pose and r.keypoints is not None else None
                    max_id = max(max_id, int(ids.max()))
                else:
                    boxes, ids, confs, clss, kpts = np.zeros((0, 4)), np.zeros(0, int), np.zeros(0), np.zeros(0, int), None
                if ball_box and "ball" in ball_box:
                    geo["ball"][idx] = ball_box["ball"]
                if prop is not None:
                    prop.seed_from_tracker(frame, own.tracker if own is not None else detector.predictor.trackers[0])

            if self.ball is not None:
                with prof("2c. ball detect", n_items=1):
                    bl = self.ball(frame)
                if bl is not None:
                    geo["ball"][idx] = bl

            # các dòng của frame này: vị trí trên sân (x_m, y_m, h_status) điền sau, ở bước minimap ngay dưới
            row0 = len(frame_log)
            for b, t, c, cl in zip(boxes, ids, confs, clss):
                frame_log.append((idx, int(t), *[int(v) for v in b], float(c), int(cl), shot_id, None, None, ""))
            prev_boxes = boxes
            if store is not None and idx % store.step == 0:
                with prof("5e. reid-memory: giữ crop", n_items=len(boxes)):
                    store.add(idx, frame, boxes, ids, [role_of(self.class_names[int(c)]) != "referee"
                                                       and int(c) != ball_cls for c in clss])

            # --- minimap: homography ảnh -> sân, chiếu chân cầu thủ (mọi frame, kể cả không có cầu thủ)
            if self.calib is not None:
                job = (idx, frame, np.array(boxes, dtype=np.float32, copy=True), is_cut,
                       (idx - shot_start) % max(a.pitch_every, 1) == 0, shot_id, row0)
                if calib_q is None:
                    self._calib_frame(job, prof, geo, frame_log)
                else:
                    with prof("2r. chờ hàng đợi calib", n_items=1):
                        calib_q.submit(job)
            for b, t in zip(boxes, ids):
                span.setdefault(int(t), [idx, idx])[1] = idx

            # đọc số áo: mỗi --stride frame; với --det-every > 1 chỉ ở frame có detect (bbox dự đoán kém chính xác hơn)
            if not len(boxes) or (idx % a.stride if prop is None else not is_key):
                continue

            # --- mẫu màu áo để chia đội (mọi cầu thủ đủ lớn, không phụ thuộc legibility)
            if teamer is not None:
                with prof("5b. team color sample", n_items=1):
                    for b, t, cl in zip(boxes, ids, clss):
                        if b[3] - b[1] >= config.TEAM_MIN_BOX_HEIGHT and int(cl) in self.read_classes:
                            tb = torso_from_bbox(b, frame.shape, config.TEAM_BBOX_RATIO)
                            if tb is not None:
                                teamer.add(int(t), idx, frame[tb[1]:tb[3], tb[0]:tb[2]])

            # --- embedding ngoại hình (--reid) cho bước nối định danh
            if self.reid is not None:
                sel = [i for i, (b, cl) in enumerate(zip(boxes, clss))
                       if b[3] - b[1] >= config.REID_MIN_BOX_HEIGHT and int(cl) in self.read_classes]
                if sel:
                    with prof("5c. re-ID embed", n_items=len(sel)):
                        h, w = frame.shape[:2]
                        crops = [frame[max(int(boxes[i][1]), 0):min(int(boxes[i][3]), h),
                                       max(int(boxes[i][0]), 0):min(int(boxes[i][2]), w)] for i in sel]
                        for i, e in zip(sel, self.reid(crops)):
                            geo["emb"][(idx, int(ids[i]))] = e

            # --- embedding ngoại hình cho Tầng 3 (--gallery): GALLERY_EMB_FIRST keyframe đầu của mỗi track, sau đó
            #     cứ GALLERY_EMB_EVERY keyframe 1 lần (track dài vẫn có mẫu ở mọi đoạn nếu sau này bị tách)
            if self.gallery_reid is not None:
                sel = []
                for i, (b, t, cl) in enumerate(zip(boxes, ids, clss)):
                    if int(cl) in self.read_classes and b[3] - b[1] >= config.GALLERY_MIN_BOX_HEIGHT:
                        c = gcount[int(t)]
                        gcount[int(t)] += 1
                        if c < config.GALLERY_EMB_FIRST or c % config.GALLERY_EMB_EVERY == 0:
                            sel.append(i)
                if sel:
                    # gom crop (đã resize về cỡ đầu vào ReID) rồi embed theo lô cố định GALLERY_BATCH: mỗi lần gọi
                    # model trên MPS tốn ~13 ms dù chỉ 3 crop, và cỡ batch đổi liên tục làm MPS biên dịch lại
                    h, w = frame.shape[:2]
                    for i in sel:
                        c = frame[max(int(boxes[i][1]), 0):min(int(boxes[i][3]), h),
                                  max(int(boxes[i][0]), 0):min(int(boxes[i][2]), w)]
                        if c.size:
                            gbuf.append(((idx, int(ids[i])), cv2.resize(c, self.gallery_reid.SIZE)))
                    if len(gbuf) >= config.GALLERY_BATCH:
                        self._gallery_flush(gbuf, geo, prof)

            # --- đọc số áo: cùng luồng, hoặc đẩy sang luồng OCR (--async-ocr) để detect + track không phải chờ
            job = (idx, frame, boxes, ids, clss, kpts, feats)
            if ocr is None:
                self._read_numbers(job, prof, voter, read_log, stats, crops_dir)
            else:
                with prof("2q. chờ hàng đợi OCR", n_items=1):
                    ocr.submit(job)

        if gbuf:
            self._gallery_flush(gbuf, geo, prof)
        if ocr is not None:
            with prof("2q. chờ OCR xong", n_items=1):
                ocr.close()
        self._leg_run(prof, voter, read_log, stats, crops_dir, final=True)   # crop còn chờ ResNet34 (--leg-batch)
        self._str_flush(prof, voter, read_log, stats, crops_dir)   # crop còn chờ trong bộ đệm PARSeq (--str-batch)
        if calib_q is not None:
            with prof("2r. chờ calib xong", n_items=1):
                calib_q.close()
        geo["shots"] = shots.shot_id + 1 if shots is not None else 1
        geo["reads"] = read_log
        return voter, frame_log, span, stats, geo, teamer

    def _calib_frame(self, job, prof, geo, frame_log):
        """Minimap cho 1 frame: cập nhật homography (PitchCalibrator.update), chiếu chân cầu thủ, điền (x_m, y_m,
        h_status) vào các dòng frame_log[row0:row0 + len(boxes)]. job = (idx, frame, boxes, is_cut, run_model,
        shot_id, row0). Chạy trên luồng chính, hoặc trên luồng calib riêng (--async-calib): chỉ hàm này ghi các
        khoá minimap của geo và các dòng đó, nên không cần khoá."""
        idx, frame, boxes, is_cut, run_model, shot_id, row0 = job
        with prof("2b. pitch calib", n_items=1):
            H, status, info = self.calib.update(frame, is_cut, boxes, run_model=run_model)
        if "model_ms" in info:
            prof.add("   ├ pitch keypoints", info["model_ms"])
        pos = self._project_feet(H, boxes, frame.shape, geo)
        geo["status"][status] += 1
        geo["motion"][idx], geo["shot_of"][idx], geo["shape"] = info.get("motion"), shot_id, frame.shape
        if status == "kp" and "err_m" in info:
            geo["err_m"].append(info["err_m"])
        if status == "kp" and "rep_err_px" in info:
            geo["err_px"].append(info["rep_err_px"])
        dbg = None
        if self.args.pitch_debug:
            dbg = {k: info[k] for k in ("kp_xy", "kp_conf", "n_kp", "n_lines", "n_inliers", "err_m",
                                        "rep_err_px", "rejected") if k in info}
            dbg["shot"] = shot_id
        geo["homs"][idx] = (H, status, dbg)
        for k, p in enumerate(pos):
            r = frame_log[row0 + k]
            frame_log[row0 + k] = (*r[:9], None if p is None else round(float(p[0]), 2),
                                   None if p is None else round(float(p[1]), 2), status)

    def _read_numbers(self, job, prof, voter, read_log, stats, crops_dir=None):
        """Đọc số áo trên 1 frame: legibility -> (pose) -> crop thân áo -> PARSeq -> phiếu bầu.
        job = (idx, frame, boxes, ids, clss, kpts, feats). Chạy trên luồng chính, hoặc trên luồng OCR riêng (--async-ocr):
        chỉ hàm này ghi voter / read_log / stats nên không cần khoá."""
        a = self.args
        idx, frame, boxes, ids, clss, kpts, feats = job
        # --- chọn cầu thủ cần đọc số ở frame này
        cand = [i for i, (b, t) in enumerate(zip(boxes, ids))
                if b[3] - b[1] >= a.min_box_height and stats[int(t)]["attempts"] < a.max_reads
                and int(clss[i]) in self.read_classes]
        if a.read_lock > 0 and cand:                         # track đã khoá: chỉ đọc lại mỗi --read-lock-every frame detect
            keep = []
            for i in cand:
                lk = self._lock[int(ids[i])]
                if lk["label"] is not None:
                    lk["since"] += 1
                    if lk["since"] % max(1, a.read_lock_every):
                        self._lock_skips += 1
                        continue
                keep.append(i)
            cand = keep
        if not cand:
            return
        if a.reader == "yolo":
            self._read_numbers_yolo(job, cand, prof, voter, read_log, stats, crops_dir)
            return
        # box lớn bỏ qua legibility (ngoài phân phối SoccerNet), lọc sau bằng prob của PARSeq
        bypass = {i for i in cand if a.leg_bypass_h > 0 and boxes[i][3] - boxes[i][1] >= a.leg_bypass_h}
        to_check = [i for i in cand if i not in bypass]
        for i in cand:
            stats[int(ids[i])]["attempts"] += 1
        leg_prob, send = np.ones(len(to_check)), []
        if to_check and not a.no_legibility:
            sent = np.ones(len(to_check), bool)              # crop đưa qua ResNet34
            if self.leg_head is not None and feats is not None:
                with prof("3a. leg-head", n_items=len(to_check)):
                    sent = self.leg_head(feats, boxes[to_check], frame.shape) >= self.leg_head.threshold
                self._head_skips += int((~sent).sum())
            leg_prob = np.zeros(len(to_check))               # crop bị đầu nhỏ bỏ = không rõ số
            send = np.flatnonzero(sent).tolist()
            if not send and not bypass:
                return
        lj = {"job": job[:6], "to_check": to_check, "bypass": bypass, "prob": leg_prob, "left": len(send)}
        self._leg_jobs.append(lj)
        for k in send:
            x1, y1, x2, y2 = (int(v) for v in boxes[to_check[k]][:4])
            self._leg_crops.append((lj, k, frame[y1:y2, x1:x2]))
        self._leg_run(prof, voter, read_log, stats, crops_dir)

    def _leg_run(self, prof, voter, read_log, stats, crops_dir=None, final=False):
        """Chấm legibility (ResNet34) các crop đang chờ rồi đọc tiếp những frame đã đủ điểm, đúng thứ tự frame.
        --leg-batch N: mỗi lần gọi đúng N crop, phần lẻ chờ frame sau (cỡ lô cố định vì MPS phải biên dịch lại cho mỗi
        cỡ mới); final = cuối analyse(), chấm nốt. N <= 1: chấm hết crop của frame vừa vào, như trước."""
        n = self.args.leg_batch
        while self._leg_crops and (n <= 1 or final or len(self._leg_crops) >= n):
            m = len(self._leg_crops) if n <= 1 else n
            part, self._leg_crops = self._leg_crops[:m], self._leg_crops[m:]
            with prof("3. legibility", n_items=len(part)):
                probs = self.legibility.predict([c for _, _, c in part])
            for (lj, k, _), p in zip(part, probs):
                lj["prob"][k] = p
                lj["left"] -= 1
        while self._leg_jobs and self._leg_jobs[0]["left"] == 0:
            self._read_torsos(self._leg_jobs.popleft(), prof, voter, read_log, stats, crops_dir)

    def _read_torsos(self, lj, prof, voter, read_log, stats, crops_dir=None):
        """1 frame đã có điểm legibility: cắt thân áo của crop rõ số, dồn vào lô PARSeq."""
        a = self.args
        idx, frame, boxes, ids, clss, kpts = lj["job"]
        bypass = lj["bypass"]
        legible = [i for i, p in zip(lj["to_check"], lj["prob"]) if p > a.legibility_th] + sorted(bypass)
        if not legible:
            return

        # --- keypoints -> crop thân áo
        bbox_mode = a.torso_mode == "bbox"
        hybrid = a.torso_mode == "hybrid"
        big = {i for i in legible if boxes[i][3] - boxes[i][1] >= a.torso_pose_min_h or touches_bottom(boxes[i], frame.shape)}
        small_pose = hybrid and a.small_pose
        use_pose = {i for i in legible if not bbox_mode and (not hybrid or small_pose or i in big)}
        p_boxes, p_kpts = np.zeros((0, 4)), None
        if kpts is None and use_pose:
            with prof("4. pose (model riêng)", n_items=1):
                # --small-pose: cầu thủ xa chỉ 60-100 px -> imgsz 640 chỉ bắt được keypoint ~25% box nhỏ, 1280 ~61%
                pimg = (config.POSE_IMGSZ_SMALL if small_pose and use_pose - big else config.POSE_IMGSZ) if hybrid \
                    else a.imgsz
                pr = self.pose(frame, imgsz=pimg, device=self.device, verbose=False)[0]
                p_boxes = pr.boxes.xyxy.cpu().numpy() if pr.boxes is not None else np.zeros((0, 4))
                p_kpts = pr.keypoints.data.cpu().numpy() if pr.keypoints is not None else None
        torso_crops, owners = [], []
        t_crop = time.perf_counter()
        for i in legible:
            tid = int(ids[i])
            stats[tid]["legible"] += 1
            if i not in use_pose:
                tb = torso_from_bbox(boxes[i], frame.shape, a.torso_ratio)
            else:
                if kpts is not None:
                    k = kpts[i]
                else:
                    j = match_pose_to_box(boxes[i], p_boxes)
                    k = p_kpts[j] if j >= 0 and p_kpts is not None else None
                if hybrid and i not in big:                  # --small-pose: khung vai-hông, thiếu thì tỉ lệ bbox
                    tb = torso_box(k, frame.shape, a.kpt_conf, config.TORSO_PADDING) if k is not None else None
                    if tb is None:
                        tb = torso_from_bbox(boxes[i], frame.shape, a.torso_ratio)
                elif hybrid:
                    tb = torso_box_closeup(k, boxes[i], frame.shape, a.kpt_conf, config.TORSO_PADDING)
                    if tb is None and not touches_bottom(boxes[i], frame.shape):
                        tb = torso_from_bbox(boxes[i], frame.shape, a.torso_ratio)   # box nguyên vẹn: vẫn ổn
                else:
                    tb = torso_box(k, frame.shape, a.kpt_conf, config.TORSO_PADDING)
            if tb is None:
                stats[tid]["no_pose"] += 1
                continue
            x1, y1, x2, y2 = tb
            torso_crops.append(frame[y1:y2, x1:x2])
            owners.append((tid, i in bypass))
        prof.add("5. torso crop", (time.perf_counter() - t_crop) * 1000, n_items=len(legible))

        # --- PARSeq đọc số: dồn crop của nhiều frame detect, đủ --str-batch crop mới đọc 1 lần (mỗi lần gọi PARSeq tốn
        #     ~18 ms cố định cho giải mã tự hồi quy, mỗi crop thêm chỉ ~3.4 ms). Phần còn lại đọc nốt cuối analyse().
        if not torso_crops:
            return
        self._str_buf.extend((idx, tid, byp, crop) for (tid, byp), crop in zip(owners, torso_crops))
        if len(self._str_buf) >= max(1, a.str_batch):
            self._str_flush(prof, voter, read_log, stats, crops_dir)

    def _str_flush(self, prof, voter, read_log, stats, crops_dir=None):
        """Đọc số mọi torso crop đang chờ trong self._str_buf bằng 1 lần gọi PARSeq, rồi ghi phiếu bầu / read_log /
        trạng thái --read-lock theo đúng thứ tự frame. Chạy trên luồng đang đọc số (luồng chính hoặc luồng OCR)."""
        a = self.args
        buf, self._str_buf = self._str_buf, []
        if not buf:
            return
        with prof("6. STR (PARSeq)", n_items=len(buf)):
            preds = self.recognizer.predict([e[3] for e in buf])
        for (idx, tid, byp, crop), (label, prob) in zip(buf, preds):
            if byp:
                stats[tid]["bypass"] += 1
                if prob < a.str_min_prob:
                    continue
                stats[tid]["bypass_ok"] += 1
            voter.add(tid, label, prob)
            read_log.append((idx, tid, label, prob))
            if a.read_lock > 0 and label and prob >= config.READ_LOCK_PROB:
                lk = self._lock[tid]
                lk["conf"][label] += 1
                if lk["label"] is not None and label != lk["label"]:
                    lk["label"], lk["since"] = None, 0                      # đọc chắc ra số khác -> mở khoá
                elif lk["label"] is None:
                    lab, n = lk["conf"].most_common(1)[0]
                    if n >= a.read_lock and n / sum(lk["conf"].values()) >= config.READ_LOCK_SHARE:
                        lk["label"], lk["since"] = lab, 0
            if crops_dir is not None:
                with prof("   save crops (debug)", n_items=1):
                    cv2.imwrite(str(crops_dir / f"t{tid:04d}_f{idx:06d}_{label or 'x'}_{prob:.2f}.jpg"), crop)

    def _read_numbers_yolo(self, job, cand, prof, voter, read_log, stats, crops_dir):
        """--reader yolo: detector chữ số trên crop toàn thân của mọi cầu thủ ứng viên (không legibility / pose)."""
        idx, frame, boxes, ids = job[:4]
        h, w = frame.shape[:2]
        crops, owners = [], []
        for i in cand:
            tid = int(ids[i])
            stats[tid]["attempts"] += 1
            bx1, by1, bx2, by2 = (float(v) for v in boxes[i][:4])
            bw, bh = bx2 - bx1, by2 - by1
            rx1, ry1, rx2, ry2 = self.args.jersey_crop
            x1, y1 = max(0, int(bx1 + rx1 * bw)), max(0, int(by1 + ry1 * bh))
            x2, y2 = min(w, int(bx1 + rx2 * bw)), min(h, int(by1 + ry2 * bh))
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            crops.append(frame[y1:y2, x1:x2])
            owners.append(tid)
        if not crops:
            return
        with prof("6. STR (YOLO digits)", n_items=len(crops)):
            preds = self.recognizer.predict(crops)
        for tid, crop, (label, prob) in zip(owners, crops, preds):
            if not label:
                continue
            stats[tid]["legible"] += 1
            voter.add(tid, label, prob)
            read_log.append((idx, tid, label, prob))
            if crops_dir is not None:
                with prof("   save crops (debug)", n_items=1):
                    cv2.imwrite(str(crops_dir / f"t{tid:04d}_f{idx:06d}_{label}_{prob:.2f}.jpg"), crop)

    def _gallery_flush(self, gbuf, geo, prof):
        """Embed các crop đang gom (--gallery) -> geo['gemb'][(frame, track)], rồi làm rỗng bộ đệm."""
        with prof("5d. gallery embed", n_items=len(gbuf)):
            for (k, _), e in zip(gbuf, self.gallery_reid([c for _, c in gbuf])):
                geo["gemb"][k] = e
        gbuf.clear()

    def _gallery(self, frame_log, tracks, roles, team_of, det_num, det_src, gemb):
        """Tầng 3 (--gallery, pipeline/players/gallery.py): tracklet = track, tách theo tracks[tid]['segments'] (--split-tracks).
        Tracklet chưa có số được phân cụm ngoại hình cùng các tracklet đã có số trong cùng (shot, đội); nhận số thì ghi
        vào det_num, det_src = 'gallery'. -> thống kê + danh sách gán (kèm 'dist' để thử ngưỡng thấp hơn offline)."""
        frames_of, shot_at = defaultdict(list), {}
        for r in frame_log:
            frames_of[r[1]].append(r[0])
            shot_at[r[:2]] = r[8]
        emb_of = defaultdict(list)
        for (f, t), e in gemb.items():
            emb_of[t].append((f, e))
        items, spans = [], []
        for tid, frs in frames_of.items():
            if roles.get(tid, "player") == "referee":
                continue
            frs.sort()
            for s0, s1, *_ in tracks.get(tid, {}).get("segments") or [[frs[0], frs[-1]]]:
                fr = np.array([f for f in frs if s0 <= f <= s1])
                if not len(fr):
                    continue
                es = [e for f, e in emb_of.get(tid, ()) if s0 <= f <= s1]
                emb = None
                if es:
                    m = np.mean(np.asarray(es, np.float32), 0)
                    emb = m / max(np.linalg.norm(m), 1e-9)
                num = Counter(det_num[(f, tid)] for f in fr).most_common(1)[0][0]
                items.append({"frames": fr, "num": num if num >= 0 else -1, "emb": emb,
                              "team": Counter(team_of.get((f, tid), -1) for f in fr).most_common(1)[0][0],
                              "group": Counter(shot_at[(f, tid)] for f in fr).most_common(1)[0][0]})
                spans.append((tid, int(fr[0]), int(fr[-1])))
        got = assign_numbers(items, self.args.gallery_theta, config.GALLERY_TOL)
        out, n_det = [], 0
        for i, (n, d) in sorted(got.items(), key=lambda kv: spans[kv[0]]):
            tid, s0, s1 = spans[i]
            for f in items[i]["frames"].tolist():
                det_num[(f, tid)], det_src[(f, tid)] = n, "gallery"
            n_det += len(items[i]["frames"])
            out.append({"track": tid, "first_frame": s0, "last_frame": s1, "number": int(n), "dist": round(d, 4),
                        "shot": int(items[i]["group"]), "team": int(items[i]["team"])})
        return {"theta": self.args.gallery_theta, "reid": config.GALLERY_REID_FILE, "tol": config.GALLERY_TOL,
                "tracklets": len(items), "with_emb": sum(t["emb"] is not None for t in items),
                "unnumbered_with_emb": sum(t["emb"] is not None and t["num"] < 0 for t in items),
                "assigned": len(out), "dets_assigned": n_det, "assignments": out}

    def _reid_memory(self, frame_log, geo, team_of, det_pid, det_num, det_src, players, fps, prof):
        """--reid-memory: cắt player_id ở chỗ lẫn đồng đội (pipeline/players/swap_cut.py), rồi nối thêm trong từng shot
        (pipeline/players/reid_memory.py). Sửa det_pid, det_num, det_src tại chỗ.
        -> (players mới, {(frame, track): (số suy ra, trạng thái)}, thống kê)."""
        vkw, crops = voter_kw(self.args), geo["crops"].crops
        with prof("7g. reid-memory: chọn crop", n_items=len(frame_log)):
            dets = [(*r[:6], self.class_names[r[7]], r[8]) for r in frame_log]
            cutter = SwapCutter(dets, det_pid, det_num, team_of, geo["reads"], vkw, fps)
            chosen = cutter.select(crops)
        with prof("7h. reid-memory: OSNet", n_items=len(chosen)):
            emb = dict(zip(chosen, self.memory_reid([crops[k] for k in chosen])))
        with prof("7i. reid-memory: cắt", n_items=len(players)):
            emb = centre(emb, team_of)
            pid, number, n_cut = cutter.cut(emb, MEMORY_MODEL["cut"])
            changed = 0
            for k, n in number.items():
                if n != det_num[k]:
                    det_num[k], det_src[k] = n, "read" if n > 0 else ""
                    changed += 1
        with prof("7j. reid-memory: nối", n_items=len(players)):
            img = image_points({(r[0], r[1]): r[2:6] for r in frame_log}, geo["motion"], {r[0]: r[8] for r in frame_log},
                               geo["hd"], config.LINK_IMG_MAX_HOLD, config.LINK_IMG_HD_BREAK)
            mem = ReIDMemory(dets, pid, number, team_of, img, geo["reads"], emb, vkw, fps)
            n_short = mem.link(mem.short_pairs(), MEMORY_MODEL["short"])
            n_long = mem.link(mem.long_pairs(), MEMORY_MODEL["long"])
            guess = mem.guesses()
            det_guess = {k: guess[p] for k, p in pid.items() if p in guess}
            det_pid.update((k, mem.owner[p]) for k, p in pid.items())
            table = player_table(players, dets, det_pid, det_num, team_of, geo["reads"])
        stats = {"cuts": n_cut, "dets_number_changed": changed, "links_short": n_short, "links_long": n_long,
                 "players_before": len(players), "players_after": len(table),
                 "crops": len(crops), "crops_mb": round(geo["crops"].megabytes(), 1), "embedded": len(chosen),
                 "guesses": dict(Counter(s for _, s in guess.values()))}
        geo["crops"] = None                               # trả RAM trước khi render
        return table, det_guess, stats

    def _fill_gaps(self, frame_log, geo):
        """Frame chưa có H trong shot -> lan H qua chuyển động camera (PitchCalibrator.fill_gaps), chiếu lại chân
        cầu thủ ở các frame đó, h_status = 'fill'. Trả frame_log mới."""
        homs = {f: h[0] for f, h in geo["homs"].items()}
        filled = self.calib.fill_gaps(homs, geo["motion"], geo["shot_of"], geo["shape"]) if geo["shape"] else {}
        geo["n_filled"] = len(filled)
        if not filled:
            return frame_log
        for f, H in filled.items():
            geo["homs"][f] = (H, "fill", geo["homs"][f][2])
            geo["status"]["none"] -= 1
            geo["status"]["fill"] += 1
        by_f = defaultdict(list)
        for k, r in enumerate(frame_log):
            if r[0] in filled:
                by_f[r[0]].append(k)
        out = list(frame_log)
        for f, ks in by_f.items():
            boxes = np.array([frame_log[k][2:6] for k in ks], dtype=np.float32)
            pos = self._project_feet(filled[f], boxes, geo["shape"], geo, count=False)
            for k, p in zip(ks, pos):
                r = frame_log[k]
                out[k] = (*r[:9], None if p is None else round(float(p[0]), 2),
                          None if p is None else round(float(p[1]), 2), "fill")
        return out

    def _project_feet(self, H, boxes, shape, geo, count=True):
        """Điểm chân (đáy-giữa bbox) -> toạ độ sân (m). None nếu không chiếu được / không tin được.
        count=False: chiếu lại (fill_gaps) -> không đếm thêm vào tổng số cầu thủ."""
        pos = [None] * len(boxes)
        if count:
            geo["players"] += len(boxes)
        if H is None or not len(boxes):
            return pos
        L, W, m = self.pitch_cfg.length, self.pitch_cfg.width, config.PITCH_OUTSIDE_M
        feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
        xy, w = project(H, feet)
        for k, ((x, y), ww) in enumerate(zip(xy, w)):
            if boxes[k, 3] >= shape[0] - 2:            # chân bị cắt ở mép dưới frame -> điểm chân sai
                geo["cut_off"] += 1
            elif ww <= 0 or not np.isfinite([x, y]).all() or not (-m <= x <= L + m and -m <= y <= W + m):
                geo["outside"] += 1
            else:
                pos[k] = (x, y)
                geo["projected"] += 1
        return pos

    # ------------------------------------------------------------------ pass 2
    def render(self, src, dst, frame_log, numbers, roles, fps, size, prof: StepTimer, positions=None, geo=None,
               team_of=None, palette=None, ball=None):
        """palette: đội -> màu BGR (màu áo thật của đội). Track có đội: bbox màu đội, viền dày nếu đã có số."""
        a = self.args
        by_frame = defaultdict(list)
        for row in frame_log:
            by_frame[row[0]].append(row)
        team_of, palette = team_of or {}, palette or {}
        det_num, det_src = numbers                    # (frame, track) -> số áo, nguồn ('read' | 'linked' | '')
        mm = MinimapRenderer(self.pitch_cfg, config.MINIMAP_WIDTH, palette=palette) if positions is not None else None
        t0 = time.perf_counter()
        n = 0
        writer = VideoSink(dst, fps, size, a.encoder)
        mm_writer = (VideoSink(dst.with_name(f"{source_name(src)}_minimap.mp4"), fps, mm.size, a.encoder)
                     if mm is not None and a.minimap_video else None)
        last_dots, stale_n = [], 0
        ball = ball or {}
        ball_frames = sorted(ball)
        full = a.labels == "full"
        for idx, frame in tqdm(read_frames(src, a.max_frames), total=None, desc="render"):
            rows = by_frame.get(idx, [])
            H, status, dbg = (geo["homs"].get(idx) or (None, "none", None)) if geo else (None, "none", None)
            if a.pitch_debug and geo is not None:
                draw_debug(frame, self.pitch_cfg, H, status, dbg, a.pitch_kpt_conf)
            for _, tid, x1, y1, x2, y2, *_ in rows:
                num = det_num.get((idx, tid), -1)
                # * = số có được nhờ nối, chưa tự đọc; ? = chỉ có nhờ nối qua lần gặp đồng đội (có thể nhầm người);
                # ~ = nhờ ngoại hình trong shot (--gallery, độ tin thấp hơn)
                mark = {"linked": "*", "uncertain": "?", "gallery": "~"}.get(det_src.get((idx, tid)), "")
                team = team_of.get((idx, tid), -1)
                text = f"#{num}{mark}" if num > 0 else None           # --labels number: chỉ số áo
                if team in palette:
                    color = palette[team]
                    if full:
                        text = f"{'AB'[team]} #{num}{mark}" if num > 0 else f"{'AB'[team]} id{tid}"
                elif roles.get(tid) == "goalkeeper":
                    color = (0, 215, 255)
                    if full:
                        text = f"GK #{num}{mark}" if num > 0 else "GK"
                else:
                    color = (0, 220, 0) if num > 0 else (160, 160, 160)
                    if full:
                        text = f"#{num}{mark}" if num > 0 else ("ref" if roles.get(tid) == "referee" else f"id{tid}")
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)    # viền đen để thấy cả áo trắng/đen
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                if text is None:
                    continue
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
                cv2.putText(frame, text, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_ink(color), 2)
            bl = ball_at(ball, ball_frames, idx, max(1, a.det_every)) if ball else None
            if bl is not None:                                # bóng: vòng vàng viền đen
                c, rad = (int(bl[0]), int(bl[1])), max(7, int(bl[2] * 0.7))
                cv2.circle(frame, c, rad, (0, 0, 0), 4)
                cv2.circle(frame, c, rad, (0, 255, 255), 2)
            if geo is not None and geo.get("holder"):         # --ball: người giữ bóng (tam giác)
                ht = geo.get("holder", {}).get(idx)
                for _, tid, x1, y1, x2, y2, *_ in rows:
                    if tid == ht:
                        cx = (x1 + x2) // 2
                        pts = np.array([[cx, y1 - 30], [cx - 9, y1 - 46], [cx + 9, y1 - 46]], np.int32)
                        cv2.fillPoly(frame, [pts], (0, 255, 255))
            if mm is not None:
                dots = [(*positions[(idx, row[1])], roles.get(row[1], "player"), det_num.get(row[:2], -1),
                         team_of.get(row[:2], -1)) for row in rows if (idx, row[1]) in positions]
                if H is not None or dots:
                    last_dots, stale_n = dots, 0
                    view = mm.view_polygon(H, frame.shape) if H is not None else None
                    img = mm.draw(dots, view=view, label=f"H: {status}" if a.pitch_debug else None)
                else:                                   # close-up / khán đài / replay: giữ vị trí cuối, vẽ mờ
                    stale_n += 1
                    keep = last_dots if stale_n <= config.MINIMAP_STALE_FRAMES else []
                    img = mm.draw(keep, stale=True, label="no pitch view")
                overlay(frame, img, a.minimap_pos)
                if mm_writer is not None:
                    mm_writer.write(img)
            writer.write(frame)
            n += 1
        # "9." gồm cả thời gian chờ ffmpeg nhận frame (encode chạy song song); "10." = chờ encode nốt phần còn lại
        prof.add("9. render video", (time.perf_counter() - t0) * 1000, n_items=n)
        with prof("10. ffmpeg -> H.264", n_items=1):
            out = [writer.close()]
            if mm_writer is not None:
                out.append(mm_writer.close())
        return out

    # ------------------------------------------------------------------ run
    def process_video(self, src: Path, out_root: Path):
        a = self.args
        out_dir = out_root / source_name(src)
        out_dir.mkdir(parents=True, exist_ok=True)
        crops_dir = None
        if a.save_crops:
            crops_dir = out_dir / "torso_crops"
            crops_dir.mkdir(exist_ok=True)

        if src.is_dir():                                   # chuỗi ảnh
            ims = seq_images(src)
            h0, w0 = cv2.imread(str(ims[0])).shape[:2]
            fps, total, size = SEQ_FPS, len(ims), (w0, h0)
        else:
            cap = cv2.VideoCapture(str(src))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
            size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            cap.release()
        if a.max_frames:
            total = min(total or a.max_frames, a.max_frames)

        prof = StepTimer(self.device, sync=not (a.async_ocr or (a.async_calib and a.minimap)))
        self.crop_fps = fps
        t_start = time.perf_counter()
        voter, frame_log, span, stats, geo, teamer = self.analyse(read_frames(src, a.max_frames), total, prof, crops_dir)
        elapsed = time.perf_counter() - t_start

        t_agg = time.perf_counter()
        cls_votes = defaultdict(lambda: defaultdict(int))     # class của track = class xuất hiện nhiều nhất
        for row in frame_log:
            cls_votes[row[1]][row[7]] += 1
        roles = {t: role_of(self.class_names[max(v, key=v.get)]) for t, v in cls_votes.items()}
        team_of, team_info = {}, None                 # (frame, track) -> đội 0 | 1 | -1
        if teamer is not None:
            t_team = time.perf_counter()
            team_info = teamer.fit(roles)
            if team_info["ok"]:
                for t in teamer.as_player:            # detector gọi là goalkeeper nhưng áo đúng màu 1 đội
                    roles[t] = "player"
                team_of = {(r[0], r[1]): teamer.team_at(r[1], r[0]) for r in frame_log}
            prof.add("7c. team clustering", (time.perf_counter() - t_team) * 1000, n_items=len(roles))
        roster_info = None
        if a.roster:
            # ràng buộc đội hình: cần đội của từng detection (chỉ có sau khi chia đội) -> lọc lần đọc rồi bỏ phiếu lại
            teams = load_roster(a.roster)
            mapping, scores = map_teams(geo["reads"], team_of, teams)
            geo["reads"], geo["reads_dropped"] = filter_reads(geo["reads"], team_of, teams, mapping)
            voter = TrackletVoter(**voter_kw(a))
            for _, t, lb, p in geo["reads"]:
                voter.add(t, lb, p)
            roster_info = {"file": str(a.roster), "team_names": {str(k): teams[v]["name"] for k, v in mapping.items()},
                           "map_scores": scores, "reads_kept": len(geo["reads"]),
                           "reads_dropped": len(geo["reads_dropped"])}
        tracks, numbers = {}, {}
        for tid in sorted(span):
            num, weight = voter.best(tid)
            numbers[tid] = num
            tracks[tid] = {
                "role": roles.get(tid, "player"),
                **(teamer.track_summary(tid) if team_of else {}),
                "jersey_number": num,
                "weight": round(weight, 3),
                "votes": {str(k): round(v, 3) for k, v in sorted(voter.weights(tid).items(), key=lambda kv: -kv[1])},
                "first_frame": span[tid][0],
                "last_frame": span[tid][1],
                **stats[tid],
                "str_reads": len(voter.reads.get(tid, [])),
            }
        prof.add("7. aggregate (vote)", (time.perf_counter() - t_agg) * 1000, n_items=len(span))

        positions, mm_summary = None, None
        if a.minimap:
            with prof("7a. fill homography gaps", n_items=len(geo["homs"])):
                frame_log = self._fill_gaps(frame_log, geo)
            with prof("7b. smooth positions", n_items=len(frame_log)):
                positions = smooth_positions([(r[0], (r[1], r[8]), r[9], r[10]) for r in frame_log])
            mm_summary = minimap_summary(geo)
            mm_summary["n_mirror_measurements"] = self.calib.n_mirror - geo.get("n_mirror0", 0)

        # số áo theo từng detection: mặc định = số của cả track; với --link = số của cầu thủ (chuỗi nối)
        det_num = {(r[0], r[1]): numbers.get(r[1], -1) for r in frame_log}
        do_link = a.link and (positions is not None or (a.img_link and bool(geo["motion"])))
        if a.split_tracks and not do_link:
            # tracker hoán ID giữa 2 người -> tách track (đội đổi ổn định / số áo đổi rõ), mỗi đoạn bỏ phiếu riêng
            with prof("7e. split tracks", n_items=len(span)):
                fr_of, rd_of = defaultdict(list), defaultdict(list)
                for r in frame_log:
                    fr_of[r[1]].append(r[0])
                for fr, t, lb, p in geo["reads"]:
                    rd_of[t].append((fr, lb, p))
                vkw = voter_kw(a)
                for tid, frs in fr_of.items():
                    frs.sort()
                    team_run = 0 if roles.get(tid) == "goalkeeper" else config.SPLIT_TEAM_MIN_RUN
                    segs = split_track(frs, [team_of.get((f, tid), -1) for f in frs], rd_of.get(tid, []), vkw,
                                       team_run, config.SPLIT_NUMBER_SHARE, number_min_edit=config.SPLIT_NUMBER_MIN_EDIT)
                    if len(segs) > 1 and tid in tracks:
                        tracks[tid]["segments"] = [[s0, s1, n] for s0, s1, n, _ in segs]
                        for f in frs:
                            det_num[(f, tid)] = next(n for s0, s1, n, _ in segs if s0 <= f <= s1)
        det_src = {k: ("read" if n > 0 else "") for k, n in det_num.items()}
        gallery_stats = None
        if self.gallery_reid is not None:
            with prof("7f. gallery (Tầng 3)", n_items=len(geo["gemb"])):
                gallery_stats = self._gallery(frame_log, tracks, roles, team_of, det_num, det_src, geo["gemb"])
        det_pid, players, link_stats = {}, None, None
        det_guess, memory_stats = {}, None                # --reid-memory: (frame, track) -> (số suy ra, trạng thái)
        if do_link:
            with prof("7d. link identities", n_items=len(frame_log)):
                linker = IdentityLinker(fps, config, voter_kw(a))
                linker.enc_split = a.enc_split
                linker.solver = a.link_solver
                linker.xcut = a.xcut
                br = None
                if self.ball is not None:
                    rbf = defaultdict(list)
                    for r in frame_log:
                        rbf[r[0]].append((r[1], r[2], r[3], r[4], r[5]))
                    br, geo["ball_stats"], geo["holder"] = ball_bridges(
                        rbf, geo["ball"], {r[0]: r[8] for r in frame_log} | {f: s for f, s in geo["shot_of"].items()},
                        size[1], roles, team_of, fps, config)
                img = None
                if a.img_link and geo["motion"]:
                    # đoạn không có H -> nối theo toạ độ ảnh đã bù chuyển động camera (pipeline/common/camera.py)
                    img = image_points({(r[0], r[1]): (r[2], r[3], r[4], r[5]) for r in frame_log}, geo["motion"],
                                       {r[0]: r[8] for r in frame_log}, geo["hd"], config.LINK_IMG_MAX_HOLD,
                                       config.LINK_IMG_HD_BREAK)
                l_dets, l_team, l_roles, l_reads, l_pos = ([(r[0], r[1]) for r in frame_log], team_of, roles,
                                                           geo["reads"], positions or {})
                vid, orig, l_emb = {}, {}, geo["emb"] or None
                if a.split_tracks and config.LINK_PRESPLIT and br is None:
                    # giữ luật tách track (hoán ID) của đường bỏ phiếu cũ -> mỗi đoạn = 1 track ảo (cả khi có minimap;
                    # bỏ qua với --ball: cầu nối bóng tính theo track gốc)
                    vid, orig = presplit(l_dets, team_of, geo["reads"], roles, voter_kw(a), config)
                    if l_emb:
                        l_emb = {(f, vid.get((f, t), t)): e for (f, t), e in l_emb.items()}
                    l_dets, l_team, l_roles, l_reads, l_pos, img = remap(vid, l_dets, team_of, roles, geo["reads"],
                                                                         l_pos, img)
                ident, players, link_stats = linker.run(l_dets, l_pos, l_team, l_roles, l_reads,
                                                        emb=l_emb, bridges=br,
                                                        shot_of={r[0]: r[8] for r in frame_log}, img=img)
                if vid:                                       # track ảo -> track gốc
                    ident = {(f, t): ident[(f, vid.get((f, t), t))] for f, t in ((r[0], r[1]) for r in frame_log)
                             if (f, vid.get((f, t), t)) in ident}
                    link_stats["presplit_tracks"] = len({t for (_, t) in vid})
                    for p in players.values():
                        p["tracks"] = sorted({orig.get(t, t) for t in p["tracks"]})
                if self.ball is not None:
                    link_stats["ball"] = geo["ball_stats"]
                    with open(out_dir / "ball_links.json", "w") as f:
                        json.dump(linker.ball_links, f, indent=1)
            for k, (pid, num, how) in ident.items():
                det_pid[k], det_num[k], det_src[k] = pid, num, how
            if self.memory_reid is not None and geo["motion"]:
                players, det_guess, memory_stats = self._reid_memory(frame_log, geo, team_of, det_pid, det_num, det_src,
                                                                     players, fps, prof)
            ids = defaultdict(lambda: defaultdict(int))     # track -> player_id -> số frame
            for (fr, tid), pid in det_pid.items():
                ids[tid][pid] += 1
            for tid, tr in tracks.items():
                tr["player_ids"] = dict(ids.get(tid, {}))

        t_out = time.perf_counter()
        if geo["motion"]:                                  # để relink.py / link_bench.py --img chạy lại offline
            fr = sorted(geo["motion"])
            np.savez_compressed(out_dir / "camera_motion.npz", frame=np.array(fr),
                                M=np.array([geo["motion"][f] if geo["motion"][f] is not None else np.eye(3) for f in fr]),
                                ok=np.array([geo["motion"][f] is not None for f in fr]),
                                hd=np.array([geo["hd"].get(f, 0.0) for f in fr], np.float32))
        with open(out_dir / "tracks.json", "w") as f:
            json.dump({"source": str(src), "fps": fps, "frame_size": list(size), "shots": geo["shots"],
                       "minimap": mm_summary,
                       "teams": team_info, "roster": roster_info, "link": link_stats, "gallery": gallery_stats,
                       **({"reid_memory": memory_stats} if memory_stats is not None else {}),
                       "players": players,
                       "tracks": tracks,
                       "det_every": a.det_every, "propagate": "flow-track" if a.det_every > 1 else None,
                       "pred_frames": geo["pred_frames"]}, f, indent=2)
        if geo.get("ball"):
            with open(out_dir / "ball.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frame", "cx", "cy", "w", "conf", "holder_track"])
                hold = geo.get("holder", {})
                w.writerows((fr, f"{b[0]:.1f}", f"{b[1]:.1f}", f"{b[2]:.1f}", f"{b[3]:.3f}", hold.get(fr, ""))
                            for fr, b in sorted(geo["ball"].items()))
        with open(out_dir / "reads.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "track_id", "label", "prob"])
            w.writerows((fr, t, lb, f"{p:.3f}") for fr, t, lb, p in geo["reads"])
        if geo.get("reads_dropped") is not None:                # --roster: lần đọc bị loại (số không có trong đội)
            with open(out_dir / "reads_dropped.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frame", "track_id", "label", "prob"])
                w.writerows((fr, t, lb, f"{p:.3f}") for fr, t, lb, p in geo["reads_dropped"])
        with open(out_dir / "detections.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame", "track_id", "x1", "y1", "x2", "y2", "det_conf", "jersey_number", "number_source",
                        "player_id", "class", "team", "shot_id", "x_m", "y_m", "h_status",
                        *(["number_guess", "guess_status"] if memory_stats is not None else [])])
            for row in frame_log:
                k = row[:2]
                w.writerow([*row[:6], f"{row[6]:.3f}", det_num[k], det_src[k], det_pid.get(k, ""),
                            self.class_names[row[7]], team_of.get(k, -1), row[8],
                            "" if row[9] is None else row[9], "" if row[10] is None else row[10], row[11],
                            *(det_guess.get(k, (-1, "")) if memory_stats is not None else ())])
        if positions is not None:
            # vị trí đã làm mượt, chỉ những frame chiếu được; toạ độ (0,0) = góc sân, x dọc chiều dài
            status = {f: h[1] for f, h in geo["homs"].items()}
            with open(out_dir / "positions.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["frame", "track_id", "player_id", "role", "team", "jersey_number", "number_source",
                            "shot_id", "h_status", "x_m", "y_m"])
                for row in frame_log:
                    p = positions.get((row[0], row[1]))
                    if p is not None:
                        k = row[:2]
                        w.writerow([row[0], row[1], det_pid.get(k, ""), roles.get(row[1], "player"),
                                    team_of.get(k, -1), det_num[k], det_src[k], row[8], status.get(row[0], ""),
                                    f"{p[0]:.2f}", f"{p[1]:.2f}"])
        prof.add("8. write json/csv", (time.perf_counter() - t_out) * 1000)

        n_frames = len(prof.calls.get("1. decode frame", [])) or len(prof.calls.get("2. detect+track", []))
        identified = {t: n for t, n in numbers.items() if n > 0}
        print(f"\n[{source_name(src)}] {n_frames} frames, {elapsed:.1f}s ({n_frames / max(elapsed, 1e-6):.1f} fps)")
        print(f"  tracks: {len(tracks)}, có số áo: {len(identified)}")
        n_key = n_frames - len(geo["pred_frames"])
        print(f"  detect {n_key}/{n_frames} frame (--phi {a.det_every}, trung bình mỗi {n_frames / max(n_key, 1):.2f} frame)")
        if a.read_lock > 0:
            n_lock = sum(1 for v in self._lock.values() if v["label"] is not None)
            print(f"  --read-lock {a.read_lock}/{a.read_lock_every}: {n_lock} track đang khoá, bỏ qua {self._lock_skips} lần đọc")
        if team_info is not None:
            if team_info["ok"]:
                for d in team_info["teams"]:
                    print(f"  đội {'AB'[d['team']]}: {d['n_tracks']} track cầu thủ, màu {d['dominant']} "
                          f"(BGR {d['color_bgr']})")
                det_p = [k for (f, t), k in team_of.items() if roles.get(t) == "player"]
                n_sw = sum(1 for t in tracks if tracks[t].get("team_switches", 0) > 0)
                print(f"    detection cầu thủ chưa rõ đội: {100 * det_p.count(-1) / max(len(det_p), 1):.1f}% | "
                      f"track đổi đội giữa chừng (đổi ID): {n_sw} | track 'goalkeeper' thực ra là cầu thủ "
                      f"(áo khớp màu đội): {team_info['n_goalkeeper_as_player']}")
            else:
                print(f"  chia đội: bỏ qua ({team_info['reason']})")
        for t, n in sorted(identified.items(), key=lambda kv: kv[1]):
            print(f"    track {t:>4}: #{n:<3} (weight {tracks[t]['weight']}, frames {span[t][0]}-{span[t][1]})")

        if roster_info is not None:
            r = roster_info
            n_all = r["reads_kept"] + r["reads_dropped"]
            print(f"  roster: đội A = {r['team_names'].get('0')}, đội B = {r['team_names'].get('1')} "
                  f"(lần đọc khớp: {r['map_scores']}) | bỏ {r['reads_dropped']}/{n_all} lần đọc ngoài danh sách "
                  f"({100 * r['reads_dropped'] / max(n_all, 1):.1f}%) -> reads_dropped.csv")
        if gallery_stats is not None:
            g = gallery_stats
            print(f"  gallery (Tầng 3, theta {g['theta']}, trong shot): {g['assigned']}/{g['unnumbered_with_emb']} "
                  f"tracklet chưa có số được gán số ({g['dets_assigned']} detection, number_source 'gallery'); "
                  f"{g['tracklets']} tracklet, {g['with_emb']} có embedding")
        if link_stats is not None:
            ls = link_stats
            n_before = sum(1 for k, n in det_src.items() if n == "read")
            pl = sorted(((p["team"], p["number"], pid) for pid, p in players.items() if p["number"] > 0))
            print(f"  định danh ({'minimap' if a.minimap else 'theo ảnh'}): {ls['segments']} đoạn -> nối {ls['links']} lần "
                  f"(theo ảnh {ls.get('links_img', 0)}; ghép {ls['solver']}; bỏ {ls['skipped_ambiguous']} cặp mập mờ, {ls['skipped_crowd']} cặp đám đông, "
                  f"{ls['skipped_number_conflict']} cặp khác số áo)")
            if a.reid:
                print(f"    re-ID: {ls['crowd_resolved_by_reid']} cặp đám đông được ngoại hình phân định -> "
                      f"nối {ls['links_reid']} lần (số áo qua đó = 'uncertain')")
            if a.enc_split:
                print(f"    gặp đồng đội: {ls['encounters']} lần -> nối qua lần gặp {ls['encounter_links']}, "
                      f"đoạn E gắn lại {ls['encounter_segments_attached']}/{ls['encounter_segments']}")
            print(f"    detection có số áo: tự đọc {100 * ls['dets_read'] / max(ls['dets_total'], 1):.1f}% + "
                  f"nhờ nối {100 * ls['dets_linked'] / max(ls['dets_total'], 1):.1f}% + "
                  f"không chắc {100 * ls['dets_uncertain'] / max(ls['dets_total'], 1):.1f}% | "
                  f"{ls['players_with_number']} cầu thủ có số: {', '.join(pid for _, _, pid in pl)}")
            print(f"    cảnh báo trùng (cùng player_id 2 lần trong 1 frame): {ls['dup_frame_ids']} lần")
        if memory_stats is not None:
            m = memory_stats
            print(f"  reid-memory: cắt {m['cuts']} chỗ nghi lẫn đồng đội ({m['dets_number_changed']} box đổi số áo), "
                  f"nối thêm {m['links_short']} chỗ đứt ngắn + {m['links_long']} lần mất dấu lâu, "
                  f"{m['players_before']} -> {m['players_after']} player_id | embed {m['embedded']}/{m['crops']} crop "
                  f"({m['crops_mb']} MB) | đoạn có số suy ra: {m['guesses']}")
        if mm_summary is not None:
            s = mm_summary
            print(f"  minimap: {geo['shots']} shot | frame có phép chiếu: kp {s['pct_kp']}%, flow {s['pct_flow']}%, "
                  f"lan ngược {s['pct_fill']}%, không có {s['pct_none']}% | lỗi reprojection trung vị "
                  + (f"{s['median_err_px']} px" if s['median_err_px'] is not None else f"{s['median_err_m']} m"))
            print(f"           cầu thủ chiếu lên sân được: {s['pct_projected']}% "
                  f"(ngoài sân -> bỏ {s['pct_outside']}%, chân bị cắt ở mép frame {s['pct_cut_off']}%)")
        elif geo["shots"] > 1:
            print(f"  shots: {geo['shots']}" + (" (tracker reset ở mỗi cắt cảnh)" if a.reset_on_cut else ""))
        if a.dedup_iou > 0:
            print(f"  dedup: bỏ {geo['dedup']['removed']} box trùng khác class (IoU > {a.dedup_iou}, trước tracker)")
        if geo.get("ball_stats") is not None:
            bs, lb = geo["ball_stats"], (link_stats or {}).get("ball_bridges", {})
            print(f"  ball: có bóng {bs.get('frames_with_ball', 0)}/{n_frames} frame, xác định người giữ bóng "
                  f"{bs.get('frames_with_holder', 0)} frame | {bs.get('cuts', 0)} cắt cảnh: có người giữ bóng trước "
                  f"{bs.get('holder_before', 0)}, sau {bs.get('holder_after', 0)} -> {bs.get('bridges', 0)} cặp "
                  f"(lệch đội {bs.get('team_mismatch', 0)}, lệch vai trò {bs.get('role_mismatch', 0)}) -> nối {lb}")
        if a.tile:
            print(f"  tile: thêm {geo['tile_extra']} box cầu thủ nhỏ mà full frame không thấy (trước tracker)")

        if not a.no_video:
            palette = ({k: tuple(d["color_bgr"]) for k, d in enumerate(team_info["teams"])}
                       if team_info and team_info["ok"] else {})
            paths = self.render(src, out_dir / f"{source_name(src)}_jersey.mp4", frame_log, (det_num, det_src), roles, fps, size,
                                prof, positions, geo if a.minimap else None, team_of, palette, ball=geo.get("ball"))
            for path in paths:
                print(f"  video: {path}")
        print(f"  json:  {out_dir / 'tracks.json'}")
        if positions is not None:
            print(f"  positions: {out_dir / 'positions.csv'}")

        timing = prof.summary(n_frames, time.perf_counter() - t_start)
        timing["analyse_fps"] = round(n_frames / max(elapsed, 1e-9), 2)
        timing["config"] = {"det_model": a.det_model, "reader": a.reader,
                            "jersey_model": (a.jersey_model or config.JERSEY_DET_FILE) if a.reader == "yolo" else None,
                            "jersey_conf": a.jersey_conf if a.reader == "yolo" else None,
                            "jersey_crop": list(a.jersey_crop) if a.reader == "yolo" else None,
                            "torso_mode": a.torso_mode, "torso_ratio": list(a.torso_ratio),
                            "pose_model": None if (self.det_is_pose or a.torso_mode == "bbox") else a.pose_model,
                            "torso_pose_min_h": a.torso_pose_min_h, "small_pose": a.small_pose,
                            "leg_bypass_h": a.leg_bypass_h,
                            "str_min_prob": a.str_min_prob,
                            "read_lock": a.read_lock, "read_lock_every": a.read_lock_every, "str_batch": a.str_batch,
                            "imgsz": a.imgsz, "stride": a.stride, "no_legibility": a.no_legibility,
                            "minimap": a.minimap, "pitch_every": a.pitch_every if a.minimap else None,
                            "det_every": a.det_every, "async_ocr": a.async_ocr,
                            "flow_width": a.flow_width, "det_batch": a.det_batch,
                            "leg_batch": a.leg_batch,
                            "leg_head": config.LEG_HEAD_FILE if self.leg_head is not None else None,
                            "leg_head_th": self.leg_head.threshold if self.leg_head is not None else None,
                            "leg_head_skips": self._head_skips,
                            "async_calib": a.async_calib if a.minimap else None,
                            "reset_on_cut": a.reset_on_cut, "teams": a.teams, "tracker": Path(a.tracker).name,
                            "conf": a.conf, "tile": a.tile, "enc_split": a.enc_split,
                            "link_solver": a.link_solver, "reid": a.reid, "xcut": a.xcut,
                            "gallery": a.gallery_theta if self.gallery_reid is not None else None,
                            "reid_memory": a.reid_memory,
                            "roster": a.roster,
                            "detect_ball": bool(a.detect_ball and self.ball is None), "labels": a.labels,
                            "str_model": Path(a.str_model).name if a.reader == "parseq" else None,
                            "calib": (f"{a.calib}:{config.PNL_KP_FILE}" if a.calib == "pnlcalib" else a.calib)
                            if a.minimap else None,
                            "encoder": None if a.no_video else pick_encoder(a.encoder)}
        StepTimer.print_table(timing)
        print(f"  analyse (pass 1, không tính render): {timing['analyse_fps']} fps")
        with open(out_dir / "timing.json", "w") as f:
            json.dump(timing, f, indent=2, ensure_ascii=False)
        print(f"  timing: {out_dir / 'timing.json'}")


def minimap_summary(geo) -> dict:
    n = max(sum(geo["status"].values()), 1)
    p = max(geo["players"], 1)
    pct = lambda v, d: round(100 * v / d, 1)  # noqa: E731
    return {"shots": geo["shots"],
            "pct_kp": pct(geo["status"]["kp"], n), "pct_flow": pct(geo["status"]["flow"], n),
            "pct_fill": pct(geo["status"]["fill"], n), "pct_none": pct(geo["status"]["none"], n),
            "median_err_m": round(float(np.median(geo["err_m"])), 3) if geo["err_m"] else None,
            "median_err_px": round(float(np.median(geo["err_px"])), 2) if geo["err_px"] else None,
            "pct_projected": pct(geo["projected"], p), "pct_outside": pct(geo["outside"], p),
            "pct_cut_off": pct(geo["cut_off"], p)}


@functools.lru_cache(maxsize=None)
def pick_encoder(pref: str = config.VIDEO_ENCODER) -> str:
    """Encoder thật sự dùng được: thử encode 1 clip nhỏ với đúng tham số sẽ dùng (h264_nvenc có trong
    bản build ffmpeg chưa chắc chạy được: cần GPU NVIDIA + driver có libnvidia-encode). Kết quả được cache."""
    if pref == "mp4v" or not shutil.which("ffmpeg"):
        return "mp4v"
    for enc in (["h264_nvenc", "libx264"] if pref == "auto" else [pref]):
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=black:s=256x144:r=25:d=0.2",
               *config.VIDEO_ENCODER_ARGS[enc], "-pix_fmt", "yuv420p", "-f", "null", "-"]
        try:
            if subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30).returncode == 0:
                return enc
        except subprocess.TimeoutExpired:
            pass
    print(f"[video] ffmpeg không encode được bằng {pref} -> ghi mp4v (trình duyệt không xem được)")
    return "mp4v"


class VideoSink:
    """Ghi frame BGR thẳng vào ffmpeg qua stdin -> H.264 trong 1 lần encode.

    Trước đây: cv2 ghi mp4v ra file tạm, rồi ffmpeg giải mã lại + encode libx264 (2 lần encode, tuần tự).
    Giờ ffmpeg là process riêng nên encode chạy song song với vòng vẽ của Python. Không có ffmpeg -> mp4v (cv2).
    """

    def __init__(self, dst: Path, fps: float, size, pref: str = config.VIDEO_ENCODER):
        self.dst, self.size = Path(dst), tuple(int(v) for v in size)
        self.encoder = pick_encoder(pref)
        self.proc = self.writer = None
        if self.encoder == "mp4v":
            self.writer = cv2.VideoWriter(str(self.dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, self.size)
            return
        w, h = self.size
        pad = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"] if w % 2 or h % 2 else []   # yuv420p cần cạnh chẵn
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-",
               *pad, *config.VIDEO_ENCODER_ARGS[self.encoder], "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(self.dst)]
        self._err = tempfile.TemporaryFile()           # stderr ra file: không bao giờ nghẽn pipe
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._err)

    def write(self, frame: np.ndarray):
        if self.writer is not None:
            self.writer.write(frame)
            return
        if (frame.shape[1], frame.shape[0]) != self.size or frame.dtype != np.uint8:
            self._fail(f"frame {frame.shape} {frame.dtype} không khớp kích thước khai báo {self.size}")
        try:
            self.proc.stdin.write(np.ascontiguousarray(frame).data)
        except BrokenPipeError:
            self._fail("ffmpeg dừng giữa chừng")

    def close(self) -> Path:
        if self.writer is not None:
            self.writer.release()
            return self.dst
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        if self.proc.wait() != 0:
            self._fail(f"ffmpeg thoát với mã {self.proc.returncode}")
        self._err.close()
        return self.dst

    def _fail(self, why: str):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        self._err.seek(0)
        msg = self._err.read().decode(errors="replace").strip()[-2000:]
        raise RuntimeError(f"Ghi video {self.dst} ({self.encoder}) lỗi: {why}\n{msg}")


def resolve_classes(names: dict, spec) -> list:
    """Đổi --classes (id hoặc tên) thành list id. Không truyền -> tự chọn theo tên class.

    Tránh lỗi dùng id cứng: COCO có 0 = person, nhưng model bóng đá tự train
    thường có 0 = ball -> chỉ track được bóng.
    """
    lower = {str(n).lower(): i for i, n in names.items()}
    if not spec:
        ids = [i for n, i in lower.items() if n in config.PLAYER_CLASS_NAMES]
        if not ids:
            raise SystemExit(f"Không tìm thấy class cầu thủ trong detector {names}. "
                             f"Hãy chỉ định --classes (id hoặc tên).")
        return sorted(ids)
    ids = []
    for s in spec:
        if str(s).isdigit():
            i = int(s)
        elif str(s).lower() in lower:
            i = lower[str(s).lower()]
        else:
            raise SystemExit(f"--classes: không có class '{s}' trong detector {names}")
        if i not in names:
            raise SystemExit(f"--classes: id {i} không tồn tại trong detector {names}")
        ids.append(i)
    if any(str(names[i]).lower() in {"ball", "sports ball"} for i in ids):
        print("[warn] --classes đang gồm class bóng: bóng sẽ được track như cầu thủ")
    return sorted(set(ids))


def timed_frames(frames, prof: StepTimer):
    """Bọc generator đọc frame để đo thời gian decode video."""
    it = iter(frames)
    while True:
        t0 = time.perf_counter()
        try:
            item = next(it)
        except StopIteration:
            return
        prof.add("1. decode frame", (time.perf_counter() - t0) * 1000)
        yield item


SEQ_FPS = 25.0          # chuỗi ảnh không mang fps; SoccerNet GSR / tracking = 25 fps


def seq_images(p: Path):
    """Thư mục chỉ gồm ảnh tên là số (000001.jpg, ... — img1/ của SoccerNet GSR, MOT) = 1 video: trả list ảnh đã sắp
    theo số, không phải thì None."""
    if not p.is_dir():
        return None
    ims = [f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS]
    if not ims or not all(f.stem.isdigit() for f in ims):
        return None
    return sorted(ims, key=lambda f: int(f.stem))


def source_name(src: Path) -> str:
    """Tên thư mục output: tên video, hoặc tên clip cho chuỗi ảnh (SNGS-021/img1 -> SNGS-021)."""
    if src.is_dir():
        return src.parent.name if src.name == "img1" else src.name
    return src.stem


def read_frames(src: Path, max_frames: int = 0):
    """Yield (frame_idx, frame BGR). Ảnh đơn được coi là video 1 frame; thư mục chuỗi ảnh (seq_images) = 1 video."""
    if src.is_dir():
        for idx, f in enumerate(seq_images(src) or []):
            if max_frames and idx >= max_frames:
                break
            yield idx, cv2.imread(str(f))
        return
    if src.suffix.lower() in IMAGE_EXTS:
        yield 0, cv2.imread(str(src))
        return
    cap = cv2.VideoCapture(str(src))
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and idx >= max_frames):
            break
        yield idx, frame
        idx += 1
    cap.release()


def collect_sources(source: str):
    """File video/ảnh; thư mục chuỗi ảnh (1 video); thư mục chứa video/ảnh và/hoặc các clip dạng <clip>/img1/ hay
    <clip>/ là chuỗi ảnh (vd dataset/SoccerNetGS/valid -> 58 clip)."""
    p = Path(source)
    if seq_images(p):
        files = [p]
    elif p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in VIDEO_EXTS | IMAGE_EXTS)
        for d in sorted(x for x in p.iterdir() if x.is_dir()):
            seq = d / "img1" if seq_images(d / "img1") else d if seq_images(d) else None
            if seq is not None:
                files.append(seq)
    else:
        files = [p]
    if not files:
        raise SystemExit(f"Không tìm thấy video/ảnh trong {source}")
    return files


def main():
    args = parse_args()
    pipe = PlayerJerseyPipeline(args)
    out_root = Path(args.output)
    for src in collect_sources(args.source):
        pipe.process_video(src, out_root)


if __name__ == "__main__":
    main()
