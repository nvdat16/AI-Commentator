"""Cấu hình mặc định cho pipeline. Mọi giá trị đều có thể override qua CLI (xem run.py)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Trên Kaggle có thể trỏ tới Kaggle Dataset chứa weights: MODELS_DIR=/kaggle/input/<dataset>
MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "models"))

# Code PARSeq (strhub) được vendor sẵn trong repo
PARSEQ_DIR = ROOT / "third_party" / "parseq"

# ---------------------------------------------------------------- models
# Detector + tracker. Nếu là model *-pose thì keypoints có sẵn luôn, khỏi chạy pose riêng.
# Có thể thay bằng model detect cầu thủ tự train (vd yolo26s-soccer.pt).
# Mặc định: detector bóng đá tự train (có trong repo); không có thì dùng YOLO COCO pose.
# detect1280.pt (mặc định từ 2026-12-14): YOLO26n train imgsz 1280 trên snv3-detect (SoccerNet-v3, 40% ảnh replay),
# 5 class 0 player, 1 goalkeeper, 2 referee, 3 ball, 4 staff. Đo trên GSR valid, phi 5, reader v3:
#   bóng (8086 keyframe có bóng GT): recall 31.9 -> 53.7%, precision 63.8 -> 92.5% so với best.pt
#   số áo: cầu thủ đúng / sai 769 / 75 (best.pt) -> 757 / 75; nhanh hơn 25.9 -> 28.9 fps
#   (experiments/phi5_2026-12-12, experiments/ball_eval_2026-12-14). Box ôm sát đầu -> tỉ lệ thân áo riêng, xem
#   TORSO_BBOX_RATIO_BY_DET.
# best.pt (2026-11-25, YOLO26s, 0 ball, 1 goalkeeper, 2 player, 3 referee): bản trước, đọc số hơn chút, bóng kém hơn.
# Thiếu file thì lùi về best.pt -> yolo26s-soccer.pt -> YOLO COCO pose.
_D1280_DET = ROOT / "detect1280.pt"
_BEST_DET = ROOT / "best.pt"
_SOCCER_DET = ROOT / "yolo26s-soccer.pt"
DET_MODEL = str(next((p for p in (_D1280_DET, _BEST_DET, _SOCCER_DET) if p.exists()), "yolo11m-pose.pt"))
POSE_MODEL = "yolo26n-pose.pt"          # chỉ dùng khi --torso-mode pose và DET_MODEL không phải model pose
# Class cầu thủ được chọn THEO TÊN trong model.names (không dùng id cứng: model tự train
# thường có 0 = ball). COCO -> 'person'; model bóng đá -> 'player', 'goalkeeper'.
# Muốn đọc số trọng tài thì thêm 'referee' hoặc truyền --classes player goalkeeper referee.
PLAYER_CLASS_NAMES = ["person", "player", "goalkeeper", "goalie"]
# ByteTrack với ngưỡng chỉnh cho bóng đá (trackers/bytetrack_soccer.yaml). Đo trên clip_3400 (1500 frame):
#   bytetrack.yaml + conf 0.3 (cũ)  : 10.5 lần đứt track giữa shot / 1000 detection, số áo phủ 43.9% detection
#   bytetrack_soccer.yaml + conf 0.1: 7.5 / 1000 (-29%), số áo phủ 45.8%                       <- mặc định
#   botsort_soccer.yaml (thêm GMC)  : 7.5 / 1000, số áo phủ 38.1%, tracker chậm gấp ~3 lần
# Từ 2026-12-16 mặc định = botsort_soccer_ext.yaml: BoT-SORT + GMC dùng chuyển động camera 320 px của pipeline
# (pipeline/track/tracker_gmc.py). GSR valid so với ByteTrack: IDF1 60.5 -> 65.1, đổi ID -21%, số áo P/R 93.7/57.9 ->
# 95.0/60.4, cầu thủ đúng/sai 777/70 -> 777/65, cùng tốc độ (47 fps). experiments/break_link_2026-12-16 mục 7.
TRACKER = str(ROOT / "trackers" / "botsort_soccer_ext.yaml")

LEGIBILITY_FILE = "legibility_resnet34_soccer_20240215.pth"
# PARSeq gốc của paper (fine-tune trên SoccerNet Jersey, crop theo pose) — tải được qua download_models.py, là điểm
# khởi tạo của tools/train/parseq_train.py.
STR_BASE_FILE = "parseq_epoch=24-step=2575-val_accuracy=95.6044-val_NED=96.3255.ckpt"
# Mặc định từ 2026-12-12: fine-tune trên crop thân áo của chính pipeline (GSR train + SN-Jersey + 269 trận SoccerNet-v3).
# Đo (đọc lại cùng crop): GSR valid cầu thủ đúng/sai 629/190 -> 742/77, P 78.6 -> 92.6%; video1 track đúng/sai
# 23/14 -> 34/3 (experiments/parseq_ft_2026-12-11). File tự train, KHÔNG có link tải: copy models/parseq_ft_v3.ckpt
# (hoặc upload lên Kaggle Dataset, MODELS_DIR). Thiếu file -> run.py dùng STR_BASE_FILE và in cảnh báo.
STR_FILE = "parseq_ft_v3.ckpt"
# --reader: 'parseq' = legibility -> torso crop -> PARSeq (mặc định); 'yolo' = detector chữ số (JERSEY_DET_FILE,
# YOLO26n 10 class '0'..'9', train trên crop toàn thân, imgsz 320) chạy trên crop toàn thân, không legibility / pose.
READER = "parseq"
JERSEY_DET_FILE = "jersey320.pt"
JERSEY_DET_IMGSZ = 320
JERSEY_DET_CONF = 0.25
# --jersey-crop: vùng (x1 y1 x2 y2, tỉ lệ bbox) đưa vào jersey320. Mặc định toàn thân (model train trên crop toàn thân).
# Mức crop (360 crop / 45 track video1, conf 0.25): toàn thân precision 25% / recall 14%; thân trên (0 0 1 0.65) 31% / 14%;
# (0.1 0.12 0.9 0.6) 34% / 14%; torso hẹp như PARSeq (0.22 0.20 0.78 0.52) 26% / 6%. Cả video1 (pipeline): thân trên
# giảm track đúng 17 -> 12-13/45, recall 41% -> 28-34% (box < 80px gần như mất) -> giữ toàn thân. experiments/jersey320_2026-12-09
JERSEY_CROP = (0.0, 0.0, 1.0, 1.0)
# Minimap: calibration camera <-> sân
#   yolo: yolo26s-pose 32 điểm tự train (tools/train/pitch_pose_data.py trên SN-Calibration + GSR train, docs/train_pitch_pose.md)
#     + homography RANSAC — MẶC ĐỊNH từ 2026-12-14. GSR valid: H 93.1%, sai số trung vị 0.57 m (ft30, 12-17), 39 ms/lần (M1);
#     minimap mỗi 5 frame gần như không làm chậm pipeline. Yếu ở camera cáp bay thấp góc sân.
#     experiments/pitch_yolo26s_2026-12-14. 'roboflow' = tên cũ của backend này (model Roboflow cũ sai 5.6 m, đã thay).
#   pnlcalib: PnLCalib (HRNet keypoints 57 + vạch có tên 23, train SoccerNet) — chính xác hơn (95.4%, 0.57 m), chậm ~20×
# MV (multi-view, mặc định từ 2026-12-01) vs SV: trên 480 frame mẫu của 1_720p (tools/compare/calib_compare.py,
# experiments/calib_mv_2026-12-01): frame cả 2 có H lệch nhau trung vị 0.25 m (camera chính như nhau); MV có H thêm
# 19 frame (SV 165 -> MV 184): 13 frame góc sau khung thành / trên cao lúc đá phạt đền ĐÚNG khi xem vạch chiếu ngược,
# 6 frame camera thấp cạnh khung thành (phạt góc) phần lớn SAI và lỗi reprojection không phân biệt được (1.3-2.1 px).
PNL_KP_FILE = "pnlcalib_MV_kp.pth"
PNL_LINE_FILE = "pnlcalib_MV_lines.pth"
PITCH_FILE = "yolo26s-pitch-ft30.pt"    # MẶC ĐỊNH từ 2026-12-17: train tiếp 30 epoch từ yolo26s-pitch.pt (AdamW lr0 0.002).
#   GSR valid: calib 0.57 / 1.35 m (= PnLCalib; bản cũ 0.70 / 2.43 m), minimap mọi frame 0.63 / 1.77 m (cũ 0.75 / 2.44),
#   --minimap số áo 774/67 (cũ 772/71). Kém hơn bản cũ ở camera cáp bay thấp góc sân. experiments/pitch_ft_2026-12-17.
#   KHÔNG có URL. Thiếu file -> dùng PITCH_FILE_PREV nếu có, không thì PnLCalib.
PITCH_FILE_PREV = "yolo26s-pitch.pt"    # bản trước: last.pt epoch 18 (Kaggle 12-14); epoch 13 = yolo26s-pitch-e13.pt
# model Roboflow cũ (YOLOv8x-pose, sai 5.6 m trên GSR): football-pitch-detection.pt
#   https://drive.google.com/uc?id=1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf -> dùng qua --pitch-model ... --pitch-imgsz 640

# Weights của paper (Koshkina & Elder, CVPRW 2024) — fine-tune trên SoccerNet
MODEL_URLS = {
    LEGIBILITY_FILE: "https://drive.google.com/uc?id=18HAuZbge3z8TSfRiX_FzsnKgiBs-RRNw",
    STR_BASE_FILE: "https://drive.google.com/uc?id=1uRln22tlhneVt3P6MePmVxBWSLMsL3bm",
    # PnLCalib v1.0.0 (https://github.com/mguti97/PnLCalib), weights CC BY 4.0, ~265 MB mỗi file
    PNL_KP_FILE: "https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/MV_kp",
    PNL_LINE_FILE: "https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/MV_lines",
    # bản SV (single-view, mặc định cũ): .../v1.0.0/SV_kp và .../v1.0.0/SV_lines -> models/pnlcalib_SV_{kp,lines}.pth
    # OSNet-AIN x1.0 train MSMT17 (model zoo của deep-person-reid / torchreid, MIT) — chỉ cần với --reid
    "osnet_ain_x1_0_msmt17.pt": "https://drive.google.com/uc?id=1SigwBE6mPdqiJMqhuIY4aqC7--5CsMal",
    # OSNet x1.0 của Deep-EIoU (Huang et al., WACVW 2024), fine-tune trên crop cầu thủ SportsMOT (sports_model.pth.tar-60;
    # repo không ghi license, SportsMOT chỉ cho nghiên cứu) — REID_FILE mặc định của --reid
    "osnet_x1_0_sportsmot_deepeiou.pt": "https://drive.google.com/uc?id=14zzlm1nI9Ws_Il9RYNChwPC7Fsul7xwl",
}

# ---------------------------------------------------------------- detection
# Ngưỡng của DETECTOR (lọc trước tracker). Để thấp: tracker tự chia ngưỡng (track_high/low/new_track_thresh
# trong file yaml). Với 0.3 (cũ) > track_low_thresh, bước ghép thứ 2 của BYTE không bao giờ nhận được box nào.
DET_CONF = 0.1
DET_IMGSZ = 1280                        # cầu thủ trong video broadcast khá nhỏ -> imgsz lớn
# YOLO26 end2end không có NMS giữa các class -> 1 người có thể có box 'goalkeeper' + 'referee' chồng khít
# (best.pt: ~2% box). Bỏ box conf thấp hơn khi IoU > ngưỡng với box người KHÁC class (pipeline/detect/dedup.py). 0 = tắt.
DEDUP_IOU = 0.7
# --tile: detect thêm trên tile (vùng xa camera) để bắt cầu thủ nhỏ. Chậm hơn ~(1 + số tile) lần ở bước detect.
# Chỉ bật khi tools/compare/far_report.py --video cho thấy full frame bỏ sót nhiều cầu thủ nhỏ.
TILE = False
TILE_GRID = (3, 1)                      # (cột, hàng)
TILE_REGION = (0.0, 0.0, 1.0, 0.6)      # vùng cắt tile (tỉ lệ x1, y1, x2, y2): nửa trên = phía xa camera chính
TILE_OVERLAP = 0.2
TILE_UPSCALE = 1.5                      # tile được phóng to N lần so với ảnh gốc trước khi detect
TILE_MAX_H = 60                         # chỉ lấy box từ tile thấp hơn N px (box lớn thì full frame đã thấy)
TILE_IOS = 0.5                          # box tile trùng box đã có (giao / box nhỏ hơn >= N) -> bỏ

# ---------------------------------------------------------------- jersey recognition
# --phi N (--det-every): detector + tracker chỉ chạy mỗi N frame (và ở frame cắt cảnh); frame ở giữa box dời theo optical
# flow rồi đưa vào tracker như detection giả (flow-track, pipeline/track/propagate.py), không đọc số áo ở frame dự đoán.
# flow-track so với detect mọi frame (3000 frame v2_m05-08, Mac): N=3 IDF1 86.6%, recall box 98.1%, 1.8x nhanh hơn;
# N=5 82.0%, 96.8%, 2.7x (experiments/flow_track_2026-12-05). Mặc định 3 từ 2026-12-07.
# 2026-12-12 đo bằng nhãn số áo (GSR valid, PARSeq v3): N=5 tốt hơn N=3 — cầu thủ đúng / sai 742 / 77 -> 769 / 75,
# cầu thủ xa 317 -> 336 đúng, 1.34x nhanh hơn; track ít bị cắt nên số lan ra nhiều box hơn (experiments/phi5_2026-12-12).
# Mặc định 5 từ 2026-12-12.
DET_EVERY = 5
# --async-ocr: đọc số áo trên luồng riêng (pipeline/common/async_ocr.py), detect + track không chờ OCR; kết quả giống chạy tuần tự.
# Bật mặc định từ 2026-12-13: Mac, đoạn 10 s nhanh thêm 10-15% (720p 7.8 -> 7.0 s, 1080p 10.6 -> 9.6 s;
# experiments/parseq_batch_2026-12-13). --no-async-ocr để tắt.
FLOW_WIDTH = 0                          # --flow-width: optical flow dời box trên ảnh rộng tối đa N px, ảnh xám tính 1 lần (0 = bản gốc; nên dùng 1920, 960 kém)
DET_BATCH = 0                           # --det-batch: gom N keyframe detect 1 lô trên luồng riêng, nhìn trước (0 = tắt)
LEG_HEAD = False                        # --leg-head: đầu nhỏ trên đặc trưng detector lọc bớt crop trước ResNet34
LEG_HEAD_FILE = "leg_head_d1280.pt"     # tools/train/train_leg_head.py; ngưỡng nằm trong file
LEG_BATCH = 0                           # --leg-batch: dồn crop nhiều keyframe, mỗi lần gọi ResNet34 đúng N crop (0 = từng frame; nên dùng 32)
ASYNC_OCR = True
OCR_QUEUE = 16                          # số frame tối đa chờ OCR
# --async-calib: calibration minimap trên luồng riêng (cùng ý tưởng --async-ocr). Mặc định tắt tới khi đo trên T4.
ASYNC_CALIB = False
CALIB_QUEUE = 32                        # số frame tối đa chờ calib (mỗi frame giữ 1 ảnh ~2.7 MB ở 720p)
FRAME_STRIDE = 2                        # chỉ đọc số áo mỗi N frame (tracking vẫn chạy mọi frame)
MIN_BOX_HEIGHT = 60                     # bỏ cầu thủ quá nhỏ (px)
LEGIBILITY_THRESHOLD = 0.5
KPT_CONF = 0.4                          # ngưỡng confidence keypoint vai/hông (như repo gốc)
TORSO_PADDING = 5
# --torso-mode: 'pose' = cắt theo keypoint vai/hông (như paper), 'bbox' = cắt theo tỉ lệ bbox, không cần pose.
# So sánh trên liver-mu.mp4 (2500 frame): bbox nhận ra 35 track vs pose 22, nhanh hơn ~5%, 0 crop mất vì thiếu keypoint.
TORSO_MODE = "hybrid"
# 'hybrid' (mặc định từ 2026-11-25): box nhỏ cắt theo tỉ lệ bbox; box cao >= TORSO_POSE_MIN_H hoặc chạm mép dưới frame
# (close-up bị cắt ngang, 34% box >= 250px trên video1) cắt theo keypoint vai/hông (pipeline/jersey/torso.torso_box_closeup)
# vì tỉ lệ bbox rơi vào mặt/vai. Box bị cắt mà không có pose -> bỏ; box nguyên vẹn -> fallback tỉ lệ bbox.
TORSO_POSE_MIN_H = 200
POSE_IMGSZ = 640                        # pose chỉ chạy cho cầu thủ lớn -> imgsz nhỏ là đủ
# --small-pose (hybrid): box nhỏ cũng cắt theo khung vai-hông của pose, thiếu keypoint thì tỉ lệ bbox. Đo có kiểm soát
# (4000 lần đọc GSR, box < 200 px, yolo26n-pose): PARSeq đúng 66.0% (tỉ lệ bbox) -> 71.1% (pose imgsz 1280, phủ 61%);
# imgsz 640 chỉ phủ 25% -> 67.0%. End-to-end: GSR (1080p) +11 cầu thủ đúng / -9 sai (cầu thủ xa không đổi), video1
# (720p) precision 70.1 -> 65.2%, track sai 11 -> 12 -> tắt. experiments/d1280_parseq_2026-12-10/RESULTS.md
TORSO_SMALL_POSE = False
POSE_IMGSZ_SMALL = 1280
# Tỉ lệ (x1, y1, x2, y2) của thân áo trong bbox. Đo trên 636 cầu thủ (liver-mu.mp4, yolo26s-soccer):
# vai ~0.25, hông ~0.50 chiều cao; thân 0.34-0.66 chiều rộng (p10-p90: 0.24-0.76) -> nới rộng một chút.
TORSO_BBOX_RATIO = (0.22, 0.20, 0.78, 0.52)
# Tỉ lệ riêng theo detector (tên file). Không truyền --torso-ratio thì run.py tự chọn theo --det-model.
# detect1280 cho box ôm sát đầu (kiểu nhãn SoccerNet), best.pt cho box cao hơn đầu ~2%. Với 0.20, crop bắt đầu quá thấp
# và mất phần trên chữ số. Với 0.14, PARSeq đọc đúng 65.9% (best.pt 66.0%) trên 4000 lần đọc ghép cặp
# (experiments/d1280_parseq_2026-12-10). Đổi detector thì phải chỉnh lại tỉ lệ này.
TORSO_BBOX_RATIO_BY_DET = {"detect1280.pt": (0.22, 0.14, 0.78, 0.52)}


def torso_ratio_for(det_model) -> tuple:
    """Tỉ lệ thân áo mặc định cho detector (theo tên file), không có thì TORSO_BBOX_RATIO."""
    return TORSO_BBOX_RATIO_BY_DET.get(Path(str(det_model)).name, TORSO_BBOX_RATIO)
# --leg-bypass-h: box cao >= N bỏ qua legibility, lọc bằng prob PARSeq >= STR_MIN_PROB_BYPASS. TẮT (0) vì đo trên
# video1 (2026-11-25, box >= 250px): PARSeq "đọc" ra số với prob 0.85-1.0 trên logo Nike/EA/PL, áo mờ, áo khoác
# BHL -> chỉ ~9/40 lần đọc prob>=0.8 là số thật. Legibility > 0.5 thì gần như toàn số thật; 0.2-0.5 phần lớn là rác.
# Legibility loại ~94% close-up là ĐÚNG: phần lớn close-up không thấy số (mặt trước, chuyển động, logo).
LEG_BYPASS_H = 0
STR_MIN_PROB_BYPASS = 0.8
MAX_READS_PER_TRACK = 60                # đủ mẫu thì ngừng đọc track đó để tiết kiệm thời gian
# Khoá track đã chắc số (2026-12-12, experiments/legibility_speed_2026-12-12): track có >= READ_LOCK_K lần đọc
# prob >= READ_LOCK_PROB và số dẫn đầu chiếm >= READ_LOCK_SHARE thì chỉ chạy legibility + PARSeq mỗi READ_LOCK_EVERY frame
# detect; 1 lần đọc chắc ra số khác -> mở khoá (vẫn bắt được hoán ID để tách track). Mô phỏng GSR valid: legibility
# -16%, PARSeq -39% lần đọc, cầu thủ 769 / 75 / 122 không đổi; video1 không đổi. READ_LOCK_K = 0 để tắt.
READ_LOCK_K = 5
READ_LOCK_EVERY = 3
READ_LOCK_PROB = 0.9
READ_LOCK_SHARE = 0.8
# --str-batch: dồn torso crop của nhiều frame detect rồi mới gọi PARSeq (2026-12-13, experiments/parseq_batch_2026-12-13).
# Mac MPS: 1 lần gọi ~18 ms cố định + ~3.4 ms / crop; pipeline trung bình chỉ ~2 crop / frame detect (~11 ms / crop).
STR_BATCH = 32

# Gộp kết quả theo tracklet (giống helpers.find_best_prediction của repo gốc)
FILTER_THRESHOLD = 0.2                  # bỏ dự đoán có xác suất < 0.2
SUM_THRESHOLD = 1.0                     # tổng trọng số tối thiểu để chốt số áo
USE_BIAS = True                         # ưu tiên số 2 chữ số (0.61 vs 0.39)
# Luật phụ (TrackletVoter min_agree): tổng chưa tới SUM_THRESHOLD nhưng có >= VOTE_MIN_AGREE lần đọc cùng số với
# prob >= VOTE_AGREE_PROB, số đó chiếm >= VOTE_AGREE_SHARE tổng phiếu -> vẫn chốt. 0 = tắt.
# Mặc định từ 2026-12-14 = "1 lần đọc >= 0.99 và không có số nào khác" (chọn sau khi xem 0.95 / 0.98; số 1 chữ số
# đọc chắc 2 lần trước chỉ được 0.78 < 1.0 -> bỏ trống dù nhìn rõ). GSR valid cầu thủ đúng / sai: cũ 759 / 75,
# 0.99 -> 771 / 73, 0.98 -> 772 / 75, 0.95 -> 774 / 78. video1 track 31 / 2 / 12 -> 33 / 2 / 10; detection sai 293 không đổi với 0.97-0.99 (0.95-0.96: 297).
# Hạ SUM_THRESHOLD 0.6 thì sai tăng (GSR 84). experiments/vote_relax_2026-12-14
VOTE_MIN_AGREE = 1
VOTE_AGREE_PROB = 0.99
VOTE_AGREE_SHARE = 1.0
# Tách track theo đoạn trước khi bỏ phiếu (aggregator.split_track; thử offline bằng tools/offline/resplit.py). Chỉ khi không
# --link (với --link, IdentityLinker tự chia đoạn). video1 (nhãn đã loại crop người khác): P/R 64.5/56.8 -> 68.7/57.5,
# track sai 12 -> 11. SoccerNet GSR valid (966 cầu thủ): P/R 74.6/39.0 -> 78.6/38.5, cầu thủ sai số 224 -> 190 (ở xa
# 123 -> 99). experiments/split_2026-12-09
SPLIT_TRACKS = True
SPLIT_TEAM_MIN_RUN = 10                # đội đổi và giữ >= N detection liên tiếp -> đoạn mới; 0 = tắt
SPLIT_NUMBER_SHARE = 0.7                # số áo đổi, mỗi bên số thắng chiếm >= tỉ lệ này -> đoạn mới; > 1 = tắt
SPLIT_NUMBER_MIN_EDIT = 2               # ...và 2 số khác nhau >= N chữ số (18↔28 là PARSeq đọc nhầm, không phải đổi người)

# ---------------------------------------------------------------- minimap (--minimap)
# Video broadcast = 1 feed nhiều góc máy -> tính lại phép chiếu ảnh->sân mỗi frame, reset ở mỗi cắt cảnh.
CALIB_BACKEND = "yolo"                  # yolo | pnlcalib (yolo thiếu file model -> tự dùng pnlcalib)
PNL_REFINE = False                      # PnLCalib: tinh chỉnh homography theo vạch (chậm hơn)
PNL_MAX_REPROJ_PX = 8.0                 # PnLCalib: lỗi reprojection RMS tối đa (px, frame gốc)
PITCH_SIZE = (105.0, 68.0)              # dài x rộng (m). Anfield 101x68, Old Trafford 105x68...
PITCH_IMGSZ = 960                       # yolo26s-pitch train ở 960 (640: 1.10 m thay vì 0.82 m)
PITCH_DET_CONF = 0.3
PITCH_KPT_CONF = 0.3                    # chỉ dùng điểm mốc có conf >= ngưỡng này (0.5: H 91.2% thay vì 93.4%, sai số như nhau)
PITCH_EVERY = {"pnlcalib": 10,          # chạy calibration mỗi N frame; giữa các lần nối bằng optical flow
               "yolo": 5}               # (PnLCalib: 2 HRNet-w48 ~0.8 s/frame trên M1, nhanh hơn nhiều trên T4)
# yolo 5 (2026-12-14, 3000 frame 1_720p): lệch so với calib mọi frame trung vị 0.10 m, p90 0.61 m (mỗi 10: 0.20 / 1.20 m);
# đoạn 5 s 720p 4.2 s (mỗi 10: 3.7 s, không minimap 3.6 s).
# pnlcalib 5 -> 10 (2026-12-05, 3000 frame 1_720p phút 5-8): 1.5x nhanh hơn, vị trí lệch so với 5: trung vị 0.07 m,
# p90 0.29 m, 99.3% < 1 m, độ phủ 99.5%. 15: 1.8x nhưng mất ~3% vị trí (tools/compare/pitch_every_eval.py).
PITCH_RANSAC_M = 1.0                    # ngưỡng inlier RANSAC (mét trên sân)
PITCH_MAX_REPROJ_M = 1.0                # lỗi reprojection trung vị tối đa để tin homography
PITCH_MAX_JUMP_M = 5.0                  # H mới lệch H dự đoán > N mét -> coi là sai (trong cùng shot)
PITCH_SWITCH_AFTER = 12                 # ...trừ khi các lần đo trong N frame liên tiếp cùng chỉ về vị trí mới
PITCH_EMA = 0.5                         # trọng số H đo được khi trộn với H dự đoán từ optical flow
PITCH_MAX_FLOW_FRAMES = 50              # nối bằng optical flow tối đa N frame (~2 s) khi thiếu điểm mốc
# H đo được bị lật gương (định thức âm: model nhầm điểm mốc trái <-> phải; camera thật không cho ảnh gương)
#   'flip' = lật lại x -> dài sân - x (mặc định), 'reject' = bỏ lần đo, 'off' = không kiểm tra
PITCH_MIRROR = "flip"
# Camera gate (pitch.PitchCalibrator.camera_check): giải H ra camera pinhole (vị trí, cao, FOV...). Camera nằm sau
# đường biên xa (cam_y < rotate_below_y) -> H bị xoay 180°, xoay lại; không ứng với camera nào / cao / FOV vô lý -> bỏ.
# Chỉ cho lỗi thô (vòng tròn giữa nhận thành cung phạt đền...): camera cáp bay thấp 4-9 m nên KHÔNG dùng min_height.
# experiments/camgate_2026-12-09. None = tắt.
PITCH_CAMERA_GATE = {"rotate_below_y": 0.0, "max_height": 40.0, "min_fov": 8.0, "max_fov": 110.0}
PITCH_OUTSIDE_M = 3.0                   # cầu thủ chiếu ra ngoài sân quá N mét -> bỏ (ghế dự bị, khán đài)
MINIMAP_WIDTH = 420                     # px
MINIMAP_POS = "bottom-right"            # bottom-left | bottom-center | bottom-right | top-left | ...
MINIMAP_STALE_FRAMES = 75               # frame không có phép chiếu: giữ chấm mờ tối đa N frame (~3 s)
REFEREE_CLASS_NAMES = ["referee"]       # --minimap: track thêm trọng tài (vẽ màu đen, không đọc số)

# ---------------------------------------------------------------- chia đội (--teams)
# Histogram HSV vùng thân áo -> KMeans 2 cụm trên mọi track 'player' -> bỏ phiếu theo track.
TEAM_BBOX_RATIO = (0.25, 0.15, 0.75, 0.50)  # vùng thân áo lấy màu (tỉ lệ bbox), hẹp để ít cỏ
TEAM_MIN_BOX_HEIGHT = 30                # cầu thủ nhỏ hơn N px không lấy mẫu màu
TEAM_FIT_SAMPLES = 30                   # KMeans dùng tối đa N mẫu / track (mỗi --stride frame lấy 1 mẫu)
TEAM_MIN_SAMPLES = 3                    # track ít mẫu hơn không dùng để fit (vẫn được gán đội)
TEAM_OUTLIER_MAD = 4.0                  # mẫu xa tâm đội > median + N*MAD -> màu lạ, team = -1
TEAM_SMOOTH = 4                         # làm mượt nhãn đội: đa số trong ±N mẫu của cùng track

# ---------------------------------------------------------------- định danh cầu thủ trên minimap (--link)
# Nối các đoạn track thành 1 cầu thủ bằng vị trí + vận tốc + hướng trên sân (mét); số áo đọc rõ ở 1 đoạn
# được truyền sang cả chuỗi. Cần --minimap.
LINK_MAX_GAP_S = 3.0                    # nối 2 đoạn cách nhau tối đa N giây
LINK_PREDICT_S = 1.0                    # ngoại suy theo vận tốc tối đa N giây, sau đó coi như đứng yên
LINK_R0 = 2.0                           # bán kính cho phép (m) khi khoảng trống = 0 (nhiễu phép chiếu)
LINK_SPREAD = 3.0                       # bán kính nở thêm N m mỗi giây mất dấu
LINK_R_MAX = 10.0                       # bán kính tối đa (m)
LINK_W_DIR = 0.5                        # trọng số độ lệch hướng chạy (cả 2 đoạn đang chạy)
LINK_MOVING_MS = 1.5                    # coi là "đang chạy" khi tốc độ > N m/s
LINK_VEL_POINTS = 10                    # số điểm cuối/đầu đoạn để ước lượng vận tốc
LINK_VMAX = 10.0                        # giới hạn tốc độ ước lượng (m/s), chặn nhiễu phép chiếu
LINK_W_VEL = 0.3                        # trọng số đổi vận tốc đột ngột
# Ghép: 'global' = Hungarian trên từng cụm ứng viên (max Σ LINK_ACCEPT - chi phí), 'greedy' = tham lam (bản cũ).
# Benchmark cắt track nhân tạo trên clip_3400 (518 chỗ đứt có đáp án, chỉ dùng chuyển động, tools/offline/link_bench.py):
#                                                 benchmark                       | dữ liệu thật: số áo nhờ nối
#   greedy, ambiguity 0.15, crowd 1.0 (cũ)       : đúng 56%, sai 48 (chính xác 85.8%) | 5.3% detection
#   global, accept 1.2, ambiguity 0.3, crowd 0.5 : đúng 72%, sai 37 (91.0%)           | 5.2%   <- mặc định
#   global, accept 1.0, ambiguity 0.3, crowd 0.5 : đúng 70%, sai 26 (93.3%)           | 4.1%
#   global, accept 1.2, ambiguity 0.15, crowd 0.5: đúng 77%, sai 47 (89.5%)           | 5.6%
LINK_SOLVER = "global"
LINK_ACCEPT = 1.2                       # chỉ nối cặp có chi phí < N (khoảng cách dự đoán = bán kính cho phép -> 1)
LINK_AMBIGUITY = 0.3                    # bỏ cặp mà phương án tốt nhất không có nó chỉ kém < N -> mập mờ, không nối
LINK_CROWD_MARGIN = 0.5                 # cầu thủ cùng đội khác cách vị trí dự đoán <= (khoảng cách tới B + N m) -> không nối
# Nối theo toạ độ ảnh khi 1 trong 2 đoạn không có vị trí trên sân (không có H): ảnh đã bù chuyển động camera
# (pipeline/common/camera.py), px -> "mét giả" theo chiều cao người, rồi dùng chung các luật nối ở trên.
# experiments/break_link_2026-12-16
LINK_IMAGE = True
LINK_PRESPLIT = True                    # --link: tách track (split_track: đội / số áo đổi rõ) trước khi nối, mỗi đoạn
                                        # = 1 track ảo (identity.presplit); trước 2026-12-17 chỉ khi không --minimap
LINK_IMG_PERSON_M = 1.8                 # 1 chiều cao box = N m
LINK_IMG_Y_STRETCH = 2.0                # trục dọc ảnh nhân N (nhìn chéo xuống sân: 1 px dọc = nhiều mét hơn)
LINK_IMG_MAX_HRATIO = 1.6               # cỡ người cuối A / đầu B (đã bù zoom) lệch > N lần -> không nối
LINK_IMG_PENALTY = 0.1                  # cộng vào chi phí (kém tin hơn vị trí trên sân)
LINK_IMG_MAX_GAP_S = 3.0
LINK_LONG_GAP_S = 3.0                   # vòng 2: nối thêm khoảng trống tới N giây cho đầu/cuối còn trống (<= LINK_MAX_GAP_S = tắt)
LINK_LONG_ACCEPT = 1.0                  # ngưỡng chi phí của vòng 2
LINK_IMG_NEED_TEAM = True               # nối theo ảnh chỉ khi cả 2 đoạn rõ đội (đội -1: cận cảnh / người ngoài sân)
LINK_IMG_ALSO = False                   # True: cả cặp có vị trí trên sân mà nhánh sân không cho ứng viên
LINK_IMG_MAX_HOLD = 5                   # thiếu chuyển động camera <= N frame liền: coi camera đi tiếp như cũ
LINK_IMG_HD_BREAK = 0.25                # ...trừ khi histogram đổi > N (cắt cảnh ShotDetector bỏ sót)

# ---------------------------------------------------------------- re-ID ngoại hình (--reid, mặc định tắt)
# OSNet-AIN (MSMT17) chỉ dùng để phân định cặp bị luật đám đông chặn: ngoại hình cuối A giống B hơn mọi đồng đội
# đứng gần > REID_MARGIN (khoảng cách cosine) -> cho nối, số áo truyền qua đó là 'uncertain'.
# Đo trên clip_3400: trong đám đông ngoại hình chỉ chọn đúng ~62% (đồng đội mặc áo giống hệt; LDA theo video không
# giúp), benchmark cắt track: +5 nối đúng / +3 nối sai -> mặc định tắt. Giữ lại để thay model re-ID riêng cho bóng đá.
# 2026-11-25, Deep-EIoU OSNet (SportsMOT) trên clip_3400 (tools/offline/reid_bench.py + link_bench --emb):
#   phân biệt đồng đội < 3 m: rank-1 67.9% (MSMT17) -> 89.3%; link_bench tổng 387 đúng/33 sai (không re-ID)
#   -> 392/22 (MSMT17: 380/32). Nhưng chỗ đứt THẬT: chỉ 5/96 cặp đám đông được phân định (45 cặp B quá ngắn, thiếu emb)
#   -> vẫn tắt mặc định cho tới khi kiểm tra bằng mắt.
#   SoccerNet-ReID OSNet (models/osnet_x1_0_soccernet_reid.pt, sn-reid baseline): rank-1 80.4%, link_bench 390/26;
#   ở margin >= 0.1 không cho qua cặp sai nào. Chi tiết: experiments/reid_2026-11-25/RESULTS.md
REID = False
REID_FILE = "osnet_x1_0_sportsmot_deepeiou.pt"
REID_MARGIN = 0.06
REID_FRAMES = 10                        # trung bình embedding N frame cuối A / đầu B
REID_MIN_BOX_HEIGHT = 40                # px

# ---------------------------------------------------------------- Tầng 3: số áo nhờ ngoại hình TRONG SHOT (--gallery)
# pipeline/players/gallery.py: trong mỗi (shot, đội), phân cụm ngoại hình (SoccerNet-ReID) mọi tracklet, tracklet cùng số gộp
# sẵn, 2 tracklet có mặt cùng lúc / 2 số khác nhau không bao giờ chung cụm. Tracklet chưa đọc được số rơi vào cụm có số
# -> nhận số đó, number_source = 'gallery' (độ tin thấp hơn 'read'). Đo 2026-12-11 bằng run.py --gallery trên GSR
# valid (58 clip, experiments/gallery_2026-12-11/RESULTS.md), so với baseline cùng lần chạy (P 78.8 / R 38.6):
#   theta 0.10: P/R box 78.4 / 42.3%, cầu thủ xa < 80 px 76.0 / 22.1% (từ 76.1 / 18.1); phần số thêm đúng 74.6%
#   theta 0.15: 77.1 / 45.7%, xa 73.6 / 26.0%; phần thêm đúng 69.0%
#   theta 0.20: 75.5 / 47.9%, xa 69.8 / 28.8%; phần thêm đúng 64.4%
# Số cầu thủ gọi đúng tên không tăng (cầu thủ chưa từng đọc được số thì memory không có số của họ). Qua cắt cảnh
# ngoại hình chỉ đúng 55–58% -> chỉ trong shot. Mac M1: embed ~11% thời gian (crop theo lô). Mặc định tắt.
GALLERY = False
GALLERY_REID_FILE = "osnet_x1_0_soccernet_reid.pt"
GALLERY_THETA = 0.1                     # gộp khi khoảng cách cosine trung bình < N (0.15: +3.4 điểm recall, kém đúng hơn)
GALLERY_TOL = 10                        # 2 tracklet cùng có mặt > N frame = 2 người (<= N: track cũ còn chạy flow)
GALLERY_MIN_BOX_HEIGHT = 8              # px
GALLERY_EMB_FIRST = 10                  # embedding ở N keyframe đầu của mỗi track ...
GALLERY_EMB_EVERY = 10                  # ... sau đó cứ N keyframe 1 lần (giới hạn bộ nhớ / thời gian với track dài)
GALLERY_BATCH = 64                      # gom N crop rồi mới embed 1 lần (= batch của embedder)

# ---------------------------------------------------------------- sửa danh tính bằng ngoại hình (--reid-memory)
# Sau IdentityLinker, với OSNet SoccerNet-ReID (GALLERY_REID_FILE): cắt player_id ở chỗ lẫn 2 đồng đội và bỏ phiếu số áo
# lại (pipeline/players/swap_cut.py), rồi nối các đoạn trong cùng shot, kể cả khi mất dấu > 6 s (pipeline/players/reid_memory.py).
# Thêm cột number_guess / guess_status. Số đo: experiments/swap_cut_2026-12-26/RESULTS.md. Tắt vì tốn thêm thời gian.
REID_MEMORY = False
# Gặp nhau: 2 đồng đội cách nhau < ENC_R m -> tracker hay hoán ID / làm đứt track. Cắt track ở đó (A | E | B),
# rồi quyết định lại A -> B bằng chuyển động trước lần gặp (tin tracker trừ khi có bằng chứng rõ là đã hoán ID).
# Số áo chỉ có nhờ nối qua 1 lần gặp không phân định rõ = 'uncertain'.
ENC_SPLIT = False                       # mặc định tắt: trên clip_3400 không thêm được lần nối đúng nào, độ phủ -1.8 điểm

# --ball (cần --minimap --link): nối định danh QUA CẮT CẢNH bằng người giữ bóng (pipeline/detect/ball.py). Close-up không có
# phép chiếu nên IdentityLinker không nối được; người giữ bóng trước/sau khi cắt thường là cùng 1 người.
# TẮT mặc định (thử 2026-11-28 trên clip 3000 frame của video1, experiments/ball_bridge_2026-11-28/RESULTS.md):
# 22 cắt cảnh, ngưỡng chuẩn -> 0 cặp; ngưỡng nới -> 8 cặp, chỉ 2 đúng (và đúng nhờ may), minimap 38.5% -> 37.5%.
# Broadcast này cắt sang close-up khi bóng ĐÃ chết (phạm lỗi, ăn mừng); detector bóng nhầm logo CLB trên ngực áo.
# --xcut (cần --minimap --link): nối định danh QUA CẮT CẢNH giữa 2 shot rộng liên tiếp (giữa là close-up / replay không
# có phép chiếu). Cắt cảnh thường xảy ra khi bóng chết -> cầu thủ gần như đứng yên: ghép theo vị trí trên sân, không
# ngoại suy vận tốc; 1 độ dời chung cho cả lần cắt (phép chiếu 2 shot lệch nhau / cả đội cùng dịch).
# CHỈ đúng với broadcast liên tục: video highlight (video1) nhảy thời gian ở cắt cảnh -> vị trí vô nghĩa.
XCUT = False
XCUT_MAX_GAP_S = 30.0                   # 2 shot rộng cách nhau tối đa N giây
XCUT_EDGE_S = 1.0                       # đoạn kết thúc trong N giây cuối shot trước / bắt đầu trong N giây đầu shot sau
XCUT_POS_POINTS = 10                    # vị trí = trung vị N điểm cuối / đầu đoạn
XCUT_R0 = 3.0                           # bán kính cho phép (m) ...
XCUT_SPREAD = 0.2                       # ... + N m mỗi giây khoảng trống (bóng chết: đi bộ chậm)
XCUT_R_MAX = 8.0
XCUT_SHIFT = True                       # ước lượng độ dời chung của cả lần cắt
XCUT_MAX_SHIFT_M = 12.0
XCUT_ACCEPT = 1.0                       # nối cặp có chi phí (khoảng cách / bán kính) < N
XCUT_AMBIGUITY = 0.3                    # bỏ cặp mà phương án không có nó chỉ kém < N
XCUT_MIN_WIDE = 0.5                     # shot rộng = >= N detection có vị trí trên sân
XCUT_W_APP = 0.0                        # >0: cộng ngoại hình re-ID vào chi phí nối qua cắt cảnh (cần embedding,
                                        # vd PRTReID); chi phí += W * (khoảng cách cosine - trung vị của lần cắt)
XCUT_APP_FRAMES = 20                    # embedding trung bình N frame cuối A / đầu B

BALL = False
BALL_MODEL = DET_MODEL                  # detect1280: bóng recall 53.7% / precision 92.5% vs best.pt 31.9 / 63.8% (GSR)
BALL_CONF = 0.25
# --detect-ball (mặc định BẬT, 2026-12-12): lấy bóng từ CHÍNH lượt detect cầu thủ (class 'ball' của detector, không
# chạy thêm model), tách ra trước tracker. Frame không detect (--phi) được nội suy khi vẽ. Ghi ball.csv + vẽ vòng vàng.
DETECT_BALL = True
BALL_MAX_W = 0.05                       # bóng rộng tối đa 5% chiều rộng ảnh (chặn logo tròn lúc chuyển cảnh)
# Nhãn trên video: 'number' = chỉ "#số" (box chưa có số thì không ghi chữ); 'full' = thêm đội A/B, id track, GK, ref.
LABELS = "number"
BALL_IMGSZ = 1280                       # bóng chỉ ~12-18 px -> imgsz lớn
BALL_HOLD_R = 0.5                       # giữ bóng: khoảng cách bóng -> chân (đáy-giữa bbox) <= R x chiều cao box
BALL_HOLD_MARGIN = 0.15                 # người thứ 2 gần gần bằng (chênh < margin) -> tranh bóng, không tính
BALL_WINDOW_S = 1.0                     # xét người giữ bóng trong N giây cuối shot trước / đầu shot sau
BALL_MIN_FRAMES = 3                     # cần >= N frame giữ bóng trong cửa sổ
BALL_MIN_SHARE = 0.6                    # và chiếm >= tỉ lệ này số frame có người giữ bóng của cửa sổ
BALL_MIN_SHOT_S = 0.4                   # shot ngắn hơn (chớp / chuyển cảnh) -> bỏ
BALL_LINK_RISKY = False                 # True -> số áo truyền qua nối bóng đánh dấu 'uncertain' ('?')

# ---------------------------------------------------------------- xuất video kết quả
# Frame được ghi thẳng vào ffmpeg qua pipe (1 lần encode, chạy song song với vòng render).
#   auto = thử h264_nvenc (GPU NVIDIA) rồi libx264; không có ffmpeg -> mp4v (cv2, trình duyệt không xem được)
VIDEO_ENCODER = "auto"                  # auto | h264_nvenc | libx264 | mp4v
VIDEO_ENCODER_ARGS = {
    "h264_nvenc": ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23"],
    "libx264": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"],
}
