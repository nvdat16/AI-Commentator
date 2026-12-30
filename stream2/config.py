"""Cấu hình pipeline mặc định của stream 2. Các ngưỡng đã được chỉnh trên SoccerNet GSR, đổi thì phải đo lại."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- model
# Trên Kaggle trỏ tới Dataset chứa weights: MODELS_DIR=/kaggle/input/<dataset>
MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "models"))
PARSEQ_DIR = ROOT / "third_party" / "parseq"

DET_MODEL = ROOT / "detect1280.pt"                  # YOLO26n: player, goalkeeper, referee, ball, staff
POSE_MODEL = "yolo26n-pose.pt"                      # ultralytics tự tải khi chạy lần đầu
LEG_HEAD_FILE = "leg_head_d1280.pt"                 # chỉ dùng được với đặc trưng của detect1280.pt
LEGIBILITY_FILE = "legibility_resnet34_soccer_20240215.pth"
STR_FILE = "parseq_ft_v3.ckpt"
REID_FILE = "osnet_x1_0_soccernet_reid.pt"
MODEL_FILES = (LEG_HEAD_FILE, LEGIBILITY_FILE, STR_FILE, REID_FILE)      # phải có trong MODELS_DIR
# File không có ở đây là model tự train, phải copy tay vào MODELS_DIR
MODEL_URLS = {
    LEGIBILITY_FILE: "https://drive.google.com/uc?id=18HAuZbge3z8TSfRiX_FzsnKgiBs-RRNw",   # Koshkina & Elder, CVPRW 2024
}

# ---------------------------------------------------------------- detect + track
PLAYER_CLASSES = ("player", "goalkeeper")           # chọn theo tên class của detector
BALL_CLASS = "ball"
DET_IMGSZ = 1280
DET_CONF = 0.1                                      # để thấp: tracker tự chia ngưỡng (trackers/*.yaml)
DET_EVERY = 5                                       # detect mỗi N frame và ở frame cắt cảnh; ở giữa dời box bằng optical flow
DET_BATCH = 3                                       # gom N keyframe thành 1 batch
DEDUP_IOU = 0.7                                     # 1 người có 2 box khác class chồng nhau > ngưỡng -> bỏ box yếu hơn
BALL_CONF = 0.25
BALL_MAX_W = 0.05                                   # bóng rộng tối đa 5% ảnh (chặn logo tròn lúc chuyển cảnh)
TRACKER = ROOT / "trackers" / "botsort_soccer.yaml"
FLOW_WIDTH = 1920                                   # optical flow trên ảnh rộng tối đa N px (960: số áo sai nhiều hơn)

# ---------------------------------------------------------------- đọc số áo
OCR_QUEUE = 16                                      # số frame tối đa chờ luồng đọc số
MIN_BOX_HEIGHT = 60                                 # px, cầu thủ nhỏ hơn thì không đọc
MAX_READS_PER_TRACK = 60
LEGIBILITY_THRESHOLD = 0.5
LEG_BATCH = 32                                      # crop mỗi lần gọi ResNet34
STR_BATCH = 32                                      # crop thân áo dồn đủ N mới gọi PARSeq
# Box cao >= TORSO_POSE_MIN_H hoặc chạm mép dưới: cắt thân áo theo vai / hông. Box nhỏ: theo tỉ lệ (x1, y1, x2, y2)
TORSO_POSE_MIN_H = 200
TORSO_RATIO = (0.22, 0.14, 0.78, 0.52)              # chỉnh riêng cho box của detect1280.pt
TORSO_PADDING = 5
POSE_IMGSZ = 640
KPT_CONF = 0.4
# Track có >= K lần đọc chắc, số dẫn đầu >= SHARE: chỉ đọc lại mỗi EVERY keyframe. Đọc chắc ra số khác -> mở khoá
READ_LOCK_K = 5
READ_LOCK_EVERY = 3
READ_LOCK_PROB = 0.9
READ_LOCK_SHARE = 0.8

# ---------------------------------------------------------------- bỏ phiếu số áo
VOTE_MIN_PROB = 0.2                                 # bỏ lần đọc có xác suất thấp hơn
VOTE_SUM = 1.0                                      # tổng phiếu tối thiểu để chốt
VOTE_SURE_PROB = 0.99                               # hoặc: 1 lần đọc >= ngưỡng này và không có số nào khác
# Tách track khi tracker nhảy sang người khác: đội đổi và giữ >= N box, hoặc số áo đổi rõ
SPLIT_TEAM_MIN_RUN = 10
SPLIT_NUMBER_SHARE = 0.7                            # số thắng chiếm >= tỉ lệ này ở mỗi bên
SPLIT_NUMBER_MIN_EDIT = 2                           # 2 số khác nhau >= N chữ số (18 và 28 thường là đọc nhầm)

# ---------------------------------------------------------------- chia đội
TEAM_BBOX_RATIO = (0.25, 0.15, 0.75, 0.50)          # vùng lấy màu áo, hẹp để ít cỏ
TEAM_MIN_BOX_HEIGHT = 30
TEAM_FIT_SAMPLES = 30                               # KMeans dùng tối đa N mẫu mỗi track
TEAM_MIN_SAMPLES = 3
TEAM_OUTLIER_MAD = 4.0                              # xa tâm đội > median + N x MAD -> đội -1
TEAM_SMOOTH = 4                                     # lấy đa số trong ±N mẫu của cùng track

# ---------------------------------------------------------------- nối track đứt (pipeline/players/identity.py)
# Toạ độ ảnh đã bù chuyển động camera, đổi ra "mét" theo chiều cao người
LINK_PERSON_M = 1.8                                 # 1 chiều cao box = N m
LINK_Y_STRETCH = 2.0                                # nhìn chéo: 1 px dọc ứng với nhiều mét hơn 1 px ngang
LINK_MAX_GAP_S = 3.0
LINK_PREDICT_S = 1.0                                # ngoại suy vận tốc tối đa N giây
LINK_R0 = 2.0                                       # bán kính cho phép (m) = R0 + SPREAD x giây, tối đa R_MAX
LINK_SPREAD = 3.0
LINK_R_MAX = 10.0
LINK_VEL_POINTS = 10                                # số điểm ở đầu / cuối đoạn để tính vận tốc
LINK_VMAX = 10.0                                    # m/s
LINK_MOVING_MS = 1.5                                # nhanh hơn thì coi là đang chạy
LINK_W_DIR = 0.5                                    # trọng số lệch hướng chạy
LINK_W_VEL = 0.3                                    # trọng số đổi vận tốc
LINK_PENALTY = 0.1
LINK_MAX_HRATIO = 1.6                               # cỡ người đổi > N lần -> không nối
LINK_CROWD_MARGIN = 0.5                             # đồng đội khác ở gần bằng (+N m) -> không nối
LINK_ACCEPT = 1.2                                   # chỉ nối cặp có chi phí < N
LINK_AMBIGUITY = 0.3                                # phương án khác chỉ kém < N -> không nối

# ---------------------------------------------------------------- video kết quả
# Thử lần lượt; không có ffmpeg thì ghi mp4v bằng OpenCV (trình duyệt không xem được)
VIDEO_ENCODERS = {
    "h264_nvenc": ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23"],
    "libx264": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"],
}
