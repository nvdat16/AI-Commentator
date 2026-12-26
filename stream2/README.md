# Player Detection + Jersey Number Recognition

Phát hiện và theo dõi cầu thủ trong video bóng đá, sau đó nhận dạng số áo, chia đội và đặt cầu thủ lên minimap 2D.
Pipeline **chỉ chạy inference**. Detector mặc định `detect1280.pt` (YOLO26n, train trên SoccerNet-v3 có ảnh replay,
mặc định từ 14/12) được train riêng, xem [Detector & dataset](#detector--dataset).
Weights nhận dạng số áo lấy từ paper
[A General Framework for Jersey Number Recognition in Sports Video](https://openaccess.thecvf.com/content/CVPR2024W/CVsports/papers/Koshkina_A_General_Framework_for_Jersey_Number_Recognition_in_Sports_Video_CVPRW_2024_paper.pdf)
(Koshkina & Elder, CVPRW 2024), fine-tune trên SoccerNet.

```
video ─► detect1280.pt (player + goalkeeper, bóng) mỗi 5 frame (--phi 5) + ở frame cắt cảnh ─► bỏ box trùng khác class
      ─► ByteTrack (gán track id); 2 frame ở giữa: box dời theo optical flow rồi đưa vào tracker (flow-track)
      ─► ở frame detect, với từng cầu thủ:
           legibility classifier (ResNet34) ── không thấy số ─► bỏ qua
           crop thân áo hybrid: tỉ lệ bbox, hoặc theo vai/hông (pose) với box >= 200px / chạm mép dưới
           PARSeq đọc số (0-99) + xác suất
      ─► bỏ phiếu theo track (cộng xác suất, ưu tiên số 2 chữ số)
      ─► chia đội: histogram màu thân áo ─► KMeans 2 cụm ─► nhãn đội theo frame
      ─► video có nhãn + tracks.json + detections.csv
```

## Chạy trên Kaggle

1. Tạo Kaggle Notebook, import file [benchmark-pipeline.ipynb](benchmark-pipeline.ipynb) (File → Import Notebook).
2. Settings: **Accelerator = GPU T4**, **Internet = On**. Add Input: dataset chứa video `.mp4`, và dataset chứa 2 model
   tự train không có link tải: `parseq_ft_v3.ckpt` (PARSeq fine-tune) và `yolo26s-pitch-ft30.pt` (điểm mốc sân cho minimap).
   Muốn so cấu hình tăng tốc (cell 4b–4d) thì thêm `leg_head_d1280.pt`. Cell 3 copy vào `models/`; thiếu `yolo26s-pitch-ft30.pt` thì minimap dùng bản cũ `yolo26s-pitch.pt` nếu có, không thì
   PnLCalib (chậm hơn).
3. Chạy cell 1 → 5 (cài đặt, model tự train, chọn video, chạy pipeline có minimap), cell 6–8 xem kết quả; cell 7b in
   backend minimap đã chạy.
4. (Tuỳ chọn) Cell 9 đo tốc độ trên GPU bằng `tools/compare/benchmark.py`: cấu hình mặc định, detector imgsz 1280, không render,
   đoạn 1 / 5 / 10 s, 3 chế độ: không minimap, minimap YOLO-pose (mặc định), minimap PnLCalib (so sánh, `BENCH_PNL`).

Hoặc chạy bằng lệnh:
```bash
git clone https://github.com/nvdat16/SoccerPipeline.git
cd SoccerPipeline
bash scripts/setup.sh                                   # pip install + tải weights
bash scripts/run_best.sh /kaggle/input/<dataset>/match.mp4 /kaggle/working/outputs            # số áo
MINIMAP=1 bash scripts/run_best.sh /kaggle/input/<dataset>/match.mp4 /kaggle/working/outputs  # + minimap
```

## Scripts cho từng luồng

Cú pháp chung: `bash scripts/<script>.sh <video> [output_dir] [flag thêm cho run.py...]`.
**Cấu hình tăng tốc** (mặc định tắt, 2026-12-23): `--flow-width 1920 --det-batch 3 --leg-head --leg-batch 32`. GSR valid 58 clip trên
Mac M1: 22.07 → 10.18 ms/frame gồm đọc ảnh, cầu thủ đúng / sai 777 / 65 → 777 / 64; `video1.mp4` 720p nạp sẵn trong RAM: −44 đến −46%
trên 300 frame. Chưa đo trên T4. Số áo có trễ thêm ~2 giây, chỉ hợp video có sẵn. Cần `models/leg_head_d1280.pt` (không có URL,
train bằng `tools/train/train_leg_head.py`, chỉ dùng với detect1280.pt).

Biến môi trường: `MAX_FRAMES` (test nhanh), `DEVICE`, `MODELS_DIR`, `PYTHON`.

| Script | Luồng | Khi nào dùng |
|---|---|---|
| `setup.sh` | cài requirements + tải weights | 1 lần sau khi clone |
| **`run_best.sh`** | **detect1280.pt → bỏ box trùng → ByteTrack → crop thân áo hybrid → legibility → PARSeq** | **mặc định** (GSR valid: 771 / 73 cầu thủ đúng / sai, bóng recall 53.7% / precision 92.5%) |
| `MINIMAP=1 run_best.sh` | như trên + **minimap 2D** (YOLO-pose 32 điểm tự train, mỗi 5 frame) + nối định danh | cần vị trí cầu thủ trên sân; gần như không chậm thêm (đoạn 5 s 720p 3.6 → 4.2 s). Thiếu `models/yolo26s-pitch-ft30.pt` (và bản cũ `yolo26s-pitch.pt`) thì dùng PnLCalib, chậm ~3.5 lần |
| `diagnose.sh` | chạy mọi bước trên mọi cầu thủ, ghi `attempts.csv` | tìm vì sao số rõ mà không nhận; `EVERY`, `START` |

`run.py` không truyền tham số cũng chạy cấu hình mặc định (config.py: `DET_MODEL` = detect1280.pt, `TORSO_MODE` = hybrid,
`DET_EVERY` = 5). Muốn chạy bản trước thì thêm `--det-model best.pt` (tỉ lệ thân áo tự đổi theo detector). Các luồng cũ (yolo26s-soccer, crop bbox/pose, COCO, bỏ legibility) và `compare.sh` đã bỏ ngày
09/12, xem lịch sử git và [VERSIONS.md](VERSIONS.md).
Cấu hình thực sự đã chạy được ghi trong `timing.json` → `config` của mỗi output.

```bash
MAX_FRAMES=750 bash scripts/run_best.sh match.mp4 outputs/best --save-crops
START=600 MAX_FRAMES=200 EVERY=5 bash scripts/diagnose.sh match.mp4
```

> Nếu Google Drive báo hết lượt tải weights: tải 2 file trong `config.MODEL_URLS` về máy, upload
> thành 1 Kaggle Dataset, rồi chạy với `MODELS_DIR=/kaggle/input/<dataset> python run.py ...`

## Detector & dataset

| Weights | Model | Class | Ghi chú |
|---|---|---|---|
| **`detect1280.pt`** (mặc định từ 14/12, trong repo) | YOLO26n, train imgsz 1280 trên `snv3-detect` (bên dưới) | 0 player, 1 goalkeeper, 2 referee, 3 ball, 4 staff | xem bảng so sánh bên dưới. Box ôm sát đầu hơn best.pt nên crop thân áo dùng tỉ lệ riêng `0.22 0.14 0.78 0.52` (`config.TORSO_BBOX_RATIO_BY_DET`) |
| `best.pt` (mặc định 25/11–13/12, trong repo) | YOLO26s, train imgsz 640, chạy 1280 | 0 ball, 1 goalkeeper, 2 player, 3 referee | `yolo26s-soccer` train lại thêm ảnh cảnh cận (25/11): recall box >= 250px 0.16 -> 0.68 |
| `yolo26s-soccer.pt` (đã bỏ khỏi repo 09/12) | YOLO26s | như trên | bản cũ, không detect được cảnh cận; lấy lại từ lịch sử git nếu cần |
| `jersey320.pt` (trong repo) | YOLO26n detect chữ số 0-9, imgsz 320, crop toàn thân | 10 chữ số | dùng với `--reader yolo`; trên video1 kém PARSeq (precision 46% vs 64%), xem `experiments/jersey320_2026-12-09` (local) |

So sánh trên GSR valid (58 clip, 966 cầu thủ), `--phi 5`, PARSeq v3
([phi5](experiments/phi5_2026-12-12/RESULTS.md), [bóng](experiments/ball_eval_2026-12-14/RESULTS.md)):

| | detect1280 (mặc định) | best.pt |
|---|---|---|
| Bóng: recall / precision (8086 keyframe có bóng GT) | **53.7% / 92.5%** | 31.9% / 63.8% |
| Cầu thủ đúng / sai / không số | 757 / 75 / 134 | **769** / 75 / **122** |
| Thêm `--roster` | 758 / 70 | **772 / 66** |
| Cầu thủ xa (< 100 px) đúng | 328 | **336** |
| video1: recall box có số < 80 px | 50.8% | **63.9%** |
| fps (Mac, GSR 1080p) | **28.9** | 25.9 |

Sau khi nới luật bỏ phiếu (12-14, `--vote-agree`, xem bảng tham số): detect1280 771 / 73 / 122, best.pt 787 / 70 / 109
cầu thủ đúng / sai / không số.

Đổi sang detect1280 vì bóng tốt hơn nhiều (cần để biết ai giữ bóng). Đổi lại, số cầu thủ đúng ít hơn khoảng 1.2%, và
mất bớt box xa trên video1. Box nhiều hơn nhưng track dài hơn, nên mỗi cầu thủ có ít track để bù khi một track bỏ
phiếu sai.

### Bộ `snv3-detect` (SoccerNet-v3, 10k ảnh)

Bộ dùng để train `detect1280.pt`: 10.000 ảnh (7.500 / 1.200 / 1.300, chia theo trận như split gốc) lấy từ SoccerNet-v3,
60% ảnh camera chính + 40% replay, ảnh >= 720p, giữ PNG gốc. Định dạng YOLO 5 class, kèm `meta/*.jsonl` giữ số áo,
ID đa góc nhìn, phía sân và vạch sân của từng box. Nằm ở HF dataset (private) `DatNguyen05/soccernetv3`, thư mục
`snv3-detect/` (README trên HF mô tả chi tiết).

```bash
pip install SoccerNet
python tools/train/download_dataset.py                 # SoccerNet-v3 gốc -> dataset/ (~60 GB)
python tools/train/build_det_dataset.py --dry-run      # xem trước lựa chọn + dung lượng
python tools/train/build_det_dataset.py                # -> data/sn3_det10k (~15 GB); --viz 50 vẽ nhãn để kiểm tra
python tools/compare/det_compare.py --source video.mp4 --models best.pt models/detect1280.pt --out outputs/det_compare --video
```

### Dataset của `yolo26s-soccer` / `best.pt`

Detector bóng đá có 4 class: `player`, `goalkeeper`, `referee`, `ball`. Dataset nằm trên Hugging Face:
[DatNguyen05/soccer_dataset](https://huggingface.co/datasets/DatNguyen05/soccer_dataset).

| File | Nguồn |
|---|---|
| `dataset_cu.zip` | trích từ [SoccerNet Tracking](https://github.com/SoccerNet/sn-tracking) |
| `dataset.zip` | thu thập từ [Roboflow Universe](https://universe.roboflow.com) |

```bash
pip install -U huggingface_hub
huggingface-cli download DatNguyen05/soccer_dataset --repo-type dataset --local-dir data/soccer_dataset
```

Cả 4 cấu hình bên dưới được đánh giá trên **cùng một tập đánh giá**, nên so sánh được giữa hai bộ.

Mỗi bộ có 2 cấu hình train:
- `yolo26s`: train thẳng yolo26s trên dataset.
- `yolo26l (...) ⇒ yolo26s`: **knowledge distillation**. Trước tiên train một teacher `yolo26l` trên bộ chỉ gồm các class
  ghi trong ngoặc (`gk + ball` là goalkeeper và ball, `ball` là chỉ ball). Sau đó distill teacher này sang student `yolo26s`.

**`yolo26s-soccer.pt` trong repo** là cấu hình `yolo26s + new dataset`, tức yolo26s train trên `dataset.zip`, không
distillation. Đây là cấu hình có mAP50:95 (`all`) cao nhất: 0.514.

### Kết quả trên `dataset_cu.zip` (SoccerNet Tracking)

`yolo26s`:

| Class | Precision | Recall | F1 | mAP50 | mAP50:95 |
|---|---|---|---|---|---|
| all | 0.807 | 0.797 | 0.802 | 0.790 | 0.465 |
| player | 0.968 | 0.956 | 0.962 | 0.974 | 0.630 |
| goalkeeper | 0.848 | 0.844 | 0.846 | 0.871 | 0.519 |
| referee | 0.794 | 0.956 | 0.867 | 0.906 | 0.566 |
| ball | 0.619 | 0.443 | 0.516 | 0.407 | 0.145 |

`yolo26l (gk + ball) ⇒ yolo26s`:

| Class | Precision | Recall | F1 | mAP50 | mAP50:95 |
|---|---|---|---|---|---|
| all | 0.839 | 0.812 | 0.825 | 0.803 | 0.446 |
| player | 0.952 | 0.937 | 0.944 | 0.960 | 0.579 |
| goalkeeper | 0.911 | 0.901 | 0.906 | 0.904 | 0.495 |
| referee | 0.849 | 0.911 | 0.879 | 0.907 | 0.536 |
| ball | 0.643 | 0.501 | 0.563 | 0.443 | 0.173 |

### Kết quả trên `dataset.zip` (Roboflow)

`yolo26s + new dataset` — **đang dùng (`yolo26s-soccer.pt`)**:

| Class | Precision | Recall | F1 | mAP50 | mAP50:95 |
|---|---|---|---|---|---|
| all | 0.846 | 0.824 | 0.835 | 0.830 | 0.514 |
| player | 0.935 | 0.938 | 0.936 | 0.961 | 0.673 |
| goalkeeper | 0.830 | 0.839 | 0.834 | 0.849 | 0.553 |
| referee | 0.862 | 0.841 | 0.851 | 0.870 | 0.569 |
| ball | 0.757 | 0.677 | 0.715 | 0.638 | 0.261 |

`yolo26l (ball) ⇒ yolo26s + new dataset`:

| Class | Precision | Recall | F1 | mAP50 | mAP50:95 |
|---|---|---|---|---|---|
| all | 0.853 | 0.802 | 0.827 | 0.828 | 0.507 |
| player | 0.942 | 0.931 | 0.936 | 0.958 | 0.660 |
| goalkeeper | 0.858 | 0.804 | 0.830 | 0.860 | 0.550 |
| referee | 0.849 | 0.828 | 0.838 | 0.849 | 0.554 |
| ball | 0.762 | 0.647 | 0.700 | 0.645 | 0.262 |

Nhận xét:
- Đổi dữ liệu train từ `dataset_cu` sang `dataset.zip` (cùng `yolo26s`, không distill) giúp nhiều nhất:
  mAP50:95 (`all`) 0.465 → 0.514, `ball` tăng mạnh (mAP50 0.407 → 0.638, recall 0.443 → 0.677), `player`
  0.630 → 0.673. Đổi lại, recall của `referee` giảm 0.956 → 0.841 và mAP50 của `goalkeeper` giảm 0.871 → 0.849.
- `ball` là class khó nhất ở cả hai bộ: mAP50:95 chỉ 0.145–0.262, trong khi `player` đạt 0.58–0.67.
- Trên `dataset_cu`, distill từ teacher `yolo26l (gk + ball)` tăng mAP50 của `goalkeeper` (0.871 → 0.904) và `ball` (0.407 → 0.443).
  Đổi lại, mAP50:95 giảm ở `player` (0.630 → 0.579) và ở `all` (0.465 → 0.446): box kém khít hơn.
- Trên `dataset.zip`, distill từ teacher `yolo26l (ball)` gần như không đổi gì: mAP50 của `ball` 0.638 → 0.645,
  mAP50:95 của `all` 0.514 → 0.507, recall của `all` giảm 0.824 → 0.802. Vì vậy bản đang dùng không distill.

## Tham số hay dùng

| Flag | Mặc định | Ý nghĩa |
|---|---|---|
| `--source` | — | video, ảnh, hoặc folder |
| `--max-frames` | 0 (all) | giới hạn số frame để test nhanh |
| `--stride` | 2 | đọc số mỗi N frame (chỉ khi `--phi 1`; với `--phi` > 1 đọc ở mọi frame detect) |
| `--imgsz` | 1280 | kích thước input YOLO (cầu thủ nhỏ thì để lớn) |
| `--det-model` | `detect1280.pt` | model detect (Ultralytics). Không có thì lùi về `best.pt`, rồi `yolo11m-pose.pt` (COCO) |
| `--phi` / `--det-every` | 5 | detector + tracker chạy mỗi N frame (và ở frame cắt cảnh); frame ở giữa box dời theo optical flow, không đọc số. 1 = mọi frame. 5 thay 3 từ 12-12: đúng số áo hơn trên GSR (769 / 75 so với 742 / 77 cầu thủ) và nhanh hơn 1.3–1.5× ([phi5](experiments/phi5_2026-12-12/RESULTS.md)) |
| `--async-ocr` / `--no-async-ocr` | bật (từ 13-12) | đọc số áo trên luồng riêng, detect + track không phải chờ (kết quả giống hệt). Mac: đoạn 10 s nhanh thêm 10–15% |
| `--reader` | `parseq` | `parseq`: legibility → torso → PARSeq. `yolo`: detector chữ số (`--jersey-model`, mặc định `jersey320.pt`) trên vùng `--jersey-crop` (mặc định toàn thân), không legibility / pose |
| `--classes` | tự chọn | class cầu thủ, theo id hoặc tên (`player goalkeeper`). Không truyền thì tự lấy các class tên `person` / `player` / `goalkeeper` / `goalie` |
| `--tracker` | `trackers/bytetrack_soccer.yaml` | ByteTrack với ngưỡng cho bóng đá. `trackers/botsort_soccer.yaml` = thêm bù chuyển động camera; `bytetrack.yaml` = mặc định ultralytics (xem [Cầu thủ ở xa](#cầu-thủ-ở-xa)) |
| `--conf` | 0.1 | ngưỡng **detector**. Để thấp: box 0.1–0.3 không tạo track mới, chỉ giữ track cũ (bước ghép thứ 2 của BYTE). Ngưỡng tạo track nằm trong file yaml |
| `--tile` / `--no-tile` | off | detect thêm trên lưới tile vùng xa camera để bắt cầu thủ nhỏ (`TILE_*` trong `config.py`, xem [Cầu thủ ở xa](#cầu-thủ-ở-xa)) |
| `--min-box-height` | 60 | bỏ cầu thủ nhỏ hơn N px |
| `--legibility-th` | 0.5 | ngưỡng "thấy được số áo" |
| `--read-lock` / `--read-lock-every` | 5 / 3 | track đã có 5 lần đọc chắc (prob ≥ 0.9, số dẫn đầu ≥ 80%) thì chỉ chạy legibility + PARSeq mỗi 3 frame detect; đọc chắc ra số khác thì mở khoá. GSR: số áo không đổi (775 / 71 so với 770 / 73), legibility −26%. `--read-lock 0` để tắt ([legibility_speed](experiments/legibility_speed_2026-12-12/RESULTS.md)) |
| `--str-batch` | 32 | dồn torso crop của nhiều frame detect, đủ N crop mới gọi PARSeq 1 lần (mỗi lần gọi tốn ~18 ms cố định). PARSeq −67%, số áo không đổi. 1 = đọc ngay từng frame ([parseq_batch](experiments/parseq_batch_2026-12-13/RESULTS.md)) |
| `--sum-th` | 1.0 | tổng trọng số tối thiểu để chốt số áo cho track |
| `--vote-agree N` / `--vote-agree-prob P` | 1 / 0.99 | chưa đủ `--sum-th` nhưng có ≥ N lần đọc cùng số với prob ≥ P và không có số nào khác thì vẫn chốt (số 1 chữ số đọc chắc 2 lần trước chỉ được 0.78). GSR 759 / 75 → 771 / 73 cầu thủ đúng / sai (P = 0.98: 772 / 75, P = 0.95: 774 / 78). `0` = tắt |
| `--torso-mode` | `hybrid` | `hybrid`: tỉ lệ bbox, riêng box >= 200px hoặc chạm mép dưới cắt theo keypoint vai/hông. `pose`: luôn theo keypoint (như paper). `bbox`: luôn theo tỉ lệ bbox, không cần model pose |
| `--torso-ratio` | theo detector | vùng thân áo (x1 y1 x2 y2) theo tỉ lệ bbox, cho box nhỏ của hybrid và `--torso-mode bbox`. detect1280: `0.22 0.14 0.78 0.52`; detector khác: `0.22 0.20 0.78 0.52` |
| `--no-legibility` | off | bỏ legibility, đọc số mọi cầu thủ (debug) |
| `--save-crops` | off | lưu crop thân áo kèm số đọc được |
| `--teams` / `--no-teams` | on | chia 2 đội theo màu áo (xem [Chia đội](#chia-đội)) |
| `--link` / `--no-link` | on | (cần `--minimap`) nối track thành cầu thủ, truyền số áo (xem [Định danh cầu thủ](#định-danh-cầu-thủ-trên-minimap)) |
| `--enc-split` / `--no-enc-split` | off | (cần `--link`) xử lý riêng lúc 2 đồng đội gặp nhau (xem [Cầu thủ ở xa](#cầu-thủ-ở-xa)) |
| `--link-solver` | `global` | (cần `--link`) `global`: ghép Hungarian tối ưu toàn cục; `greedy`: tham lam (bản cũ) |
| `--reid` / `--no-reid` | off | (cần `--link`) ngoại hình OSNet phân định cặp nối trong đám đông (xem [Cầu thủ ở xa](#cầu-thủ-ở-xa)) |
| `--str-model` | **`parseq_ft_v3.ckpt`** (từ 2026-12-12) | checkpoint PARSeq. `parseq_ft_v3.ckpt` = fine-tune trên crop của chính pipeline từ GSR train + SN-Jersey + 269 trận SoccerNet-v3 (2026-12-12): GSR cầu thủ sai 190 -> 77 (kết hợp `--roster`: 69), video1 track đúng 23 -> 34. `parseq_ft_v1.ckpt` = bản cũ không có SN-v3 (190 -> 175). Train lại: `tools/train/parseq_sn3.py` + `tools/train/parseq_train.py` (`experiments/parseq_ft_2026-12-11`). File tự train, không có link tải: trên Kaggle cần upload lên Kaggle Dataset (`MODELS_DIR`); thiếu file thì run.py dùng checkpoint gốc (`config.STR_BASE_FILE`) và in cảnh báo |
| `--roster` | — | file JSON danh sách số áo 2 đội `{"teams": [{"name": ..., "numbers": [...]}, {...}]}`: lần đọc ra số không có trong danh sách của đội bị bỏ trước khi bỏ phiếu; đội pipeline tự ghép với đội trong file theo lần đọc. GSR: precision 78.6 -> 83%, cầu thủ sai 190 -> 159 (`experiments/roster_2026-12-11`) |
| `--detect-ball` | bật | lấy bóng từ chính lượt detect (class `ball` của `--det-model`, không chạy thêm model; bỏ box rộng > 5% ảnh để chặn logo tròn lúc chuyển cảnh). Frame không detect (`--phi`) được nội suy khi vẽ. Ghi `ball.csv` (chỉ frame detect được). `--no-detect-ball` để tắt |
| `--labels` | `number` | nhãn trên video: `number` = chỉ `#số` (box chưa có số không ghi chữ); `full` = thêm đội A/B, id track, GK, ref (để debug) |
| `--gallery` / `--no-gallery` | off | Tầng 3: tracklet chưa đọc được số nhận số của đồng đội đã biết số **trong cùng shot** nhờ phân cụm ngoại hình (SoccerNet-ReID); `number_source` = `gallery`. Không dùng cùng `--minimap --link` (xem [Cầu thủ ở xa](#cầu-thủ-ở-xa)) |
| `--gallery-theta` | 0.1 | ngưỡng gộp của `--gallery` (khoảng cách cosine); nhỏ hơn = gán ít hơn nhưng đúng hơn |
| `--reid-memory` / `--no-reid-memory` | off | sửa danh tính bằng ngoại hình (OSNet SoccerNet-ReID) sau bước nối: cắt `player_id` ở chỗ lẫn 2 đồng đội và bỏ phiếu số áo lại, rồi nối thêm **trong cùng shot**, kể cả khi mất dấu hơn 6 giây. Thêm cột `number_guess`, `guess_status`. GSR valid: cầu thủ đúng / sai số 777 / 64 -> 781 / 55, IDF1 77.5 -> 81.6, recall box 60.3 -> 59.1%. Mac: +1.4 ms/frame (cấu hình tăng tốc 10.6 -> 11.9). Cần `--link --img-link --teams` (mặc định bật) và `models/osnet_x1_0_soccernet_reid.pt` |

Với `--torso-mode pose`: nếu `--det-model` không phải model pose (ví dụ `yolo26s-soccer.pt`), pipeline chạy thêm
`--pose-model` (mặc định `yolo26n-pose.pt`) để lấy keypoints rồi ghép với bbox theo IoU.

## Chia đội

Không cần model hay train. Chạy mặc định, tắt bằng `--no-teams`. Tham số `TEAM_*` nằm trong `config.py`.

1. Mỗi `--stride` frame, với mỗi cầu thủ cao từ 30 px: lấy vùng thân áo (`TEAM_BBOX_RATIO`) rồi tính histogram
   HSV 21 chiều (18 bin hue cho pixel có màu, 3 bin đen/xám/trắng), bỏ pixel cỏ.
2. Hết video: KMeans 2 cụm trên mẫu của mọi track `player` (tối đa 30 mẫu/track). Đội A là cụm đông hơn.
3. Gán đội **cho từng mẫu**: mẫu xa cả 2 tâm cụm (median + 4·MAD) bị coi là màu lạ, ví dụ trọng tài bị detect
   thành player. Sau đó làm mượt trong track (đa số ±4 mẫu). Mỗi frame lấy nhãn của mẫu gần nhất.
   Gán theo frame vì ByteTrack hay **đổi ID** giữa 2 cầu thủ khác đội khi họ chạm nhau. `team_switches` trong
   `tracks.json` đếm số lần như vậy.
4. Track mà detector gọi là `goalkeeper` nhưng áo khớp màu một đội (≥ 70% mẫu) thực ra là cầu thủ bị nhận nhầm
   class: đổi role thành `player` và gán đội theo màu.

Video: bbox và chấm minimap tô bằng **màu áo thật** của đội, nhãn `A #10` / `B id42`. Thủ môn thật hiện `GK` màu vàng.

Trên `liver-mu` (clip 1500 frame, Liverpool đỏ / MU trắng): 2 cụm "đỏ + cam" / "trắng + xám". 94% detection
cầu thủ có đội. Các track bị đổi ID (trắng → đỏ giữa chừng) được tách đúng theo frame.

Giới hạn:
- **Thủ môn thật không có đội** (`team = -1`). Đã thử gán theo vị trí (cầu thủ sâu nhất, trọng tâm đội, số
  cầu thủ gần khung thành) nhưng đều sai khi một đội tấn công liên tục trong clip.
- Hai đội mặc áo gần màu nhau (ví dụ đỏ và cam, xanh đậm và đen) thì histogram dễ lẫn. Khi đó cần embedding
  (SigLIP/CLIP).
- Áo xanh lá: pixel cỏ bị bỏ, nên chỉ nhận được nếu hơn 70% crop là màu xanh lá.
- Hai cầu thủ chồng nhau: crop thân áo lẫn màu của người phía sau.

## Minimap 2D

Đặt từng cầu thủ thấy trong frame vào đúng vị trí (mét) trên sân, vẽ minimap ở góc video, số áo trong chấm.
Video broadcast là **1 feed nhiều góc máy** (wide, close-up, replay, chuyển cảnh) nên phép chiếu được tính lại
**mỗi frame** và reset ở mỗi lần cắt cảnh:

```
frame ─► phát hiện cắt cảnh (histogram HSV) ── cut? ─► reset tracker + reset phép chiếu
      ─► calibration (mặc định YOLO-pose 32 điểm mốc, mỗi 5 frame) ─► homography ảnh → sân (RANSAC)
      ─► kiểm tra: lỗi reprojection, vùng sân nhìn thấy hợp lý, không nhảy so với dự đoán
      ─► frame xen giữa / thiếu điểm mốc ─► nối H bằng optical flow (chuyển động camera, tối đa ~2 s)
      ─► hết video: frame vẫn thiếu H trong shot ─► lan NGƯỢC từ lần đo tốt kế tiếp qua chuyển động camera
      ─► chân cầu thủ (đáy-giữa bbox) × H ─► (x, y) mét ─► làm mượt theo track ─► minimap + positions.csv
```

Hai backend calibration (`--calib`):

| | `yolo` (mặc định từ 2026-12-14) | `pnlcalib` |
|---|---|---|
| Model | yolo26s-pose 32 điểm mốc, tự train trên SN-Calibration + GSR train ([hướng dẫn](docs/train_pitch_pose.md)) + homography RANSAC | [PnLCalib](https://github.com/mguti97/PnLCalib): 2 HRNet-w48, 57 điểm mốc + 23 vạch có tên, train SoccerNet |
| GSR valid (852 frame) | có H 93.1%, sai số trung vị **0.57 m** (p90 1.35 m), `yolo26s-pitch-ft30.pt` từ 2026-12-17 (bản cũ 0.70 m) | có H 95.4%, **0.57 m** (p90 1.4 m) |
| Điểm yếu | camera cáp bay thấp ở góc sân (vẽ vòng cấm sai, ft30 sai nhiều hơn bản cũ); khung giữa sân chỉ thấy vạch giữa | chậm |
| Tốc độ | 39 ms/lần trên M1, đo mỗi 5 frame -> minimap gần như không làm chậm pipeline | ~0.8 s/lần trên M1 (MPS); nhanh hơn nhiều trên T4 (fp16) -> đo mỗi 10 frame |
| Weights | `yolo26s-pitch-ft30.pt` (27 MB, **không có URL**: copy tay vào `models/`; thiếu thì dùng bản cũ `yolo26s-pitch.pt`, rồi `pnlcalib`) | `pnlcalib_MV_kp.pth` + `pnlcalib_MV_lines.pth` (~265 MB mỗi file, GitHub release, `download_models.py`) |

Model Roboflow cũ (`--calib roboflow` trước 12-14, YOLOv8x-pose của roboflow/sports) sai 5.6 m trên GSR (nhầm vạch 16.5 m +
cung phạt đền thành vạch giữa sân + vòng tròn giữa) nên đã thay; `--calib roboflow` giờ là tên cũ của `yolo`.
Chi tiết: `experiments/pitch_yolo26s_2026-12-14/RESULTS.md`.

```bash
MINIMAP=1 MAX_FRAMES=1500 bash scripts/run_best.sh match.mp4 outputs/minimap --pitch-debug   # kiểm tra trước
MINIMAP=1 bash scripts/run_best.sh match.mp4 outputs/minimap --minimap-video
```

| Flag | Mặc định | Ý nghĩa |
|---|---|---|
| `--minimap` | off | bật minimap |
| `--calib` | `yolo` | `yolo` hoặc `pnlcalib` (xem bảng trên) |
| `--pnl-refine` | off | PnLCalib: tinh chỉnh homography theo vạch sân (chậm hơn một chút) |
| `--pitch-every N` | 5 (yolo) / 10 (pnlcalib) | chạy calibration mỗi N frame, giữa các lần nối bằng optical flow |
| `--async-calib` | off | chạy calibration trên luồng riêng (kết quả giống hệt tuần tự) |
| `--pitch-model` / `--pitch-imgsz` | `models/yolo26s-pitch-ft30.pt` / 960 | chỉ cho `yolo` |
| `--pitch-size L W` | `105 68` | chỉ cho `yolo`; PnLCalib dùng sân 105 x 68 cố định |
| `--pitch-kpt-conf` | 0.3 | chỉ cho `yolo`: ngưỡng confidence điểm mốc |
| `--pitch-debug` | off | vẽ vạch sân chiếu ngược + điểm mốc lên video: vạch tím phải trùng vạch thật |
| `--reset-on-cut` | bật khi `--minimap` | reset tracker ở cắt cảnh (ID không bị kéo sang góc máy khác). `--no-reset-on-cut` để tắt |
| `--minimap-video` | off | xuất thêm `<tên>_minimap.mp4` chỉ có minimap |
| `--minimap-pos` | `bottom-right` | vị trí minimap: `bottom-left/center/right`, `top-left/center/right` |

Trên minimap: chấm tô màu áo của đội (xem [Chia đội](#chia-đội)), có số nếu đã nhận ra số áo. Cầu thủ chưa rõ đội:
trắng nếu có số, xám nếu chưa. Thủ môn màu vàng, trọng tài màu đen.
Vùng xanh nhạt là phần sân camera đang nhìn thấy. Frame không phải cảnh sân (close-up, khán đài, replay logo) -> minimap mờ đi, giữ vị
trí cuối tối đa 3 s, ghi "no pitch view". Một cầu thủ ra khỏi khung hình thì biến khỏi minimap (chỉ vẽ ai đang thấy).

Hệ toạ độ: (0, 0) = góc sân trên-trái của minimap, x theo chiều dài (0..L), y theo chiều rộng (0..W); cạnh dưới
minimap là đường biên phía camera chính (cả 2 backend cùng quy ước).

Giới hạn:
- Chưa vẽ bóng lên minimap (detector có class `ball` nhưng pipeline chưa dùng).
- Cảnh chỉ thấy vạch biên + cỏ (giữa sân, camera zoom) có ít điểm mốc -> sau ~2 s optical flow thì mất phép chiếu.
  Sau cả video, đoạn thiếu H trong shot được lan ngược từ lần đo tốt kế tiếp (`h_status = fill`). Trên `clip_3400`:
  +2.0% frame, cầu thủ chiếu lên sân được 91.2% -> 94.1% (ví dụ frame 777–798: 1 lần đo lệch làm mất H 22 frame
  giữa cảnh rộng). Ở chỗ chuỗi lan xuôi gặp chuỗi lan ngược, chấm có thể nhảy vài mét nếu 2 lần đo lệch nhau
  (frame 777: 4.7 m); bước nhảy này trước đây vẫn có, chỉ bị che bởi khoảng trống.
- Homography coi sân là mặt phẳng và bỏ qua méo ống kính: ở mép khung hình góc rộng có thể lệch 1–2 m.
- Trong 1 shot, H mới lệch > 5 m so với dự đoán (thường do model nhầm khung thành trái/phải) bị loại và optical flow
  nối qua; chỉ chuyển khi các lần đo trong `PITCH_SWITCH_AFTER` (12) frame liên tiếp cùng chỉ về vị trí mới.
  Nếu ngay đầu shot model đã sai thì phải chờ tới khi nó tự đúng lại.
- Góc máy lạ (tactical cam, sau khung thành) có thể không nhận ra.

## Định danh cầu thủ trên minimap

Track id của ByteTrack sống rất ngắn: trên `clip_3400`, một nửa số track kéo dài chưa tới 1 s, vì bị che khuất, cắt
cảnh hoặc đổi ID. Số áo đọc được ở một track vì vậy bị mất khi cầu thủ sang track mới. `--link` (mặc định bật cùng
`--minimap`, code trong `pipeline/players/identity.py`, tham số `LINK_*` trong `config.py`) giải quyết bằng cách:

1. **Ghi nhớ khi nhìn rõ**: đoạn track nào đọc được số áo (bỏ phiếu như bình thường) thì gắn số đó.
   Track bị cắt thành nhiều đoạn ở chỗ đội đổi giữa chừng (ByteTrack đổi ID giữa 2 cầu thủ khác đội).
2. **Nối lại khi mất dấu**, dựa trên vị trí (mét) trên minimap. Đoạn A kết thúc, đoạn B cùng đội bắt đầu trong
   vòng 3 s:
   - vị trí dự đoán = cuối A + **vận tốc** A × khoảng trống (ngoại suy tối đa 1 s);
   - cho phép lệch 2 m + 3 m mỗi giây mất dấu (tối đa 10 m);
   - chi phí cộng thêm nếu **hướng chạy** của A và B lệch nhau, hoặc vận tốc đổi đột ngột;
   - **không nối** nếu: có cầu thủ cùng đội khác cũng đứng gần vị trí dự đoán (đám đông), chi phí quá cao
     (`LINK_ACCEPT`), cặp mập mờ, hoặc hai bên đã đọc được số khác nhau;
   - **ghép toàn cục** (`--link-solver global`, mặc định): chọn tập cặp nối có tổng chi phí tốt nhất (Hungarian
     trên từng cụm ứng viên) thay vì lấy cặp rẻ nhất trước. Cặp mập mờ = bỏ nó đi thì phương án tốt nhất còn lại
     chỉ kém hơn < `LINK_AMBIGUITY`; khác bản tham lam ở chỗ có tính tới việc ứng viên thứ hai đã thuộc về đoạn khác.
3. **Định danh = (đội, số áo)**, ví dụ `A26`, `B10`. Số áo đọc ở một đoạn được truyền sang mọi đoạn trong chuỗi.
   Một cầu thủ không thể ở hai nơi cùng lúc: nếu hai chuỗi cùng `A27` xuất hiện trong cùng frame, chuỗi ít phiếu
   hơn bị bỏ số (thường do PARSeq đọc nhầm).

Video: `A #26` là số tự đọc được ở đoạn đó, `A #26*` là số có được nhờ nối, `A #26?` là số chỉ có nhờ nối qua một
lần gặp đồng đội không phân định được (có thể nhầm người). Minimap ghi số trong chấm cho cả ba.

Ràng buộc cứng khi nối: hai chuỗi từng có mặt trong **cùng một frame** là hai người khác nhau, không bao giờ nối.

Trên `clip_3400` (1500 frame, 18 shot), tracker cũ: 284 đoạn, 52 lần nối, 155 cặp bị bỏ vì đám đông. 19 cầu thủ
có số. Không có `player_id` nào xuất hiện hai lần trong cùng một frame. Detection có số áo: 38.6% tự đọc + 5.1% nhờ
nối. Với tracker mặc định mới (`bytetrack_soccer.yaml`): 246 đoạn, 45 lần nối, 110 cặp bỏ vì đám đông, 40.6% + 5.3%.
Trước đây con số là 44% theo cả track, nhưng gồm cả các đoạn bị gán sai số sau khi ByteTrack đổi ID.
Ghép toàn cục + lấp phép chiếu: 246 đoạn, 47 lần nối, 96 cặp bỏ vì đám đông, 40.6% + 5.2%.

Chất lượng nối đo bằng `tools/offline/link_bench.py`: cắt nhân tạo các track dài (518 chỗ đứt có đáp án, 5 seed), ẩn số
áo, đếm số chỗ được nối lại đúng / nối sai:

| Cấu hình | Nối lại đúng | Nối sai | Độ chính xác | Dữ liệu thật: số áo nhờ nối |
|---|---|---|---|---|
| tham lam, ambiguity 0.15, crowd 1.0 (cũ) | 56% | 48 | 85.8% | 5.3% |
| **toàn cục, accept 1.2, ambiguity 0.3, crowd 0.5** (mặc định) | 72% | 37 | 91.0% | 5.2% |
| toàn cục, accept 1.0, ambiguity 0.3, crowd 0.5 | 70% | 26 | 93.3% | 4.1% |

Chỗ đứt thật hay xảy ra lúc bị che khuất nên khó hơn chỗ cắt nhân tạo: bảng này dùng để so sánh các cấu hình.

Giới hạn:
- Chỉ nối được khi có phép chiếu. Cảnh close-up, replay và khán đài (khoảng 40% frame của clip) làm đứt chuỗi.
- Ở đám đông (phạt góc, tranh chấp trong vòng cấm), cách nối này chủ động không nối. Re-ID ngoại hình chung
  (OSNet, `--reid`) đã thử và không đủ (xem [Cầu thủ ở xa](#cầu-thủ-ở-xa)); cần model re-ID train riêng cho bóng đá.
- Số áo sai từ PARSeq (ví dụ 18 → 28, 11 → 10) vẫn lan ra cả chuỗi. Bước "không ở hai nơi cùng lúc" chỉ bắt được
  khi hai người cùng số xuất hiện cùng lúc.

## Cầu thủ ở xa

Nguyên tắc: **đọc số khi gần, giữ danh tính bằng chuyển động khi xa, lan số áo cả tiến lẫn lùi** (offline,
union-find trong `identity.py`). Đo bằng `tools/compare/far_report.py`, thử tham số định danh bằng `tools/offline/relink.py`:

```bash
python tools/compare/far_report.py outputs/minimap/match                          # A-E: chỉ đọc CSV
python tools/compare/far_report.py outputs/minimap/match --video match.mp4        # + F: recall cầu thủ nhỏ (full vs tile)
python tools/offline/relink.py outputs/minimap/match --set LINK_AMBIGUITY=0.2     # chạy lại định danh, không cần GPU
```

`far_report` in theo nhóm chiều cao box: số lần track đứt giữa shot / 1000 detection, độ phủ số áo
(`read` / `linked` / `uncertain`), số lần 2 đồng đội gặp nhau (< 1.5 m) và bao nhiêu lần có track đứt ngay sau đó,
track đọc ra 2 số áo ở 2 quãng tách biệt (dấu hiệu hoán ID), và recall cầu thủ nhỏ.

Kết quả trên `clip_3400` (1500 frame, 720p), từ đó chọn mặc định:

| Thay đổi | Kết quả | Mặc định |
|---|---|---|
| Detector `conf` 0.3 → 0.1, tracker `bytetrack_soccer.yaml` | Với conf 0.3 bước ghép thứ 2 của BYTE (box 0.1–0.3 giữ track cũ) không bao giờ nhận được box nào. Sửa: đứt track giữa shot 10.5 → 7.5 / 1000 detection (−29%), "gặp nhau rồi đứt" 58% → 39%, số áo phủ 43.9% → 45.8% | **bật** |
| BoT-SORT + bù chuyển động camera (`botsort_soccer.yaml`) | Đứt track như trên (7.5), số áo phủ 38.1%, tracker chậm ~3 lần | tắt |
| Cannot-link: 2 chuỗi có mặt trong cùng 1 frame không được nối | Chặn được lần nối sai (2 cầu thủ áo trắng đứng cạnh nhau); trên dữ liệu không có `--enc-split` thì chưa gặp ca nào | **luôn bật** |
| `--enc-split`: cắt track lúc 2 đồng đội gặp nhau, phân định lại bằng chuyển động | Xem lại trên video: 2/2 lần "chuyển động nói đã hoán ID" đều sai (2 người chồng nhau chỉ cách ~0.5 m trên sân, trong nhiễu phép chiếu) -> chuyển sang tin tracker; khi đó không thêm được lần nối đúng nào, độ phủ −1.8 điểm | tắt |
| `--tile`: detect thêm trên tile vùng xa | 80 frame rải khắp `video1.mp4`: full frame (imgsz 1280) thấy 97 cầu thủ < 45 px, tile thêm 0 | tắt |
| Ghép toàn cục (Hungarian) thay tham lam | Benchmark cắt track: nối lại đúng 56% -> 72%, nối sai 48 -> 37; dữ liệu thật giữ 5.2% số áo nhờ nối | **bật** |
| Lan ngược phép chiếu (`fill`) | +2.0% frame có H, cầu thủ chiếu lên sân 91.2% -> 94.1% | **luôn bật** |
| `--roster` (2026-12-11): bỏ lần đọc ra số không có trong danh sách số áo của đội | GSR valid (danh sách mô phỏng từ GT): 98% lần đọc bị bỏ là đọc sai thật; ghép đội tự động đúng 58/58 clip. Danh sách cầu thủ ra sân cả trận: precision 78.6 -> 83.1%, cầu thủ đúng / sai 623 / 190 -> 642 / 159; theo hiệp: 85.2%, 654 / 144; danh sách đăng ký 23 số: ~82.7%, ~640 / ~162. Danh sách 1..26 cho cả 2 đội (kiểu giải quốc tế) hỏng trên dữ liệu CLB. `experiments/roster_2026-12-11/RESULTS.md` | cần file danh sách |
| `--gallery` (2026-12-11): tracklet chưa có số -> phân cụm ngoại hình (SoccerNet-ReID) cùng các tracklet đã có số trong cùng (shot, đội); cannot-link, 2 số khác nhau không chung cụm | GSR valid (nhãn thật, `run.py --gallery`), θ 0.1: P/R box 78.8 / 38.6 -> 78.4 / 42.3%, cầu thủ xa < 80 px recall 18.1 -> 22.1% (precision giữ 76%), phần số thêm đúng 74.6%; θ 0.15: R 45.7%, xa 26.0%, phần thêm đúng 69%. Số cầu thủ gọi đúng tên không đổi. So khớp gallery (khoá gần nhất) kém hơn nhiều vì 54% tracklet chưa có số là cầu thủ chưa từng đọc được số. Qua cắt cảnh chỉ đúng 55–58% -> giới hạn trong shot. Mac: embed ~11–17% thời gian (3000 frame broadcast 33.0 -> 27.5 fps). `experiments/gallery_2026-12-11/RESULTS.md` | tắt |
| `--reid`: OSNet-AIN (MSMT17) phân định cặp bị luật đám đông chặn | Mô phỏng đứt track: trong đám đông ngoại hình chọn đúng 62% (vị trí: 39%), chỉ quyết khi chênh rõ thì ~79% nhưng chỉ quyết được 12–21% ca; LDA học theo video không giúp. Benchmark: +5 nối đúng / +3 nối sai; chạy thật: nối thêm 1 lần; chậm thêm ~8% thời gian (5 ms/crop trên M1). Đồng đội mặc áo giống hệt, 720p không đủ chi tiết | tắt |

Chưa làm: tracker trong hệ toạ độ sân (Kalman theo mét). Sau các thay đổi trên, 65 lần track đứt giữa shot chưa
nối được, linker bỏ 110 cặp vì có đồng đội đứng gần: đúng những ca vị trí + vận tốc không phân biệt được, nên một
tracker cũng chỉ dùng vị trí + vận tốc sẽ không giải quyết được. Cần thêm tín hiệu khác (số áo đọc được nhiều hơn,
hoặc re-ID ngoại hình cho khoảng trống ngắn — OSNet chung đã thử, không đủ; cần model train trên cầu thủ, ví dụ
SoccerNet Re-ID).

Video độ phân giải cao hơn (1080p, camera rộng hơn) có thể cho kết quả khác: chạy `far_report --video` trước khi
quyết định bật `--tile`.

## Đánh giá số áo bằng nhãn thật
Độ phủ (bao nhiêu % detection có số) không cho biết số đó đúng hay sai. Gán nhãn tay một tập track rồi chấm:
```bash
# 1) chọn 100 track từ 1 lần chạy tham chiếu (40% đã có số, 40% box to nhưng chưa có số, 20% ngẫu nhiên), cắt 8 crop/track
python tools/score/label_jerseys.py prepare outputs/video1_hybrid/video1 --video ../video1.mp4 --out eval/video1
# 2) gán nhãn ở http://localhost:8765 (gõ số + Enter; U = không xác định; N = không phải cầu thủ;
#    bấm crop = người khác). Nhãn lưu ngay vào eval/video1/labels.json, có thể dừng và gán tiếp sau
python tools/score/label_jerseys.py serve eval/video1
# 3) chấm nhiều lần chạy cùng lúc (box ghép với track tham chiếu theo IoU cùng frame)
python tools/score/score_jerseys.py eval/video1 outputs/video1_old/video1 outputs/video1_best/video1 outputs/video1_hybrid/video1
```
Kết quả hiện có trên `eval/video1` (45 track có số, detect mọi frame):

| Cấu hình | Precision | Recall | Track đúng / sai / không số |
|---|---|---|---|
| best.pt + legibility + PARSeq, torso hybrid (mặc định đến 13/12) | 63.8% | 56.5% | 24 / 12 / 9 |
| detect1280 + legibility + PARSeq | 63.2% | 54.1% | 24 / 12 / 9 |
| detect1280 + jersey320 (`--reader yolo`) | 46.1% | 40.9% | 17 / 21 / 7 |

Trang gán nhãn không hiện số pipeline đọc ra, để người gán không bị dẫn dắt. Tập track chọn từ một lần chạy, nên
nhóm "box to chưa có số" đo bỏ sót của lần chạy đó; các lần chạy khác được chấm trên cùng các box.

## Output (`outputs/<tên video>/`)
- `<tên>_jersey.mp4`: bbox màu đội kèm `#số` (`*` sau số = số có nhờ nối, `?` = không chắc, `~` = nhờ `--gallery`);
  box chưa có số không ghi chữ. Track chưa rõ đội: xanh nếu có số, xám nếu chưa. Thủ môn: box vàng. Bóng: vòng vàng
  (`--detect-ball`). `--labels full`: nhãn cũ `A #số` / `B idN` / `GK` / `ref`. Thêm minimap nếu bật `--minimap`.
  Không có ffmpeg thì video ghi bằng mp4v (nặng, nhiều trình phát không mở được); trên Mac đổi sang H.264 bằng
  `avconvert --source X --output Y --preset Preset1280x720`.
- `ball.csv` (`--detect-ball`): `frame, cx, cy, w, conf, holder_track`, chỉ các frame detect thấy bóng.
- `tracks.json`: mỗi track gồm `role`, `team` (đội chiếm đa số, 0 = A | 1 = B | -1), `team_conf`, `team_switches`,
  `jersey_number` (-1 nếu không đọc được), `votes`, `attempts`, `legible`, `str_reads`. Thêm `shots`, `teams`
  (màu BGR và màu chủ đạo của mỗi đội), và thống kê `minimap` nếu bật `--minimap`. Với `--link`: mỗi track có thêm
  `player_ids`; thêm `players` (mỗi cầu thủ: đội, số, các track, số frame) và thống kê `link`. Với `--gallery`:
  `gallery` = tham số + danh sách gán (`track, first_frame, last_frame, number, dist, shot, team`); `dist` < θ' cho
  biết kết quả ở ngưỡng θ' thấp hơn (`tools/offline/gallery_bench.py retheta`).
- `reads.csv`: mọi lần đọc số (PARSeq, hoặc detector chữ số với `--reader yolo`): `frame, track_id, label, prob`.
  Với `--roster`: chỉ các lần đọc được giữ; lần bị loại ở `reads_dropped.csv`, và `tracks.json` có `roster`
  (tên đội ứng với đội 0/1, số lần đọc giữ/bỏ).
- `detections.csv`: `frame, track_id, x1, y1, x2, y2, det_conf, jersey_number, number_source, player_id, class, team,
  shot_id, x_m, y_m, h_status` (với `--reid-memory` thêm `number_guess, guess_status` = số suy ra nhờ nối: `confirmed` |
  `pooled` | `inferred` | `unsure`, chỉ nên hiển thị như phỏng đoán). `team`, `jersey_number` và `player_id` tính theo frame. `number_source` = `read`
  (đoạn này có đọc ra số đó) | `linked` (nhờ nối) | `uncertain` (chỉ nhờ nối qua lần gặp đồng đội không phân định
  được, hoặc nhờ `--reid`) | `gallery` (`--gallery`: nhờ ngoại hình trong shot, độ tin thấp hơn `read`) | rỗng. `x_m, y_m` là giá trị thô, chưa làm mượt. `h_status` = `kp` | `flow` | `fill`
  (lan ngược sau cả video) | `none`.
- `positions.csv` (`--minimap`): `frame, track_id, player_id, role, team, jersey_number, number_source, shot_id,
  h_status, x_m, y_m`, đã làm mượt
- `timing.json`: thời gian suy luận từng bước (decode, detect+track, legibility, pose, crop, PARSeq, vote, render)

## Cấu trúc
```
run.py                  # entry point: analyse (pass 1) + render (pass 2)
scripts/                # setup.sh, run_best.sh (mặc định), diagnose.sh
tools/
  score/                        # chấm với nhãn thật
    gsr_eval.py                 # số áo trên SoccerNet GSR: precision / recall, cầu thủ đúng / sai / trống
    gsr_track_eval.py           # giữ danh tính trên GSR: IDF1, số lần đổi ID, số mảnh
    gsr_calib_eval.py           # sai số calibration (mét) trên GSR
    gsr_minimap_eval.py         # sai lệch vị trí minimap trên mọi frame GSR
    label_jerseys.py/.html      # trang gán nhãn số áo thật (prepare + serve, http://localhost:8765) -> eval/<video>/labels.json
    score_jerseys.py            # chấm số áo của nhiều lần chạy so với nhãn: precision / recall, theo cỡ box, lỗi sai nặng nhất
  compare/                      # đo tốc độ, so cấu hình / model, chẩn đoán
    benchmark.py                # đo TỐC ĐỘ toàn pipeline trên các đoạn video ngắn (không đo độ đúng)
    async_calib_bench.py        # --async-calib so với chạy tuần tự
    det_compare.py              # so 2+ detector trên 1 video (chỉ detect): số box, cỡ box, mức khớp, video cạnh nhau
    det_every_eval.py           # --phi N so với detect mọi frame
    pitch_every_eval.py         # vị trí trên sân khi đổi --pitch-every
    calib_compare.py            # so nhiều backend calibration trên các frame mẫu
    far_report.py               # đo tracking/định danh theo kích thước box, lần gặp đồng đội, recall box nhỏ (tile)
    diagnose.py                 # chẩn đoán từng bước đọc số trên mọi cầu thủ
  offline/                      # chạy lại / thử luật từ CSV có sẵn, không chạy lại video
    relink.py                   # chạy lại bước định danh (không GPU) để thử tham số
    resplit.py, resplit_all.sh  # gán lại số áo theo đoạn track
    camera_motion.py            # tính lại chuyển động camera cho lần chạy cũ
    vote_bench.py               # bỏ phiếu số áo lại với luật khác
    link_bench.py               # benchmark bước nối có đáp án: cắt nhân tạo track dài, đếm nối lại đúng / sai
    reid_bench.py               # so model re-ID cho bước nối
    roster_bench.py             # ràng buộc đội hình
    gallery_bench.py            # Tầng 3 (--gallery)
    outlier_bench.py            # lọc outlier bằng re-ID trong track trước khi bỏ phiếu (+ trần theo GT của GSR)
    switch_bench.py             # hoán ID giữa 2 cầu thủ cùng đội
    break_pairs.py              # chỗ đứt của track đã có số: chọn cặp, gán nhãn, chấm bộ nối
  xcut/                         # nối danh tính qua cắt cảnh
    xcut_pairs.py               # tạo tập cặp track đánh giá
    xcut_probe.py               # re-ID nhận đúng bao nhiêu trên tập cặp
    xcut_link_eval.py           # chấm các lần nối qua cắt cảnh
    xcut_review.py              # ảnh kiểm tra bằng mắt
    replay_flags.py             # đánh dấu frame replay
  train/                        # tải dữ liệu, tạo tập train, train model
    download_dataset.py         # tải SoccerNet-v3 gốc (~60 GB) -> dataset/
    build_det_dataset.py        # SoccerNet-v3 -> bộ detect YOLO 10k ảnh (snv3-detect) + meta số áo
    parseq_data.py              # crop thân áo có nhãn từ GSR
    parseq_sn3.py               # crop thân áo có nhãn từ SoccerNet-v3
    parseq_snjersey.py          # crop thân áo có nhãn từ SoccerNet Jersey 2023
    parseq_train.py             # fine-tune PARSeq
    parseq_eval.py              # đọc lại crop đã lưu bằng 1 checkpoint PARSeq
    pitch_pose_data.py          # nhãn vạch sân -> dataset YOLO-pose 32 điểm
    train_leg_head.py           # train đầu chấm độ rõ số cho --leg-head
eval/                   # tập đánh giá: manifest.json (track đã chọn), crops/, labels.json
trackers/               # cấu hình tracker (bytetrack_soccer.yaml mặc định, botsort_soccer.yaml thêm GMC)
detect1280.pt           # detector mặc định, YOLO26n train trên snv3-detect (5 class, có ball, staff), xem "Detector & dataset"
best.pt                 # detector trước đây (0 ball, 1 goalkeeper, 2 player, 3 referee)
jersey320.pt            # detector chữ số cho --reader yolo
config.py               # đường dẫn weights, ngưỡng mặc định
download_models.py      # tải weights legibility + PARSeq từ Google Drive
benchmark-pipeline.ipynb  # notebook Kaggle: chạy pipeline + các cell đo tốc độ trên GPU
pipeline/
  common/               # phần dùng chung: thiết bị, đo thời gian, luồng phụ, chuyển động camera, cắt cảnh
    device.py           # chọn cuda / mps / cpu
    profiler.py         # đo thời gian từng bước -> timing.json
    async_ocr.py        # luồng riêng cho OCR (--async-ocr) và calibration (--async-calib)
    camera.py           # chuyển động camera giữa 2 frame, toạ độ ảnh đã bù camera (nối track khi không có minimap)
    shots.py            # phát hiện cắt cảnh
  detect/               # phát hiện cầu thủ và bóng: detect theo batch, theo tile, bỏ box trùng
    batch_detect.py     # --det-batch: detect keyframe theo batch trên luồng riêng
    dedup.py            # bỏ box trùng khác class (cùng người bị gán player + goalkeeper) trước tracker
    tiling.py           # detect trên tile (cầu thủ nhỏ) + gọi tracker trực tiếp với detection đã gộp
    ball.py             # detect bóng cho --ball (nối định danh qua cắt cảnh bằng người giữ bóng, mặc định tắt)
  track/                # bám vết: dời box giữa các frame detect, phần bổ sung cho BoT-SORT
    propagate.py        # --phi: dời box theo optical flow ở frame không detect, đưa vào tracker (flow-track)
    tracker_gmc.py      # BoT-SORT dùng chuyển động camera do pipeline tính sẵn (tracker mặc định)
    tracker_reid.py     # BoT-SORT + OSNet (trackers/botsort_snreid_soccer.yaml)
  jersey/               # đọc số áo: lọc độ rõ, cắt thân áo, đọc số, bỏ phiếu theo track
    legibility.py       # ResNet34 legibility classifier
    leg_head.py         # --leg-head: đầu nhỏ trên đặc trưng của detector, lọc bớt crop trước ResNet34
    torso.py            # crop thân áo: theo keypoints COCO hoặc theo tỉ lệ bbox
    str_recognizer.py   # PARSeq loader + inference
    digit_reader.py     # --reader yolo: detector chữ số (jersey320) trên crop toàn thân -> số áo
    aggregator.py       # bỏ phiếu số áo theo track
    roster.py           # ràng buộc đội hình (--roster): đọc file danh sách số, tự ghép đội, lọc lần đọc ngoài danh sách
  players/              # danh tính cầu thủ: chia đội, ngoại hình, nối và cắt track
    team.py             # chia đội: histogram màu áo + KMeans, nhãn đội theo frame
    reid.py             # OSNet-AIN (rút gọn từ torchreid, MIT) -> embedding ngoại hình cho --reid / --gallery
    identity.py         # nối track thành cầu thủ theo vị trí/vận tốc/hướng trên minimap (Hungarian), truyền số áo
    swap_cut.py         # --reid-memory, bước 1: cắt player_id ở chỗ lẫn 2 đồng đội, bỏ phiếu số áo lại
    reid_memory.py/.json  # --reid-memory, bước 2: nối thêm trong shot bằng chuyển động + OSNet; hệ số cả 2 bước, học từ GSR train
    gallery.py          # Tầng 3 (--gallery): phân cụm ngoại hình có ràng buộc trong từng shot -> số cho tracklet chưa đọc được
  field/                # sân bóng: hiệu chỉnh camera sang toạ độ sân, minimap
    pitch.py            # 32 điểm mốc sân -> homography ảnh->sân, kiểm tra, optical flow, lan ngược lấp khoảng trống
    calib_pnl.py        # backend PnLCalib (HRNet điểm + vạch) -> homography
    minimap.py          # vẽ minimap, làm mượt vị trí, overlay debug
third_party/parseq/     # code strhub (PARSeq, Apache-2.0), vendor từ jersey-number-pipeline
third_party/pnlcalib/   # PnLCalib, chỉ phần inference (GPL-2.0-or-later)
```

## Giới hạn
- Với detector COCO (`yolo11m-pose.pt`), mọi "person" đều được track: trọng tài, khán giả sát biên. Detector bóng đá
  (`detect1280.pt`, mặc định) chỉ track class player + goalkeeper, tự chọn theo tên.
- Không có bước lọc outlier bằng re-ID như paper gốc: đã thử 2026-12-11 (`tools/offline/outlier_bench.py`,
  `experiments/reid_outlier_2026-12-11`), không cải thiện. Sau khi tách track, chỉ 1.8% lần đọc thuộc người khác và
  ngay cả bộ lọc hoàn hảo cũng không thêm cầu thủ đúng. ByteTrack đổi ID giữa 2 cầu thủ **khác đội** thì được tách ra
  (tách track theo đội / `--link`). Đổi ID giữa 2 cầu thủ **cùng đội** trong một đoạn thì số của track vẫn bị gán cho
  box của người kia (nếu phát hiện được: cầu thủ sai trên GSR giảm 190 -> 146), ReID chung không phân biệt được.
- Số áo cần đủ lớn: góc quay broadcast xa thường chỉ đọc được khi camera zoom gần.
- `yolo26s-soccer` gần như **không detect được cầu thủ ở cảnh cận** (box > ~300px) — đúng lúc số áo rõ nhất.
  Đã xử lý bằng best.pt (train lại có ảnh cận, mặc định từ 2026-11-25).
- PARSeq có xu hướng bịa "10" khi số mờ hoặc crop lẫn logo; legibility giúp chặn phần lớn.

## License
Weights và phương pháp nhận dạng số áo: CC BY-NC 3.0 (của repo gốc), **chỉ dùng phi thương mại**.
PARSeq: Apache-2.0. Ultralytics YOLO: AGPL-3.0. PnLCalib (`third_party/pnlcalib`): code GPL-2.0-or-later, weights
CC BY 4.0. Pitch keypoint model Roboflow `sports`: kiểm tra license của repo đó trước khi dùng ngoài mục đích nghiên cứu.
OSNet (`pipeline/players/reid.py`, chỉ dùng với `--reid`): kiến trúc từ deep-person-reid/torchreid (MIT); weights train trên
MSMT17, bộ dữ liệu chỉ cho phép nghiên cứu.
