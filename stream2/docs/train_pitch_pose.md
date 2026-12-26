# Hướng dẫn train model YOLO-pose điểm mốc sân cho minimap

Mục tiêu: thay model Roboflow `football-pitch-detection.pt` của `--calib roboflow` bằng model tự train trên dữ liệu
calibration SoccerNet.

Vì sao làm:

- Đo trên GSR valid (2026-12-14, `experiments/yolopose_calib_2026-12-14`), model Roboflow sai 5.6 m (trung vị). Lý do:
  nó train trên vài trăm ảnh.
- PnLCalib (mặc định) sai 0.57 m nhưng mất ~0.8 s mỗi lần trên Mac.
- YOLO-pose chỉ mất ~70 ms mỗi lần. Nếu đủ chính xác thì minimap gần như không làm chậm pipeline.

Pipeline không cần sửa gì thêm. Model mới xuất cùng 32 điểm mốc, cùng thứ tự với `PitchConfig.vertices`
(`pipeline/field/pitch.py`), nên dùng thẳng với `--calib roboflow --pitch-model <file>`. Homography RANSAC, optical flow, EMA
và camera gate vẫn như cũ.

## 0. Tổng quan

| Bước | Ở đâu | Thời gian ước tính |
|---|---|---|
| 1. Tải SN-Calibration-2023 (train 2.56 GB, valid 0.5 GB) | Mac hoặc Kaggle | vài phút |
| 2. Chuyển nhãn vạch sân → nhãn YOLO-pose 32 điểm (`tools/train/pitch_pose_data.py`) | Mac (MPS) hoặc Kaggle (GPU) | valid ~20 phút trên Mac có `--pnl-init`; train lâu hơn ~5× |
| 3. Train `yolo26s-pose` imgsz 960 | Kaggle T4 | xem thời gian epoch đầu rồi nhân lên |
| 4. Đánh giá trên GSR valid + đo tốc độ | Mac | ~10 phút |
| 5. Dùng trong pipeline | — | — |

## 1. Tải dữ liệu

SoccerNet calibration 2023 nằm trên Hugging Face, không cần đăng ký. Mỗi ảnh `NNNNN.jpg` đi kèm `NNNNN.json` chứa các
vạch sân, mỗi vạch là chuỗi điểm chuẩn hoá theo kích thước ảnh. Tên vạch giống nhãn "pitch" của GSR.

```bash
cd player-jersey-pipeline
python - <<'EOF'
from huggingface_hub import hf_hub_download
for s in ["train", "valid"]:            # test.zip (0.5 GB) nếu muốn thêm 1 tập kiểm tra
    hf_hub_download("SoccerNet/SN-Calibration-2023", f"{s}.zip", repo_type="dataset", local_dir="data/sn_calib")
EOF
cd data/sn_calib && unzip -q train.zip && unzip -q valid.zip && rm train.zip valid.zip && cd ../..
```

Thêm dữ liệu (tuỳ chọn): GSR train (`dataset/SoccerNetGS/train`, đã có sẵn trên máy) cũng có nhãn vạch sân.
**Không dùng GSR valid để train**, vì nó là tập đánh giá ở bước 4.

## 2. Chuyển nhãn (`tools/train/pitch_pose_data.py`)

```bash
python tools/train/pitch_pose_data.py sncalib data/sn_calib/train --out data/pitch_pose --split train --pnl-init --sheet 16
python tools/train/pitch_pose_data.py sncalib data/sn_calib/valid --out data/pitch_pose --split val   --pnl-init --sheet 16
python tools/train/pitch_pose_data.py gsr dataset/SoccerNetGS/train --every 25 --out data/pitch_pose --split train --pnl-init
```

Công cụ làm gì với mỗi ảnh:

1. **Lấy điểm vạch:** các điểm trên vạch thẳng của mặt sân, cộng 3 đường tròn (vòng giữa sân, 2 cung phạt đền). Bỏ
   khung thành (3D) và các vạch "unknown".
2. **Khởi tạo homography:** ảnh → sân, đơn vị mét, gốc ở góc sân, `y = 0` là "Side line top" (cùng quy ước PnLCalib).
   Khởi tạo bằng giao điểm các cặp vạch. Ảnh có dưới 4 giao điểm (cảnh giữa sân, cận cảnh) thì dùng `--pnl-init`:
   lấy H của PnLCalib làm điểm xuất phát.
3. **Tinh chỉnh bằng least squares:** mọi điểm vạch phải nằm trên vạch, mọi điểm đường tròn phải cách tâm đúng bán
   kính. Bỏ ảnh có sai số trung vị > 0.5 m.
4. **Ghi nhãn:** chiếu 32 điểm mốc ra ảnh. Điểm ngoài ảnh có `v = 0`. Box "pitch" là vùng sân nhìn thấy. Ảnh rộng hơn
   1280 px được thu nhỏ.

Kết quả ghi vào `data/pitch_pose/{images,labels}/{train,val}/`:

- `pitch32.yaml`: dataset cho ultralytics, có `kpt_shape: [32, 3]` và `flip_idx` để lật ảnh ngang (đổi trái ↔ phải).
- `<split>_<nguồn>_stats.csv`: thống kê từng ảnh.
- `<split>_<nguồn>_sheet.jpg`: vạch sân chiếu từ nhãn, để xem bằng mắt.

**Đã kiểm tra (2026-12-14):**

| Tập | Ảnh giữ lại | Sai số khớp vạch (trung vị) | Điểm mốc / ảnh |
|---|---|---|---|
| GSR valid (mỗi 50 frame) | 722 / 870 | 0.06 m | 9.5 |
| SN-Calibration valid, không `--pnl-init` | 2 158 / 3 212 | 0.08 m | 9.2 |
| SN-Calibration valid, `--pnl-init` (→ split `val`) | 2 405 / 3 212 | 0.07 m | 8.8 |
| SN-Calibration train, `--pnl-init` + giao điểm xa (→ `train`) | 12 592 / 16 463 | 0.07 m | 9.0 |
| GSR train mỗi 25 frame, `--pnl-init` (→ `train`) | 1 639 / 1 710 | 0.04 m | 8.6 |

- **Khi không có `--pnl-init`:** 945 ảnh calibration valid bị bỏ vì không khởi tạo được, đa số là cảnh giữa sân. Nên
  luôn bật `--pnl-init`.
- **Kiểm tra độc lập trên GSR valid:** chiếu chân cầu thủ qua homography của nhãn rồi so với vị trí thật (`bbox_pitch`).
  Sai số trung vị 0.41 m, p90 1.13 m, chỉ 13 / 715 frame sai > 3 m. Nhãn chính xác hơn PnLCalib (0.57 m).
- Trên Mac, `--pnl-init` tốn ~0.8 s mỗi ảnh cần khởi tạo (~30% số ảnh). Có GPU CUDA thì nhanh hơn nhiều.

Trước khi train, mở `data/pitch_pose/train_sncalib_sheet.jpg` xem vạch tím có nằm đúng vạch trắng không.

## 3. Train (Kaggle, GPU T4)

**Đã build sẵn (2026-12-14): `data/pitch_pose.zip`** (2.33 GB, nén kiểu store). Gồm train 14 231 ảnh (12 592 SN-Calibration + 1 639 GSR train), val 2 405 ảnh (SN-Calibration valid), `pitch32.yaml`, thống kê và ảnh kiểm tra. Đã train thử 1 epoch trên Mac (`yolo26n-pose`, 10% dữ liệu): ultralytics đọc được dataset. Log ở `experiments/pitch_pose_2026-12-14/`.

Ảnh không khởi tạo được (dưới 4 giao điểm và PnLCalib cũng không ra H) bị bỏ: train 2 907, val ~650. Đa số chỉ thấy 2–3 vạch (cận cảnh), không đủ ràng buộc để tính homography.

1. Nén `data/pitch_pose` (`cd data && zip -r -0 pitch_pose.zip pitch_pose`, ảnh đã là JPEG nên không cần nén thêm) và
   tải lên làm Kaggle Dataset.
2. Notebook Kaggle, bật GPU T4:

```python
!pip -q install -U ultralytics
!cp -r /kaggle/input/<tên-dataset>/pitch_pose /kaggle/working/
# pitch32.yaml không ghi 'path' -> ultralytics lấy thư mục chứa yaml làm gốc, không cần sửa gì

from ultralytics import YOLO
model = YOLO("yolo26s-pose.pt")          # n nhanh hơn, s chính xác hơn; head 32 điểm được tạo lại tự động
model.train(
    data="/kaggle/working/pitch_pose/pitch32.yaml",
    imgsz=960,            # điểm mốc cần độ phân giải: 640 quá thô cho cầu thủ / vạch ở xa
    epochs=100, patience=20,
    batch=16,             # T4 16 GB; hết bộ nhớ thì 8
    mosaic=0.0,           # mỗi ảnh chỉ 1 sân, ghép 4 ảnh làm hỏng hình học toàn cục
    close_mosaic=0,
    fliplr=0.5,           # dùng flip_idx trong yaml để đổi điểm trái <-> phải
    degrees=0.0, shear=0.0, perspective=0.0,   # biến dạng hình học làm sai nhãn điểm mốc
    translate=0.1, scale=0.3,
    hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,          # sân / ánh sáng nhiều kiểu
    project="/kaggle/working/runs", name="pitch32_s960",
)
```

3. Tải về `/kaggle/working/runs/pitch32_s960/weights/best.pt` → đặt vào `models/pitch32_s960.pt`.

**Theo dõi:** `pose mAP50-95(P)` trên val. Epoch đầu cho biết mỗi epoch mất bao lâu. Model gốc `yolo26s-pose` học
17 điểm người, nên phần head sẽ được khởi tạo lại, chỉ thân mạng được dùng lại.

**Lần 1 (2026-12-14) → `models/yolo26s-pitch.pt`:**
- Mỗi epoch ~13 phút trên T4. Đặt `patience=5` nên early stop ở epoch 18; best.pt là epoch 13 (pose mAP50 0.89).
- Lúc dừng, LR vẫn ~0.02, chưa giảm, nên đừng đặt patience nhỏ.
- Kết quả: `experiments/pitch_yolo26s_2026-12-14/RESULTS.md`.

**Train tiếp từ checkpoint đã có** (LR nhỏ, giảm dần, không early stop; 30 epoch ≈ 6.5 giờ T4):

```python
model = YOLO("/kaggle/input/<dataset-chứa-checkpoint>/yolo26s-pitch.pt")
model.train(
    data="/kaggle/working/pitch_pose/pitch32.yaml", imgsz=960, epochs=30, patience=0, batch=16,
    optimizer="SGD", lr0=0.002, lrf=0.05, cos_lr=True, warmup_epochs=0,   # optimizer='auto' tự chọn LR, bỏ qua lr0
    mosaic=0.0, close_mosaic=0, fliplr=0.5, degrees=0.0, shear=0.0, perspective=0.0, translate=0.1, scale=0.3,
    hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, project="/kaggle/working/runs", name="pitch32_s960_ft",
)
```

## 4. Đánh giá (Mac)

```bash
# sai số mét trên GSR valid, cùng thước đo với PnLCalib / model Roboflow / KpSFR
python tools/score/gsr_calib_eval.py dataset/SoccerNetGS/valid --backend roboflow --pitch-model models/pitch32_s960.pt \
    --pitch-imgsz 960 --every 50 --gate --out experiments/<ngày>_pitch32/gsr
# tốc độ đoạn 5 s, calib mỗi frame và mỗi 5 frame
python tools/compare/benchmark.py --source <clip 5 s> --durations 5 --repeats 3 --out experiments/<ngày>_pitch32/bench_pe1 \
    -- --minimap --calib roboflow --pitch-model models/pitch32_s960.pt --pitch-imgsz 960 --pitch-every 1
```

Mốc để so (GSR valid, 852 frame, camera gate bật):

| Backend | Frame có H | Sai số trung vị / p90 | Thời gian 1 lần (M1) |
|---|---|---|---|
| PnLCalib MV (mặc định) | 95.4% | 0.57 / 1.43 m | ~0.8 s |
| YOLO-pose Roboflow | 83.6% | 5.62 / 14.5 m | 72 ms |
| KpSFR (đã bỏ) | 49.6% | 1.27 / 3.41 m | 0.38 s |
| Mục tiêu cho model mới | ≥ 90% | ≤ ~1 m | ≤ ~50 ms (imgsz 960, bản s) |
| **yolo26s-pitch (lần 1, kpt_conf 0.3)** | 92.4% | 0.82 / 2.34 m | 39 ms |

Xem thêm bằng mắt: `run.py --minimap --calib roboflow --pitch-model ... --pitch-debug` vẽ vạch sân chiếu ngược lên video.
Nên xem cả cảnh vòng cấm zoom gần, là chỗ model Roboflow từng nhầm thành giữa sân.

## 5. Dùng trong pipeline

**Từ 2026-12-14 đây là backend minimap mặc định** (`--calib yolo`). Trong config.py:
- `PITCH_FILE = "yolo26s-pitch-ft30.pt"` (từ 2026-12-17: lần 2, train tiếp 30 epoch từ last.pt lần 1 với AdamW lr0 0.002;
  GSR 0.57 / 1.35 m thay vì 0.70 / 2.43 m, `experiments/pitch_ft_2026-12-17`). Bản lần 1 `yolo26s-pitch.pt` là
  `PITCH_FILE_PREV`, dùng khi thiếu file mới;
- `PITCH_IMGSZ = 960`, `PITCH_KPT_CONF = 0.3`;
- `PITCH_EVERY["yolo"] = 5`.

```bash
python run.py --source video.mp4 --minimap                                    # mặc định
python run.py --source video.mp4 --minimap --pitch-model models/<model mới>.pt  # thử checkpoint khác
```

Model mới tốt hơn thì đặt tên mới trong `models/` và sửa `PITCH_FILE` (bản trước vào `PITCH_FILE_PREV`). Thiếu cả hai thì run.py tự dùng PnLCalib
và in cảnh báo. Trên Kaggle cần upload file này như `parseq_ft_v3.ckpt`.

## Lưu ý

- **Quy ước trái / phải:** nhãn theo SoccerNet. "Left" / "top" là theo camera chính, giống PnLCalib. Camera gate có luật
  "camera sau đường biên xa → xoay 180°". `PitchCalibrator(far_top=None)` tự bật luật này cho PnLCalib và cho model nào
  train trên `pitch32.yaml` (đọc `train_args.data` trong checkpoint).
- **`PITCH_KPT_CONF` (0.5):** ngưỡng conf điểm mốc. Với `yolo26s-pitch.pt`, 0.3 tốt hơn: có H ở 85% → 92% frame,
  sai số không đổi (`experiments/pitch_yolo26s_2026-12-14/sweep.py`).
- **Rò rỉ dữ liệu:** ảnh SN-Calibration lấy từ các trận SoccerNet, có thể trùng trận với GSR valid (khác frame). Nếu kết
  quả tốt bất thường, kiểm tra trùng trận trước khi tin.
- **Ảnh không có sân** (cận cảnh mặt cầu thủ, khán đài) bị công cụ bỏ khỏi dataset. Nếu model hay "thấy sân" ở cận
  cảnh, thêm ảnh không có sân làm ảnh nền: ảnh có file nhãn rỗng.
