# Stream 2: track cầu thủ và nhận dạng số áo

Nhận một file video bóng đá, trả về vị trí, đội, số áo và danh tính của từng cầu thủ ở mỗi frame, kèm vị trí bóng.
Chạy **offline**: bước chia đội và memory cầu thủ cần xem hết video mới cho kết quả.

## Cài đặt

```bash
pip install torch torchvision opencv-python numpy   # bỏ qua trên Kaggle, đã có sẵn
bash scripts/setup.sh                               # cài thư viện, tải model có link, báo model còn thiếu
```

Thiếu model nào thì pipeline dừng ngay và in tên file. Model để trong `models/`, hoặc đặt biến môi trường `MODELS_DIR`:

| File | Dùng để | Lấy ở đâu |
|---|---|---|
| `detect1280.pt` | Detect cầu thủ, thủ môn, bóng (YOLO26n) | Có sẵn trong repo |
| `yolo26n-pose.pt` | Tìm vai, hông khi cầu thủ ở gần | ultralytics tự tải |
| `legibility_resnet34_soccer_20240215.pth` | Lọc ảnh rõ số áo | `setup.sh` tải |
| `leg_head_d1280.pt` | Lọc nhanh trước bước trên | Tự train, copy tay |
| `parseq_ft_v3.ckpt` | Đọc số áo (PARSeq) | Tự train, copy tay |
| `osnet_x1_0_soccernet_reid.pt` | Ngoại hình cầu thủ (OSNet) | Copy tay |

## Chạy

```bash
python run.py --source match.mp4 --output outputs/
```

`--source` nhận video, thư mục chuỗi ảnh `000001.jpg, ...`, hoặc thư mục chứa nhiều video. Các tuỳ chọn khác:
`--no-video` (không render), `--max-frames N`, `--device`, `--models-dir`. Mọi ngưỡng nằm trong `config.py`.

Gọi từ Python:

```python
from pipeline.player_jersey import PlayerJerseyPipeline

pipe = PlayerJerseyPipeline()
an = pipe.analyse(frames, fps=25)      # frames: iterator (số frame, ảnh BGR)
res = pipe.identify(an, fps=25)        # res.ident[(frame, track)] = (player_id, số áo, nguồn)
```

## Các bước

```
TRONG LÚC VIDEO CHẠY
  đọc frame ─► tìm cắt cảnh ─► detect mỗi 5 frame, gom 3 frame 1 batch
            ─► BoT-SORT, bù chuyển động camera; frame ở giữa dời box bằng optical flow
            ─► đọc số áo: leg-head ─► ResNet34 lọc ảnh rõ số ─► cắt thân áo ─► PARSeq
            ─► lấy mẫu màu áo, giữ crop cầu thủ mỗi 10 frame cho memory
KHI HẾT VIDEO
  chia đội (KMeans màu áo)
  nối track đứt theo vị trí và vận tốc, bỏ phiếu số áo
  memory cầu thủ: OSNet ─► cắt chỗ 2 đồng đội bị lẫn ─► nối cầu thủ mất dấu rồi quay lại
```

## Kết quả

Ghi vào `<output>/<tên video>/`:

| File | Nội dung |
|---|---|
| `<tên>_jersey.mp4` | Video có box màu đội và `#số`. `*` = số có nhờ nối track, `?` = chưa chắc |
| `detections.csv` | Mỗi dòng 1 cầu thủ ở 1 frame, xem bảng dưới |
| `tracks.json` | Bảng `players` theo `player_id`, bảng `tracks`, thống kê từng bước |
| `ball.csv` | Tâm bóng và độ rộng ở các frame có detect |
| `reads.csv` | Mọi lần PARSeq đọc số |
| `timing.json` | Thời gian từng bước |

Các cột cần chú ý của `detections.csv`:

| Cột | Ý nghĩa |
|---|---|
| `player_id` | Danh tính cuối. `A10` = đội A số 10, `?10` = chưa rõ đội, `c12` = chưa rõ số, `A10~1` = đoạn bị memory cắt ra khỏi `A10`. **Dùng cột này**, `track_id` hay bị đứt |
| `jersey_number` | Số áo, `-1` = chưa đọc được |
| `number_source` | `read` tự đọc, `linked` nhờ nối track, `uncertain` chưa chắc |
| `team` | `0` (A), `1` (B), `-1` = chưa rõ, thường là thủ môn |
| `number_guess`, `guess_status` | Số suy ra từ memory cho cầu thủ chưa đọc được số, kém tin hơn `jersey_number` |

## Cấu trúc

```
run.py                     dòng lệnh
config.py                  model và ngưỡng
pipeline/player_jersey.py  điều phối: analyse() trong video, identify() khi hết video
pipeline/analyser.py       vòng lặp trong video: detect, track, đọc số, lấy mẫu
pipeline/output.py         ghi csv, json, render video
pipeline/detect/           detect theo batch trên luồng riêng
pipeline/track/            BoT-SORT, optical flow
pipeline/jersey/           đọc số áo, bỏ phiếu
pipeline/players/          chia đội, nối track (identity), memory (reid_memory, swap_cut, reid), hàm dùng chung (shared)
pipeline/common/           đọc và ghi video, cắt cảnh, chuyển động camera, luồng phụ, đo thời gian, phép tính box, batch ảnh
third_party/parseq/        code PARSeq, đã bỏ các model khác
```

Mọi hàm: [FUNCTIONS.md](../FUNCTIONS.md).

## Độ chính xác

SoccerNet GSR valid, 58 clip: 781 cầu thủ đúng số, 55 sai, IDF1 theo `player_id` 81.6. Tốc độ trên Mac (MPS), clip
1080p: khoảng 12.5 ms/frame, chưa tính render. GPU T4 chưa đo.

Code train, script đánh giá, minimap và các thí nghiệm nằm ở repo [SoccerPipeline](https://github.com/nvdat16/SoccerPipeline).
