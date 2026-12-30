# Stream 1: đọc video, phát frame vào queue

Đọc một nguồn video ở luồng riêng và đưa từng frame (ảnh + số frame) vào queue của mỗi stream nhận.

```
nguồn video ──> FrameReader ──┬──> queue "stream2"  mọi frame       ──> detect, tracking, số áo
                              └──> queue "stream3"  2 frame / giây  ──> sinh lời bình
```

## Chạy thử

Chạy ở thư mục gốc của repo:

```bash
pip install -r stream1/requirements.txt
python -m stream1 --source video1.mp4 --seconds 10
python -m unittest stream1.tests.test_stream1
```

Lệnh đầu in số frame đọc được, số frame bị bỏ và thời gian chờ trong queue.

## Nguồn nhận được

| `source` | Cách đọc |
|---|---|
| File video, link http tới file | Phát đúng fps như đang live. `realtime=False`: đọc nhanh hết mức |
| Thư mục ảnh `000001.jpg, ...` (SoccerNet GSR) | Như file, 25 fps |
| Link HLS `.m3u8` | Live, tự giữ đúng nhịp, tự nối lại khi mất mạng |
| `rtsp://`, `rtmp://`, `udp://`, `srt://`, số thứ tự camera | Live, frame tới lúc nào nhận lúc đó, tự nối lại |

## Dùng trong code

```python
from stream1 import FrameReader

reader = FrameReader("video1.mp4")
q2 = reader.subscribe("stream2")           # mọi frame
q3 = reader.subscribe("stream3", fps=2)    # 2 frame mỗi giây

with reader:                               # bắt đầu đọc; ra khỏi with thì dừng
    for frame in q2:                       # mỗi queue đọc ở một luồng riêng
        frame.index                        # số frame, từ 0
        frame.pts                          # giây kể từ frame đầu
        frame.image                        # ảnh BGR, chỉ đọc; muốn vẽ lên thì .copy()
        frame.age                          # số giây từ lúc frame xuất hiện, để đo độ trễ
```

Nối vào stream 2 (`pipe` là `PlayerJerseyPipeline`):

```python
an = pipe.analyse(((f.index, f.image) for f in q2), fps=25)
res = pipe.identify(an, fps=25)            # chạy khi nguồn đã kết thúc
```

`analyse()` hiện chỉ trả kết quả khi nguồn kết thúc. Muốn có kết quả liên tục trong lúc live thì phải sửa stream 2.

## Khi stream nhận chạy không kịp

- **Live:** queue đầy (mặc định 50 frame, khoảng 2 giây) thì bỏ frame cũ nhất, nên độ trễ không tăng mãi. Số frame bị bỏ nằm ở
  `q.dropped`; `frame.index` nhảy số ở chỗ bị bỏ.
- **`realtime=False`:** stream 1 chờ, không mất frame. Mọi queue phải được đọc song song, vì một queue đầy sẽ giữ cả nguồn lại.
  Không cần queue nào nữa thì gọi `q.close()`.

50 frame 1080p chiếm khoảng 300 MB RAM. Các queue dùng chung ảnh nên thêm queue không nhân đôi bộ nhớ.

## Giới hạn

- Các stream phải chạy trong **cùng một tiến trình Python**. Nếu stream 3 chạy ở tiến trình hoặc máy khác thì cần thêm lớp truyền frame.
- Frame chỉ nằm trong RAM, không lưu ra đĩa. Không đọc âm thanh.
- Đã thử với file, thư mục ảnh và một link HLS trên máy. RTSP, RTMP, UDP, SRT và camera chưa thử với nguồn thật.
