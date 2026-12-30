# Mục lục hàm

Tra ở đây trước khi viết hàm mới. Thêm, đổi hoặc xoá hàm thì sửa bảng này. Tên bắt đầu bằng `_` chỉ dùng trong file đó.

## stream1

### [stream1/__main__.py](stream1/__main__.py)

| Hàm | Mô tả |
|---|---|
| `parse_args()` | Tham số dòng lệnh. |
| `consume(q, ages, shapes)` | Đọc hết queue, ghi độ trễ (ms) và cỡ ảnh của từng frame. |
| `main()` | Đọc nguồn, in tốc độ, số frame bị bỏ và độ trễ. |

### [stream1/frame_queue.py](stream1/frame_queue.py)

| Hàm | Mô tả |
|---|---|
| `class Frame` | 1 frame từ nguồn. |
| `Frame.age()` | Số giây đã trôi qua từ lúc frame xuất hiện. |
| `class FrameQueue(name, maxsize, drop, fps)` | Tạo bằng FrameReader.subscribe(). Đọc bằng `for frame in q` hoặc q.get(timeout). Khi đầy: drop=True bỏ frame CŨ NHẤT (live, độ trễ có giới hạn), drop=False thì stream 1 chờ (không mất frame). fps: chỉ nhận bấy nhiêu frame mỗi giây. |
| `FrameQueue.__len__()` | Số frame đang chờ. |
| `FrameQueue.get(timeout)` | Frame kế tiếp, hoặc None khi nguồn đã hết. Quá timeout giây chưa có frame: queue.Empty. Nguồn bị lỗi: trả nốt các frame còn trong queue rồi mới báo lỗi. |
| `FrameQueue.__iter__()` | Yield frame tới khi nguồn hết. |
| `FrameQueue.close()` | Stream nhận nghỉ giữa chừng: bỏ các frame còn lại, stream 1 không gửi hay chờ queue này nữa. |
| `FrameQueue._is_due(pts)` | Frame này có tới lượt lấy mẫu không (theo fps của queue). |
| `FrameQueue._has_room()` | Hết phải chờ: còn chỗ, hoặc queue đã dừng. |
| `FrameQueue._put(frame)` | Thêm 1 frame, xử lý khi đầy theo drop. |
| `FrameQueue._end(error)` | Báo nguồn đã hết, chỉ lần gọi đầu có tác dụng. |

### [stream1/reader.py](stream1/reader.py)

| Hàm | Mô tả |
|---|---|
| `class FrameReader(source, realtime, reconnect, fps, max_frames)` | Đọc 1 nguồn ở luồng riêng, phát frame vào các queue. Ví dụ dùng: xem docstring. realtime: chỉ có tác dụng với file / thư mục ảnh. True = phát đúng fps, stream nhận chậm thì mất frame, giống live; False = đọc nhanh hết mức, không mất frame. reconnect: nguồn live mất kết nối thì thử nối lại tối đa bấy nhiêu giây. fps: ghi đè khi nguồn báo sai. max_frames: 0 = tới hết. |
| `FrameReader.subscribe(name, maxsize, fps, drop)` | Thêm một queue nhận, xem FrameQueue. drop mặc định: bỏ frame cũ khi chạy đúng nhịp, chờ khi đọc nhanh hết mức. |
| `FrameReader.start()` | Bắt đầu đọc ở luồng riêng. |
| `FrameReader.stop()` | Dừng đọc. Frame đã nằm trong queue vẫn lấy ra được. |
| `FrameReader.__exit__(*_)` | Ra khỏi with thì dừng. |
| `FrameReader._end_queues(error)` | Báo mọi queue là nguồn đã hết. |
| `FrameReader._run()` | Thân của luồng đọc. |
| `FrameReader._read_all()` | Đọc và phát từng frame -> lý do kết thúc. |
| `FrameReader._frame_times()` | -> (pts, captured) của frame vừa đọc, chờ tới đúng nhịp nếu cần. None = bị dừng trong lúc chờ. |
| `FrameReader._reopen()` | Nối lại nguồn live -> True nếu được. |

### [stream1/sources.py](stream1/sources.py)

| Hàm | Mô tả |
|---|---|
| `kind_of(source)` | Loại nguồn: file \| images \| hls \| live. |
| `open_source(source)` | Mở nguồn theo loại, lỗi ngay nếu không mở được. |
| `_open_capture(source)` | Tạo cv2.VideoCapture cho camera, link hoặc file. |
| `class Capture(source)` | Nguồn đọc bằng OpenCV: file, link, camera. Mở nguồn và lấy fps. |
| `Capture.read()` | Ảnh kế tiếp \| None. |
| `Capture.close()` | Đóng nguồn. |
| `class ImageFolder(source)` | Nguồn là thư mục ảnh tên là số. Sắp ảnh theo số trong tên. |
| `ImageFolder.read()` | Ảnh kế tiếp \| None. |
| `ImageFolder.close()` | Không có gì để đóng. |

## stream2

### [stream2/download_models.py](stream2/download_models.py)

| Hàm | Mô tả |
|---|---|
| `main()` | Tải và in trạng thái từng model. |

### [stream2/pipeline/analyser.py](stream2/pipeline/analyser.py)

| Hàm | Mô tả |
|---|---|
| `class Box` | 1 cầu thủ ở 1 frame. |
| `Box.key()` | Khoá (frame, track) dùng ở mọi bước sau. |
| `class Analysis` | Kết quả phần chạy trong video. |
| `class _FrameInfo` | Thông tin luồng đọc tính sẵn cho luồng chính. |
| `class VideoAnalyser(detector, reader, device, fps, prof)` | Trạng thái khi xử lý 1 video. Dùng: VideoAnalyser(...).run(frames, total). detector: KeyDetector; reader: JerseyReader; prof: StepTimer. |
| `VideoAnalyser.run(frames, total)` | frames: iterator (số frame, ảnh BGR), số frame tăng dần liên tục từ 0. -> Analysis. |
| `VideoAnalyser._plan(idx, frame)` | Chạy trên luồng đọc: tìm cắt cảnh, chọn keyframe. -> (_FrameInfo, là keyframe?). |
| `VideoAnalyser._detect(images)` | Chạy trên luồng detect. |
| `VideoAnalyser._update_camera(idx, info, boxes)` | Tính chuyển động camera và báo cho tracker. |
| `VideoAnalyser._track_detection(idx, frame, detection)` | Keyframe: cập nhật tracker bằng box của detector -> (boxes, mảng của Tracker.update). |
| `VideoAnalyser._track_flow(idx, frame)` | Frame không detect: cập nhật tracker bằng box dời theo optical flow -> như _track_detection(). |
| `VideoAnalyser._save_boxes(idx, shot, boxes, tracks)` | Ghi box của frame này vào kết quả. |
| `VideoAnalyser._sample_colors(idx, frame, boxes, ids)` | Lấy mẫu màu áo để chia đội. |

### [stream2/pipeline/common/camera.py](stream2/pipeline/common/camera.py)

| Hàm | Mô tả |
|---|---|
| `_background_mask(shape, boxes, scale)` | Mask nền: bỏ dải trên cùng và cầu thủ (cầu thủ tự chuyển động). |
| `_track_background(prev, cur, mask)` | Điểm nền ở 2 ảnh -> (điểm trước, điểm sau), None nếu quá ít điểm. |
| `camera_motion(prev, cur, boxes, scale)` | prev, cur: ảnh xám đã thu nhỏ; boxes ở ảnh gốc. -> (homography để nối track, affine 2x3 cho tracker) theo toạ độ ảnh gốc, frame trước -> frame này. None = không rõ. Lấy affine từ homography thì kém chính xác hơn. |
| `class MotionTracker(width)` | Chuyển động camera của từng frame so với frame trước. width: bề rộng ảnh thu nhỏ. |
| `MotionTracker.small(frame)` | -> (ảnh BGR thu nhỏ, tỉ lệ). Dùng chung cho ShotDetector. |
| `MotionTracker.update(small, is_cut, boxes)` | small: kết quả small(frame); boxes: box của frame trước. -> như camera_motion(). |
| `stabilise(motion, shot_of, hist_diff, max_hold, hd_break)` | -> {frame: (mảnh, C)}, C đưa ảnh của frame về ảnh của frame đầu mảnh. Mảnh mới khi: đổi shot, frame không liên tiếp, thiếu homography mà histogram đổi > hd_break (cắt cảnh bị bỏ sót), hoặc thiếu quá max_hold frame liền. Thiếu ít hơn thì coi camera đi tiếp như lần gần nhất. |
| `to_ref(C, x, y)` | Điểm (x, y) của frame -> toạ độ ở ảnh tham chiếu. |
| `zoom(C, x, y, d)` | 1 px quanh (x, y) ở frame ứng với bao nhiêu px ở ảnh tham chiếu. |
| `image_points(boxes, motion, shot_of, hist_diff)` | {(frame, track): box} -> {(frame, track): (x, y, h, mảnh)}: điểm chân và chiều cao trong ảnh tham chiếu. |

### [stream2/pipeline/common/device.py](stream2/pipeline/common/device.py)

| Hàm | Mô tả |
|---|---|
| `pick_device(requested)` | 'auto' -> cuda, mps (Apple Silicon) hoặc cpu, theo thứ tự ưu tiên. |

### [stream2/pipeline/common/geometry.py](stream2/pipeline/common/geometry.py)

| Hàm | Mô tả |
|---|---|
| `area(boxes)` | Diện tích từng box. |
| `intersection(a, b)` | Diện tích giao của mọi cặp box -> mảng (len(a), len(b)). |
| `iou(a, b)` | IoU của mọi cặp box -> mảng (len(a), len(b)). |
| `crop(frame, box)` | Phần ảnh nằm trong box (không copy). |
| `clip_boxes(boxes, shape)` | Cắt box (sửa tại chỗ) cho nằm trong khung hình. |

### [stream2/pipeline/common/images.py](stream2/pipeline/common/images.py)

| Hàm | Mô tả |
|---|---|
| `crops_to_tensor(crops, size, device)` | List ảnh BGR -> tensor uint8 RGB (N, 3, cao, rộng). size = (rộng, cao). |
| `channel_tensor(values, device, dtype)` | 3 giá trị theo kênh (thang 0..1) -> tensor (1, 3, 1, 1) thang 0..255. |

### [stream2/pipeline/common/profiler.py](stream2/pipeline/common/profiler.py)

| Hàm | Mô tả |
|---|---|
| `class StepTimer()` | Dùng: `with timer("tên bước", số item): ...` Bộ đếm rỗng, dùng được từ nhiều luồng. |
| `StepTimer.__call__(step, n_items)` | Đo khối lệnh trong with. |
| `StepTimer.add(step, ms, n_items)` | Ghi 1 lần đo. |
| `StepTimer.timed(step, iterable)` | Yield lại iterable, đo thời gian lấy từng phần tử. |
| `StepTimer.summary(n_frames, wall_s)` | Bảng thống kê dạng dict, ghi ra timing.json. |
| `print_table(summary)` | In kết quả StepTimer.summary(). |

### [stream2/pipeline/common/shots.py](stream2/pipeline/common/shots.py)

| Hàm | Mô tả |
|---|---|
| `_histogram(small)` | Histogram Hue x Saturation đã chuẩn hoá. |
| `_distance(a, b)` | Khoảng cách Bhattacharyya giữa 2 histogram. |
| `class ShotDetector(threshold, adaptive, gradual_threshold, gradual_window, min_shot_len, history)` | Sau update(): shot_id = số thứ tự shot, last_diff = khoảng cách histogram với frame trước. min_shot_len: số frame bỏ qua sau mỗi lần cắt, để 1 lần chuyển mờ không bị đếm nhiều lần. |
| `ShotDetector.update(small)` | small: ảnh BGR đã thu nhỏ. -> True nếu frame này mở đầu shot mới (kể cả frame đầu tiên). |
| `ShotDetector._is_cut(hist)` | So với các frame trước, cập nhật last_diff. |

### [stream2/pipeline/common/video.py](stream2/pipeline/common/video.py)

| Hàm | Mô tả |
|---|---|
| `seq_images(folder)` | Ảnh đã sắp của thư mục chỉ gồm ảnh tên là số (000001.jpg, ...), None nếu không phải chuỗi ảnh. |
| `collect_sources(source)` | 1 video, 1 chuỗi ảnh, hoặc thư mục chứa nhiều video / clip (<clip>/img1/ hay <clip>/) -> list đường dẫn. |
| `source_name(src)` | Tên thư mục output: tên video, hoặc tên clip của chuỗi ảnh (SNGS-021/img1 -> SNGS-021). |
| `video_info(src)` | -> (fps, số frame \| None, (rộng, cao)). |
| `read_frames(src, max_frames)` | Yield (số frame từ 0, ảnh BGR). max_frames = 0: cả video. |
| `_encoder_works(args)` | Encode thử 1 clip nhỏ: h264_nvenc có trong bản build chưa chắc chạy được. |
| `pick_encoder()` | Encoder ffmpeg đầu tiên chạy được, hoặc 'mp4v' (OpenCV). |
| `class VideoSink(dst, fps, size)` | Ghi frame BGR thẳng vào ffmpeg qua stdin, encode song song với vòng vẽ. Không có ffmpeg -> mp4v (OpenCV). size = (rộng, cao). |
| `VideoSink._start_ffmpeg(fps)` | Mở tiến trình ffmpeg nhận frame thô. |
| `VideoSink.write(frame)` | Ghi 1 frame. |
| `VideoSink.close()` | Chờ encode xong rồi đóng file. |
| `VideoSink._fail(why)` | Dừng ffmpeg và ném lỗi kèm stderr của nó. |

### [stream2/pipeline/common/worker.py](stream2/pipeline/common/worker.py)

| Hàm | Mô tả |
|---|---|
| `class AsyncWorker(fn, maxsize, device, name)` | Hàng đợi có giới hạn: luồng nền chậm thì submit() chờ. Lỗi của luồng nền được ném lại ở submit() / close() kế tiếp. fn(job) chạy trên luồng nền; maxsize: số job chờ tối đa. |
| `AsyncWorker._run()` | Vòng lặp của luồng nền. |
| `AsyncWorker._run_job(job, stream)` | Chạy 1 job, trong stream CUDA riêng nếu có. |
| `AsyncWorker._raise()` | Ném lại lỗi của luồng nền, nếu có. |
| `AsyncWorker.submit(job)` | Gửi 1 job, chờ nếu hàng đợi đầy. |
| `AsyncWorker.close()` | Chờ xử lý hết hàng đợi rồi dừng luồng. |

### [stream2/pipeline/detect/detector.py](stream2/pipeline/detect/detector.py)

| Hàm | Mô tả |
|---|---|
| `class Detection` | Kết quả detect của 1 ảnh. |
| `cross_class_keep(xyxy, conf, cls, iou_th)` | Vị trí các box được giữ. YOLO26 không có NMS giữa các class nên 1 người có thể có cả box 'player' và 'goalkeeper' -> bỏ box yếu hơn. Box cùng class chồng nhau thường là 2 người thật nên giữ. |
| `_best_ball(xyxy, conf, image_width)` | Bóng chắc nhất và không quá to -> (cx, cy, w, conf), hoặc None. |
| `class KeyDetector(device)` | YOLO cho 1 batch ảnh cùng cỡ, giữ lại đặc trưng ở các lớp mà leg-head cần. Nạp config.DET_MODEL. |
| `KeyDetector._hook(predictor)` | Gắn hook lấy đặc trưng, chỉ 1 lần. |
| `KeyDetector._keep_feature(layer)` | Hook lưu đầu ra của 1 lớp. |
| `KeyDetector.__call__(frames)` | List ảnh BGR -> list Detection. |
| `KeyDetector._parse(k, result)` | Kết quả YOLO của ảnh thứ k trong batch -> Detection. |
| `class KeyframeStream(frames, plan, detect, device)` | Lặp ra (số frame, ảnh, thông tin, Future[Detection] \| None) đúng thứ tự frame. Lỗi ở luồng nền được ném lại ở luồng chính. frames: iterator (số frame, ảnh); plan(số frame, ảnh) -> (thông tin, là keyframe?); detect(list ảnh) -> list Detection. |
| `KeyframeStream.__iter__()` | Bắt đầu đọc và yield từng frame; dừng 2 luồng nền khi kết thúc. |
| `KeyframeStream._run_batch(batch)` | batch: [(ảnh, Future)]. Chạy trên luồng detect. |
| `KeyframeStream._put(item)` | Đưa vào hàng đợi, bỏ cuộc nếu luồng chính đã dừng. |
| `KeyframeStream._read()` | Vòng lặp của luồng đọc. |
| `KeyframeStream._read_all()` | Đọc hết frame, gom keyframe thành batch. |

### [stream2/pipeline/jersey/aggregator.py](stream2/pipeline/jersey/aggregator.py)

| Hàm | Mô tả |
|---|---|
| `is_valid_number(label)` | Nhãn là số áo hợp lệ 1..99. |
| `bias(number)` | Trọng số phiếu: ưu tiên số 2 chữ số, vì số 1 chữ số hay là số 2 chữ số bị che. |
| `class TrackletVoter()` | Cộng xác suất theo từng số cho mỗi khoá (track hoặc đoạn). Chưa có lần đọc nào. |
| `TrackletVoter.add(key, label, prob)` | Thêm 1 lần đọc, bỏ nhãn không hợp lệ. |
| `TrackletVoter.weights(key)` | -> {số: tổng phiếu}. |
| `TrackletVoter.sure_counts(key)` | -> Counter số lần đọc rất chắc theo từng số. |
| `TrackletVoter.accept(number, weights, sure)` | Chốt số khi tổng phiếu > VOTE_SUM, hoặc có 1 lần đọc rất chắc và không có số nào khác. |
| `TrackletVoter.best(key)` | -> (số \| -1, tổng phiếu của số dẫn đầu). |
| `vote(reads)` | reads: [(nhãn, xác suất)] -> (số \| -1, tổng phiếu của số dẫn đầu, {số: phiếu}). |
| `digit_edit(a, b)` | Khoảng cách Levenshtein giữa 2 số viết dạng chuỗi: 18 / 28 -> 1; 4 / 27 -> 2. |
| `_team_cuts(frames, teams)` | Frame mà đội đổi ổn định. Chỉ xét khối cùng đội dài >= SPLIT_TEAM_MIN_RUN box: khối ngắn và đội -1 là nhiễu. |
| `_number_share(reads)` | reads: [(frame, nhãn, xác suất)] -> (số \| -1, tỉ lệ phiếu của số dẫn đầu). |
| `_number_cut(reads)` | Frame mà số áo đổi rõ, hoặc None. Hợp lệ khi mỗi bên chốt được số, số đó áp đảo, và 2 số khác nhau đủ nhiều chữ số. Chọn điểm 2 bên áp đảo nhất. |
| `_split_by_number(start, end, reads, max_cuts)` | Cắt [start, end) ở chỗ số áo đổi rõ -> [(frame đầu, frame cuối)]. |
| `split_track(frames, teams, reads, by_team, max_number_cuts)` | Tách track ở chỗ đội đổi ổn định, rồi ở chỗ số áo đổi rõ. frames, teams: theo từng box, đã sắp theo frame; reads: [(frame, nhãn, xác suất)]. -> [(frame đầu, frame cuối)]. |

### [stream2/pipeline/jersey/leg_head.py](stream2/pipeline/jersey/leg_head.py)

| Hàm | Mô tả |
|---|---|
| `class LegHead(channels, d)` | Mạng conv nhỏ trên đặc trưng RoI. Không đổi tên module: phải khớp file trọng số. channels: số kênh của 3 mức đặc trưng. |
| `LegHead.forward(x)` | x: 3 tensor RoI (N, C, h, w) theo GRID -> logit (N,). |
| `letterbox_map(shape, net_shape)` | (tỉ lệ, đệm x, đệm y): toạ độ ảnh gốc -> ảnh vào mạng của ultralytics LetterBox (đệm giữa). |
| `pool(feats, boxes, shape)` | feats: 3 feature map (1, C, H, W) của 1 ảnh; boxes xyxy ảnh gốc; shape ảnh gốc -> 3 tensor RoI. |
| `class LegHeadScorer(path, device, det_name)` | Chấm điểm rõ số cho các box của 1 keyframe. Nạp trọng số, dừng nếu không khớp detector det_name. |
| `LegHeadScorer.__call__(feats, boxes, shape)` | -> điểm rõ số (0..1) của từng box. |

### [stream2/pipeline/jersey/legibility.py](stream2/pipeline/jersey/legibility.py)

| Hàm | Mô tả |
|---|---|
| `class LegibilityClassifier34()` | ResNet34 với 1 đầu ra. Không đổi tên module: phải khớp file trọng số. Mạng chưa có trọng số. |
| `LegibilityClassifier34.forward(x)` | -> xác suất rõ số (N, 1). |
| `class LegibilityModel(weights_path, device)` | fp16 trên GPU, fp32 trên CPU (CPU chạy fp16 chậm / thiếu kernel). Nạp trọng số lên device. |
| `LegibilityModel.predict(crops_bgr)` | -> xác suất rõ số của từng crop (BGR). |

### [stream2/pipeline/jersey/reader.py](stream2/pipeline/jersey/reader.py)

| Hàm | Mô tả |
|---|---|
| `class _Lock` | Khoá đọc số của 1 track. |
| `_Lock.skip()` | True nếu keyframe này không cần đọc. |
| `_Lock.update(label)` | Thêm 1 lần đọc chắc: khoá, hoặc mở khoá nếu ra số khác. |
| `class _Pending` | 1 keyframe chờ điểm rõ số. |
| `class JerseyReader(models_dir, device)` | start(prof) -> read(job) mỗi keyframe -> finish(). Kết quả: voter, reads, stats. Nạp 4 model đọc số. |
| `JerseyReader.start(prof)` | Bắt đầu 1 video mới. |
| `JerseyReader.read(job)` | job = (số frame, ảnh, boxes, ids, đặc trưng detector) của 1 keyframe. |
| `JerseyReader.finish()` | Hết video: xử lý nốt các crop còn chờ. |
| `JerseyReader._should_read(box, track)` | Cầu thủ đủ lớn, chưa hết lượt đọc và không bị khoá. |
| `JerseyReader._run_legibility(final)` | Chấm điểm rõ số khi đủ batch (final: chấm hết), rồi cắt thân áo các frame đã đủ điểm. |
| `JerseyReader._cut_torsos(pending)` | Cắt thân áo các box rõ số của 1 frame, đủ batch thì đọc. |
| `JerseyReader._needs_pose(box, shape)` | Cầu thủ lớn hoặc bị cắt ở mép dưới thì cắt thân áo theo keypoint. |
| `JerseyReader._run_pose(frame)` | -> (box của các pose, keypoint). |
| `JerseyReader._torso(box, shape, pose)` | Box thân áo, theo keypoint nếu có pose, không được thì theo tỉ lệ. None = bỏ. |
| `JerseyReader._run_parseq()` | Đọc mọi crop thân áo đang chờ, cộng phiếu và cập nhật khoá. |

### [stream2/pipeline/jersey/str_recognizer.py](stream2/pipeline/jersey/str_recognizer.py)

| Hàm | Mô tả |
|---|---|
| `load_parseq(checkpoint)` | Như PARSeq.load_from_checkpoint nhưng chạy được với torch >= 2.6: checkpoint PL 1.9 chứa object Python nên cần weights_only=False. |
| `class JerseyNumberRecognizer(checkpoint, device)` | PARSeq đọc batch crop thân áo. Nạp checkpoint lên device. |
| `JerseyNumberRecognizer._to_tensor(crop_bgr)` | Crop BGR -> tensor đầu vào của PARSeq. |
| `JerseyNumberRecognizer.predict(crops_bgr)` | -> [(nhãn, xác suất)] của từng crop. Xác suất = tích xác suất các ký tự (bỏ EOS). |

### [stream2/pipeline/jersey/torso.py](stream2/pipeline/jersey/torso.py)

| Hàm | Mô tả |
|---|---|
| `torso_from_bbox(box, frame_shape, ratio)` | Cắt theo tỉ lệ (x1, y1, x2, y2) của box -> box thân áo, None nếu quá nhỏ. |
| `match_pose_to_box(box, pose_boxes)` | Vị trí pose có IoU lớn nhất với box cầu thủ, -1 nếu không có cái nào > 0.5. |
| `touches_bottom(box, frame_shape, margin)` | Box chạm mép dưới frame = người bị cắt ngang, tỉ lệ box không còn đúng. |
| `torso_box_closeup(kpts, box, frame_shape, kpt_conf, padding)` | Cắt theo keypoint -> box thân áo, None nếu không rõ 2 vai hoặc quá nhỏ. Không thấy hông thì kéo xuống 1.4 lần độ rộng vai. Không quá đáy box. |

### [stream2/pipeline/output.py](stream2/pipeline/output.py)

| Hàm | Mô tả |
|---|---|
| `_write_csv(path, header, rows)` | Ghi 1 file csv. |
| `_write_json(path, data, ensure_ascii)` | Ghi 1 file json. ensure_ascii=False: giữ nguyên chữ tiếng Việt. |
| `_detection_row(b, res)` | 1 dòng của detections.csv. |
| `write_results(out_dir, src, fps, size, an, res, timing)` | Ghi mọi file kết quả trừ video. |
| `ball_at(ball, keys, idx)` | Bóng ở frame idx, nội suy giữa 2 keyframe liền kề, None nếu không rõ. keys = sorted(ball). |
| `_box_color(b, number, res, palette)` | Màu áo của đội; chưa rõ đội thì theo vai trò, rồi theo có số áo hay chưa. |
| `_draw_player(frame, b, res, palette)` | Vẽ box và nhãn '#số' ('*' = số nhờ nối track, '?' = chưa chắc). |
| `_draw_ball(frame, ball)` | Vẽ bóng = vòng vàng. |
| `render(frames, dst, an, res, fps, size)` | Ghi video có box, số áo và bóng. |
| `print_summary(name, an, res, timing)` | In tóm tắt kết quả 1 video. |

### [stream2/pipeline/player_jersey.py](stream2/pipeline/player_jersey.py)

| Hàm | Mô tả |
|---|---|
| `class Result` | Kết quả cuối. Các dict theo khoá (frame, track). |
| `check_models(models_dir)` | Dừng và in tên các file model còn thiếu. |
| `track_roles(boxes)` | -> {track: class xuất hiện nhiều nhất}. |
| `track_table(an, roles, ident, has_teams)` | Bảng tracks cho tracks.json. |
| `class PlayerJerseyPipeline(models_dir, device)` | Nạp model 1 lần, xử lý được nhiều video. device: auto \| cuda \| mps \| cpu. |
| `PlayerJerseyPipeline.analyse(frames, fps, total, prof)` | frames: iterator (số frame, ảnh BGR), số frame tăng dần liên tục từ 0. -> Analysis. |
| `PlayerJerseyPipeline.identify(an, fps, prof)` | Các bước chỉ chạy được khi đã xem hết video. an: kết quả analyse(). -> Result. |
| `PlayerJerseyPipeline.process_video(src, out_root, max_frames, video)` | Xử lý 1 video, ghi kết quả vào <out_root>/<tên video>/. -> (Analysis, Result, bảng thời gian). |

### [stream2/pipeline/players/identity.py](stream2/pipeline/players/identity.py)

| Hàm | Mô tả |
|---|---|
| `class _Point` | Vị trí 1 box trong ảnh đã bù camera. |
| `class _Pair` | Ứng viên nối: đoạn a rồi tới đoạn b. |
| `class _Segment` | Phần liên tục cùng đội của 1 track. |
| `_Segment.start()` | Điểm đầu đoạn. |
| `_Segment.end()` | Điểm cuối đoạn. |
| `_virtual_tracks(keys, team_of, roles, reads)` | Tách track ở chỗ tracker nhảy sang người khác -> {(frame, track): số hiệu track ảo} cho các track bị tách. |
| `_end_state(points, fps, at_end)` | points: [(frame, x, y)] theo mét -> (vị trí, vận tốc m/s) ở cuối hoặc đầu đoạn. |
| `_components(pairs)` | Chia các cặp thành nhóm không liên quan nhau (không chung đoạn đầu / cuối). |
| `_best_match(gain)` | Ghép có tổng lợi ích lớn nhất -> (tổng, [(hàng, cột)]). |
| `_solve_component(pairs)` | Ghép trong 1 nhóm -> (các cặp được chọn, số cặp mập mờ). Mập mờ = bỏ cặp đó đi thì phương án tốt nhất còn lại chỉ kém < LINK_AMBIGUITY. |
| `class IdentityLinker(keys, team_of, roles, reads, img, fps)` | Dùng: IdentityLinker(...).run(). keys: [(frame, track)] theo thứ tự frame; team_of: {(frame, track): đội}; roles: {track: vai trò}; reads: [(frame, track, nhãn, xác suất)]; img: kết quả camera.image_points. |
| `IdentityLinker._build_segments(roles)` | Tạo segs và seg_of {(frame, track): đoạn}; đoạn mới khi đội đổi. |
| `IdentityLinker._init_chains()` | Ban đầu mỗi đoạn là 1 chuỗi. Các list / dict dưới đây tra theo gốc chuỗi. |
| `IdentityLinker._candidates()` | -> [_Pair] đã sắp theo chi phí. |
| `IdentityLinker._compatible(a, b, number_a, number_b)` | Cùng vai trò, đội, mảnh camera, cỡ người gần nhau và không khác số áo. |
| `IdentityLinker._cost(a, b, same_number, others)` | Chi phí nối a -> b, None = không nối. others: mọi cầu thủ ở frame đầu của b. |
| `IdentityLinker._velocity_cost(va, vb)` | Phạt lệch hướng chạy và đổi vận tốc. |
| `IdentityLinker._root(i)` | Gốc chuỗi của đoạn i. |
| `IdentityLinker._chain_number(root)` | Số áo chốt được của chuỗi, hoặc -1. |
| `IdentityLinker._link(pairs)` | Gộp chuỗi theo các cặp, bỏ cặp mâu thuẫn số áo hoặc cùng có mặt. |
| `IdentityLinker._chain_teams()` | -> {gốc chuỗi: đội có nhiều frame nhất \| -1}. |
| `IdentityLinker._chain_numbers(team)` | -> {gốc chuỗi: số áo \| -1}. 2 chuỗi cùng (đội, số) mà có mặt cùng lúc: chuỗi ít phiếu hơn mất số. |
| `IdentityLinker._player_id(root, number, team, role)` | A10, GK1, ?7, hoặc c<gốc chuỗi> khi chưa có số. |
| `IdentityLinker.run()` | -> ({(frame, track): (player_id, số áo \| -1, nguồn)}, {player_id: vai trò}, thống kê). |

### [stream2/pipeline/players/reid.py](stream2/pipeline/players/reid.py)

| Hàm | Mô tả |
|---|---|
| `class ConvLayer(cin, cout, k, stride, padding)` | Conv + BatchNorm + ReLU. |
| `ConvLayer.forward(x)` | Lan truyền xuôi. |
| `class Conv1x1(cin, cout)` | ConvLayer với kernel 1x1. |
| `class Conv1x1Linear(cin, cout)` | Conv 1x1 + BatchNorm, không có ReLU. |
| `Conv1x1Linear.forward(x)` | Lan truyền xuôi. |
| `class LightConv3x3(cin, cout)` | Conv 1x1 rồi conv 3x3 theo từng kênh. |
| `LightConv3x3.forward(x)` | Lan truyền xuôi. |
| `class ChannelGate(cin, reduction)` | Trọng số theo kênh, tính từ trung bình toàn ảnh. |
| `ChannelGate.forward(x)` | Lan truyền xuôi. |
| `class OSBlock(cin, cout, reduction)` | 4 nhánh có vùng nhìn khác nhau, cộng lại qua ChannelGate, nối tắt. |
| `OSBlock.forward(x)` | Lan truyền xuôi. |
| `class OSNet(channels, feature_dim)` | OSNet x1.0, bỏ lớp phân loại. |
| `OSNet.forward(x)` | Ảnh (N, 3, H, W) -> đặc trưng (N, 512). |
| `load_osnet(weights)` | Nạp OSNet từ checkpoint, bỏ lớp phân loại và tiền tố "module.". |
| `class Embedder(weights, device, batch)` | fp16 trên GPU (CPU: fp32), luôn chạy đúng 1 cỡ batch vì MPS phải biên dịch lại cho mỗi cỡ mới. Nạp trọng số và chạy thử 1 lần để biên dịch trước khi vào video. |
| `Embedder.__call__(crops)` | List ảnh BGR -> (N, 512), mỗi hàng chuẩn hoá L2. |

### [stream2/pipeline/players/reid_memory.py](stream2/pipeline/players/reid_memory.py)

| Hàm | Mô tả |
|---|---|
| `class CropStore(fps, size)` | Giữ crop cầu thủ mỗi `step` frame. Crop lớn hơn đầu vào của model thì thu nhỏ ngay để tiết kiệm RAM. size: (rộng, cao) đầu vào của model. |
| `CropStore.add(idx, frame, boxes, ids)` | Lưu crop của mọi cầu thủ, nếu tới lượt frame này. |
| `CropStore.megabytes()` | RAM đang dùng. |
| `class _Segment` | Đoạn liên tục của 1 player_id. |
| `_Segment.velocity(at_start)` | Vận tốc (px / frame) trong 15 frame ở đầu hoặc cuối đoạn. |
| `class _Group` | Mọi box của 1 cầu thủ đã nối, dùng cho nối dài. |
| `_motion_features(a, b)` | 7 đặc trưng chuyển động của cặp a -> b (đơn vị: chiều cao cầu thủ), None = không thể là 1 người. |
| `_nearest_frames(a, b)` | Vị trí 2 frame gần nhau nhất của 2 nhóm -> (vị trí trong a, vị trí trong b). |
| `class ReIDMemory(dets, pid, number, team, img, reads, emb, fps)` | link(short_pairs()) -> link(long_pairs()) -> guesses(). owner: {player_id: player_id sau khi nối}. dets: [(frame, track, x1, y1, x2, y2, class, shot)] của mọi box người; pid / number / team: {(frame, track): ...}; img: kết quả camera.image_points; reads: [(frame, track, nhãn, xác suất)]; emb: {(frame, track): ngoại hình} từ centre(). |
| `ReIDMemory._is_player(rows)` | Box đầu tiên là cầu thủ, không phải thủ môn. |
| `ReIDMemory._members()` | -> {owner: [các player_id gốc]}. |
| `ReIDMemory._segments()` | Yield các đoạn liên tục đủ dài, đội rõ ràng, không đổi mảnh camera. |
| `ReIDMemory._can_follow(a, b)` | Đoạn b có thể là a quay lại: cùng đội, cùng mảnh, không cùng có số áo, không cùng có mặt. |
| `ReIDMemory.short_pairs()` | [(player_id, player_id, đặc trưng)] cho các chỗ đứt ngắn. |
| `ReIDMemory._groups()` | -> {owner: _Group} cho các cầu thủ rõ đội và có >= 2 crop. |
| `ReIDMemory._similarities(groups)` | -> {(owner, owner): cosine} cho mọi cặp đồng đội có chung shot mà không cùng có mặt. |
| `ReIDMemory.long_pairs()` | [(owner, owner, đặc trưng)] cho cầu thủ quay lại sau hơn SHORT_GAP frame trong cùng shot. |
| `ReIDMemory.link(pairs, model)` | Nối tham lam từ điểm cao xuống; không gộp 2 người cùng có mặt hoặc cùng có số áo. -> số lần nối. |
| `ReIDMemory._guess_status(pid, number, pooled)` | Độ tin của số suy ra cho pid, xem guesses(). |
| `ReIDMemory.guesses()` | {player_id gốc chưa có số: (số suy ra \| -1, trạng thái)}. confirmed: lần đọc yếu của chính đoạn đó khớp; pooled: gộp lần đọc yếu của các đoạn đã nối thì đủ phiếu; inferred: chỉ nhờ liên kết; unsure: đọc yếu ra số khác. |
| `player_table(roles, dets, pid, number, team, reads)` | Bảng players cho tracks.json sau khi cắt / nối. roles: {player_id: vai trò} từ IdentityLinker. |
| `refine(dets, ident, roles, team_of, reads, img, store, embedder, fps, prof)` | Chạy cả 3 bước trên kết quả của IdentityLinker (ident, roles). -> (ident mới, {(frame, track): (số suy ra, trạng thái)}, bảng players, thống kê). |

### [stream2/pipeline/players/shared.py](stream2/pipeline/players/shared.py)

| Hàm | Mô tả |
|---|---|
| `find_root(parent, i)` | Gốc của i trong union-find, rút ngắn đường đi. parent: list hoặc dict. |
| `rows_by_pid(pids)` | pids: player_id theo từng hàng ('' = bỏ qua) -> {player_id: mảng số hàng}. |
| `main_team(teams)` | Đội chiếm đa số, bỏ qua -1 -> (đội \| -1, tỉ lệ). |
| `logistic(features, model)` | Xác suất của hồi quy logistic cho từng hàng đặc trưng. model: 1 mục trong reid_memory.json. |
| `unit(x)` | Chuẩn hoá L2 theo chiều cuối. |
| `mean_look(emb, rows)` | Ngoại hình trung bình của các hàng có embedding -> (vector \| None, số embedding). emb: {hàng: vector}. |
| `cosine(u, v)` | Độ giống nhau của 2 vector đã chuẩn hoá, 0 nếu thiếu 1 bên. |
| `centre(emb, team_of)` | {khoá: embedding thô} -> đã trừ trung bình đồng đội (cùng màu áo), chuẩn hoá. Bỏ box chưa rõ đội. |

### [stream2/pipeline/players/swap_cut.py](stream2/pipeline/players/swap_cut.py)

| Hàm | Mô tả |
|---|---|
| `class SwapCutter(dets, pid, number, team, reads, fps)` | select() -> embed các crop được chọn -> cut(). Mỗi box là 1 hàng, theo thứ tự trong dets. dets: [(frame, track, x1, y1, x2, y2, class, shot)] theo thứ tự frame; pid / number / team: {(frame, track): ...}; reads: [(frame, track, nhãn, xác suất)]. |
| `SwapCutter._measure_touch(boxes)` | Với mỗi box: cover = bị ai đó đè, touch = bị đồng đội đè, partner = hàng của đồng đội đang chạm \| -1. |
| `SwapCutter._clean_runs(rows)` | Các đoạn liên tục, cùng track, không chạm đồng đội. |
| `SwapCutter._least_covered(rows)` | Hàng ít bị che nhất, bằng nhau thì lấy hàng đầu. |
| `SwapCutter._select_in_run(run, available)` | Tối đa 3 hàng của 1 đoạn sạch: đầu, cuối, giữa. |
| `SwapCutter.select(available)` | Khoá của các crop cần embed, chọn trong available. |
| `SwapCutter._look(rows)` | Ngoại hình trung bình của các hàng, hoặc None. |
| `SwapCutter._near(rows, when)` | Các hàng cách thời điểm when không quá WINDOW. |
| `SwapCutter._look_beside(pid, when, before)` | Ngoại hình của pid ngay trước hoặc ngay sau thời điểm when, hoặc None. |
| `SwapCutter._swap_score(pid, middle, look_a, look_b, end_a, start_b)` | Đổi chéo với đồng đội hay chạm nhất thì khớp hơn bao nhiêu, None = không so được. |
| `SwapCutter._features(pid, k)` | Đặc trưng ở ranh giới giữa đoạn sạch k và k + 1, theo thứ tự của mục "cut" trong reid_memory.json. |
| `SwapCutter._cut_times(model)` | -> {player_id: [thời điểm cắt]}. |
| `SwapCutter._split_pid(pid, times)` | Cắt 1 player_id, bỏ phiếu lại -> [(player_id cũ, thứ tự mảnh, các hàng, số áo)]. |
| `SwapCutter.cut(emb, model)` | emb: kết quả centre(). -> (pid mới, số áo mới, số lần cắt), 2 dict theo (frame, track) của mọi box có pid. |

### [stream2/pipeline/players/team.py](stream2/pipeline/players/team.py)

| Hàm | Mô tả |
|---|---|
| `class _Sample` | Màu áo của 1 box. |
| `jersey_feature(crop)` | Crop BGR -> (đặc trưng FEAT_DIM chiều, màu BGR trung bình của pixel áo), None nếu quá ít pixel. |
| `_cluster(X, seed)` | KMeans 2 cụm -> (nhãn, tâm). Đội 0 = cụm đông hơn, để đánh số ổn định giữa các lần chạy. |
| `_outlier_limits(X, labels, centers)` | Khoảng cách tối đa tới tâm của mỗi cụm: median + TEAM_OUTLIER_MAD x MAD. |
| `_nearest_team(features, centers, limits)` | Đội gần nhất của từng mẫu, -1 nếu xa cả 2 tâm. |
| `_smooth(labels)` | Đa số trong cửa sổ ±TEAM_SMOOTH mẫu (bỏ qua -1); hoà thì giữ nhãn gốc. |
| `class TeamClassifier(seed)` | add() trong lúc video chạy -> fit() khi hết video -> team_at(), track_summary(). seed: cho kết quả lặp lại được. |
| `TeamClassifier.add(track, frame_idx, crop)` | Thêm mẫu màu áo của 1 box. |
| `TeamClassifier._fit_samples(tracks)` | Tối đa TEAM_FIT_SAMPLES mẫu ngẫu nhiên mỗi track, để track dài không lấn át. |
| `TeamClassifier.fit(roles)` | roles: track -> player \| goalkeeper. -> thông tin để ghi vào tracks.json. |
| `TeamClassifier._team_info(team, colors, center)` | Số track, màu hiển thị và tên màu của 1 đội. |
| `TeamClassifier.team_at(track, frame_idx)` | Đội của track ở frame này = nhãn mẫu gần nhất theo thời gian, -1 nếu chưa rõ. |
| `TeamClassifier.track_summary(track)` | team = đội chiếm đa số; team_conf = tỉ lệ; team_switches = số lần đổi đội (dấu hiệu đổi ID). |
| `describe(center)` | Tên 2 màu chiếm ưu thế trong tâm cụm (chỉ để in log). |
| `vivid(bgr)` | Tăng S, V để màu áo dễ nhìn trên video (màu trung bình bị tối vì bóng, da, số áo). Áo không màu giữ nguyên. |
| `text_ink(bgr)` | Chữ đen trên nền sáng, chữ trắng trên nền tối. |

### [stream2/pipeline/track/propagate.py](stream2/pipeline/track/propagate.py)

| Hàm | Mô tả |
|---|---|
| `class BoxPropagator()` | Mỗi frame: step() để dời box (nếu không detect), rồi seed() với track vừa cập nhật. Chưa có box nào. |
| `BoxPropagator._set_frame(frame)` | Cập nhật ảnh xám, bỏ qua nếu vẫn là frame đó. |
| `BoxPropagator.seed(frame, live, flow_boxes)` | Lấy track vừa cập nhật (Tracker.live) làm điểm xuất phát cho frame sau. flow_boxes: box đã đưa vào tracker ở frame này; có thì dùng nó thay cho box Kalman đã làm mượt. |
| `BoxPropagator.step(frame)` | -> (boxes xyxy, confs, clss) dời từ frame trước sang frame này. |
| `BoxPropagator._flow(frame)` | Box đã dời, chưa cắt theo khung hình. |

### [stream2/pipeline/track/tracker.py](stream2/pipeline/track/tracker.py)

| Hàm | Mô tả |
|---|---|
| `class ExternalGMC()` | Thay GMC của ultralytics. warp được đặt trước mỗi lần cập nhật tracker và chỉ dùng 1 lần. Mặc định camera đứng yên. |
| `ExternalGMC.apply(raw_frame, detections)` | Tracker gọi để lấy warp của frame này. |
| `ExternalGMC.reset_params()` | Đặt lại camera đứng yên. |
| `class Tracker()` | update*() -> mảng [x1, y1, x2, y2, track_id, score, class, vị trí trong đầu vào] của các track đã xác nhận. Tạo tracker theo config.TRACKER. |
| `Tracker.set_camera_motion(affine)` | affine 2x3 frame trước -> frame này, None = coi như đứng yên. Gọi trước update*(). |
| `Tracker.update(boxes, conf, cls, frame)` | Cập nhật bằng box của detector. |
| `Tracker.update_from_flow(boxes, conf, cls, frame)` | Cập nhật bằng box dời theo optical flow. Box này không được tạo track mới. |
| `Tracker.live()` | Các track vừa được cập nhật ở frame này, kể cả track chưa xác nhận. |

### [stream2/run.py](stream2/run.py)

| Hàm | Mô tả |
|---|---|
| `parse_args()` | Tham số dòng lệnh. |
| `main()` | Xử lý lần lượt từng video. |
