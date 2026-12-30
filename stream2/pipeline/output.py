"""Ghi kết quả (json, csv) và video có nhãn."""
import csv
import json
from bisect import bisect_left
from collections import defaultdict

import cv2
from tqdm import tqdm

import config
from pipeline.common.video import VideoSink
from pipeline.players.team import text_ink

BLACK, YELLOW, GREEN, GRAY = (0, 0, 0), (0, 255, 255), (0, 220, 0), (160, 160, 160)
GOALKEEPER_COLOR = (0, 215, 255)
SOURCE_MARK = {"linked": "*", "uncertain": "?"}           # ký hiệu sau số áo trên video
DETECTION_COLUMNS = ["frame", "track_id", "x1", "y1", "x2", "y2", "det_conf", "jersey_number", "number_source",
                     "player_id", "class", "team", "shot_id", "number_guess", "guess_status"]


def _write_csv(path, header, rows):
    """Ghi 1 file csv."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def _write_json(path, data, ensure_ascii=True):
    """Ghi 1 file json. ensure_ascii=False: giữ nguyên chữ tiếng Việt."""
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=ensure_ascii)


def _detection_row(b, res):
    """1 dòng của detections.csv."""
    pid, number, source = res.ident[b.key]
    guess, status = res.guess.get(b.key, (-1, ""))
    team = res.team_of.get(b.key, -1)
    return [b.frame, b.track, b.x1, b.y1, b.x2, b.y2, f"{b.conf:.3f}", number, source, pid, b.role, team, b.shot,
            guess, status]


def write_results(out_dir, src, fps, size, an, res, timing):
    """Ghi mọi file kết quả trừ video."""
    _write_json(out_dir / "tracks.json", {
        "source": str(src), "fps": fps, "frame_size": list(size), "frames": an.n_frames, "shots": an.n_shots,
        **res.info, "players": res.players, "tracks": res.tracks, "det_every": config.DET_EVERY,
        "pred_frames": an.flow_frames})
    _write_json(out_dir / "timing.json", timing, ensure_ascii=False)
    _write_csv(out_dir / "detections.csv", DETECTION_COLUMNS, (_detection_row(b, res) for b in an.boxes))
    _write_csv(out_dir / "reads.csv", ["frame", "track_id", "label", "prob"],
               ((frame, track, label, f"{prob:.3f}") for frame, track, label, prob in an.reads))
    _write_csv(out_dir / "ball.csv", ["frame", "cx", "cy", "w", "conf"],
               ((frame, f"{cx:.1f}", f"{cy:.1f}", f"{w:.1f}", f"{conf:.3f}")
                for frame, (cx, cy, w, conf) in sorted(an.ball.items())))


def ball_at(ball, keys, idx):
    """Bóng ở frame idx, nội suy giữa 2 keyframe liền kề, None nếu không rõ. keys = sorted(ball)."""
    if idx in ball:
        return ball[idx]
    k = bisect_left(keys, idx)
    if k == 0 or k == len(keys):
        return None
    before, after = keys[k - 1], keys[k]
    if after - before > config.DET_EVERY:
        return None
    t = (idx - before) / (after - before)
    return tuple(a + (b - a) * t for a, b in zip(ball[before], ball[after]))


def _box_color(b, number, res, palette):
    """Màu áo của đội; chưa rõ đội thì theo vai trò, rồi theo có số áo hay chưa."""
    team = res.team_of.get(b.key, -1)
    if team in palette:
        return palette[team]
    if res.roles[b.track] == "goalkeeper":
        return GOALKEEPER_COLOR
    return GREEN if number > 0 else GRAY


def _draw_player(frame, b, res, palette):
    """Vẽ box và nhãn '#số' ('*' = số nhờ nối track, '?' = chưa chắc)."""
    _, number, source = res.ident[b.key]
    color = _box_color(b, number, res, palette)
    cv2.rectangle(frame, (b.x1, b.y1), (b.x2, b.y2), BLACK, 4)        # viền đen để thấy cả áo trắng / đen
    cv2.rectangle(frame, (b.x1, b.y1), (b.x2, b.y2), color, 2)
    if number <= 0:
        return
    text = f"#{number}" + SOURCE_MARK.get(source, "")
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(frame, (b.x1, b.y1 - h - 6), (b.x1 + w + 4, b.y1), color, -1)
    cv2.putText(frame, text, (b.x1 + 2, b.y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_ink(color), 2)


def _draw_ball(frame, ball):
    """Vẽ bóng = vòng vàng."""
    cx, cy, w, _ = ball
    center, radius = (int(cx), int(cy)), max(7, int(w * 0.7))
    cv2.circle(frame, center, radius, BLACK, 4)
    cv2.circle(frame, center, radius, YELLOW, 2)


def render(frames, dst, an, res, fps, size):
    """Ghi video có box, số áo và bóng."""
    teams = res.info["teams"]
    palette = {t["team"]: tuple(t["color_bgr"]) for t in teams["teams"]} if teams["ok"] else {}
    boxes_at = defaultdict(list)
    for b in an.boxes:
        boxes_at[b.frame].append(b)
    ball_frames = sorted(an.ball)
    sink = VideoSink(dst, fps, size)
    for idx, frame in tqdm(frames, total=an.n_frames, desc="render"):
        for b in boxes_at[idx]:
            _draw_player(frame, b, res, palette)
        ball = ball_at(an.ball, ball_frames, idx)
        if ball is not None:
            _draw_ball(frame, ball)
        sink.write(frame)
    sink.close()


def print_summary(name, an, res, timing):
    """In tóm tắt kết quả 1 video."""
    teams, link, memory = res.info["teams"], res.info["link"], res.info["memory"]
    print(f"\n[{name}] {an.n_frames} frame, {an.n_shots} shot, {timing['ms_per_frame']} ms/frame không tính render "
          f"(trong video {timing['analyse_s']} s + hết video {timing['identify_s']} s)")
    if teams["ok"]:
        for t in teams["teams"]:
            print(f"  đội {'AB'[t['team']]}: {t['n_tracks']} track, màu {t['dominant']}")
    else:
        print(f"  không chia được đội: {teams['reason']}")
    print(f"  nối track đứt: {link['segments']} đoạn, nối {link['links']} lần")
    print(f"  memory: cắt {memory['cuts']} chỗ nghi lẫn đồng đội, nối thêm {memory['links_short']} chỗ đứt ngắn + "
          f"{memory['links_long']} lần mất dấu lâu, giữ {memory['crops']} crop ({memory['crops_mb']} MB)")
    named = sorted((p["team"], p["number"], pid) for pid, p in res.players.items() if p["number"] > 0)
    names = ", ".join(pid for _, _, pid in named)
    print(f"  {len(res.players)} player_id, {len(named)} có số áo: {names}")
