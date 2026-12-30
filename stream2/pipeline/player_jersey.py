"""Pipeline offline: analyse() trong lúc video chạy, identify() khi hết video (chia đội, nối track đứt, sửa danh tính bằng
memory ngoại hình)."""
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import config
from pipeline.analyser import VideoAnalyser
from pipeline.common.camera import image_points
from pipeline.common.device import pick_device
from pipeline.common.profiler import StepTimer
from pipeline.common.video import read_frames, source_name, video_info
from pipeline.detect.detector import KeyDetector
from pipeline.jersey.reader import JerseyReader
from pipeline.output import render, write_results
from pipeline.players.identity import IdentityLinker
from pipeline.players.reid import Embedder
from pipeline.players.reid_memory import refine


@dataclass
class Result:
    """Kết quả cuối. Các dict theo khoá (frame, track)."""
    team_of: dict                 # đội 0 | 1 | -1
    ident: dict                   # (player_id, số áo | -1, nguồn)
    guess: dict                   # (số suy ra, trạng thái), chỉ các box có số suy ra
    roles: dict                   # track -> player | goalkeeper
    tracks: dict
    players: dict
    info: dict                    # thống kê: teams, link, memory


def check_models(models_dir):
    """Dừng và in tên các file model còn thiếu."""
    needed = [config.DET_MODEL, *(models_dir / name for name in config.MODEL_FILES)]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise SystemExit("Thiếu model:\n  " + "\n  ".join(missing) + "\nChạy `python download_models.py`; model tự train "
                         "thì copy tay vào thư mục models (xem README).")


def track_roles(boxes):
    """-> {track: class xuất hiện nhiều nhất}."""
    votes = defaultdict(Counter)
    for b in boxes:
        votes[b.track][b.role] += 1
    return {track: count.most_common(1)[0][0] for track, count in votes.items()}


def track_table(an, roles, ident, has_teams):
    """Bảng tracks cho tracks.json."""
    frames, player_ids = defaultdict(list), defaultdict(Counter)
    for b in an.boxes:
        frames[b.track].append(b.frame)
        player_ids[b.track][ident[b.key][0]] += 1
    table = {}
    for t in sorted(frames):
        number, weight = an.voter.best(t)
        votes = sorted(an.voter.weights(t).items(), key=lambda item: -item[1])
        team = an.teams.track_summary(t) if has_teams else {}
        table[t] = {"role": roles[t], **team, "jersey_number": number, "weight": round(weight, 3),
                    "votes": {str(n): round(w, 3) for n, w in votes},
                    "first_frame": frames[t][0], "last_frame": frames[t][-1], **an.read_stats[t],
                    "str_reads": len(an.voter.reads.get(t, [])), "player_ids": dict(player_ids[t])}
    return table


class PlayerJerseyPipeline:
    """Nạp model 1 lần, xử lý được nhiều video."""

    def __init__(self, models_dir=config.MODELS_DIR, device="auto"):
        """device: auto | cuda | mps | cpu."""
        models_dir = Path(models_dir)
        check_models(models_dir)
        self.device = pick_device(device)
        print(f"[init] device={self.device}, models={models_dir}")
        self.detector = KeyDetector(self.device)
        self.reader = JerseyReader(models_dir, self.device)
        self.embedder = Embedder(models_dir / config.REID_FILE, self.device)

    def analyse(self, frames, fps=25.0, total=None, prof=None):
        """frames: iterator (số frame, ảnh BGR), số frame tăng dần liên tục từ 0. -> Analysis."""
        analyser = VideoAnalyser(self.detector, self.reader, self.device, fps, prof or StepTimer())
        return analyser.run(frames, total)

    def identify(self, an, fps=25.0, prof=None):
        """Các bước chỉ chạy được khi đã xem hết video. an: kết quả analyse(). -> Result."""
        prof = prof or StepTimer()
        roles, team_of = track_roles(an.boxes), {}
        with prof("4a. chia đội", len(roles)):
            team_info = an.teams.fit(roles)
            if team_info["ok"]:
                roles.update({t: "player" for t in an.teams.as_player})
                team_of = {b.key: an.teams.team_at(b.track, b.frame) for b in an.boxes}

        with prof("4b. nối track đứt", len(an.boxes)):
            corners = {b.key: (b.x1, b.y1, b.x2, b.y2) for b in an.boxes}
            shot_of = {b.frame: b.shot for b in an.boxes}
            points = image_points(corners, an.motion, shot_of, an.hist_diff)
            linker = IdentityLinker(list(corners), team_of, roles, an.reads, points, fps)
            ident, player_roles, link_info = linker.run()

        dets = [(b.frame, b.track, b.x1, b.y1, b.x2, b.y2, b.role, b.shot) for b in an.boxes]
        ident, guess, players, memory_info = refine(dets, ident, player_roles, team_of, an.reads, points, an.crops,
                                                    self.embedder, fps, prof)
        tracks = track_table(an, roles, ident, has_teams=bool(team_of))
        info = {"teams": team_info, "link": link_info, "memory": memory_info}
        return Result(team_of, ident, guess, roles, tracks, players, info)

    def process_video(self, src, out_root, max_frames=0, video=True):
        """Xử lý 1 video, ghi kết quả vào <out_root>/<tên video>/. -> (Analysis, Result, bảng thời gian)."""
        name = source_name(src)
        out_dir = Path(out_root) / name
        out_dir.mkdir(parents=True, exist_ok=True)
        fps, total, size = video_info(src)
        if max_frames:
            total = min(total or max_frames, max_frames)
        prof = StepTimer()
        t0 = time.perf_counter()
        an = self.analyse(read_frames(src, max_frames), fps, total, prof)
        if not an.n_frames:
            raise SystemExit(f"Không đọc được frame nào từ {src}")
        t1 = time.perf_counter()
        res = self.identify(an, fps, prof)
        t2 = time.perf_counter()
        an.crops.crops.clear()                                   # trả RAM trước khi render
        if video:
            with prof("6. render video", an.n_frames):
                render(read_frames(src, max_frames), out_dir / f"{name}_jersey.mp4", an, res, fps, size)
        timing = prof.summary(an.n_frames, time.perf_counter() - t0)
        timing.update(device=self.device, analyse_s=round(t1 - t0, 2), identify_s=round(t2 - t1, 2),
                      ms_per_frame=round((t2 - t0) * 1000 / an.n_frames, 2))     # không tính render
        write_results(out_dir, src, fps, size, an, res, timing)
        return an, res, timing
