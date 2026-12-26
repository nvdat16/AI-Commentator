"""Chạy lại bước định danh (IdentityLinker) từ output CSV của run.py — không cần GPU, không chạy lại video.

    python tools/offline/relink.py outputs/<run>/<video>                       # -> outputs/<run>/<video>/relink/
    python tools/offline/relink.py outputs/<run>/<video> --no-enc-split --out /tmp/x
    python tools/offline/relink.py outputs/<run>/<video> --set ENC_R=2.0 LINK_AMBIGUITY=0.2

Đọc detections.csv (đội, class), positions.csv (vị trí đã làm mượt, role sau khi chia đội), reads.csv, tracks.json
(fps). Ghi detections.csv / positions.csv / tracks.json mới (cột jersey_number, number_source, player_id thay bằng
kết quả nối mới) + links.json, để chạy tools/compare/far_report.py trên đó và so sánh tham số.
Lưu ý: số áo của trọng tài / detection không thuộc đoạn nào giữ nguyên như file gốc.
"""
import argparse
import csv
import json
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from pipeline.detect.ball import bridges as ball_bridges  # noqa: E402
from pipeline.players.identity import IdentityLinker, presplit, remap  # noqa: E402


def role_of(name):
    n = str(name).lower()
    if n in ("goalkeeper", "goalie"):
        return "goalkeeper"
    if n in config.REFEREE_CLASS_NAMES:
        return "referee"
    return "player"


def load_run(run: Path):
    """Đọc output của run.py -> (dict dữ liệu cho IdentityLinker.run + các dòng CSV gốc, fps)."""
    meta = json.loads((run / "tracks.json").read_text())
    with open(run / "detections.csv") as f:
        det_rows = list(csv.DictReader(f))
    pos_rows = []
    if (run / "positions.csv").exists():                                  # không có = run không --minimap
        with open(run / "positions.csv") as f:
            pos_rows = list(csv.DictReader(f))
    with open(run / "reads.csv") as f:
        reads = [(int(r["frame"]), int(r["track_id"]), r["label"], float(r["prob"])) for r in csv.DictReader(f)]
    dets = [(int(r["frame"]), int(r["track_id"])) for r in det_rows]
    team_of = {(int(r["frame"]), int(r["track_id"])): int(r["team"]) for r in det_rows}
    positions = {(int(r["frame"]), int(r["track_id"])): (float(r["x_m"]), float(r["y_m"])) for r in pos_rows}
    role_pos = {int(r["track_id"]): r["role"] for r in pos_rows}           # sau khi chia đội (GK -> player)
    cls_votes = defaultdict(Counter)
    for r in det_rows:
        cls_votes[int(r["track_id"])][r["class"]] += 1
    role_meta = {int(k): v.get("role") for k, v in meta.get("tracks", {}).items()}
    roles = {t: role_pos.get(t) or role_meta.get(t) or role_of(v.most_common(1)[0][0]) for t, v in cls_votes.items()}
    return {"meta": meta, "det_rows": det_rows, "pos_rows": pos_rows, "reads": reads, "dets": dets,
            "team_of": team_of, "positions": positions, "roles": roles}, meta.get("fps", 25.0)


def load_img(run: Path, det_rows, cfg=config):
    """detections.csv + camera_motion.npz -> {(frame, track): (x, y, h, mảnh)} cho IdentityLinker.run(img=)."""
    from pipeline.common.camera import image_points, load_npz
    motion, hd = load_npz(run / "camera_motion.npz")
    boxes = {(int(r["frame"]), int(r["track_id"])): tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2"))
             for r in det_rows}
    shot_of = {int(r["frame"]): int(r["shot_id"]) for r in det_rows if r.get("shot_id", "") != ""}
    return image_points(boxes, motion, shot_of, hd, getattr(cfg, "LINK_IMG_MAX_HOLD", 5),
                        getattr(cfg, "LINK_IMG_HD_BREAK", 0.25))


def make_cfg(overrides=(), enc_split=None, sum_th=None):
    """Hằng số config.py (+ override KEY=VALUE) -> (cfg, voter_kw)."""
    cfg = types.SimpleNamespace(**{k: getattr(config, k) for k in dir(config) if k.isupper()})
    if enc_split is not None:
        cfg.ENC_SPLIT = enc_split
    for kv in overrides:
        k, v = kv.split("=", 1)
        if not hasattr(cfg, k):
            raise SystemExit(f"--set: config không có {k}")
        old = getattr(cfg, k)
        setattr(cfg, k, v.lower() in ("1", "true") if isinstance(old, bool) else type(old)(v))
    voter_kw = dict(filter_threshold=cfg.FILTER_THRESHOLD, sum_threshold=sum_th or cfg.SUM_THRESHOLD,
                    use_bias=cfg.USE_BIAS, min_agree=cfg.VOTE_MIN_AGREE, agree_prob=cfg.VOTE_AGREE_PROB,
                    agree_share=cfg.VOTE_AGREE_SHARE)                   # giống run.py voter_kw
    return cfg, voter_kw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None, help="mặc định <run_dir>/relink")
    ap.add_argument("--enc-split", action=argparse.BooleanOptionalAction, default=config.ENC_SPLIT)
    ap.add_argument("--sum-th", type=float, default=config.SUM_THRESHOLD)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override hằng số trong config.py")
    ap.add_argument("--ball", action=argparse.BooleanOptionalAction, default=False,
                    help="nối qua cắt cảnh bằng người giữ bóng (cần <run_dir>/ball.csv của run.py --ball)")
    ap.add_argument("--replays", default=None,
                    help="replays.json (tools/xcut/replay_flags.py): shot nằm phần lớn trong replay không dùng để nối qua cắt cảnh")
    ap.add_argument("--emb", default=None, help="file .npz embedding re-ID (tools/offline/reid_bench.py embed) -> linker dùng re-ID")
    ap.add_argument("--img", action=argparse.BooleanOptionalAction, default=False,
                    help="nối cả đoạn không có vị trí trên sân theo toạ độ ảnh đã bù camera (cần <run_dir>/camera_motion.npz)")
    ap.add_argument("--no-pitch", action="store_true", help="bỏ vị trí trên sân (đo riêng phần nối theo ảnh)")
    ap.add_argument("--hide-numbers", action="store_true",
                    help="linker không thấy số áo đọc được (đo khả năng nối thuần vị trí / ngoại hình, chấm bằng số áo thật)")
    ap.add_argument("--presplit", action=argparse.BooleanOptionalAction, default=None,
                    help="tách track (split_track) trước khi nối; mặc định: config.LINK_PRESPLIT (giống run.py)")
    a = ap.parse_args()
    run = Path(a.run_dir)
    if (run / "detections.csv").exists():
        relink_one(run, Path(a.out) if a.out else run / "relink", a)
        return
    clips = sorted(c for c in run.iterdir() if (c / "detections.csv").exists())   # thư mục nhiều clip (GSR)
    out = Path(a.out) if a.out else run.with_name(run.name + "_relink")
    tot = Counter()
    for c in clips:
        st = relink_one(c, out / c.name, a, quiet=True)
        tot.update({k: st[k] for k in ("links", "links_img", "img_candidates", "dets_linked", "dets_read",
                                       "dets_total", "skipped_crowd", "skipped_ambiguous")})
    print(f"{len(clips)} clip -> {out}: {dict(tot)}")


def relink_one(run, out, a, quiet=False):
    out.mkdir(parents=True, exist_ok=True)
    d, fps = load_run(run)
    det_rows, pos_rows, reads = d["det_rows"], d["pos_rows"], d["reads"]
    det_header = list(det_rows[0].keys()) if det_rows else []
    pos_header = list(pos_rows[0].keys()) if pos_rows else []
    meta = d["meta"]
    cfg, voter_kw = make_cfg(a.set, enc_split=a.enc_split, sum_th=a.sum_th)
    linker = IdentityLinker(fps, cfg, voter_kw)
    emb = None
    if a.emb:
        import numpy as np
        z = np.load(a.emb)
        emb = {(int(f), int(t)): e for f, t, e in zip(z["frame"], z["track"], z["emb"])}
    br = None
    if a.ball:
        ball = {}
        with open(run / "ball.csv") as f:
            for r in csv.DictReader(f):
                ball[int(r["frame"])] = (float(r["cx"]), float(r["cy"]), float(r["w"]), float(r["conf"]))
        rbf = defaultdict(list)
        shot_of = {}
        for r in det_rows:
            fr = int(r["frame"])
            rbf[fr].append((int(r["track_id"]), *(float(r[c]) for c in ("x1", "y1", "x2", "y2"))))
            shot_of[fr] = int(r["shot_id"])
        br, bstats, _ = ball_bridges(rbf, ball, shot_of, meta["frame_size"][1], d["roles"], d["team_of"], fps, cfg)
        print("ball:", bstats)
    shot_of = {int(r["frame"]): int(r["shot_id"]) for r in det_rows if r.get("shot_id", "") != ""}
    skip = set()
    if a.replays:
        rr = json.loads(Path(a.replays).read_text())["replay_ranges"]
        in_rep, tot = Counter(), Counter()
        for f, k in shot_of.items():
            tot[k] += 1
            in_rep[k] += any(lo <= f <= hi for lo, hi in rr)
        skip = {k for k in tot if in_rep[k] > 0.5 * tot[k]}
        print(f"replay: {len(rr)} đoạn -> bỏ {len(skip)} shot khi nối qua cắt cảnh: {sorted(skip)}")
    img = load_img(run, det_rows, cfg) if a.img else None
    if a.no_pitch:
        d["positions"] = {}
    l_dets, l_team, l_roles, l_reads, l_pos = d["dets"], d["team_of"], d["roles"], reads, d["positions"]
    vid = {}
    if (a.presplit if a.presplit is not None else (cfg.LINK_PRESPLIT and not a.ball)) and cfg.SPLIT_TRACKS:
        vid, _ = presplit(l_dets, l_team, reads, l_roles, voter_kw, cfg)
        l_dets, l_team, l_roles, l_reads, l_pos, img = remap(vid, l_dets, l_team, l_roles, reads, l_pos, img)
    ident, players, stats = linker.run(l_dets, l_pos, l_team, l_roles, [] if a.hide_numbers else l_reads, emb=emb,
                                       bridges=br, shot_of=shot_of, skip_shots=skip, img=img)
    if vid:
        ident = {(f, t): ident[(f, vid.get((f, t), t))] for f, t in d["dets"] if (f, vid.get((f, t), t)) in ident}

    def patch(rows, header, path):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header)
            w.writeheader()
            for r in rows:
                k = (int(r["frame"]), int(r["track_id"]))
                if k in ident:
                    pid, num, src = ident[k]
                    r = {**r, "player_id": pid, "jersey_number": num, "number_source": src}
                w.writerow(r)

    patch(det_rows, det_header, out / "detections.csv")
    if pos_rows:
        patch(pos_rows, pos_header, out / "positions.csv")
    with open(out / "reads.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "track_id", "label", "prob"])
        w.writerows(reads)
    meta = {**meta, "link": stats, "players": players, "relink": {"img": a.img, "no_pitch": a.no_pitch, "enc_split": a.enc_split, "set": a.set, "emb": a.emb, "ball": a.ball, "hide_numbers": a.hide_numbers}}
    (out / "tracks.json").write_text(json.dumps(meta, indent=2))
    (out / "links.json").write_text(json.dumps(linker.links, indent=1))
    if linker.xcut:
        (out / "xcut_links.json").write_text(json.dumps({"transitions": stats["xcut_transitions"],
                                                         "links": linker.xcut_links,
                                                         "candidates": getattr(linker, "xcut_cands", [])}, indent=1))
    if a.ball:
        (out / "ball_links.json").write_text(json.dumps(linker.ball_links, indent=1))

    if quiet:
        return stats
    n = max(stats["dets_total"], 1)
    print(f"[{run}] enc_split={a.enc_split} {' '.join(a.set)}" + (f" emb={Path(a.emb).name}" if a.emb else ""))
    if a.emb:
        print(f"  re-ID: {stats['crowd_resolved_by_reid']} cặp đám đông được ngoại hình phân định -> nối {stats['links_reid']}")
    print(f"  {stats['segments']} đoạn -> nối {stats['links']} ({stats['solver']}; qua lần gặp {stats['encounter_links']}), bỏ mập mờ "
          f"{stats['skipped_ambiguous']}, bỏ đông người {stats['skipped_crowd']}, khác số {stats['skipped_number_conflict']}"
          + (f" | theo ảnh: {stats['img_candidates']} ứng viên -> nối {stats['links_img']}" if a.img else ""))
    if linker.xcut:
        print(f"  qua cắt cảnh: {len(stats['xcut_transitions'])} lần chuyển shot rộng -> nối {stats['links_xcut']}, "
              f"bỏ mập mờ {stats['xcut_skipped_ambiguous']}")
    print(f"  gặp đồng đội {stats['encounters']} lần, đoạn E gắn lại {stats['encounter_segments_attached']}/"
          f"{stats['encounter_segments']}")
    print(f"  detection có số: tự đọc {100 * stats['dets_read'] / n:.1f}% + nhờ nối {100 * stats['dets_linked'] / n:.1f}%"
          f" + không chắc {100 * stats['dets_uncertain'] / n:.1f}% | {stats['players_with_number']} cầu thủ có số | "
          f"trùng ID trong 1 frame: {stats['dup_frame_ids']} | hạ số (chồng thời gian): {stats['demoted_same_frame']}")
    on_map = [ident[k] for k in d["positions"] if k in ident]
    print(f"  minimap: {100 * sum(1 for v in on_map if v[1] > 0) / max(len(on_map), 1):.1f}% chấm cầu thủ có số áo "
          f"({len(on_map)} chấm)" + (f" | nối bóng: {stats['ball_bridges']}" if a.ball else ""))
    print(f"  -> {out}")

    return stats

if __name__ == "__main__":
    main()
