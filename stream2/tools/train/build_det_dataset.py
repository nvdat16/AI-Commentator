"""Build a ~10k-image YOLO detection dataset from SoccerNet-v3 (dataset/**/Labels-v3.json + Frames-v3.zip).

Classes: 0 player, 1 goalkeeper, 2 referee (main + side), 3 ball, 4 staff (subs warming up, coaches,
medics). Wall / flag / card are dropped
(kept in meta as `dropped`). Images are copied byte-for-byte (original PNG, original resolution).

Selection
  - official SoccerNet split (by game) is kept: train / valid -> val / test
  - eligible: height >= --min-height, >= 1 player/goalkeeper box, no "Wall of players" box
  - per split: --action-frac actions, rest replays; round-robin across games so every game contributes
    about equally (max diversity of kits / stadiums / lighting)

Output (--out)
  images/{train,val,test}/<gameidx>_<orig>.png
  labels/{train,val,test}/<gameidx>_<orig>.txt   YOLO: cls cx cy w h (normalised)
  meta/{train,val,test}.jsonl                    one line per image; meta["boxes"][i] <-> line i of the .txt
                                                 boxes carry jersey number, SoccerNet ID, team side, original class
  games.csv, data.yaml, stats.json

Usage
  python tools/train/build_det_dataset.py --dry-run          # selection + size estimate only
  python tools/train/build_det_dataset.py                    # build
  .venv/bin/python tools/train/build_det_dataset.py --viz 50 # draw 50 random images to <out>/_viz (needs cv2)
"""
import argparse
import collections
import csv
import json
import random
import struct
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CLASSES = ["player", "goalkeeper", "referee", "ball", "staff"]
CLASS_MAP = {
    "Player team left": 0, "Player team right": 0,
    "Goalkeeper team left": 1, "Goalkeeper team right": 1,
    "Main referee": 2, "Side referee": 2,
    "Ball": 3,
    "Staff members": 4,
}
SPLIT_DIR = {"train": "train", "valid": "val", "test": "test"}


def load_games(src):
    files = sorted(src.glob("*/*/*/Labels-v3.json"))
    return [(i, f.parent, json.loads(f.read_text())) for i, f in enumerate(files)]


def eligible(im, min_h):
    m = im["imageMetadata"]
    if m["height"] < min_h:
        return False
    cls = [b["class"] for b in im["bboxes"]]
    if "Wall of players" in cls:
        return False
    return any(c in CLASS_MAP and CLASS_MAP[c] in (0, 1) for c in cls)


def round_robin(pools, k, rng):
    """pools: {game: [items]} (shuffled in place). Take k items spreading evenly over games."""
    out, games = [], [g for g in pools if pools[g]]
    while len(out) < k and games:
        rng.shuffle(games)
        for g in games:
            out.append(pools[g].pop())
            if len(out) == k:
                break
        games = [g for g in games if pools[g]]
    return out


def select(games, args):
    rng = random.Random(args.seed)
    # (split, kind) -> game_idx -> [(game_idx, kind, name)]
    pools = collections.defaultdict(lambda: collections.defaultdict(list))
    for gi, _, d in games:
        for kind, sec in (("action", "actions"), ("replay", "replays")):
            for name in sorted(d[sec]):
                im = d[sec][name]
                if eligible(im, args.min_height):
                    pools[(im["imageMetadata"]["set"], kind)][gi].append((gi, kind, name))
    for p in pools.values():
        for lst in p.values():
            rng.shuffle(lst)

    fracs = dict(zip(["train", "valid", "test"], args.split_frac))
    chosen = {}
    for split, frac in fracs.items():
        n = round(args.total * frac)
        n_act = round(n * args.action_frac)
        acts = round_robin(pools[(split, "action")], n_act, rng)
        reps = round_robin(pools[(split, "replay")], n - len(acts), rng)
        if len(acts) + len(reps) < n:  # not enough replays -> top up with remaining actions
            acts += round_robin(pools[(split, "action")], n - len(acts) - len(reps), rng)
        chosen[split] = sorted(acts + reps)
    return chosen


def png_size(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    w, h = struct.unpack(">II", data[16:24])
    return w, h


def convert(im, W, H, stem_of):
    m = im["imageMetadata"]
    yolo, boxes, dropped = [], [], []
    for b in im["bboxes"]:
        p = b["points"]
        x1, x2 = sorted((p["x1"], p["x2"]))
        y1, y2 = sorted((p["y1"], p["y2"]))
        x1, x2 = max(0.0, x1), min(float(W), x2)
        y1, y2 = max(0.0, y1), min(float(H), y2)
        rec = {"orig_class": b["class"], "xyxy": [round(v, 2) for v in (x1, y1, x2, y2)], "uai": b.get("UAI")}
        c = CLASS_MAP.get(b["class"])
        if c is None or x2 - x1 < 1 or y2 - y1 < 1:
            dropped.append(rec)
            continue
        sid = b.get("ID") or None
        side = "left" if b["class"].endswith("left") else "right" if b["class"].endswith("right") else None
        boxes.append({"cls": c, "cls_name": CLASSES[c], "side": side,
                      "jersey": sid if sid and sid.isdigit() else None, "sn_id": sid, **rec})
        yolo.append(f"{c} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    links = im.get("linked_replays") or ([im["linked_action"]] if im.get("linked_action") else [])
    meta = {k: v for k, v in m.items() if k not in ("localpath",)}
    meta.update({
        "game": m["localpath"], "width": W, "height": H,
        "linked": links, "linked_in_dataset": [stem_of[l] for l in links if l in stem_of],
        "boxes": boxes, "dropped": dropped, "lines": im["lines"],
    })
    return yolo, meta


def build_game(gi, gdir, d, items, args, out):
    """items: [(split, kind, name)] for this game. Returns (records, warnings, bytes)."""
    stem_of = {name: f"{gi:03d}_{Path(name).stem}" for _, _, name in items}
    zpath, fdir = gdir / "Frames-v3.zip", gdir / "Frames-v3"
    zf = zipfile.ZipFile(zpath) if zpath.exists() else None
    members = {Path(n).name: n for n in zf.namelist()} if zf else {}
    recs, warns, nbytes = [], [], 0
    try:
        for split, kind, name in items:
            im = d["actions" if kind == "action" else "replays"][name]
            if zf and name in members:
                data = zf.read(members[name])
            elif (fdir / name).exists():
                data = (fdir / name).read_bytes()
            else:
                warns.append(f"missing {gdir}/{name}")
                continue
            m = im["imageMetadata"]
            size = png_size(data)
            if size is None:
                warns.append(f"not png {gdir}/{name}")
                continue
            if size != (m["width"], m["height"]):
                warns.append(f"size {gdir}/{name}: png {size} vs label {(m['width'], m['height'])}")
            W, H = size
            yolo, meta = convert(im, W, H, stem_of)
            sd, stem = SPLIT_DIR[split], stem_of[name]
            nbytes += len(data)
            if not args.dry_run:
                (out / "images" / sd / f"{stem}.png").write_bytes(data)
                (out / "labels" / sd / f"{stem}.txt").write_text("\n".join(yolo) + ("\n" if yolo else ""))
            meta = {"image": f"images/{sd}/{stem}.png", "game_idx": gi, "src_name": name, **meta}
            recs.append((sd, meta))
    finally:
        if zf:
            zf.close()
    return recs, warns, nbytes


def estimate_bytes(games, chosen):
    by_game = collections.defaultdict(set)
    for items in chosen.values():
        for gi, _, name in items:
            by_game[gi].add(name)
    total = 0
    for gi, gdir, _ in games:
        if gi not in by_game:
            continue
        zpath = gdir / "Frames-v3.zip"
        if zpath.exists():
            with zipfile.ZipFile(zpath) as zf:
                total += sum(i.file_size for i in zf.infolist() if Path(i.filename).name in by_game[gi])
        else:
            total += sum((gdir / "Frames-v3" / n).stat().st_size for n in by_game[gi] if (gdir / "Frames-v3" / n).exists())
    return total


def summarize(chosen, games):
    gd = {gi: d for gi, _, d in games}
    s = {}
    for split, items in chosen.items():
        c = collections.Counter(k for _, k, _ in items)
        res = collections.Counter()
        cls = collections.Counter()
        jersey = 0
        for gi, kind, name in items:
            im = gd[gi]["actions" if kind == "action" else "replays"][name]
            res[f"{im['imageMetadata']['width']}x{im['imageMetadata']['height']}"] += 1
            for b in im["bboxes"]:
                if b["class"] in CLASS_MAP:
                    cls[CLASSES[CLASS_MAP[b["class"]]]] += 1
                    jersey += bool(b.get("ID") and b["ID"].isdigit())
        s[SPLIT_DIR[split]] = {"images": len(items), "actions": c["action"], "replays": c["replay"],
                               "games": len({gi for gi, _, _ in items}), "resolutions": dict(res),
                               "boxes": dict(cls), "boxes_with_jersey": jersey}
    return s


def visualize(out, n, seed):
    import cv2
    colors = {0: (60, 200, 60), 1: (0, 200, 255), 2: (40, 40, 40), 3: (255, 0, 255), 4: (255, 160, 0)}
    recs = []
    for f in sorted((out / "meta").glob("*.jsonl")):
        recs += [json.loads(l) for l in f.read_text().splitlines()]
    vdir = out / "_viz"
    vdir.mkdir(exist_ok=True)
    for r in random.Random(seed).sample(recs, min(n, len(recs))):
        img = cv2.imread(str(out / r["image"]))
        for b in r["boxes"]:
            x1, y1, x2, y2 = map(int, b["xyxy"])
            col = colors[b["cls"]]
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            tag = b["cls_name"][0].upper() + (b["side"][0] if b["side"] else "") + (f" #{b['sn_id']}" if b["sn_id"] else "")
            cv2.putText(img, tag, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        for b in r["dropped"]:
            x1, y1, x2, y2 = map(int, b["xyxy"])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 1)
        hdr = f"{r['imageType']} | {r['label']} | {r['gameTime']} | {r['game']}"
        cv2.putText(img, hdr, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imwrite(str(vdir / Path(r["image"]).with_suffix(".jpg").name), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"wrote {min(n, len(recs))} images to {vdir}")


def main():
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=root / "dataset")
    ap.add_argument("--out", type=Path, default=root / "data" / "sn3_det10k")
    ap.add_argument("--total", type=int, default=10000)
    ap.add_argument("--split-frac", type=float, nargs=3, default=[0.75, 0.12, 0.13], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--action-frac", type=float, default=0.6)
    ap.add_argument("--min-height", type=int, default=720)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="select + estimate size, write nothing")
    ap.add_argument("--viz", type=int, default=0, help="only draw N random built images to <out>/_viz")
    args = ap.parse_args()

    if args.viz:
        visualize(args.out, args.viz, args.seed)
        return

    games = load_games(args.src)
    print(f"{len(games)} games")
    chosen = select(games, args)
    stats = summarize(chosen, games)
    print(json.dumps(stats, indent=1))
    est = estimate_bytes(games, chosen)
    print(f"estimated image bytes: {est / 1e9:.1f} GB")
    if args.dry_run:
        return
    if args.out.exists() and any(args.out.iterdir()):
        sys.exit(f"{args.out} is not empty; remove it or pass another --out")

    for sub in ("images", "labels"):
        for sd in SPLIT_DIR.values():
            (args.out / sub / sd).mkdir(parents=True, exist_ok=True)
    (args.out / "meta").mkdir(parents=True, exist_ok=True)

    per_game = collections.defaultdict(list)
    for split, items in chosen.items():
        for gi, kind, name in items:
            per_game[gi].append((split, kind, name))
    gmap = {gi: (gdir, d) for gi, gdir, d in games}

    recs, warns, nbytes = collections.defaultdict(list), [], 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(build_game, gi, *gmap[gi], items, args, args.out) for gi, items in sorted(per_game.items())]
        for i, f in enumerate(futs, 1):
            r, w, b = f.result()
            for sd, meta in r:
                recs[sd].append(meta)
            warns += w
            nbytes += b
            if i % 50 == 0:
                print(f"  {i}/{len(futs)} games")

    for sd, lst in recs.items():
        lst.sort(key=lambda m: m["image"])
        with open(args.out / "meta" / f"{sd}.jsonl", "w") as f:
            for m in lst:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
    with open(args.out / "games.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game_idx", "split", "game", "n_images"])
        for gi, gdir, d in games:
            if gi in per_game:
                w.writerow([gi, SPLIT_DIR[per_game[gi][0][0]], str(gdir.relative_to(args.src)), len(per_game[gi])])
    (args.out / "data.yaml").write_text(
        "# SoccerNet-v3 detection subset, built by tools/train/build_det_dataset.py\n"
        "# no `path:` -> ultralytics resolves train/val/test relative to this file\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        f"nc: {len(CLASSES)}\nnames: {json.dumps(CLASSES)}\n")
    stats["_args"] = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    stats["_written_images"] = sum(len(v) for v in recs.values())
    stats["_bytes"] = nbytes
    stats["_warnings"] = warns
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(f"wrote {stats['_written_images']} images ({nbytes / 1e9:.1f} GB) to {args.out}; {len(warns)} warnings")
    for w in warns[:20]:
        print("  !", w)


if __name__ == "__main__":
    main()
