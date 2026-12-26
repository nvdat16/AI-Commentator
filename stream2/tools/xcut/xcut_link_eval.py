"""Chấm các lần nối qua cắt cảnh (xcut_links.json của tools/offline/relink.py) bằng danh tính của tools/xcut/xcut_pairs.py build.

    python tools/xcut/xcut_link_eval.py eval/xcut/v2_m05-08/pairs_pseudo.json outputs/v2_m05-08/v2_m05-08/relink_*/

Mỗi lần nối (track A cuối shot trước -> track B đầu shot sau):
  đúng  = A và B cùng đội, cùng số;  sai = cùng đội, khác số;  chưa biết = một bên chưa có danh tính.
Nên chạy relink với --hide-numbers: linker không thấy số áo nên số áo dùng để chấm là độc lập với quyết định nối.

--rank W1 W2 ...: chấm thêm trên MỌI cặp ứng viên (xcut_links.json 'candidates', cần relink có embedding):
  với mỗi đoạn A (và mỗi đoạn B, chiều ngược) có danh tính, có ứng viên cùng người và >= 2 ứng viên đã biết danh tính,
  ứng viên có chi phí geo + W * (app - app_ref) nhỏ nhất có đúng là cùng người không. W = 'app' -> chỉ ngoại hình.
"""
from collections import defaultdict
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs")
    ap.add_argument("relinks", nargs="+")
    ap.add_argument("--rank", nargs="*", default=[])
    a = ap.parse_args()
    T = json.loads(Path(a.pairs).read_text())["tracks"]
    print(f"{'cấu hình':40s} nối  đúng  sai  chưa biết  bỏ mập mờ")
    for r in a.relinks:
        r = Path(r)
        X = json.loads((r / "xcut_links.json").read_text())
        st = json.loads((r / "tracks.json").read_text())["link"]
        ok = bad = unk = 0
        for L in X["links"]:
            ia, ib = T.get(str(L["from_track"]), {}).get("id"), T.get(str(L["to_track"]), {}).get("id")
            if not ia or not ib:
                unk += 1
            elif ia["number"] == ib["number"]:
                ok += 1
            else:
                bad += 1
        print(f"{r.name:40s} {len(X['links']):4d} {ok:5d} {bad:4d} {unk:10d} {st['xcut_skipped_ambiguous']:10d}")

    for r in a.relinks:
        C = json.loads((Path(r) / "xcut_links.json").read_text()).get("candidates", [])
        if not a.rank or not C:
            continue
        print(f"\n{Path(r).name}: xếp hạng ứng viên ({len(C)} cặp)")
        print(f"  {'W':>5s} {'query':>6s} {'đúng':>6s} {'ngẫu nhiên':>11s}")
        for w in a.rank:
            hit = n = 0
            chance = 0.0
            for side, other in (("from_track", "to_track"), ("to_track", "from_track")):
                groups = defaultdict(list)
                for c in C:
                    groups[(tuple(c["cut"]), c[side])].append(c)
                for (_, q), cs in groups.items():
                    iq = T.get(str(q), {}).get("id")
                    known = [c for c in cs if T.get(str(c[other]), {}).get("id")]
                    known = [c for c in known if c["app"] is not None]      # cùng tập mẫu cho mọi W
                    pos = [c for c in known if iq and T[str(c[other])]["id"]["number"] == iq["number"]]
                    if not iq or not pos or len(known) < 2:
                        continue
                    if w == "app":
                        key = lambda c: c["app"]  # noqa: E731
                    elif w == "geo":
                        key = lambda c: c["geo"]  # noqa: E731
                    else:
                        key = lambda c, w=float(w): c["geo"] + w * (c["app"] - c["app_ref"])  # noqa: E731
                    best = min(known, key=key)
                    n += 1
                    hit += best in pos
                    chance += len(pos) / len(known)
            if n:
                print(f"  {w:>5s} {n:6d} {100 * hit / n:5.1f}% {100 * chance / n:10.1f}%")


if __name__ == "__main__":
    main()
