"""Tầng 3 (--gallery): gán số áo cho tracklet CHƯA đọc được số bằng ngoại hình (ReID), chỉ TRONG TỪNG SHOT.

Tầng 1 = tracklet tự đọc được số (TrackletVoter). Tầng 3 lấy các tracklet cùng (shot, đội):
  1. cụm ban đầu: mọi tracklet cùng số gộp sẵn thành 1 cụm (= 1 cầu thủ đã biết), tracklet chưa có số đứng riêng;
  2. phân cụm agglomerative, average linkage trên khoảng cách cosine giữa embedding tracklet (trung bình các crop);
     KHÔNG gộp 2 cụm nếu có 2 tracklet cùng có mặt > tol frame (1 người không ở 2 chỗ), hoặc 2 cụm mang số khác nhau;
     dừng khi cặp gần nhất còn lại cách >= theta;
  3. tracklet chưa có số rơi vào cụm có số -> nhận số đó (nguồn 'gallery'). Cầu thủ chưa từng đọc được số thì tự thành
     cụm riêng -> không bị ép nhận số của đồng đội gần nhất (đây là lý do dùng phân cụm thay vì so khớp gallery).

Chỉ trong 1 shot vì qua cắt cảnh ngoại hình không đủ tin (đo 2026-12-11: trong shot ~84% đúng, qua cắt cảnh 55–58%;
experiments/gallery_2026-12-11/RESULTS.md). run.py --gallery trên GSR (1 camera), theta 0.1: recall box 38.6 -> 42.3%,
cầu thủ xa < 80 px 18.1 -> 22.1%; phần số thêm đúng 74.6% (Tầng 1: 78.8%) -> stream 3 nên coi 'gallery' là độ tin
thấp hơn 'read'.

Vì gộp theo khoảng cách tăng dần và 2 số khác nhau không bao giờ chung cụm, mỗi tracklet được gán ghi kèm khoảng cách
lúc nó nhập cụm có số ('dist'): kết quả ở ngưỡng theta' < theta = chỉ giữ các gán có dist < theta' (không cần chạy lại).
"""
from collections import defaultdict

import numpy as np


def merge_sequence(X, groups, nums, cannot, theta=np.inf):
    """Phân cụm có ràng buộc.
    X: (m, d) embedding tracklet đã chuẩn hoá L2; groups: list cụm ban đầu (list chỉ số hàng của X);
    nums: số áo của từng cụm ban đầu (-1 = chưa có); cannot: (m, m) bool — 2 tracklet không thể là 1 người.
    -> [(khoảng cách, a, b)] theo thứ tự gộp (cụm ban đầu b nhập vào a, a giữ chỉ số), dừng khi khoảng cách >= theta."""
    n = len(groups)
    A = np.zeros((n, len(X)), np.float32)
    for k, g in enumerate(groups):
        A[k, g] = 1
    size = A.sum(1)
    D = (A @ (1 - X @ X.T) @ A.T) / np.outer(size, size)
    num = np.asarray(nums)
    CL = (A @ cannot.astype(np.float32) @ A.T) > 0
    CL |= (num[:, None] >= 0) & (num[None, :] >= 0) & (num[:, None] != num[None, :])
    D[CL] = np.inf                                   # vô cùng giữ nguyên qua Lance-Williams -> ràng buộc tự lan
    np.fill_diagonal(D, np.inf)
    merges = []
    while n > 1:
        a, b = np.unravel_index(np.argmin(D), D.shape)
        d = D[a, b]
        if not d < theta:                            # cả inf (hết cặp được phép)
            break
        merges.append((float(d), int(a), int(b)))
        with np.errstate(invalid="ignore"):
            row = (size[a] * D[a] + size[b] * D[b]) / (size[a] + size[b])
        row[a] = np.inf
        D[a, :], D[:, a] = row, row
        D[b, :], D[:, b] = np.inf, np.inf
        size[a] += size[b]
    return merges


def join_numbers(nums, merges):
    """-> {cụm ban đầu chưa có số: (số, khoảng cách lúc nhập cụm có số)} sau khi phát lại các lần gộp."""
    num = list(nums)
    members = [[k] for k in range(len(num))]
    out = {}
    for d, a, b in merges:
        if (num[a] >= 0) != (num[b] >= 0):
            n, side = (num[a], members[b]) if num[a] >= 0 else (num[b], members[a])
            for k in side:
                out[k] = (n, d)
        num[a] = max(num[a], num[b])
        members[a] += members[b]
        members[b] = []
    return out


def overlap_counts(frames):
    """frames: list mảng frame tăng dần -> (m, m) số frame 2 tracklet cùng có mặt."""
    m = len(frames)
    ov = np.zeros((m, m), np.int32)
    lo = np.array([f[0] for f in frames])
    hi = np.array([f[-1] for f in frames])
    for i, j in zip(*np.nonzero((lo[:, None] <= hi[None, :]) & (lo[None, :] <= hi[:, None]))):
        if i < j:
            ov[i, j] = ov[j, i] = len(np.intersect1d(frames[i], frames[j], assume_unique=True))
    return ov


def assign_numbers(tracklets, theta, tol=10):
    """tracklets: list dict {frames: np.ndarray tăng dần, team, num (-1 = chưa), group (vd shot), emb (L2) | None}.
    Phân cụm riêng từng (group, team); tracklet không có emb không tham gia.
    -> {chỉ số tracklet: (số, dist)} cho tracklet chưa có số được gán."""
    by = defaultdict(list)
    for i, t in enumerate(tracklets):
        if t.get("emb") is not None:
            by[(t["group"], t["team"])].append(i)
    out = {}
    for idx in by.values():
        if not any(tracklets[i]["num"] < 0 for i in idx) or not any(tracklets[i]["num"] >= 0 for i in idx):
            continue                                 # không có gì để gán / không có số nào để lan
        keyed = defaultdict(list)
        for k, i in enumerate(idx):
            n = tracklets[i]["num"]
            keyed[("n", n) if n >= 0 else ("t", i)].append(k)
        groups = list(keyed.values())
        nums = [tracklets[idx[g[0]]]["num"] for g in groups]
        X = np.stack([tracklets[i]["emb"] for i in idx]).astype(np.float32)
        cannot = overlap_counts([tracklets[i]["frames"] for i in idx]) > tol
        merges = merge_sequence(X, groups, nums, cannot, theta)
        for k, (n, d) in join_numbers(nums, merges).items():
            out[idx[groups[k][0]]] = (n, d)
    return out
