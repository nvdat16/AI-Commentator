"""Hàm dùng chung của các bước nối track và memory."""
from collections import Counter, defaultdict

import numpy as np

FPS = 25.0            # các khoảng thời gian của memory tính theo frame ở 25 fps, như lúc học hệ số
SPLIT_GAP = 5         # cách hơn N frame -> đoạn mới


def find_root(parent, i):
    """Gốc của i trong union-find, rút ngắn đường đi. parent: list hoặc dict."""
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def rows_by_pid(pids):
    """pids: player_id theo từng hàng ('' = bỏ qua) -> {player_id: mảng số hàng}."""
    groups = defaultdict(list)
    for row, pid in enumerate(pids):
        if pid:
            groups[pid].append(row)
    return {pid: np.array(rows) for pid, rows in groups.items()}


def main_team(teams):
    """Đội chiếm đa số, bỏ qua -1 -> (đội | -1, tỉ lệ)."""
    known = [int(t) for t in teams if t >= 0]
    if not known:
        return -1, 0.0
    team, count = Counter(known).most_common(1)[0]
    return team, count / len(known)


def logistic(features, model):
    """Xác suất của hồi quy logistic cho từng hàng đặc trưng. model: 1 mục trong reid_memory.json."""
    z = np.array(features) @ np.array(model["weights"]) + model["bias"]
    return 1 / (1 + np.exp(-z))


def unit(x):
    """Chuẩn hoá L2 theo chiều cuối."""
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def mean_look(emb, rows):
    """Ngoại hình trung bình của các hàng có embedding -> (vector | None, số embedding). emb: {hàng: vector}."""
    found = [emb[i] for i in rows.tolist() if i in emb]
    if not found:
        return None, 0
    return unit(np.mean(found, axis=0)), len(found)


def cosine(u, v):
    """Độ giống nhau của 2 vector đã chuẩn hoá, 0 nếu thiếu 1 bên."""
    if u is None or v is None:
        return 0.0
    return float(u @ v)


def centre(emb, team_of):
    """{khoá: embedding thô} -> đã trừ trung bình đồng đội (cùng màu áo), chuẩn hoá. Bỏ box chưa rõ đội."""
    out = {}
    for team in (0, 1):
        keys = [k for k in emb if team_of.get(k, -1) == team]
        if len(keys) < 5:
            continue
        vectors = np.array([emb[k] for k in keys])
        out.update(zip(keys, unit(vectors - vectors.mean(0))))
    return out
