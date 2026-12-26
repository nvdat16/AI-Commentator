"""Fine-tune PARSeq đọc số áo trên crop thân áo có nhãn (manifest của tools/train/parseq_data.py).

    python tools/train/parseq_train.py --train data/parseq/gsr_train.csv --val-games 2 --epochs 8 --lr 1e-4 \
        --out models/parseq_gsr_ft.ckpt

- Khởi tạo từ checkpoint gốc (config.STR_BASE_FILE, đã fine-tune trên SoccerNet Jersey bằng crop cắt theo pose).
- Loss = loss gốc của PARSeq (permutation language modelling), viết lại từ PARSeq.training_step (bỏ self.log để
  không cần Lightning Trainer).
- Augment (train_transform): hình học nhẹ (mô phỏng box detector lệch), màu, mờ, thu nhỏ rồi phóng lại (cầu thủ xa),
  nhiễu. Không dùng rand_augment của strhub vì cần imgaug (không chạy với numpy 2).
- Chọn checkpoint theo độ đúng trên các TRẬN giữ lại của tập train (--val-games). Không dùng GSR valid (tập chấm cuối).
- Lưu cùng định dạng checkpoint gốc ({'hyper_parameters', 'state_dict'}) -> dùng ngay được cho run.py (--str-model).
"""
import argparse
import csv
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from pipeline.jersey.str_recognizer import load_parseq  # noqa: E402  (thêm strhub vào sys.path)


class LowRes:
    """Thu nhỏ rồi phóng lại (mô phỏng cầu thủ xa / video 720p)."""
    def __init__(self, lo=0.35, hi=0.8):
        self.lo, self.hi = lo, hi

    def __call__(self, img):
        w, h = img.size
        s = random.uniform(self.lo, self.hi)
        return img.resize((max(4, int(w * s)), max(4, int(h * s))), Image.BILINEAR).resize((w, h), Image.BILINEAR)


class Noise:
    def __init__(self, std=0.04):
        self.std = std

    def __call__(self, x):
        return x + torch.randn_like(x) * self.std * random.random()


def train_transform(img_size):
    """Thay rand_augment của strhub (cần imgaug, không chạy với numpy 2) bằng các phép torchvision tương đương:
    hình học nhẹ (mô phỏng box lệch), màu, mờ, độ phân giải thấp, nhiễu."""
    return T.Compose([
        T.RandomApply([T.RandomAffine(degrees=5, translate=(0.04, 0.06), scale=(0.92, 1.08), shear=8)], p=0.6),
        T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.05)], p=0.7),
        T.RandomGrayscale(p=0.1),
        T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.5))], p=0.3),
        T.RandomApply([LowRes()], p=0.3),
        T.Resize(img_size, T.InterpolationMode.BICUBIC), T.ToTensor(),
        T.RandomApply([Noise()], p=0.2),
        T.Normalize(0.5, 0.5)])


class CropSet(torch.utils.data.Dataset):
    def __init__(self, rows, tf):
        self.rows, self.tf = rows, tf

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        return self.tf(Image.open(r["path"]).convert("RGB")), str(r["gt"])


def collate(batch):
    x, y = zip(*batch)
    return torch.stack(x), list(y)


def plm_loss(model, images, labels, device):
    """= PARSeq.training_step (strhub), không gọi self.log."""
    tgt = model.tokenizer.encode(labels, device)
    memory = model.encode(images)
    tgt_perms = model.gen_tgt_perms(tgt)
    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
    pad_mask = (tgt_in == model.pad_id) | (tgt_in == model.eos_id)
    loss, numel = 0, 0
    n = (tgt_out != model.pad_id).sum().item()
    for i, perm in enumerate(tgt_perms):
        tgt_mask, query_mask = model.generate_attn_masks(perm)
        out = model.decode(tgt_in, memory, tgt_mask, pad_mask, tgt_query_mask=query_mask)
        logits = model.head(out).flatten(end_dim=1)
        loss += n * F.cross_entropy(logits, tgt_out.flatten(), ignore_index=model.pad_id)
        numel += n
        if i == 1:                                   # sau thứ tự xuôi + ngược: bỏ EOS cho các hoán vị còn lại
            tgt_out = torch.where(tgt_out == model.eos_id, model.pad_id, tgt_out)
            n = (tgt_out != model.pad_id).sum().item()
    return loss / numel


@torch.no_grad()
def evaluate(model, loader, device):
    """Độ đúng (khớp cả số) với cách decode của JerseyNumberRecognizer (<= 2 chữ số, chỉ '0'..'9')."""
    model.eval()
    right = tot = 0
    for x, y in loader:
        logits = model(x.to(device))
        preds, _ = model.tokenizer.decode(logits[:, :3, :11].softmax(-1))
        right += sum(p == t for p, t in zip(preds, y))
        tot += len(y)
    model.train()
    return right / max(tot, 1), tot


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", nargs="+", required=True, help="manifest CSV (cột path, game, gt)")
    ap.add_argument("--val-games", type=int, default=1, help="giữ lại N trận (theo cột game) để chọn checkpoint")
    ap.add_argument("--val-prefix", default="train-", help="chỉ chọn trận giữ lại trong các game có tiền tố này")
    ap.add_argument("--init", default=str(config.MODELS_DIR / config.STR_BASE_FILE))
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--min-leg", type=float, default=config.LEGIBILITY_THRESHOLD,
                    help="manifest có cột leg (SN-v3): chỉ giữ crop có prob legibility > ngưỡng, như pipeline")
    ap.add_argument("--max-steps", type=int, default=0, help="dừng sau N bước (chạy thử)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else
                                                "mps" if torch.backends.mps.is_available() else "cpu")
    rows = []
    for m in a.train:
        with open(m) as f:
            rows += [r for r in csv.DictReader(f) if r["gt"] != "" and r["gt"].isdigit() and len(r["gt"]) <= 2
                     and float(r.get("leg") or 1) > a.min_leg]
    games = sorted({r["game"] for r in rows})
    pool = [g for g in games if g.startswith(a.val_prefix)]          # chỉ giữ lại trận GSR (SN-Jersey không có mã trận)
    val_games = set(random.Random(a.seed).sample(pool, min(a.val_games, len(pool) - 1))) if a.val_games else set()
    tr = [r for r in rows if r["game"] not in val_games]
    va = [r for r in rows if r["game"] in val_games]
    print(f"crop có nhãn: {len(rows)} ({len(games)} trận) | train {len(tr)} | giữ lại {len(va)} ({sorted(val_games)}) "
          f"| device {dev}", flush=True)

    model = load_parseq(a.init).to(dev)
    img_size = tuple(model.hparams.img_size)
    eval_tf = T.Compose([T.Resize(img_size, T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(0.5, 0.5)])
    train_tf = train_transform(img_size)
    dl_kw = dict(batch_size=a.batch, num_workers=a.workers, collate_fn=collate,
                 persistent_workers=a.workers > 0)
    tl = torch.utils.data.DataLoader(CropSet(tr, train_tf), shuffle=True, drop_last=True, **dl_kw)
    vl = torch.utils.data.DataLoader(CropSet(va, eval_tf), shuffle=False, **dl_kw) if va else None

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    total = a.max_steps or a.epochs * len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total, pct_start=0.1, cycle_momentum=False)
    best, step = -1.0, 0
    if vl:
        acc0, n0 = evaluate(model, vl, dev)
        best = acc0
        print(f"epoch 0 (checkpoint gốc): giữ lại đúng {100 * acc0:.2f}% ({n0} crop)", flush=True)
    model.train()
    hp = dict(model.hparams)

    def save(path):
        torch.save({"hyper_parameters": hp, "state_dict": model.state_dict(),
                    "train_info": {"manifests": a.train, "val_games": sorted(val_games), "epochs": a.epochs,
                                   "lr": a.lr, "init": a.init}}, path)

    for ep in range(1, a.epochs + 1):
        t0, run_loss, nb = time.time(), 0.0, 0
        for x, y in tl:
            loss = plm_loss(model, x.to(dev), y, dev)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += loss.item()
            nb += 1
            step += 1
            if nb % 50 == 0:
                el = time.time() - t0
                print(f"  epoch {ep} bước {nb}/{len(tl)}: loss {run_loss / nb:.4f}, {el / nb:.2f} s/bước, "
                      f"còn ~{(len(tl) - nb) * el / nb / 60:.1f} phút cho epoch này", flush=True)
            if a.max_steps and step >= a.max_steps:
                break
        msg = f"epoch {ep}: loss {run_loss / max(nb, 1):.4f}, {time.time() - t0:.0f}s"
        if vl:
            acc, _ = evaluate(model, vl, dev)
            msg += f" | giữ lại đúng {100 * acc:.2f}%"
            if acc > best:
                best = acc
                save(a.out)
                msg += " -> lưu"
        else:
            save(a.out)
        print(msg, flush=True)
        if a.max_steps and step >= a.max_steps:
            break
    save(Path(a.out).with_suffix(".last.ckpt"))
    print(f"xong: tốt nhất (giữ lại) {100 * best:.2f}% -> {a.out}")


if __name__ == "__main__":
    main()
