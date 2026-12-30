"""Đọc số áo bằng PARSeq (fine-tune trên crop thân áo của chính pipeline)."""
import string
import sys

import cv2
import torch
from PIL import Image
from torchvision import transforms as T

import config

if str(config.PARSEQ_DIR) not in sys.path:
    sys.path.insert(0, str(config.PARSEQ_DIR))

from strhub.models.parseq.system import PARSeq  # noqa: E402

MAX_TOKENS = 3             # tối đa 2 chữ số + EOS
DIGIT_CLASSES = 11         # EOS + '0'..'9'


def load_parseq(checkpoint):
    """Như PARSeq.load_from_checkpoint nhưng chạy được với torch >= 2.6: checkpoint PL 1.9 chứa object Python nên cần
    weights_only=False."""
    ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    hparams = dict(ckpt["hyper_parameters"])
    hparams["charset_test"] = string.digits
    model = PARSeq(**hparams)
    model.load_state_dict(ckpt["state_dict"])
    return model


class JerseyNumberRecognizer:
    """PARSeq đọc batch crop thân áo."""

    def __init__(self, checkpoint, device):
        """Nạp checkpoint lên device."""
        self.device = device
        self.model = load_parseq(checkpoint).eval().to(device)
        self.transform = T.Compose([
            T.Resize(self.model.hparams.img_size, T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(0.5, 0.5),
        ])

    def _to_tensor(self, crop_bgr):
        """Crop BGR -> tensor đầu vào của PARSeq."""
        return self.transform(Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)))

    @torch.no_grad()
    def predict(self, crops_bgr):
        """-> [(nhãn, xác suất)] của từng crop. Xác suất = tích xác suất các ký tự (bỏ EOS)."""
        if not crops_bgr:
            return []
        batch = torch.stack([self._to_tensor(c) for c in crops_bgr]).to(self.device)
        logits = self.model(batch)[:, :MAX_TOKENS, :DIGIT_CLASSES]
        # về CPU 1 lần cho cả batch vì decode() lặp từng crop
        labels, probs = self.model.tokenizer.decode(logits.softmax(-1).float().cpu())
        out = []
        for label, p in zip(labels, probs):
            prob = float(p[:-1].prod()) if len(p) > 1 else 0.0
            out.append((label, prob))
        return out
