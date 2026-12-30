"""Tải các model có link về MODELS_DIR, rồi báo model nào còn thiếu (model tự train phải copy tay)."""
import gdown

import config


def main():
    """Tải và in trạng thái từng model."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name in config.MODEL_FILES:
        path = config.MODELS_DIR / name
        url = config.MODEL_URLS.get(name)
        if url and not path.exists():
            gdown.download(url, str(path), quiet=False)
        if path.exists():
            print(f"có    {path}")
        elif url:
            print(f"THIẾU {path}")
        else:
            print(f"THIẾU {path}  (tự train, không có link: copy tay)")


if __name__ == "__main__":
    main()
