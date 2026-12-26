"""Tải SoccerNet-v3 (Labels-v3.json + Frames-v3.zip của 400 trận, ~60 GB) vào <repo>/dataset/.

    pip install SoccerNet
    python tools/train/download_dataset.py

Sau đó build bộ detect 10k ảnh: python tools/train/build_det_dataset.py (xem docstring của file đó).
"""
from pathlib import Path

from SoccerNet.Downloader import SoccerNetDownloader

ROOT = Path(__file__).resolve().parents[2]

downloader = SoccerNetDownloader(LocalDirectory=str(ROOT / "dataset"))
downloader.downloadGames(files=["Labels-v3.json", "Frames-v3.zip"], split=["train", "valid", "test"], task="frames")
