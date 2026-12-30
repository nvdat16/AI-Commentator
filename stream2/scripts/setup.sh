#!/usr/bin/env bash
# Cài thư viện và tải model có link. Chạy 1 lần sau khi clone (Kaggle hoặc local).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python}"
"$PYTHON" -m pip install -q -r requirements.txt
"$PYTHON" download_models.py
