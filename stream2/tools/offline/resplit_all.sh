#!/bin/sh
# Chạy tools/offline/resplit.py cho mọi clip trong 1 thư mục output run.py (vd outputs/gsr_valid) -> <out>/<clip>/.
#   sh tools/offline/resplit_all.sh outputs/gsr_valid outputs/gsr_valid_split [tham số resplit.py...]
src=$1; dst=$2; shift 2
for d in "$src"/*/; do
  [ -f "$d/detections.csv" ] && [ -f "$d/reads.csv" ] || continue
  c=$(basename "$d")
  python=${PYTHON:-.venv/bin/python}
  $python tools/offline/resplit.py "$d" --out "$dst/$c" "$@" > /dev/null || echo "lỗi: $c"
done
