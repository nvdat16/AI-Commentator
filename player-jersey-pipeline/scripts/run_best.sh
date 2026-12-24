#!/usr/bin/env bash
# [MẶC ĐỊNH] detect1280.pt -> bỏ box trùng -> ByteTrack -> crop thân áo hybrid (pose cho box >= 200px; box nhỏ theo
# tỉ lệ 0.22 0.14 0.78 0.52, tự chọn theo detector) -> legibility -> PARSeq -> bỏ phiếu theo track.
# GSR valid (phi 5, luật bỏ phiếu 12-14): cầu thủ đúng / sai 771 / 73; bóng recall 53.7% / precision 92.5%
# (best.pt: 787 / 70, bóng 31.9 / 63.8%).
# Bản trước: thêm --det-model best.pt (tỉ lệ thân áo tự về 0.22 0.20 0.78 0.52).
# MINIMAP=1: thêm minimap 2D (YOLO-pose models/yolo26s-pitch-ft30.pt mỗi 5 frame; thiếu thì bản cũ yolo26s-pitch.pt, rồi PnLCalib MV, chậm hơn ~3.5 lần)
#   + nối định danh cầu thủ.
#   bash scripts/run_best.sh <video> [output_dir] [flag thêm...]
#   MINIMAP=1 MAX_FRAMES=1500 bash scripts/run_best.sh match.mp4 outputs/best_minimap
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
MM=()
[[ "${MINIMAP:-0}" == "1" ]] && MM=(--minimap)
"$PYTHON" run.py --source "$SOURCE" --output "${OUT:-outputs/best}" "${COMMON[@]}" \
  --det-model detect1280.pt --torso-mode hybrid ${MM[@]+"${MM[@]}"} \
  ${EXTRA[@]+"${EXTRA[@]}"}
