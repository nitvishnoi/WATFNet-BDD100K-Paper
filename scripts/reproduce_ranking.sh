#!/usr/bin/env bash
# Reproduces the paper's headline comparison (Table III / Fig. 2: RMT-PPAD protocol, where WATF-Net
# ranks first on recall and both lane metrics) from the released v1.2 checkpoint in one command:
#   1. downloads checkpoints/watfnet_veh-1232.pth and verifies its SHA-256,
#   2. evaluates it on the full 10,000-image BDD100K val set (~1 h on an RTX 4090 Laptop GPU),
#   3. checks every metric against the released results/veh-1232 numbers,
#   4. redraws the ranking figure from the fresh run.
#
#   bash scripts/reproduce_ranking.sh                  # full validation set
#   MAX_VAL=500 bash scripts/reproduce_ranking.sh      # quick smoke test (numbers differ from the paper)
#
# Needs the BDD100K data laid out by scripts/setup_data.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
CKPT=checkpoints/watfnet_veh-1232.pth
OUT=${OUT:-results/reproduced}
MAX_VAL=${MAX_VAL:-}
mkdir -p $OUT

bash scripts/download_checkpoint.sh
$PY analysis/bdd_published_protocols.py --checkpoint $CKPT --driv_rule binary --drivable_gt official \
  --nms 0.45 --det_mode vehicle --pre_nms_topk 5000 --drivable_map_root data/bdd100k/drivable_maps/labels/val \
  --lane_gt_dilate 7 --lane_dilate 1 --lane_thresh 0.125 ${MAX_VAL:+--max_val_samples $MAX_VAL} \
  --json_out $OUT/bdd100k_val_full_rmtppad_lane.json
$PY scripts/check_ranking.py --results $OUT/bdd100k_val_full_rmtppad_lane.json \
  --reference results/veh-1232/bdd100k_val_full_rmtppad_lane.json --out $OUT/fig_ranking.pdf \
  ${MAX_VAL:+--no_check}
