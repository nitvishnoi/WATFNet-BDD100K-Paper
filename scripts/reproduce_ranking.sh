#!/usr/bin/env bash
# Reproduces the paper's two headline rankings (Fig. 2) from the released v1.2 checkpoint
# (checkpoints/watfnet_veh-1232.pth), one evaluation of the full 10,000-image BDD100K val set each:
#   wide   Fig. 2a: RMT-PPAD's protocol, 2 px test lanes dilated 7x7 to ~8 px, lane threshold 0.125
#          with the prediction dilated 1 px; other rows are RMT-PPAD's re-evaluation (its Table III)
#   thin   Fig. 2b: YOLOP-family protocol, 2 px test lanes, lane threshold 0.5; other rows are each
#          paper's own published numbers (Table II)
# For each it checks every metric against results/veh-1232/ and redraws the panel.
#
#   bash scripts/reproduce_ranking.sh                       # both, ~2.3 h on an RTX 4090 Laptop GPU
#   PROTOCOLS=wide bash scripts/reproduce_ranking.sh        # one of them, ~70 min
#   MAX_VAL=500 bash scripts/reproduce_ranking.sh           # quick smoke test (numbers differ from the paper)
#
# Needs the BDD100K data laid out by scripts/setup_data.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
CKPT=checkpoints/watfnet_veh-1232.pth
OUT=${OUT:-results/reproduced}
MAX_VAL=${MAX_VAL:-}
PROTOCOLS=${PROTOCOLS:-wide thin}
mkdir -p $OUT

bash scripts/download_checkpoint.sh
for p in $PROTOCOLS; do
  case $p in
    wide) LANE="--lane_gt_dilate 7 --lane_dilate 1 --lane_thresh 0.125"; JSON=bdd100k_val_full_rmtppad_lane.json ;;
    thin) LANE="--lane_thresh 0.5"; JSON=bdd100k_val_full.json ;;
    *) echo "unknown protocol: $p (wide or thin)"; exit 1 ;;
  esac
  $PY analysis/bdd_published_protocols.py --checkpoint $CKPT --driv_rule binary --drivable_gt official \
    --nms 0.45 --det_mode vehicle --pre_nms_topk 5000 --drivable_map_root data/bdd100k/drivable_maps/labels/val \
    $LANE ${MAX_VAL:+--max_val_samples $MAX_VAL} --json_out $OUT/$JSON
  $PY scripts/check_ranking.py --protocol $p --results $OUT/$JSON --reference results/veh-1232/$JSON \
    --out $OUT/fig_ranking_$p.pdf ${MAX_VAL:+--no_check}
done
