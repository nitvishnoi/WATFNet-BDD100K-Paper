#!/usr/bin/env bash
# Reproduces every BDD100K number in the paper from the released checkpoint (~1 h per pass at
# 1232 px on an RTX 4090 Laptop GPU), writing the JSON files the figures and tables are built from.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
CKPT=${CKPT:-checkpoints/watfnet_veh-1232.pth}
OUT=${OUT:-results/veh-1232}
COMMON="--checkpoint $CKPT --driv_rule binary --drivable_gt official --nms 0.45 --det_mode vehicle
  --pre_nms_topk 5000 --drivable_map_root data/bdd100k/drivable_maps/labels/val"
mkdir -p $OUT
# Table II row "thr 0.5", Table V, Fig. 2 and Fig. 4 (YOLOP-family protocol, 2 px test lanes)
$PY analysis/bdd_published_protocols.py $COMMON --group_by weather timeofday --lane_sweep 0.3 0.4 0.5 0.6 0.7 \
  --json_out $OUT/bdd100k_val_full.json
# Table II row "thr 0.3 +2 px" (YOLOPv2's lane-accuracy operating point)
$PY analysis/bdd_published_protocols.py $COMMON --lane_thresh 0.3 --lane_dilate 2 \
  --json_out $OUT/bdd100k_val_full_lane_t03_d2.json
# Table III (RMT-PPAD protocol: test lanes dilated to the ~8 px training width)
$PY analysis/bdd_published_protocols.py $COMMON --lane_gt_dilate 7 --lane_dilate 1 --lane_thresh 0.125 \
  --lane_sweep 0.1 0.125 0.15 0.2 --json_out $OUT/bdd100k_val_full_rmtppad_lane.json
# Table VI (inference speed)
$PY analysis/benchmark_fps.py --checkpoint $CKPT --sizes 1232 1120 896 672 518 | tee $OUT/fps.txt
# all figures and generated table bodies
$PY scripts/make_figures.py
