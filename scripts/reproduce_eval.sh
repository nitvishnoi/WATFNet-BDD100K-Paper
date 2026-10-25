#!/usr/bin/env bash
# Reproduces every BDD100K number in the paper from the released checkpoint (~2 h per pass at
# 1120 px on an RTX 4090 Laptop GPU), writing the JSON files the figures and tables are built from.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
CKPT=${CKPT:-checkpoints/watfnet_trial82.pth}
COMMON="--checkpoint $CKPT --driv_rule binary --drivable_gt official --nms 0.5 --det_mode vehicle
  --drivable_map_root data/bdd100k/drivable_maps/labels/val"
mkdir -p results/trial82
# Table II row "thr 0.5", Table IV, Fig. 2 and Fig. 4
$PY analysis/bdd_published_protocols.py $COMMON --group_by weather timeofday \
  --json_out results/trial82/bdd100k_val_full.json
# Table II row "thr 0.3 +2 px" (YOLOPv2's lane-accuracy operating point)
$PY analysis/bdd_published_protocols.py $COMMON --lane_thresh 0.3 --lane_dilate 2 \
  --json_out results/trial82/bdd100k_val_full_lane_t03_d2.json
# Table V (inference speed)
$PY analysis/benchmark_fps.py --checkpoint $CKPT --sizes 1120 896 672 518 | tee results/trial82/fps.txt
# all figures and generated table bodies
$PY scripts/make_figures.py
