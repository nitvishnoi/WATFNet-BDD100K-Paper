#!/usr/bin/env bash
# Reproduces the full training lineage of the released WATF-Net checkpoint (Trial 84), stage by
# stage, with the exact arguments each stage was run with. Each stage resumes from the checkpoint
# the previous stage KEPT (best_model.pth for stages selected by the training script's own
# validation score, epoch1.pth for the later ones -- see the paper's Table I).
#
# Total: ~78 GPU-hours on one 16 GB RTX 4090 Laptop GPU. Every stage is skipped if its kept
# checkpoint already exists, so the script can be stopped and resumed.
#
#   bash scripts/train_lineage.sh            # all stages
#   STAGES="T83 T84" bash scripts/train_lineage.sh
#
# Bit-exact reproduction is not guaranteed (cuDNN non-determinism, data-loader order); expect
# results within run-to-run noise of the paper's numbers.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
DATA=${DATA:-data/bdd100k}
DAWN=${DAWN:-data/dawn}
DRIV_TRAIN=${DRIV_TRAIN:-data/bdd100k/drivable_maps/labels/train}
CK=checkpoints
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs

run() {  # run <stage> <kept checkpoint> <args...>
  local stage=$1 kept=$2; shift 2
  if [ -n "${STAGES:-}" ] && [[ " $STAGES " != *" $stage "* ]]; then return; fi
  if [ -f "$kept" ]; then echo "[$stage] $kept exists, skipping"; return; fi
  echo "[$stage] $(date)  ->  $kept"
  "$PY" train.py "$@" > "logs/${stage}.log" 2>&1
  [ -f "$kept" ] || { echo "[$stage] FAILED: $kept not written (see logs/${stage}.log)"; exit 1; }
}

EMB="--lane_embed_dim 8"
CTX="--detection_context_channels 16"

# 518 px: pretrained DINOv2-base, all heads new; then the lane instance-embedding branch and the
# detection-context conditioning
run T13 $CK/trial13_dinov2base_full_scale/best_model.pth --run_name trial13_dinov2base_full_scale \
  --data_root $DATA --backbone dinov2_base --dawn_root $DAWN --max_train_samples 70000 --max_val_samples 10000 \
  --epochs 8 --batch_size 3 --grad_accum 4 --lr 6e-4 --eval_every 2
run T15 $CK/trial15_dinov2base_continued/best_model.pth --run_name trial15_dinov2base_continued \
  --data_root $DATA --backbone dinov2_base --resume $CK/trial13_dinov2base_full_scale/best_model.pth \
  --dawn_root $DAWN --max_train_samples 70000 --max_val_samples 10000 --epochs 8 --batch_size 3 --grad_accum 4 \
  --lr 4e-4 --eval_every 2
run T26 $CK/trial26_embed/best_model.pth --run_name trial26_embed --data_root $DATA --backbone dinov2_base \
  --resume $CK/trial15_dinov2base_continued/best_model.pth --dawn_root $DAWN --epochs 8 --batch_size 3 \
  --grad_accum 4 --lr 2e-4 $EMB --lane_embed_lr 6e-4 --warmup_epochs 2 --max_train_samples 100000 \
  --max_val_samples 10000
run T29 $CK/trial29_detcontext/best_model.pth --run_name trial29_detcontext --data_root $DATA --dawn_root $DAWN \
  --resume $CK/trial26_embed/best_model.pth --backbone dinov2_base --img_h 518 --img_w 518 --batch_size 3 \
  --grad_accum 4 --epochs 8 --lr 2e-4 --max_train_samples 100000 --max_val_samples 10000 $EMB \
  --lane_embed_lr 6e-4 $CTX --detection_context_lr 6e-4 --warmup_epochs 2

# resolution ladder
run T52 $CK/trial52_img672/best_model.pth --run_name trial52_img672 --data_root $DATA --dawn_root $DAWN \
  --resume $CK/trial29_detcontext/best_model.pth --backbone dinov2_base --img_h 672 --img_w 672 --batch_size 3 \
  --grad_accum 4 --epochs 6 --lr 2e-4 --max_train_samples 100000 --max_val_samples 10000 $EMB \
  --lane_embed_lr 6e-4 $CTX --detection_context_lr 6e-4 --warmup_epochs 2
run T66 $CK/trial66_img784_detdriv/epoch1.pth --run_name trial66_img784_detdriv --data_root $DATA \
  --dawn_root $DAWN --resume $CK/trial52_img672/best_model.pth --backbone dinov2_base --img_h 784 --img_w 784 \
  --batch_size 3 --grad_accum 4 --epochs 5 --lr 1e-4 --max_train_samples 100000 --max_val_samples 10000 \
  --eval_every 99 $EMB --lane_embed_lr 3e-4 $CTX --detection_context_lr 3e-4 --det_loss_weight 2.0 \
  --drivable_loss_weight 1.5 --save_every_epoch --warmup_epochs 1
run T68 $CK/trial68_img896_det/epoch1.pth --run_name trial68_img896_det --data_root $DATA --dawn_root $DAWN \
  --resume $CK/trial66_img784_detdriv/epoch1.pth --backbone dinov2_base --img_h 896 --img_w 896 --batch_size 2 \
  --grad_accum 6 --epochs 4 --lr 1e-4 --max_train_samples 100000 --max_val_samples 10000 --eval_every 99 \
  $EMB --lane_embed_lr 3e-4 $CTX --detection_context_lr 3e-4 --det_loss_weight 2.0 --save_every_epoch \
  --warmup_epochs 1

# official drivable-area maps: head only, then the full model
run T69 $CK/trial69_official_drivable/epoch1.pth --run_name trial69_official_drivable --data_root $DATA \
  --dawn_root $DAWN --resume $CK/trial68_img896_det/epoch1.pth --backbone dinov2_base --img_h 896 --img_w 896 \
  --batch_size 2 --grad_accum 6 --epochs 2 --lr 1e-4 --max_train_samples 100000 --max_val_samples 10000 \
  --eval_every 99 $EMB --lane_embed_lr 3e-4 $CTX --detection_context_lr 3e-4 --drivable_map_root $DRIV_TRAIN \
  --trainable_prefixes drivable_head. --save_every_epoch --warmup_epochs 1
run T70 $CK/trial70_full_official/epoch1.pth --run_name trial70_full_official --data_root $DATA \
  --dawn_root $DAWN --resume $CK/trial69_official_drivable/epoch1.pth --backbone dinov2_base --img_h 896 \
  --img_w 896 --batch_size 2 --grad_accum 6 --epochs 2 --lr 5e-5 --max_train_samples 100000 \
  --max_val_samples 10000 --eval_every 99 $EMB --lane_embed_lr 1.5e-4 $CTX --detection_context_lr 1.5e-4 \
  --drivable_map_root $DRIV_TRAIN --det_loss_weight 2.0 --drivable_loss_weight 1.5 --save_every_epoch \
  --warmup_epochs 1

# 1008 px, then drivable-head re-alignment
run T72 $CK/trial72_img1008_official/epoch1.pth --run_name trial72_img1008_official --data_root $DATA \
  --dawn_root $DAWN --resume $CK/trial70_full_official/epoch1.pth --backbone dinov2_base --img_h 1008 \
  --img_w 1008 --batch_size 1 --grad_accum 12 --epochs 1 --lr 5e-5 --max_train_samples 100000 \
  --max_val_samples 10000 --eval_every 99 $EMB --lane_embed_lr 1.5e-4 $CTX --detection_context_lr 1.5e-4 \
  --drivable_map_root $DRIV_TRAIN --det_loss_weight 2.0 --drivable_loss_weight 1.5 --save_every_epoch \
  --warmup_epochs 0
run T73 $CK/trial73_drivhead_on72/epoch1.pth --run_name trial73_drivhead_on72 --data_root $DATA \
  --dawn_root $DAWN --resume $CK/trial72_img1008_official/epoch1.pth --backbone dinov2_base --img_h 1008 \
  --img_w 1008 --batch_size 2 --grad_accum 6 --epochs 1 --lr 1e-4 --max_train_samples 100000 \
  --max_val_samples 10000 --eval_every 99 $EMB --lane_embed_lr 1.5e-4 $CTX --detection_context_lr 1.5e-4 \
  --drivable_map_root $DRIV_TRAIN --trainable_prefixes drivable_head. --save_every_epoch --warmup_epochs 0

# 1120 px (bf16, gradient checkpointing, per-step warm-up), then drivable-head re-alignment
COMMON1120="--data_root $DATA --dawn_root $DAWN --backbone dinov2_base --grad_ckpt --img_h 1120 --img_w 1120
  --batch_size 1 --grad_accum 12 --epochs 1 --max_train_samples 100000 --max_val_samples 200 --eval_every 99
  --amp_dtype bf16 $EMB $CTX --drivable_map_root $DRIV_TRAIN --det_loss_weight 2.0 --drivable_loss_weight 1.5
  --save_every_epoch"
run T81 $CK/trial81_img1120_bf16/epoch1.pth --run_name trial81_img1120_bf16 $COMMON1120 \
  --resume $CK/trial73_drivhead_on72/epoch1.pth --lr 5e-5 --warmup_epochs 0 --warmup_steps 200 \
  --lane_embed_lr 1.5e-4 --detection_context_lr 1.5e-4
run T82 $CK/trial82_drivhead_on81/epoch1.pth --run_name trial82_drivhead_on81 $COMMON1120 \
  --resume $CK/trial81_img1120_bf16/epoch1.pth --trainable_prefixes drivable_head --lr 1e-4 --warmup_epochs 0

# lane head on ~8px lanes (RMT-PPAD's training width), focal-Tversky weighted toward missed lane
# pixels; then the detection head alone at 1232 px. Both freeze everything else.
HEAD1120="--data_root $DATA --backbone dinov2_base --grad_ckpt --batch_size 1 --grad_accum 12 --epochs 2
  --max_train_samples 100000 --max_val_samples 200 --eval_every 99 --amp_dtype bf16 $EMB $CTX --lr 1e-4
  --warmup_epochs 0 --lane_line_thickness 7 --save_every_epoch"
run T83 $CK/trial83_lanehead_wide/epoch2.pth --run_name trial83_lanehead_wide $HEAD1120 --img_h 1120 --img_w 1120 \
  --resume $CK/trial82_drivhead_on81/epoch1.pth --trainable_prefixes lane_head. --lane_embed_lr 1.5e-4 \
  --lane_tversky_weight 1.0 --lane_tversky_alpha 0.3 --lane_tversky_beta 0.7
run T84 $CK/trial84_dethead_1232/epoch1.pth --run_name trial84_dethead_1232 $HEAD1120 --img_h 1232 --img_w 1232 \
  --dawn_root $DAWN --resume $CK/trial83_lanehead_wide/epoch2.pth --trainable_prefixes detection_head. \
  --det_loss_weight 2.0

echo "done: $CK/trial84_dethead_1232/epoch1.pth"
