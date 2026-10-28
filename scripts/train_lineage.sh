#!/usr/bin/env bash
# Reproduces the full training lineage of the released WATF-Net checkpoint (veh-1232), stage by
# stage, with the exact arguments each stage was run with. Each stage resumes from the checkpoint
# the previous stage KEPT (best_model.pth for stages selected by the training script's own
# validation score, epoch1.pth for the later ones -- see the paper's Table I).
#
# Total: ~83 GPU-hours on one 16 GB RTX 4090 Laptop GPU. Every stage is skipped if its kept
# checkpoint already exists, so the script can be stopped and resumed.
#
#   bash scripts/train_lineage.sh            # all stages
#   STAGES="veh-1232-e1 veh-1232" bash scripts/train_lineage.sh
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
run dinov2b-base $CK/dinov2b-base/best_model.pth --run_name dinov2b-base \
  --data_root $DATA --backbone dinov2_base --dawn_root $DAWN --max_train_samples 70000 --max_val_samples 10000 \
  --epochs 8 --batch_size 3 --grad_accum 4 --lr 6e-4 --eval_every 2
run dinov2b-cont $CK/dinov2b-cont/best_model.pth --run_name dinov2b-cont \
  --data_root $DATA --backbone dinov2_base --resume $CK/dinov2b-base/best_model.pth \
  --dawn_root $DAWN --max_train_samples 70000 --max_val_samples 10000 --epochs 8 --batch_size 3 --grad_accum 4 \
  --lr 4e-4 --eval_every 2
run lane-embed $CK/lane-embed/best_model.pth --run_name lane-embed --data_root $DATA --backbone dinov2_base \
  --resume $CK/dinov2b-cont/best_model.pth --dawn_root $DAWN --epochs 8 --batch_size 3 \
  --grad_accum 4 --lr 2e-4 $EMB --lane_embed_lr 6e-4 --warmup_epochs 2 --max_train_samples 100000 \
  --max_val_samples 10000
run detctx $CK/detctx/best_model.pth --run_name detctx --data_root $DATA --dawn_root $DAWN \
  --resume $CK/lane-embed/best_model.pth --backbone dinov2_base --img_h 518 --img_w 518 --batch_size 3 \
  --grad_accum 4 --epochs 8 --lr 2e-4 --max_train_samples 100000 --max_val_samples 10000 $EMB \
  --lane_embed_lr 6e-4 $CTX --detection_context_lr 6e-4 --warmup_epochs 2

# resolution ladder
run res-672 $CK/res-672/best_model.pth --run_name res-672 --data_root $DATA --dawn_root $DAWN \
  --resume $CK/detctx/best_model.pth --backbone dinov2_base --img_h 672 --img_w 672 --batch_size 3 \
  --grad_accum 4 --epochs 6 --lr 2e-4 --max_train_samples 100000 --max_val_samples 10000 $EMB \
  --lane_embed_lr 6e-4 $CTX --detection_context_lr 6e-4 --warmup_epochs 2
run res-784 $CK/res-784/epoch1.pth --run_name res-784 --data_root $DATA \
  --dawn_root $DAWN --resume $CK/res-672/best_model.pth --backbone dinov2_base --img_h 784 --img_w 784 \
  --batch_size 3 --grad_accum 4 --epochs 5 --lr 1e-4 --max_train_samples 100000 --max_val_samples 10000 \
  --eval_every 99 $EMB --lane_embed_lr 3e-4 $CTX --detection_context_lr 3e-4 --det_loss_weight 2.0 \
  --drivable_loss_weight 1.5 --save_every_epoch --warmup_epochs 1
run res-896 $CK/res-896/epoch1.pth --run_name res-896 --data_root $DATA --dawn_root $DAWN \
  --resume $CK/res-784/epoch1.pth --backbone dinov2_base --img_h 896 --img_w 896 --batch_size 2 \
  --grad_accum 6 --epochs 4 --lr 1e-4 --max_train_samples 100000 --max_val_samples 10000 --eval_every 99 \
  $EMB --lane_embed_lr 3e-4 $CTX --detection_context_lr 3e-4 --det_loss_weight 2.0 --save_every_epoch \
  --warmup_epochs 1

# official drivable-area maps: head only, then the full model
run drivmap-896 $CK/drivmap-896/epoch1.pth --run_name drivmap-896 --data_root $DATA \
  --dawn_root $DAWN --resume $CK/res-896/epoch1.pth --backbone dinov2_base --img_h 896 --img_w 896 \
  --batch_size 2 --grad_accum 6 --epochs 2 --lr 1e-4 --max_train_samples 100000 --max_val_samples 10000 \
  --eval_every 99 $EMB --lane_embed_lr 3e-4 $CTX --detection_context_lr 3e-4 --drivable_map_root $DRIV_TRAIN \
  --trainable_prefixes drivable_head. --save_every_epoch --warmup_epochs 1
run full-896 $CK/full-896/epoch1.pth --run_name full-896 --data_root $DATA \
  --dawn_root $DAWN --resume $CK/drivmap-896/epoch1.pth --backbone dinov2_base --img_h 896 \
  --img_w 896 --batch_size 2 --grad_accum 6 --epochs 2 --lr 5e-5 --max_train_samples 100000 \
  --max_val_samples 10000 --eval_every 99 $EMB --lane_embed_lr 1.5e-4 $CTX --detection_context_lr 1.5e-4 \
  --drivable_map_root $DRIV_TRAIN --det_loss_weight 2.0 --drivable_loss_weight 1.5 --save_every_epoch \
  --warmup_epochs 1

# 1008 px, then drivable-head re-alignment
run res-1008 $CK/res-1008/epoch1.pth --run_name res-1008 --data_root $DATA \
  --dawn_root $DAWN --resume $CK/full-896/epoch1.pth --backbone dinov2_base --img_h 1008 \
  --img_w 1008 --batch_size 1 --grad_accum 12 --epochs 1 --lr 5e-5 --max_train_samples 100000 \
  --max_val_samples 10000 --eval_every 99 $EMB --lane_embed_lr 1.5e-4 $CTX --detection_context_lr 1.5e-4 \
  --drivable_map_root $DRIV_TRAIN --det_loss_weight 2.0 --drivable_loss_weight 1.5 --save_every_epoch \
  --warmup_epochs 0
run driv-1008 $CK/driv-1008/epoch1.pth --run_name driv-1008 --data_root $DATA \
  --dawn_root $DAWN --resume $CK/res-1008/epoch1.pth --backbone dinov2_base --img_h 1008 \
  --img_w 1008 --batch_size 2 --grad_accum 6 --epochs 1 --lr 1e-4 --max_train_samples 100000 \
  --max_val_samples 10000 --eval_every 99 $EMB --lane_embed_lr 1.5e-4 $CTX --detection_context_lr 1.5e-4 \
  --drivable_map_root $DRIV_TRAIN --trainable_prefixes drivable_head. --save_every_epoch --warmup_epochs 0

# 1120 px (bf16, gradient checkpointing, per-step warm-up), then drivable-head re-alignment
COMMON1120="--data_root $DATA --dawn_root $DAWN --backbone dinov2_base --grad_ckpt --img_h 1120 --img_w 1120
  --batch_size 1 --grad_accum 12 --epochs 1 --max_train_samples 100000 --max_val_samples 200 --eval_every 99
  --amp_dtype bf16 $EMB $CTX --drivable_map_root $DRIV_TRAIN --det_loss_weight 2.0 --drivable_loss_weight 1.5
  --save_every_epoch"
run res-1120 $CK/res-1120/epoch1.pth --run_name res-1120 $COMMON1120 \
  --resume $CK/driv-1008/epoch1.pth --lr 5e-5 --warmup_epochs 0 --warmup_steps 200 \
  --lane_embed_lr 1.5e-4 --detection_context_lr 1.5e-4
run driv-1120 $CK/driv-1120/epoch1.pth --run_name driv-1120 $COMMON1120 \
  --resume $CK/res-1120/epoch1.pth --trainable_prefixes drivable_head --lr 1e-4 --warmup_epochs 0

# lane head on ~8px lanes (RMT-PPAD's training width), focal-Tversky weighted toward missed lane
# pixels; then the detection head alone at 1232 px, and two more detection-head epochs with
# bus/truck/train relabelled as car (the merged vehicle class the benchmark scores). All freeze
# everything else.
HEAD1120="--data_root $DATA --backbone dinov2_base --grad_ckpt --batch_size 1 --grad_accum 12 --epochs 2
  --max_train_samples 100000 --max_val_samples 200 --eval_every 99 --amp_dtype bf16 $EMB $CTX --lr 1e-4
  --warmup_epochs 0 --lane_line_thickness 7 --save_every_epoch"
run lane-7px $CK/lane-7px/epoch2.pth --run_name lane-7px $HEAD1120 --img_h 1120 --img_w 1120 \
  --resume $CK/driv-1120/epoch1.pth --trainable_prefixes lane_head. --lane_embed_lr 1.5e-4 \
  --lane_tversky_weight 1.0 --lane_tversky_alpha 0.3 --lane_tversky_beta 0.7
run det-1232 $CK/det-1232/epoch1.pth --run_name det-1232 $HEAD1120 --img_h 1232 --img_w 1232 \
  --dawn_root $DAWN --resume $CK/lane-7px/epoch2.pth --trainable_prefixes detection_head. \
  --det_loss_weight 2.0

run veh-1232-e1 $CK/veh-1232-e1/epoch1.pth --run_name veh-1232-e1 $HEAD1120 --img_h 1232 --img_w 1232 \
  --dawn_root $DAWN --resume $CK/det-1232/epoch1.pth --trainable_prefixes detection_head. \
  --det_loss_weight 2.0 --epochs 1 --lr 5e-5 --warmup_steps 100 --merge_vehicle_classes
run veh-1232 $CK/veh-1232/epoch1.pth --run_name veh-1232 $HEAD1120 --img_h 1232 --img_w 1232 \
  --dawn_root $DAWN --resume $CK/veh-1232-e1/epoch1.pth --trainable_prefixes detection_head. \
  --det_loss_weight 2.0 --epochs 1 --lr 2.5e-5 --warmup_steps 100 --merge_vehicle_classes

echo "done: $CK/veh-1232/epoch1.pth"
