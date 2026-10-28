"""
WATF-Net V1 trainer.

Optimizer/scheduler/AMP skeleton follows WAL-Former's train.py pattern
(get_optimizer, warmup_cosine_scheduler, GradScaler+autocast+grad-accum+clip),
extended from backbone-vs-rest to per-component parameter groups (backbone /
condition encoder / each task head), since V1 has five independently-tunable
components rather than one backbone + one lane head.

Batch-to-device transfer follows trials/common.py::train_epoch_safe's approach
(filter to tensor fields only) rather than WAL-Former's own train.py, which the
codebase survey confirmed crashes on non-tensor batch fields.

evaluate() is REAL from day one -- computes a simple proxy mAP (IoU-matched
precision/recall at a fixed threshold, not full COCO mAP) for detection and
per-class IoU for lane/drivable-area segmentation. WAL-Former's train.py::evaluate()
was a permanent stub scoring against an always-empty ground truth; that mistake
is deliberately not repeated here.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler
from torch.utils.data import WeightedRandomSampler
from tqdm import tqdm

from configs import WATFNetConfig
from models.watfnet import WATFNet
from datasets.bdd100k import BDD100KDataset, DETECTION_INDEX
from datasets.base import build_dataloader
from datasets.category_derivation import derive_geometry_categories
from datasets.weather_consistency import WeatherPairDataset, weather_pair_collate_fn
from evaluate import evaluate_detection, evaluate_segmentation


def build_hard_category_weights(dataset, no_line_weight: float,
                                 curve_weight: float, crowded_weight: float) -> torch.Tensor:
    """Per-sample WeightedRandomSampler weight, upweighting the hardest derived
    categories found in lane-categories (no_line especially: lane IoU 0.519->0.259 on
    the full val set) so the model sees them more often per epoch than their
    natural ~9%/5%/11% prevalence in BDD100K would otherwise give it. Reads
    dataset.samples directly (raw, pre-__getitem__) -- cheap, no image IO.

    hardcat-concat: accepts a plain BDD100KDataset OR a ConcatDataset wrapping one
    (the --dawn_root/--culane_root mixing pattern) -- iterates .datasets and
    computes real weights only for BDD100KDataset constituents; every other
    constituent (DAWNDataset, CULaneDataset) gets a flat weight of 1.0 per
    sample. This is NOT just "no .samples" duck-typing: DAWN samples DO have
    a 'lane_polylines' key (empty by construction, has_seg_labels=False), so
    a presence-check alone would silently misclassify every DAWN image as
    no_line=True (category_derivation.py's own documented footgun) -- must
    check the dataset TYPE, not just key presence."""
    from torch.utils.data import ConcatDataset
    sub_datasets = dataset.datasets if isinstance(dataset, ConcatDataset) else [dataset]
    weights = []
    for ds in sub_datasets:
        if not isinstance(ds, BDD100KDataset):
            weights.extend([1.0] * len(ds))
            continue
        for s in ds.samples:
            boxes = np.array(s["boxes"], dtype=np.float32).reshape(-1, 4)
            polylines = [np.asarray(p, dtype=np.float32) for p in s["lane_polylines"]]
            cats = derive_geometry_categories(boxes, polylines)
            w = 1.0
            if cats["no_line"]:
                w *= no_line_weight
            if cats["curve"]:
                w *= curve_weight
            if cats["crowded"]:
                w *= crowded_weight
            weights.append(w)
    return torch.tensor(weights, dtype=torch.double)


def get_optimizer(model: WATFNet, lr: float, backbone_lr_multiplier: float = 0.1,
                   weight_decay: float = 0.01, lora_lr: float = None, embed_lr: float = None,
                   temporal_lr: float = None, detection_context_lr: float = None,
                   enhancer_lr: float = None, resa_lr: float = None):
    """lora: filters to requires_grad (LoRA freezes the Linear layers it
    wraps -- harmless no-op for every trial before this one, since every
    param had requires_grad=True everywhere). Adds a 4th param group for
    lora_A/lora_B specifically, at lora_lr instead of lr*backbone_lr_multiplier
    -- that 0.1x discount is designed for gently perturbing an
    already-pretrained full-rank weight, not applicable to a delta that
    starts at exactly zero (lora_B's zero-init, see models/backbone/lora.py)
    and needs to move meaningfully to matter at all. When lora_lr is None
    (lora_rank==0 in every prior trial), lora_params is empty and the 4th
    group is skipped -- identical membership/order to before this change.

    lane-embed: same pattern for lane_head.embed_conv specifically (not all of
    lane_head -- decode/upsample/out_conv resume fully pretrained and stay at
    the conservative fine-tune rate; only embed_conv is fresh). Unlike LoRA's
    zero-init B matrix, embed_conv uses ordinary Kaiming init, so it doesn't
    need LoRA's "escape velocity" argument -- embed_lr defaults to lane-decoder-width's
    already-validated from-scratch rate (6e-4) for a fresh head component on
    a pretrained backbone, not LoRA's more aggressive 1e-3. embed_ids is
    excluded from other_params -- without that, embed_conv's params would
    appear in both other_params and the new embed group, and AdamW would
    double-update them."""
    lora_ids = {id(p) for n, p in model.backbone.named_parameters() if "lora_" in n}
    # coordconv: embed_refine (fresh, zero-init residual) shares embed_conv's group/LR.
    embed_ids = {id(p) for n, p in model.lane_head.named_parameters()
                 if n.startswith(("embed_conv", "embed_refine", "detail_stem", "detail_fuse"))}
    # resa: same pattern for lane_resa -- its own top-level module (like
    # detection_context_encoder/low_light_enhancer), needs excluding from
    # other_params for the same double-counting reason.
    resa_ids = {id(p) for p in model.lane_resa.parameters()} if model.lane_resa else set()
    # temporal-ctx: temporal_aggregator is its own top-level module (not nested
    # under lane_head), so its params are already excluded from
    # model.lane_head's own parameter iteration above -- but they'd otherwise
    # fall into other_params below, same double-counting risk lora_ids/embed_ids
    # already guard against.
    temporal_ids = {id(p) for p in model.temporal_aggregator.parameters()} if model.temporal_aggregator else set()
    # detctx: same pattern for detection_context_encoder -- its own
    # top-level module, fresh/ordinarily-initialized, needs excluding from
    # other_params for the same double-counting reason as embed_ids/temporal_ids.
    detection_context_ids = ({id(p) for p in model.detection_context_encoder.parameters()}
                              if model.detection_context_encoder else set())
    # lowlight: same pattern for low_light_enhancer.
    enhancer_ids = ({id(p) for p in model.low_light_enhancer.parameters()}
                     if model.low_light_enhancer else set())
    backbone_ids = {id(p) for p in model.backbone.parameters()}
    condition_ids = {id(p) for p in model.condition_encoder.parameters()}

    lora_params = [p for p in model.backbone.parameters() if id(p) in lora_ids and p.requires_grad]
    embed_params = [p for p in model.lane_head.parameters() if id(p) in embed_ids and p.requires_grad]
    resa_params = [p for p in (model.lane_resa.parameters() if model.lane_resa else []) if p.requires_grad]
    temporal_params = [p for p in (model.temporal_aggregator.parameters() if model.temporal_aggregator else [])
                        if p.requires_grad]
    detection_context_params = [p for p in (model.detection_context_encoder.parameters()
                                             if model.detection_context_encoder else [])
                                 if p.requires_grad]
    enhancer_params = [p for p in (model.low_light_enhancer.parameters()
                                    if model.low_light_enhancer else [])
                        if p.requires_grad]
    backbone_params = [p for p in model.backbone.parameters()
                        if id(p) not in lora_ids and p.requires_grad]
    condition_params = [p for p in model.condition_encoder.parameters() if p.requires_grad]
    other_params = [p for p in model.parameters()
                     if id(p) not in backbone_ids and id(p) not in condition_ids
                     and id(p) not in embed_ids and id(p) not in temporal_ids
                     and id(p) not in detection_context_ids and id(p) not in enhancer_ids
                     and id(p) not in resa_ids
                     and p.requires_grad]

    groups = [
        {"params": backbone_params, "lr": lr * backbone_lr_multiplier},
        {"params": condition_params, "lr": lr},
        {"params": other_params, "lr": lr},
    ]
    if lora_params:
        groups.append({"params": lora_params, "lr": lora_lr if lora_lr is not None else lr})
    if embed_params:
        groups.append({"params": embed_params, "lr": embed_lr if embed_lr is not None else lr})
    if temporal_params:
        groups.append({"params": temporal_params, "lr": temporal_lr if temporal_lr is not None else lr})
    if detection_context_params:
        groups.append({"params": detection_context_params,
                        "lr": detection_context_lr if detection_context_lr is not None else lr})
    if enhancer_params:
        groups.append({"params": enhancer_params,
                        "lr": enhancer_lr if enhancer_lr is not None else lr})
    if resa_params:
        groups.append({"params": resa_params, "lr": resa_lr if resa_lr is not None else lr})
    return optim.AdamW(groups, weight_decay=weight_decay)


# bf16: autocast dtype, set from --amp_dtype in main(). fp16 (the original default) overflows
# on large-ViT activations (grad-ckpt/step-warmup: non-finite lane/embed terms rising every epoch).
AMP_DTYPE = torch.float16


def warmup_cosine_scheduler(optimizer, warmup_epochs: int, total_epochs: int, min_lr: float = 1e-6):
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / max(1, warmup_epochs)
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        import math
        return max(min_lr, 0.5 * (1 + math.cos(math.pi * progress)))
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def merge_vehicles(labels: torch.Tensor) -> torch.Tensor:
    """vehicle-merge: bus, train and truck become car, so the detection head learns the single
    'vehicle' class that the YOLOP-family mAP scores instead of splitting confidence across four."""
    car = DETECTION_INDEX["car"]
    out = labels.clone()
    for c in ("bus", "train", "truck"):
        out[labels == DETECTION_INDEX[c]] = car
    return out


def build_lane_sample_weight(batch: dict, no_line_weight: float, curve_weight: float):
    """Per-sample lane-LOSS weight (hardcat-lossweight) -- distinct from hardcat-sampling's
    per-sample SAMPLING weight (build_hard_category_weights above). Expects
    batch already moved to device (batch_to_device), so 'no_line'/'curve' are
    device tensors. Returns None if both weights are 1.0 (no-op, avoids
    needless overhead on the common path)."""
    if no_line_weight == 1.0 and curve_weight == 1.0:
        return None
    w = torch.ones(batch["image"].shape[0], device=batch["image"].device)
    w = torch.where(batch["no_line"], w * no_line_weight, w)
    w = torch.where(batch["curve"], w * curve_weight, w)
    return w


def batch_to_device(batch: dict, device: str) -> dict:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        elif isinstance(v, list) and len(v) > 0 and torch.is_tensor(v[0]):
            out[k] = [t.to(device) for t in v]
        else:
            out[k] = v  # img_path etc. -- left as-is, not needed on device
    return out


def _adapt_resume_state_dict(ckpt_state: dict, model_state: dict) -> dict:
    """drivctx-lane: strict=False (used by --resume below) tolerates missing/
    unexpected KEYS (new/removed layers -- e.g. lane-upsample's added upsample
    stage) but does NOT tolerate a shape mismatch on a key present in BOTH
    dicts -- that raises RuntimeError unconditionally (PyTorch's
    _load_from_state_dict appends "size mismatch" to error_msgs regardless
    of strict). Growing LaneSegHead's decode.0 input channels for optional
    drivable-context conditioning (--lane_context_channels) hits exactly
    this case, the first time any architecture change in this project has.

    Fix: preprocess the checkpoint's state dict before load_state_dict ever
    sees it. For a Conv2d weight [out_c, in_c, kH, kW] that only grew
    in_c (dim=1), everything else equal: transplant the old weight into the
    first old-in_c channels and zero-init the rest -- so the new context
    channels start at EXACTLY zero contribution (the forward pass is
    numerically identical to the checkpoint's at step 0; the new mechanism
    must earn its way in via training, not start from a partially-random
    re-init). Any other shape mismatch: drop the key, falls through to the
    normal missing-key (random re-init) path already handled below."""
    adapted = dict(ckpt_state)
    for key, old in ckpt_state.items():
        if key not in model_state:
            continue  # unexpected key -- strict=False already handles this
        new = model_state[key]
        if old.shape == new.shape:
            continue
        is_conv_weight_growth = (
            old.dim() == 4 and new.dim() == 4
            and old.shape[0] == new.shape[0]      # out_channels unchanged
            and old.shape[2:] == new.shape[2:]    # kernel size unchanged
            and new.shape[1] > old.shape[1]       # in_channels grew
        )
        if is_conv_weight_growth:
            merged = torch.zeros_like(new)
            merged[:, :old.shape[1]] = old
            adapted[key] = merged
            print(f"  [resume] {key}: transplanted {tuple(old.shape)} -> {tuple(new.shape)}, "
                  f"zero-init added {new.shape[1] - old.shape[1]} input channel(s)")
        else:
            print(f"  [resume] {key}: shape {tuple(old.shape)} -> {tuple(new.shape)}, "
                  f"dropping (will be randomly re-initialized)")
            del adapted[key]
    return adapted


def _accumulate_finite(epoch_losses: dict, epoch_counts: dict, losses: dict):
    """A small fraction of batches (~0.1-0.15%, confirmed present in both scaleup
    and weather-consist, not something the consistency branch introduced) produce a
    non-finite loss -- almost certainly fp16 overflow in the detection loss on
    some edge-case batch under autocast. GradScaler already protects the actual
    parameter update (scaler.step skips the optimizer step whenever gradients are
    inf/nan, standard documented behavior -- eval metrics in both trials stayed
    healthy throughout). The bug this fixes is purely cosmetic: naively summing
    every batch's raw loss for the printed epoch average meant ONE inf batch
    silently made the entire epoch's logged loss "inf" forever after, which is
    what actually happened in every epoch of scaleup and weather-consist's logs -- not a
    sign of divergence, just an uninformative log line. Track a per-key count so
    the average is still correct after skipping the rare non-finite entries."""
    for k, v in losses.items():
        val = v.item()
        if val == val and val not in (float("inf"), float("-inf")):  # NaN check + inf check
            epoch_losses[k] = epoch_losses.get(k, 0.0) + val
            epoch_counts[k] = epoch_counts.get(k, 0) + 1


class ModelEMA:
    """ema: exponential moving average of the weights over ONE continuous
    fine-tune (updated after every optimizer step). Every fine-tune from detctx
    drifted below it on per-lane F1; averaging along a single trajectory damps
    that step-to-step drift. Distinct from ckpt-avg's failed checkpoint averaging,
    which mixed checkpoints from separate runs with warmup restarts between them."""

    def __init__(self, model, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def save(self, model, path: str, epoch: int):
        torch.save({"epoch": epoch, "model_state_dict": self.shadow, "optimizer_state_dict": None,
                    "config": model.config.to_dict()}, path)


def train_epoch(model, loader, optimizer, scaler, device, grad_accum_steps: int = 1,
                 lane_no_line_weight: float = 1.0, lane_curve_weight: float = 1.0,
                 embed_loss_warmup_steps: int = 0, embed_loss_warmup_start_step: int = 0,
                 ema=None, task_loss_weights=None,
                 lr_warmup_steps: int = 0, lr_warmup_start_batch: int = 0,
                 merge_vehicle_classes: bool = False):
    """nan-guard found a real failure mode GradScaler's own protection didn't fully
    catch: an entire epoch went persistently NaN partway through (not the rare
    ~0.1% isolated-batch case _accumulate_finite already handles) after mixing
    in the DAWN dataset, and never recovered -- strongly suggesting something
    slipped past scaler.step()'s post-hoc inf/nan check and actually corrupted
    weights (confirmed: the saved epoch-2 checkpoint was still fully finite,
    so the corruption happened after that, mid-training, silently). Root cause
    not fully pinned down (investigated and ruled out degenerate/zero-area
    DAWN boxes). Fix: check loss.isfinite() BEFORE backward() at all, not just
    react after the fact -- skip the batch entirely (no backward, no step) if
    the forward pass itself already produced a non-finite loss, so a bad batch
    can never reach the optimizer or contribute gradients in the first place.

    embed-warmup: embed_loss_warmup_steps (0 = disabled, exact same behavior as
    every prior trial) linearly ramps the discriminative embedding loss's
    weight from 0 to its configured value over the given number of GLOBAL
    steps (not per-epoch -- embed_loss_warmup_start_step carries this across
    epoch boundaries). Motivated by embed-reinit: a freshly re-initialized,
    wider embed_conv produces an unusually large embed_var loss spike early
    in training when dropped into an otherwise-converged model, plausibly
    disrupting the GLOBAL clip_grad_norm_'s protection for detect_classification
    (same mechanism class as grad-instab's own diagnosis) -- embed-reinit's fix
    (lowering lane_embed_lr for the whole run) avoided the instability but
    likely starved the module of adequate learning signal within the epoch
    budget (confirmed: severe accuracy collapse despite clean training).
    This is a more surgical alternative: suppress embed_conv's DISRUPTIVE
    early-training loss magnitude specifically, while leaving its LR at the
    full, previously-proven-to-converge-well rate once the ramp completes."""
    model.train()
    epoch_losses, epoch_counts = {}, {}
    n_batches = len(loader)
    warmup_base_lrs = [g["lr"] for g in optimizer.param_groups]  # set by the epoch scheduler
    skipped = 0

    pbar = tqdm(loader, desc="Training", leave=False)
    for batch_idx, batch in enumerate(pbar):
        batch = batch_to_device(batch, device)
        images = batch["image"]
        targets = {k: batch[k] for k in
                   ("boxes", "box_labels", "lane_mask", "lane_instance_mask", "drivable_mask",
                    "weather_label", "timeofday_label", "has_seg_labels",
                    "has_drivable_labels", "has_det_labels")}
        if merge_vehicle_classes:
            targets["box_labels"] = [merge_vehicles(l) for l in targets["box_labels"]]
        targets["lane_sample_weight"] = build_lane_sample_weight(batch, lane_no_line_weight, lane_curve_weight)
        # temporal-ctx: only threaded through when TemporalContextDataset actually
        # put these keys in the batch -- every other call site (train_epoch_consistency,
        # evaluate.py, analysis/culane_style_lane_f1.py) is untouched.
        model_kwargs = {}
        if "past_frames" in batch:
            model_kwargs = {"past_frames": batch["past_frames"], "has_temporal_context": batch["has_temporal_context"]}

        loss_weights = dict(task_loss_weights) if task_loss_weights else None
        if embed_loss_warmup_steps > 0 and model.config.lane.embedding_dim > 0:
            step = embed_loss_warmup_start_step + batch_idx
            ramp = min(1.0, step / embed_loss_warmup_steps)
            if ramp < 1.0:
                loss_weights = {**(loss_weights or {}), "embed": model.config.lane.embed_loss_weight * ramp}

        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=AMP_DTYPE, enabled=(device == "cuda")):
            output = model(images, **model_kwargs)
            losses = model.compute_loss(output, targets, loss_weights=loss_weights)
            loss = losses["total"] / grad_accum_steps

        if not torch.isfinite(loss):
            skipped += 1
            # culane-mix, second finding: the pre-backward skip (nan-guard's own
            # fix, see this function's docstring) never calls scaler.step()/
            # update() for a skipped batch, so GradScaler's own dynamic scale
            # is FROZEN whenever a skip occurs -- it can never back off on its
            # own. Confirmed in practice: once CULane's masking made a large
            # fraction of batches compute detect_bbox_regression from only 1-2
            # real (has_det_labels=True) images instead of the always-3 every
            # prior trial had, the skip rate cascaded to near-100% and never
            # recovered -- a stuck-too-high-scale trap, not a one-off bad
            # batch. Manually back the scale off (same backoff_factor
            # GradScaler would use automatically via a real scaler.step()
            # detecting an inf/nan gradient) via the public new_scale= path,
            # so the mechanism can actually recover instead of staying wedged.
            if scaler.is_enabled() and scaler._scale is not None:
                new_scale = max(1.0, scaler.get_scale() * scaler.get_backoff_factor())
                scaler.update(new_scale=new_scale)
            # culane-mix diagnostic: an elevated, growing skip rate showed up
            # once CULane (lane-only, has_det_labels=has_drivable_labels=False)
            # was mixed in at scale, and the generic "skipped(non-finite)"
            # postfix gave no way to tell which loss term or which dataset's
            # samples were responsible. Log full detail on the first few
            # occurrences (never floods the log on a long run) so any
            # recurrence is immediately diagnosable without a separate
            # reproduction script.
            if skipped <= 20:
                bad_terms = [k for k, v in losses.items() if not torch.isfinite(v).all()]
                print(f"\n  [non-finite #{skipped}] bad terms: {bad_terms} | "
                      f"has_det_labels={targets.get('has_det_labels', 'n/a')} "
                      f"has_drivable_labels={targets.get('has_drivable_labels', 'n/a')} "
                      f"has_seg_labels={targets.get('has_seg_labels', 'n/a')} | "
                      f"img_paths={batch.get('img_path', 'n/a')}")
            optimizer.zero_grad()
            pbar.set_postfix(loss="skipped(non-finite)", skipped=skipped)
            continue

        scaler.scale(loss).backward()

        if (batch_idx + 1) % grad_accum_steps == 0 or batch_idx == n_batches - 1:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if lr_warmup_steps > 0:
                # step-warmup: per-optimizer-step linear ramp on top of the epoch scheduler's lr
                opt_step = (lr_warmup_start_batch + batch_idx) // grad_accum_steps
                ramp = min(1.0, (opt_step + 1) / lr_warmup_steps)
                for g, base in zip(optimizer.param_groups, warmup_base_lrs):
                    g["lr"] = base * ramp
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if ema is not None:
                ema.update(model)

        _accumulate_finite(epoch_losses, epoch_counts, losses)
        pbar.set_postfix(loss=f"{losses['total'].item():.4f}")

    if skipped:
        print(f"  [warn] skipped {skipped}/{n_batches} batches with a non-finite loss "
              f"(no backward/step attempted on them)")
    return {k: v / max(epoch_counts.get(k, 1), 1) for k, v in epoch_losses.items()}


def train_epoch_consistency(model, loader, optimizer, scaler, device, grad_accum_steps: int = 1,
                             consistency_weight: float = 1.0,
                             lane_no_line_weight: float = 1.0, lane_curve_weight: float = 1.0):
    """weather-consist: self-supervised weather-consistency (see datasets/weather_consistency.py
    for the full rationale). Weather branch runs under no_grad (stop-gradient,
    mean-teacher style) -- only ONE differentiable graph (the clean branch) needs
    backward, matching the memory-safe design WAL-Former settled on for the same
    technique after its own first attempt (both branches differentiable) OOM'd."""
    model.train()
    epoch_losses, epoch_counts = {}, {}
    n_batches = len(loader)

    pbar = tqdm(loader, desc="Training (weather-consistency)", leave=False)
    for batch_idx, batch in enumerate(pbar):
        batch = batch_to_device(batch, device)
        images_clean = batch["image"]
        images_weather = batch["image_weather"]
        targets = {k: batch[k] for k in
                   ("boxes", "box_labels", "lane_mask", "lane_instance_mask", "drivable_mask",
                    "weather_label", "timeofday_label", "has_seg_labels",
                    "has_drivable_labels", "has_det_labels")}
        targets["lane_sample_weight"] = build_lane_sample_weight(batch, lane_no_line_weight, lane_curve_weight)

        with torch.no_grad():
            output_weather = model(images_weather)

        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=AMP_DTYPE, enabled=(device == "cuda")):
            output_clean = model(images_clean)
            losses = model.compute_loss(output_clean, targets)

            # Purely photometric perturbation -> clean/weather outputs are already
            # pixel/anchor-aligned, so they're directly comparable with no warping.
            lane_consistency = F.mse_loss(
                output_clean.lane_logits.sigmoid(), output_weather.lane_logits.sigmoid()
            )
            drivable_consistency = F.mse_loss(
                output_clean.drivable_logits.softmax(dim=1), output_weather.drivable_logits.softmax(dim=1)
            )
            # Classification consistency only (not bbox regression) -- most anchors
            # are background, where regression targets are meaningless noise in both
            # branches; classification score consistency is meaningful everywhere.
            cls_consistency = F.mse_loss(
                output_clean.detection_head_outputs["cls_logits"].sigmoid(),
                output_weather.detection_head_outputs["cls_logits"].sigmoid(),
            )
            consistency_total = lane_consistency + drivable_consistency + cls_consistency
            losses["consistency_lane"] = lane_consistency
            losses["consistency_drivable"] = drivable_consistency
            losses["consistency_cls"] = cls_consistency
            losses["consistency_total"] = consistency_total

            loss = (losses["total"] + consistency_weight * consistency_total) / grad_accum_steps

        if not torch.isfinite(loss):
            optimizer.zero_grad()
            pbar.set_postfix(loss="skipped(non-finite)")
            continue

        scaler.scale(loss).backward()

        if (batch_idx + 1) % grad_accum_steps == 0 or batch_idx == n_batches - 1:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        _accumulate_finite(epoch_losses, epoch_counts, losses)
        pbar.set_postfix(loss=f"{losses['total'].item():.4f}", cons=f"{consistency_total.item():.4f}")

    return {k: v / max(epoch_counts.get(k, 1), 1) for k, v in epoch_losses.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--data_root", default="data/bdd100k")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--max_train_samples", type=int, default=2000)
    ap.add_argument("--max_val_samples", type=int, default=400)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--img_h", type=int, default=518)
    ap.add_argument("--img_w", type=int, default=518)
    ap.add_argument("--backbone", default="dinov2_small")
    ap.add_argument("--eval_every", type=int, default=2)
    ap.add_argument("--grad_ckpt", action="store_true",
                     help="grad-ckpt: activation checkpointing in the DINOv2 encoder (memory for compute).")
    ap.add_argument("--trainable_prefixes", type=str, default="",
                     help="lane-detail: comma-separated parameter-name prefixes to train (e.g. 'lane_head.'); "
                          "every other parameter is frozen. Empty (default) = train everything.")
    ap.add_argument("--drivable_map_root", type=str, default=None,
                     help="drivmap-896: train drivable area on BDD100K's OFFICIAL drivable maps (dir with "
                          "<name>_drivable_id.png for the TRAIN split) instead of our poly2d rasterization.")
    ap.add_argument("--merge_twin_instances", action="store_true",
                     help="lane-twins: in the EMBEDDING targets only, give BDD100K twin polylines (both "
                          "edges of one marking, dilated IoU>=0.5) a single instance id. lane_mask unchanged.")
    ap.add_argument("--det_loss_weight", type=float, default=1.0,
                     help="res-784: weight on the detection loss term (default 1.0 = unchanged).")
    ap.add_argument("--drivable_loss_weight", type=float, default=1.0,
                     help="res-784: weight on the drivable-area loss term (default 1.0 = unchanged).")
    ap.add_argument("--save_every_epoch", action="store_true",
                     help="ema: also save epoch{N}.pth (and epoch{N}_ema.pth with --ema_decay) every "
                          "epoch, so checkpoints can be selected by true per-lane F1 afterwards instead "
                          "of the dense combined score (which repeatedly failed to track it).")
    ap.add_argument("--ema_decay", type=float, default=0.0,
                     help="ema: weight EMA decay per optimizer step (e.g. 0.9998 ~ 1 epoch horizon "
                          "at batch 3 x accum 4). 0 = off.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--resume", type=str, default=None,
                     help="Existing checkpoint to fine-tune from, e.g. checkpoints/scaleup/best_model.pth")
    ap.add_argument("--resume_exclude", type=str, default="",
                     help="skip-keys: comma-separated state_dict key prefixes NOT loaded from --resume "
                          "(e.g. 'backbone.dinov2.' to keep a freshly pretrained DINOv3 encoder while "
                          "transferring heads/pyramid). Excluded keys keep their current init.")
    ap.add_argument("--consistency_weight", type=float, default=None,
                     help="If set, use the self-supervised weather-consistency training loop "
                          "(datasets/weather_consistency.py + train_epoch_consistency) instead "
                          "of plain supervised training.")
    ap.add_argument("--dawn_root", type=str, default=None,
                     help="If set, mix in the DAWN adverse-weather detection dataset "
                          "(datasets/dawn.py) alongside BDD100K -- real fog/rain/snow/sandstorm "
                          "images, detection-only (has_seg_labels=False, excluded from the "
                          "lane/drivable loss terms). e.g. data/dawn")
    ap.add_argument("--culane_root", type=str, default=None,
                     help="culane-mix: if set, mix in the real CULane dataset (datasets/culane.py) "
                          "alongside BDD100K -- lane-only, no detection/drivable-area labels "
                          "(has_det_labels=has_drivable_labels=False, excluded from those loss "
                          "terms). e.g. data/culane")
    ap.add_argument("--tusimple_root", type=str, default=None,
                     help="Joint training: if set, mix in TuSimple (datasets/tusimple.py::TuSimpleJointDataset) "
                          "alongside BDD100K -- lane-only, like --culane_root. "
                          "e.g. data/tusimple")
    ap.add_argument("--tusimple_max_samples", type=int, default=None)
    ap.add_argument("--culane_max_samples", type=int, default=None,
                     help="Optional cap on CULane train samples mixed in (None = full 88,880).")
    ap.add_argument("--oversample_no_line", type=float, default=1.0,
                     help="Sampling-weight multiplier for training images flagged 'no_line' "
                          "(<=1 lane polyline in ground truth -- see datasets/category_derivation.py). "
                          "lane-categories found this is by far the hardest derived category (lane IoU "
                          "0.519->0.259). >1.0 oversamples via WeightedRandomSampler. Not yet "
                          "supported combined with --dawn_root or --consistency_weight.")
    ap.add_argument("--oversample_curve", type=float, default=1.0,
                     help="Same as --oversample_no_line, for the 'curve' category.")
    ap.add_argument("--oversample_crowded", type=float, default=1.0,
                     help="Same as --oversample_no_line, for the 'crowded' category.")
    ap.add_argument("--lane_loss_no_line_weight", type=float, default=1.0,
                     help="hardcat-lossweight: LOSS-level (not sampling-level) upweighting of the lane "
                          "BCE+Dice loss for 'no_line' samples, normalized to mean 1 over the "
                          "batch. Tries a different lever after hardcat-sampling found sampling-level "
                          "oversampling didn't close the no_line gap.")
    ap.add_argument("--lane_loss_curve_weight", type=float, default=1.0,
                     help="Same as --lane_loss_no_line_weight, for the 'curve' category.")
    ap.add_argument("--merge_vehicle_classes", action="store_true",
                    help="vehicle-merge: train detection with bus/train/truck relabelled as car "
                         "(the YOLOP-family 'vehicle' class)")
    ap.add_argument("--lane_line_thickness", type=int, default=3,
                     help="lane-7px: width (px, at the training resolution) the train lane masks are drawn "
                          "with. RMT-PPAD trains on ~8px lanes at 1280x720 and scores against test lanes "
                          "dilated to that width; 7 at 1120 px matches it.")
    ap.add_argument("--lane_tversky_weight", type=float, default=0.0,
                     help="lane-tversky: weight of an additional focal-Tversky term in the lane loss "
                          "(0 = disabled, exact same loss as every prior trial). Tests whether the "
                          "loss SHAPE (asymmetric FP/FN weighting) is a bottleneck, a different "
                          "mechanism than hardcat-sampling's sampling-level or hardcat-lossweight's per-sample-scalar "
                          "reweighting, both of which were null on 'no_line'.")
    ap.add_argument("--lane_tversky_alpha", type=float, default=0.7,
                     help="Tversky false-positive weight (higher = penalize FP more). Default 0.7 "
                          "favors precision, targeting lane-categories/hardcat-sampling's diagnosis that FPs disproportionately "
                          "tank IoU on near-empty ground-truth masks like 'no_line'.")
    ap.add_argument("--lane_tversky_beta", type=float, default=0.3,
                     help="Tversky false-negative weight (alpha+beta need not sum to 1).")
    ap.add_argument("--lane_tversky_gamma", type=float, default=1.0,
                     help="Focal exponent on (1 - Tversky index); >1 up-weights already-hard samples.")
    ap.add_argument("--flare_root", type=str, default=None,
                     help="If set, composite real flare/glare patterns from the Flare7K++ "
                          "dataset (utils/flare_augmentation.py) onto training images as a "
                          "primary augmentation. Path to the extracted data, e.g. data/flare7k/extracted")
    ap.add_argument("--flare_probability", type=float, default=0.15,
                     help="Per-image chance of applying a flare when --flare_root is set.")
    ap.add_argument("--flare_night_only", action="store_true",
                     help="flare-night: only ever composite a flare onto samples whose own "
                          "timeofday is 'night' -- flare-flat's flat probability across ALL "
                          "conditions (including physically-implausible daytime flare) came "
                          "back null-negative; this restricts to where the premise applies.")
    ap.add_argument("--lane_context_channels", type=int, default=0,
                     help="drivctx-lane: channels of drivable-area context concatenated into the lane "
                          "head's first decode conv (0 = disabled, exact same architecture as every "
                          "prior trial). Must equal --drivable_mid_channels (128 default) -- it IS "
                          "that head's own post-decode intermediate activation. Tests "
                          "IDEAS_BACKLOG.md item 16(b): conditioning lane prediction on the model's "
                          "own drivable-area/road-edge understanding, the one no_line lever not yet "
                          "attempted after independent loss/sampling/pretraining-level nulls "
                          "(hardcat-sampling, 9, 16, 20, 21).")
    ap.add_argument("--lane_context_allow_grad", action="store_true",
                     help="By default the drivable-context feature is detached (stop-gradient) "
                          "before reaching the lane head, isolating 'does lane_head benefit from "
                          "READING drivable structure' as the one new variable. Pass this to let "
                          "gradients flow into drivable_head too -- a natural follow-up ablation, "
                          "not the first trial.")
    ap.add_argument("--drivable_mid_channels", type=int, default=128,
                     help="DrivableSegHead's decode-stage channel width -- must match "
                          "--lane_context_channels when that's enabled.")
    ap.add_argument("--lane_mid_channels", type=int, default=128,
                     help="lane-decoder-width: LaneSegHead's decode-stage channel width (default 128 = "
                          "every prior trial's exact architecture). Direct analogue of the "
                          "backbone-capacity lever (dinov2b-base/dinov2b-cont) that gave this project's two "
                          "biggest wins -- tests decoder capacity as a broad lever, independent "
                          "of the no_line/curve-specific mechanisms already screened null "
                          "(hardcat-sampling, 9, 16, 18, 20, 21).")
    ap.add_argument("--lora_rank", type=int, default=0,
                     help="lora (IDEAS_BACKLOG.md item 7): LoRA rank for DINOv2's "
                          "attention/MLP Linear layers (0 = disabled, exact same architecture/"
                          "freeze state as every prior trial). >0 freezes ONLY the wrapped "
                          "Linear layers' original weight/bias (distinct from --freeze_backbone, "
                          "which is coarser -- whole backbone) and adds a trainable low-rank "
                          "delta inside the real attention/FFN forward pass -- see "
                          "models/backbone/lora.py. Tests constrained/efficient adaptation of a "
                          "partially-frozen pretrained backbone vs full fine-tuning, a distinct "
                          "hypothesis from lane-decoder-width's null result (more capacity in an "
                          "already-fully-trainable component didn't help).")
    ap.add_argument("--lora_alpha", type=float, default=16.0,
                     help="LoRA scaling = alpha/rank. Default 16 with rank=8 gives scaling=2.0.")
    ap.add_argument("--lora_targets", type=str, default="query,value",
                     help="Comma-separated subset of query,key,value,output.dense,mlp.fc1,mlp.fc2. "
                          "Default query+value matches the original LoRA paper's own finding "
                          "that Q+V captures most of the benefit at lower cost than also adding K+O.")
    ap.add_argument("--lora_lr", type=float, default=1e-3,
                     help="LR for lora_A/lora_B specifically, used only when --lora_rank > 0. "
                          "Intentionally NOT scaled by --backbone_lr_multiplier (see "
                          "get_optimizer's docstring) -- LoRA's B matrix starts at exactly zero "
                          "and needs a notably higher LR than full fine-tuning to move meaningfully.")
    ap.add_argument("--det_box_loss", default="l1", choices=["l1", "giou", "ciou", "diou"],
                     help="det-1232: RetinaNet box-regression loss (torchvision supports all four).")
    ap.add_argument("--det_assigner", default="iou", choices=["iou", "atss"],
                     help="atss: detection anchor assignment (iou = fixed 0.5/0.4 Matcher; atss = adaptive).")
    ap.add_argument("--amp_dtype", default="fp16", choices=["fp16", "bf16"],
                     help="bf16: autocast dtype. bf16 avoids fp16 overflow on large-ViT activations.")
    ap.add_argument("--warmup_steps", type=int, default=0,
                     help="step-warmup: linear lr ramp over this many OPTIMIZER steps (per-step, unlike "
                          "the epoch-granular --warmup_epochs, where 1 means no warmup). 0 = off.")
    ap.add_argument("--warmup_epochs", type=int, default=None,
                     help="warmup-fix: overrides the hardcoded warmup_epochs=min(1,epochs-1) formula "
                          "below. Root-caused from lora's mid-training instability: "
                          "warmup_cosine_scheduler is EPOCH-granular, and LambdaLR evaluates its "
                          "lambda once immediately at construction with epoch=0 -- with the default "
                          "formula's warmup_epochs=1, lr_lambda(0) = (0+1)/1 = 1.0, i.e. FULL lr "
                          "from the very first training step of epoch 0, not a gradual ramp. That's "
                          "consistent with why lora_lr=1e-3 applied at full strength immediately "
                          "could destabilize things. None (default) preserves the exact original "
                          "formula/behavior for every prior trial; pass e.g. 2 for a real 2-epoch "
                          "ramp (lr_lambda(0)=0.5, lr_lambda(1)=1.0, cosine decay from epoch 2).")
    ap.add_argument("--lane_embed_dim", type=int, default=0,
                     help="lane-embed: LaneNet-style (Neven et al. 2018) instance-embedding branch "
                          "dim (0 = disabled, embed_conv not constructed, exact same architecture "
                          "as every prior trial). See models/heads/lane_head.py's "
                          "DiscriminativeEmbeddingLoss docstring -- addresses a confirmed instance-"
                          "SEPARATION bottleneck (analysis/culane_style_lane_f1.py): the binary "
                          "lane_mask is well-located but connectedComponents on it only recovers "
                          "~3.87 blobs/image vs BDD100K's real ~7.57 separate lane objects/image.")
    ap.add_argument("--lane_embed_loss_weight", type=float, default=1.0,
                     help="Top-level multi-task weight for the embedding loss, active only when "
                          "--lane_embed_dim > 0. First lever to reduce if a smoke test shows "
                          "lane_bce/lane_dice regressing when this branch is enabled -- embed_conv "
                          "shares LaneSegHead's decode/upsample trunk with out_conv, so this is NOT "
                          "gradient-isolated the way --lane_context_channels's detached path is.")
    ap.add_argument("--lane_embed_delta_v", type=float, default=0.5,
                     help="Discriminative-loss variance-term margin -- pixels within this distance "
                          "of their own instance's mean embedding contribute zero loss.")
    ap.add_argument("--lane_embed_delta_d", type=float, default=1.5,
                     help="Discriminative-loss distance-term margin -- instance mean embeddings "
                          "already >= 2*delta_d apart contribute zero loss.")
    ap.add_argument("--lane_embed_var_weight", type=float, default=1.0)
    ap.add_argument("--lane_embed_dist_weight", type=float, default=1.0)
    ap.add_argument("--lane_embed_reg_weight", type=float, default=0.001)
    ap.add_argument("--embed_loss_warmup_steps", type=int, default=0,
                     help="embed-warmup: linearly ramp the discriminative embedding loss's weight "
                          "from 0 to its configured value over this many GLOBAL steps (0 = "
                          "disabled, exact same behavior as every prior trial). Suppresses a "
                          "freshly re-initialized/widened embed_conv's disruptively large early "
                          "loss magnitude without reducing its LR for the whole run -- see "
                          "train_epoch's docstring for the embed-reinit motivation.")
    ap.add_argument("--lane_embed_lr", type=float, default=6e-4,
                     help="LR for lane_head.embed_conv specifically (used only when "
                          "--lane_embed_dim > 0), its own param group like LoRA's lora_lr. Unlike "
                          "LoRA's B matrix (zero-init, needs escape velocity), embed_conv is "
                          "ordinarily-initialized -- this default instead reuses lane-decoder-width's "
                          "established 'fresh head component on a pretrained backbone' from-scratch "
                          "rate rather than LoRA's more aggressive 1e-3.")
    ap.add_argument("--lane_embed_detach_trunk", action="store_true",
                     help="embed-detach: cuts the discriminative loss's gradient path into "
                          "LaneSegHead's shared decode/upsample trunk (out_conv's own path is "
                          "unaffected either way). Default (off) reproduces lane-embed exactly -- "
                          "see LaneSegHead's docstring for the real tradeoff this isn't a strict "
                          "improvement: embed_conv can no longer shape shared features to help "
                          "itself, only read whatever the segmentation-only objective produces.")
    ap.add_argument("--drivable_multiscale_levels", type=int, default=0,
                     help="driv-multiscale: fuse this many coarser pyramid levels into the drivable head (0 = off).")
    ap.add_argument("--drivable_detail_channels", type=int, default=0,
                     help="driv-multiscale: high-res detail branch on the drivable head (0 = off).")
    ap.add_argument("--drivable_dice_weight", type=float, default=0.0,
                     help="driv-multiscale: binary soft-Dice weight on p(direct)+p(alt) (0 = off).")
    ap.add_argument("--lane_detail_channels", type=int, default=0,
                     help="lane-detail: high-resolution detail branch -- a conv stem on the raw image at 1/2 "
                          "resolution, fused (zero-init residual) into the lane head before the mask and "
                          "embedding outputs. Trained in the embed_lr group. 0 (default) = off.")
    ap.add_argument("--lane_embed_coord_refine", action="store_true",
                     help="coordconv: CoordConv-style zero-init residual refiner (x/y coordinate "
                          "channels + two 3x3 convs) in front of embed_conv, trained in embed_conv's "
                          "param group. Identity at init, so resuming a pre-Trial-48 checkpoint is "
                          "exact. Default (off) reproduces lane-embed/detctx.")
    ap.add_argument("--temporal_cache_root", type=str, default=None,
                     help="temporal-ctx: path to scripts/extract_temporal_frames.py's output "
                          "(e.g. data/bdd100k_temporal). None (default) fully disables the temporal "
                          "video-context branch -- byte-identical to every prior trial. Wraps "
                          "train_ds/val_ds in datasets.temporal_context.TemporalContextDataset. Not "
                          "yet supported combined with --dawn_root, --consistency_weight, or any "
                          "--oversample_* flag (same reasoning as their existing mutual exclusion -- "
                          "TemporalContextDataset also REINDEXES when filtering to cache-available "
                          "samples, which would desync a sampler's precomputed weight list).")
    ap.add_argument("--lane_temporal_channels", type=int, default=0,
                     help="temporal-ctx: temporal-context branch output width (0 = disabled, "
                          "temporal_aggregator not constructed, exact same architecture as every "
                          "prior trial). Must be > 0 when --temporal_cache_root is set.")
    ap.add_argument("--lane_temporal_frames", type=int, default=4,
                     help="K -- must match the K that scripts/extract_temporal_frames.py cached "
                          "(its own --num_frames).")
    ap.add_argument("--lane_temporal_hidden_channels", type=int, default=64,
                     help="TemporalContextAggregator's internal width.")
    ap.add_argument("--lane_temporal_lr", type=float, default=6e-4,
                     help="LR for temporal_aggregator specifically, its own param group like "
                          "LoRA's lora_lr / lane-embed's embed_lr. A fresh, ordinarily-initialized "
                          "module on a pretrained backbone -- same rationale as --lane_embed_lr's "
                          "default, not LoRA's more aggressive escape-velocity rate.")
    ap.add_argument("--temporal_mask_missing", action="store_true",
                     help="Keep the full dataset and rely on has_temporal_context masking instead "
                          "of TemporalContextDataset's default require_available=True filtering. "
                          "Intended for later, higher-coverage runs once more video is downloaded -- "
                          "the default (filter to cache-available only) is the right choice while "
                          "coverage is sparse (a partial video download), giving an honest pilot "
                          "subset instead of a mostly-placeholder one.")
    ap.add_argument("--detection_context_channels", type=int, default=0,
                     help="detctx: detection-context branch output width (0 = disabled, "
                          "detection_context_encoder not constructed, exact same architecture as "
                          "every prior trial). Rasterizes the model's OWN detected vehicle boxes "
                          "(detached, no_grad -- verified not to perturb detection_head's own "
                          "gradients) into a confidence-weighted occupancy map fed into LaneSegHead "
                          "as context, same mechanism as --lane_context_channels/--lane_temporal_channels. "
                          "Hypothesis: other vehicles' positions are a geometric hint for lane "
                          "location, especially in no_line/occluded scenes that still have traffic. "
                          "Uses only data already in the pipeline -- no new dataset/download needed.")
    ap.add_argument("--detection_context_hidden_channels", type=int, default=16,
                     help="DetectionContextEncoder's internal width.")
    ap.add_argument("--detection_context_score_thresh", type=float, default=0.35,
                     help="Score threshold for which detected boxes count toward the occupancy map "
                          "-- reuses the project's own calibrated detection threshold "
                          "(analysis/calibrate_detection_threshold.py) by default.")
    ap.add_argument("--detection_context_lr", type=float, default=6e-4,
                     help="LR for detection_context_encoder specifically, its own param group like "
                          "LoRA's lora_lr / lane-embed's embed_lr / temporal-ctx's lane_temporal_lr -- a "
                          "fresh, ordinarily-initialized module on a pretrained backbone.")
    ap.add_argument("--enhancer_hidden_channels", type=int, default=0,
                     help="lowlight: low-light enhancement module internal width (0 = disabled, "
                          "low_light_enhancer not constructed, exact same architecture as every "
                          "prior trial). A small residual CNN, FiLM-conditioned on the existing "
                          "condition embedding, zero-initialized so it starts as the exact identity "
                          "function -- inserted between the raw image and normalization/backbone. "
                          "Targets the Night condition gap specifically; see "
                          "models/backbone/low_light_enhancer.py.")
    ap.add_argument("--enhancer_lr", type=float, default=6e-4,
                     help="LR for low_light_enhancer specifically, its own param group like LoRA's "
                          "lora_lr / lane-embed's embed_lr -- a fresh, ordinarily-initialized module "
                          "on a pretrained backbone.")
    ap.add_argument("--resa_iters", type=int, default=0,
                     help="resa: RESA (Zheng et al. AAAI 2021) long-range feature propagation "
                          "inside the lane head (0 = disabled, not constructed, exact same "
                          "architecture as every prior trial). Iteratively shifts the lane branch's "
                          "feature map by an exponentially shrinking stride in 4 directions, "
                          "letting visible lane segments inform occluded/distant ones within the "
                          "same lane -- directly targets the Crowded/Curve categories, this "
                          "project's two largest remaining gaps to published accuracy. See "
                          "models/heads/resa.py.")
    ap.add_argument("--resa_lr", type=float, default=6e-4,
                     help="LR for RESA specifically, its own param group like LoRA's lora_lr / "
                          "lane-embed's embed_lr -- a fresh (zero-initialized) module on a "
                          "pretrained backbone.")
    ap.add_argument("--cross_vehicle_sep_weight", type=float, default=0.0,
                     help="cves: Cross-Vehicle Embedding Separation (CVES) weight (0.0 = "
                          "disabled, exact zero contribution to total loss, same as every prior "
                          "trial). A genuinely original auxiliary embedding-space loss: uses the "
                          "model's own detected vehicle pairs as a free, weak hint that a lane "
                          "boundary likely passes between them, pushing apart the real lane-pixel "
                          "embeddings sampled on either side. No new model parameters -- purely a "
                          "loss-computation addition. See models/heads/cross_vehicle_separation.py.")
    ap.add_argument("--cross_vehicle_sep_margin", type=float, default=1.5,
                     help="CVES: embedding distance hinge margin (same scale as "
                          "--lane_embed_delta_d, since both operate in the same embedding space).")
    ap.add_argument("--cross_vehicle_sep_min_gap", type=float, default=20.0,
                     help="CVES: minimum pixel gap between two vehicles' x-centers to treat them "
                          "as a reliable different-lane hint (too close -> likely same lane).")
    ap.add_argument("--cross_vehicle_sep_band", type=float, default=15.0,
                     help="CVES: pixel offset left/right of the vehicle-pair midpoint to sample "
                          "embeddings from.")
    ap.add_argument("--cross_vehicle_sep_max_pairs", type=int, default=8,
                     help="CVES: max vehicle pairs sampled per image (caps the per-batch cost).")
    args = ap.parse_args()

    output_dir = Path(args.output_dir or f"checkpoints/{args.run_name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = args.device

    print(f"=== WATF-Net V1 trial: {args.run_name} ===")
    cfg = WATFNetConfig()
    cfg.backbone.name = args.backbone
    cfg.detection.box_loss = args.det_box_loss
    cfg.detection.assigner = args.det_assigner
    cfg.img_h, cfg.img_w = args.img_h, args.img_w
    cfg.lane.tversky_weight = args.lane_tversky_weight
    cfg.lane.tversky_alpha = args.lane_tversky_alpha
    cfg.lane.tversky_beta = args.lane_tversky_beta
    cfg.lane.tversky_gamma = args.lane_tversky_gamma
    cfg.lane.mid_channels = args.lane_mid_channels
    if args.lane_mid_channels != 128:
        print(f"lane decoder capacity CHANGED: mid_channels={args.lane_mid_channels} (default 128)")
    if args.lane_tversky_weight > 0:
        print(f"lane focal-Tversky loss ACTIVE: weight={args.lane_tversky_weight} "
              f"alpha={args.lane_tversky_alpha} beta={args.lane_tversky_beta} gamma={args.lane_tversky_gamma}")

    cfg.drivable.mid_channels = args.drivable_mid_channels
    cfg.lane.drivable_context_channels = args.lane_context_channels
    cfg.lane.drivable_context_detach = not args.lane_context_allow_grad
    if args.lane_context_channels > 0:
        assert args.lane_context_channels == cfg.drivable.mid_channels, (
            f"--lane_context_channels ({args.lane_context_channels}) must equal "
            f"--drivable_mid_channels ({cfg.drivable.mid_channels})"
        )
        print(f"lane drivable-context conditioning ACTIVE: {args.lane_context_channels} channels, "
              f"gradient={'ALLOWED' if args.lane_context_allow_grad else 'DETACHED (default)'}")

    cfg.backbone.lora_rank = args.lora_rank
    cfg.backbone.lora_alpha = args.lora_alpha
    cfg.backbone.lora_targets = args.lora_targets.split(",") if args.lora_rank > 0 else []
    if args.lora_rank > 0:
        print(f"LoRA backbone adaptation ACTIVE: rank={args.lora_rank} alpha={args.lora_alpha} "
              f"targets={cfg.backbone.lora_targets} lora_lr={args.lora_lr}")

    cfg.lane.embedding_dim = args.lane_embed_dim
    cfg.lane.embed_loss_weight = args.lane_embed_loss_weight
    cfg.lane.embed_delta_v = args.lane_embed_delta_v
    cfg.lane.embed_delta_d = args.lane_embed_delta_d
    cfg.lane.embed_var_weight = args.lane_embed_var_weight
    cfg.lane.embed_dist_weight = args.lane_embed_dist_weight
    cfg.lane.embed_reg_weight = args.lane_embed_reg_weight
    cfg.lane.embed_detach_trunk = args.lane_embed_detach_trunk
    cfg.lane.embed_coord_refine = args.lane_embed_coord_refine
    cfg.lane.detail_channels = args.lane_detail_channels
    cfg.drivable.multiscale_levels = args.drivable_multiscale_levels
    cfg.drivable.detail_channels = args.drivable_detail_channels
    cfg.drivable.dice_weight = args.drivable_dice_weight
    if args.drivable_multiscale_levels or args.drivable_detail_channels or args.drivable_dice_weight:
        print(f"drivable head upgrades ACTIVE: multiscale_levels={args.drivable_multiscale_levels} "
              f"detail_channels={args.drivable_detail_channels} dice_weight={args.drivable_dice_weight}")
    if args.lane_detail_channels > 0:
        print(f"lane high-res DETAIL BRANCH ACTIVE: channels={args.lane_detail_channels} (trained at embed_lr)")
    if args.lane_embed_dim > 0:
        print(f"lane instance-embedding branch ACTIVE: dim={args.lane_embed_dim} "
              f"delta_v={args.lane_embed_delta_v} delta_d={args.lane_embed_delta_d} "
              f"loss_weight={args.lane_embed_loss_weight} embed_lr={args.lane_embed_lr} "
              f"detach_trunk={args.lane_embed_detach_trunk} "
              f"coord_refine={args.lane_embed_coord_refine}")
        if args.embed_loss_warmup_steps > 0:
            print(f"  embed loss warmup ACTIVE: ramping weight 0 -> {args.lane_embed_loss_weight} "
                  f"over {args.embed_loss_warmup_steps} global steps")

    cfg.lane.temporal_context_channels = args.lane_temporal_channels
    cfg.lane.temporal_frames = args.lane_temporal_frames
    cfg.lane.temporal_hidden_channels = args.lane_temporal_hidden_channels
    if args.temporal_cache_root:
        assert args.lane_temporal_channels > 0, "--temporal_cache_root set but --lane_temporal_channels == 0"
        print(f"temporal video-context branch ACTIVE: cache_root={args.temporal_cache_root} "
              f"K={args.lane_temporal_frames} channels={args.lane_temporal_channels} "
              f"hidden={args.lane_temporal_hidden_channels} temporal_lr={args.lane_temporal_lr}")

    cfg.lane.detection_context_channels = args.detection_context_channels
    cfg.lane.detection_context_hidden_channels = args.detection_context_hidden_channels
    cfg.lane.detection_context_score_thresh = args.detection_context_score_thresh
    if args.detection_context_channels > 0:
        print(f"detection-context branch ACTIVE: channels={args.detection_context_channels} "
              f"hidden={args.detection_context_hidden_channels} "
              f"score_thresh={args.detection_context_score_thresh} "
              f"detection_context_lr={args.detection_context_lr}")

    cfg.enhancer.hidden_channels = args.enhancer_hidden_channels
    if args.enhancer_hidden_channels > 0:
        print(f"low-light enhancement module ACTIVE: hidden_channels={args.enhancer_hidden_channels} "
              f"enhancer_lr={args.enhancer_lr}")

    cfg.lane.resa_iters = args.resa_iters
    if args.resa_iters > 0:
        print(f"RESA long-range feature propagation ACTIVE: iters={args.resa_iters} resa_lr={args.resa_lr}")

    cfg.lane.cross_vehicle_sep_weight = args.cross_vehicle_sep_weight
    cfg.lane.cross_vehicle_sep_margin = args.cross_vehicle_sep_margin
    cfg.lane.cross_vehicle_sep_min_gap = args.cross_vehicle_sep_min_gap
    cfg.lane.cross_vehicle_sep_band = args.cross_vehicle_sep_band
    cfg.lane.cross_vehicle_sep_max_pairs = args.cross_vehicle_sep_max_pairs
    if args.cross_vehicle_sep_weight > 0:
        print(f"Cross-Vehicle Embedding Separation (CVES) ACTIVE: weight={args.cross_vehicle_sep_weight} "
              f"margin={args.cross_vehicle_sep_margin} min_gap={args.cross_vehicle_sep_min_gap} "
              f"band={args.cross_vehicle_sep_band} max_pairs={args.cross_vehicle_sep_max_pairs}")

    model = WATFNet(cfg).to(device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        # strict=False: tolerates architecture changes between the checkpoint and
        # the current model (e.g. lane-upsample added a new upsample stage to the
        # segmentation heads) -- new layers stay randomly initialized, everything
        # else transfers. Report what didn't match so a real mismatch (e.g. wrong
        # checkpoint) is visible, not silently swallowed.
        # drivctx-lane: _adapt_resume_state_dict runs FIRST so a shape-mismatched key
        # (e.g. lane_head.decode.0.weight when --lane_context_channels is on)
        # never reaches load_state_dict at all -- strict=False alone would raise
        # on that, not skip it (see that function's own docstring).
        state_dict = ckpt["model_state_dict"]
        if args.resume_exclude:
            prefixes = tuple(p for p in args.resume_exclude.split(",") if p)
            n_before = len(state_dict)
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith(prefixes)}
            print(f"resume_exclude {prefixes}: dropped {n_before - len(state_dict)} keys")
        state_dict = _adapt_resume_state_dict(state_dict, model.state_dict())
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"resumed from {args.resume} (epoch {ckpt['epoch']}) "
              f"-- {len(missing)} missing keys, {len(unexpected)} unexpected keys")
        if missing:
            print(f"  missing (new, randomly initialized): {missing[:10]}")

    params = model.count_parameters()
    print(f"params: total={params['total']/1e6:.1f}M trainable={params['trainable']/1e6:.1f}M")

    flare_compositor = None
    if args.flare_root:
        from utils.flare_augmentation import FlareCompositor
        flare_compositor = FlareCompositor(args.flare_root, probability=args.flare_probability)
        print(f"real-flare compositing ACTIVE: {len(flare_compositor.paths)} patterns from "
              f"{args.flare_root}, probability={args.flare_probability}, "
              f"night_only={args.flare_night_only}")

    train_ds = BDD100KDataset(root=args.data_root, split="train", img_h=cfg.img_h, img_w=cfg.img_w,
                               augment=True, max_samples=args.max_train_samples,
                               flare_night_only=args.flare_night_only,
                               flare_compositor=flare_compositor,
                               merge_twin_instances=args.merge_twin_instances,
                               drivable_map_root=args.drivable_map_root,
                               lane_line_thickness=args.lane_line_thickness)
    val_ds = BDD100KDataset(root=args.data_root, split="val", img_h=cfg.img_h, img_w=cfg.img_w,
                             augment=False, max_samples=args.max_val_samples)

    if args.dawn_root:
        from torch.utils.data import ConcatDataset
        from datasets.dawn import DAWNDataset
        dawn_ds = DAWNDataset(root=args.dawn_root, img_h=cfg.img_h, img_w=cfg.img_w,
                               augment=True, class_names=cfg.detection.class_names)
        print(f"mixing in DAWN: {len(dawn_ds)} real adverse-weather images "
              f"(detection-only, no lane/drivable labels)")
        train_ds = ConcatDataset([train_ds, dawn_ds])

    if args.culane_root:
        from torch.utils.data import ConcatDataset
        from datasets.culane import CULaneDataset
        culane_ds = CULaneDataset(root=args.culane_root, split="train", img_h=cfg.img_h, img_w=cfg.img_w,
                                   augment=True, max_samples=args.culane_max_samples)
        print(f"mixing in CULane: {len(culane_ds)} real images "
              f"(lane-only, no detection/drivable-area labels)")
        train_ds = ConcatDataset([train_ds, culane_ds])

    if args.tusimple_root:
        from torch.utils.data import ConcatDataset
        from datasets.tusimple import TuSimpleJointDataset
        tusimple_ds = TuSimpleJointDataset(root=args.tusimple_root, split="train", img_h=cfg.img_h,
                                           img_w=cfg.img_w, augment=True, max_samples=args.tusimple_max_samples)
        print(f"mixing in TuSimple: {len(tusimple_ds)} real images (lane-only)")
        train_ds = ConcatDataset([train_ds, tusimple_ds])

    oversample_active = (args.oversample_no_line != 1.0 or args.oversample_curve != 1.0
                         or args.oversample_crowded != 1.0)
    sampler = None
    if oversample_active:
        # hardcat-concat: build_hard_category_weights now handles the ConcatDataset
        # shape --dawn_root produces (assigns flat weight=1.0 to DAWN samples),
        # so that combination is no longer forbidden. culane_root/consistency_weight/
        # temporal_cache_root still aren't handled (CULane isn't a BDD100KDataset
        # either, but hasn't been needed in combination with oversampling yet;
        # WeatherPairDataset/temporal caching reindex train_ds in ways that would
        # desync the sampler's precomputed weight list) -- still forbidden.
        assert (not args.culane_root and not args.tusimple_root and args.consistency_weight is None
                and not args.temporal_cache_root), (
            "hard-category oversampling not yet supported combined with "
            "--culane_root, --consistency_weight, or --temporal_cache_root (all wrap/reindex "
            "train_ds in ways build_hard_category_weights doesn't handle, or desync the "
            "sampler's precomputed weight list)"
        )
        weights = build_hard_category_weights(
            train_ds, args.oversample_no_line, args.oversample_curve, args.oversample_crowded
        )
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        print(f"hard-category oversampling ACTIVE: no_line x{args.oversample_no_line} "
              f"curve x{args.oversample_curve} crowded x{args.oversample_crowded}")

    if args.lane_loss_no_line_weight != 1.0 or args.lane_loss_curve_weight != 1.0:
        print(f"lane LOSS-level reweighting ACTIVE: no_line x{args.lane_loss_no_line_weight} "
              f"curve x{args.lane_loss_curve_weight}")

    collate_fn = None
    if args.consistency_weight is not None:
        train_ds = WeatherPairDataset(train_ds)
        collate_fn = weather_pair_collate_fn
        print(f"weather-consistency training ACTIVE: consistency_weight={args.consistency_weight}")

    if args.temporal_cache_root:
        assert not args.dawn_root and not args.culane_root and args.consistency_weight is None, (
            "--temporal_cache_root not yet supported combined with --dawn_root, --culane_root, "
            "or --consistency_weight"
        )
        from datasets.temporal_context import TemporalContextDataset, temporal_collate_fn
        train_ds = TemporalContextDataset(train_ds, args.temporal_cache_root, split="train",
                                           num_frames=args.lane_temporal_frames,
                                           require_available=not args.temporal_mask_missing)
        val_ds = TemporalContextDataset(val_ds, args.temporal_cache_root, split="val",
                                         num_frames=args.lane_temporal_frames,
                                         require_available=not args.temporal_mask_missing)
        collate_fn = temporal_collate_fn
        print(f"temporal dataset wrapping ACTIVE: {len(train_ds)} train / {len(val_ds)} val samples "
              f"with cached video context (require_available={not args.temporal_mask_missing})")

    train_loader = build_dataloader(train_ds, batch_size=args.batch_size, shuffle=True,
                                     collate_fn=collate_fn, sampler=sampler)
    val_loader = build_dataloader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    print(f"train samples: {len(train_ds)}  val samples: {len(val_ds)}")

    if args.grad_ckpt:
        # grad-ckpt: activation (gradient) checkpointing inside the DINOv2 encoder --
        # recomputes each block's activations in backward instead of storing them, so
        # dinov2_large fits at high resolution on the 16GB card (~25-30% slower).
        model.backbone.dinov2.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        print("gradient checkpointing ENABLED on the DINOv2 encoder")
    if args.trainable_prefixes:
        # lane-detail: ema showed full fine-tunes of detctx genuinely degrade
        # per-lane F1 at every epoch (not a checkpoint-selection artifact). Freeze
        # everything outside the given prefixes so a new lane component is tested
        # on top of an UNCHANGED detctx (detection/drivable stay bit-identical,
        # and no backward pass runs through the frozen backbone).
        prefixes = tuple(args.trainable_prefixes.split(","))
        n_train = 0
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith(prefixes)
            n_train += p.numel() if p.requires_grad else 0
        print(f"TRAINABLE PREFIXES {prefixes}: {n_train / 1e6:.2f}M trainable params, everything else frozen")
        # BatchNorm running stats (condition_encoder) update in train mode even with
        # requires_grad=False -- the first smoke test changed 15 detctx buffers.
        # Keep every module with no trainable params (and its subtree) in eval mode.
        _orig_train = model.train

        def _train_keep_frozen_eval(mode: bool = True):
            _orig_train(mode)
            if mode:
                for m in model.modules():
                    ps = list(m.parameters())
                    if ps and not any(p.requires_grad for p in ps):
                        m.eval()
            return model
        model.train = _train_keep_frozen_eval
    optimizer = get_optimizer(model, lr=args.lr,
                               lora_lr=args.lora_lr if args.lora_rank > 0 else None,
                               embed_lr=args.lane_embed_lr if args.lane_embed_dim > 0 else None,
                               temporal_lr=args.lane_temporal_lr if args.lane_temporal_channels > 0 else None,
                               detection_context_lr=(args.detection_context_lr
                                                      if args.detection_context_channels > 0 else None),
                               enhancer_lr=args.enhancer_lr if args.enhancer_hidden_channels > 0 else None,
                               resa_lr=args.resa_lr if args.resa_iters > 0 else None)
    warmup_epochs = args.warmup_epochs if args.warmup_epochs is not None else max(0, min(1, args.epochs - 1))
    if args.warmup_epochs is not None:
        print(f"warmup_epochs OVERRIDDEN: {warmup_epochs} (default formula would give "
              f"{max(0, min(1, args.epochs - 1))})")
    scheduler = warmup_cosine_scheduler(optimizer, warmup_epochs, args.epochs)
    global AMP_DTYPE
    AMP_DTYPE = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    # bf16 has fp32's exponent range, so no loss scaling is needed
    scaler = GradScaler(enabled=(device == "cuda" and args.amp_dtype == "fp16"))
    print(f"autocast dtype: {args.amp_dtype}")

    eval_curve = []
    best_score = -1.0
    ema = ModelEMA(model, args.ema_decay) if args.ema_decay > 0 else None
    if ema is not None:
        print(f"weight EMA ACTIVE: decay={args.ema_decay}")
    t_start = time.time()
    for epoch in range(args.epochs):
        t0 = time.time()
        if args.consistency_weight is not None:
            losses = train_epoch_consistency(model, train_loader, optimizer, scaler, device,
                                              grad_accum_steps=args.grad_accum,
                                              consistency_weight=args.consistency_weight,
                                              lane_no_line_weight=args.lane_loss_no_line_weight,
                                              lane_curve_weight=args.lane_loss_curve_weight)
        else:
            losses = train_epoch(model, train_loader, optimizer, scaler, device, grad_accum_steps=args.grad_accum,
                                  lane_no_line_weight=args.lane_loss_no_line_weight,
                                  lane_curve_weight=args.lane_loss_curve_weight,
                                  embed_loss_warmup_steps=args.embed_loss_warmup_steps,
                                  embed_loss_warmup_start_step=epoch * len(train_loader),
                                  ema=ema,
                                  task_loss_weights={"detect": args.det_loss_weight,
                                                     "drivable": args.drivable_loss_weight},
                                  lr_warmup_steps=args.warmup_steps,
                                  lr_warmup_start_batch=epoch * len(train_loader),
                                  merge_vehicle_classes=args.merge_vehicle_classes)
        if args.warmup_steps > 0:
            for g, base in zip(optimizer.param_groups, scheduler.get_last_lr()):
                g["lr"] = base  # undo a ramp that did not finish this epoch before stepping
        scheduler.step()
        if args.save_every_epoch:
            model.save_checkpoint(str(output_dir / f"epoch{epoch + 1}.pth"), epoch=epoch)
            if ema is not None:
                ema.save(model, str(output_dir / f"epoch{epoch + 1}_ema.pth"), epoch=epoch)
        # Defensive: with the isfinite-before-backward skip now in place this
        # shouldn't happen again, but don't let a still-pathological epoch (every
        # single batch skipped) crash the run with a raw KeyError the way nan-guard
        # did -- print a clear warning and keep going instead.
        loss_str = f"{losses['total']:.4f}" if "total" in losses else "N/A (all batches skipped)"
        print(f"epoch {epoch+1}/{args.epochs} loss={loss_str} [{time.time()-t0:.0f}s]")

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            det_metrics = evaluate_detection(model, val_loader, device, class_names=cfg.detection.class_names)
            seg_metrics = evaluate_segmentation(model, val_loader, device)
            # "ALL" bucket (every condition pooled) drives the scalar best-checkpoint
            # score; the full per-condition breakdown is still recorded in eval_curve
            # and available via print_condition_table for the honest, stratified view.
            det_all = det_metrics["by_weather"]["ALL"]
            seg_all = seg_metrics["by_weather"]["ALL"]
            score = det_all["mAP_proxy"] + seg_all["lane_iou"] + seg_all["drivable_miou"]
            eval_curve.append({"epoch": epoch + 1, "detection": det_metrics, "segmentation": seg_metrics})
            print(f"  [eval@epoch{epoch+1}] detect_mAP_proxy={det_all['mAP_proxy']:.3f} "
                  f"lane_iou={seg_all['lane_iou']:.3f} drivable_mIoU={seg_all['drivable_miou']:.3f}")
            if score > best_score:
                best_score = score
                model.save_checkpoint(str(output_dir / "best_model.pth"), epoch=epoch)
                print(f"  -> new best (combined score={best_score:.3f}), saved")
            model.train()

    train_time_s = time.time() - t_start
    result = {"run_name": args.run_name, "train_time_s": train_time_s, "eval_curve": eval_curve,
              "best_combined_score": best_score}
    print(json.dumps(result, indent=2))
    with open(output_dir / "result.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
