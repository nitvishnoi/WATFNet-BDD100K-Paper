"""
Top-level WATF-Net V1 model: shared DINOv2 backbone (condition-gated via FiLM) +
ViTDet-style simple feature pyramid, feeding three task heads (detection, lane
segmentation, drivable-area segmentation) plus the condition encoder's own
classification loss.

Multi-task loss combination follows WAL-Former's two-tier weighted-sum pattern
(WALFormer.compute_loss there: each task module returns its own "*_total", a
top-level dict weights and sums them) -- but fixes a real bug the codebase survey
found in that pattern's sibling, LaneDetectionLoss: combining losses by iterating
over the LOSSES dict with `weights.get(key, 1.0)` silently defaults to weight 1.0
whenever a key doesn't literally match (there, "bezier_coarse"/"bezier_fine" never
matched the weights dict's "bezier" key, so bezier_weight was never actually
applied). Here, combination iterates over the WEIGHTS dict instead
(`weights[name] * losses[name]`), so a naming mismatch raises KeyError immediately
instead of silently no-opping.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from configs import WATFNetConfig
from models.condition_encoder import ConditionEncoder, ConditionClassificationLoss, ConditionPrediction
from models.backbone.dinov2_backbone import DINOv2Backbone
from models.backbone.simple_fpn import SimpleFeaturePyramid
from models.heads.detection_head import DetectionHead
from models.heads.lane_head import LaneSegHead, LaneSegLoss, DiscriminativeEmbeddingLoss
from models.heads.drivable_head import DrivableSegHead, DrivableSegLoss
from models.backbone.temporal_aggregator import TemporalContextAggregator
from models.backbone.detection_context_encoder import DetectionContextEncoder
from models.backbone.low_light_enhancer import LowLightEnhancer
from models.heads.resa import RESALayer
from models.heads.cross_vehicle_separation import CrossVehicleSeparationLoss


@dataclass
class WATFNetOutput:
    detection_head_outputs: dict
    detection_anchors: list
    lane_logits: torch.Tensor
    drivable_logits: torch.Tensor
    condition: ConditionPrediction
    lane_embeddings: Optional[torch.Tensor] = None


class WATFNet(nn.Module):
    def __init__(self, config: WATFNetConfig):
        super().__init__()
        self.config = config

        self.condition_encoder = ConditionEncoder(
            num_weather_classes=config.condition.num_weather_classes,
            num_timeofday_classes=config.condition.num_timeofday_classes,
            embed_dim=config.condition.embed_dim,
        )
        self.backbone = DINOv2Backbone(
            model_name=config.backbone.name,
            pretrained=config.backbone.pretrained,
            freeze_backbone=config.backbone.freeze_backbone,
            extract_layers=config.backbone.extract_layers,
            cond_dim=config.condition.embed_dim,
            lora_rank=config.backbone.lora_rank,
            lora_alpha=config.backbone.lora_alpha,
            lora_targets=config.backbone.lora_targets,
        )
        self.pyramid = SimpleFeaturePyramid(
            in_channels=self.backbone.embed_dim,
            num_scales=len(self.backbone.extract_layers),
            out_channels=config.backbone.fpn_out_channels,
        )
        self.detection_head = DetectionHead(
            in_channels=config.backbone.fpn_out_channels,
            num_classes=len(config.detection.class_names),
            assigner=config.detection.assigner,
        )
        self.detection_head.head.regression_head._loss_type = config.detection.box_loss
        self.lane_head = LaneSegHead(
            in_channels=config.backbone.fpn_out_channels,
            mid_channels=config.lane.mid_channels,
            context_channels=(config.lane.drivable_context_channels + config.lane.temporal_context_channels
                               + config.lane.detection_context_channels),
            embedding_dim=config.lane.embedding_dim,
            embed_detach_trunk=config.lane.embed_detach_trunk,
            embed_coord_refine=config.lane.embed_coord_refine,
            detail_channels=config.lane.detail_channels,
        )
        self.drivable_head = DrivableSegHead(
            in_channels=config.backbone.fpn_out_channels,
            mid_channels=config.drivable.mid_channels,
            num_classes=config.drivable.num_classes,
            multiscale_levels=config.drivable.multiscale_levels,
            detail_channels=config.drivable.detail_channels,
        )

        self.condition_loss_fn = ConditionClassificationLoss()
        self.lane_loss_fn = LaneSegLoss(
            tversky_weight=config.lane.tversky_weight,
            tversky_alpha=config.lane.tversky_alpha,
            tversky_beta=config.lane.tversky_beta,
            tversky_gamma=config.lane.tversky_gamma,
        )
        self.drivable_loss_fn = DrivableSegLoss(dice_weight=config.drivable.dice_weight)
        # lane-embed: always constructed (a stateless wrapper of scalar
        # hyperparameters), same pattern as lane_loss_fn existing regardless of
        # tversky_weight -- gating happens at call time in compute_loss via
        # `output.lane_embeddings is not None`, not by conditionally
        # constructing this module.
        self.embed_loss_fn = DiscriminativeEmbeddingLoss(
            delta_v=config.lane.embed_delta_v,
            delta_d=config.lane.embed_delta_d,
            var_weight=config.lane.embed_var_weight,
            dist_weight=config.lane.embed_dist_weight,
            reg_weight=config.lane.embed_reg_weight,
        )
        # cves: always constructed (a stateless wrapper of scalar
        # hyperparameters, no learnable params of its own), same pattern as
        # embed_loss_fn/lane_loss_fn existing regardless of their own
        # weight -- gating happens at call time via `output.lane_embeddings
        # is not None` (the same precondition embed_loss_fn itself uses) and
        # via cross_vehicle_sep_weight=0.0 (default) contributing exactly
        # zero to the total loss.
        self.cross_vehicle_sep_fn = CrossVehicleSeparationLoss(
            margin=config.lane.cross_vehicle_sep_margin,
            min_vehicle_gap_px=config.lane.cross_vehicle_sep_min_gap,
            sample_band_px=config.lane.cross_vehicle_sep_band,
            max_pairs_per_image=config.lane.cross_vehicle_sep_max_pairs,
        )
        # temporal-ctx: never constructed when disabled (temporal_context_channels=0),
        # same "doesn't exist" convention as embed_conv -- no module, no
        # state_dict key, byte-identical forward path to every prior trial.
        self.temporal_aggregator = None
        if config.lane.temporal_context_channels > 0:
            self.temporal_aggregator = TemporalContextAggregator(
                in_channels=config.backbone.fpn_out_channels,
                out_channels=config.lane.temporal_context_channels,
                hidden_channels=config.lane.temporal_hidden_channels,
            )
        # detctx: never constructed when disabled, same convention.
        # (detctx-perclass tried a per-class occupancy variant here -- reverted,
        # see detection_context_encoder.py's own docstring.)
        self.detection_context_encoder = None
        if config.lane.detection_context_channels > 0:
            self.detection_context_encoder = DetectionContextEncoder(
                out_channels=config.lane.detection_context_channels,
                hidden_channels=config.lane.detection_context_hidden_channels,
            )
        # lowlight: never constructed when disabled, same convention.
        self.low_light_enhancer = None
        if config.enhancer.hidden_channels > 0:
            self.low_light_enhancer = LowLightEnhancer(
                cond_dim=config.condition.embed_dim,
                hidden_channels=config.enhancer.hidden_channels,
            )
        # resa: never constructed when disabled, same convention.
        # Constructed LAST (a genuinely top-level module, not nested inside
        # lane_head) specifically so enabling it never shifts the RNG stream
        # for any other module's own random initialization -- confirmed
        # directly during verification that nesting it inside lane_head's
        # own __init__ (even at lane_head's OWN end) still shifted
        # drivable_head's weights, since lane_head itself isn't the last
        # top-level module constructed. Applied to a lane-specific copy of
        # `finest` in forward(), not shared with drivable_head's own path.
        self.lane_resa = None
        if config.lane.resa_iters > 0:
            self.lane_resa = RESALayer(
                channels=config.backbone.fpn_out_channels, num_iters=config.lane.resa_iters
            )

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.img_mean) / self.img_std

    def _pad_to_patch_multiple(self, x: torch.Tensor, patch_size: int = 14):
        B, C, H, W = x.shape
        pad_h = (patch_size - H % patch_size) % patch_size
        pad_w = (patch_size - W % patch_size) % patch_size
        if pad_h > 0 or pad_w > 0:
            x = nn.functional.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        return x

    def _lane_head_forward(self, finest: torch.Tensor, out_hw: tuple, context_feature=None, image=None):
        """Normalizes LaneSegHead.forward's return to a (logits, embeddings_or_None)
        2-tuple regardless of embedding_dim, so the context-on/off branching in
        forward() below doesn't grow into a 4-way branch."""
        out = self.lane_head(finest, out_hw=out_hw, context_feature=context_feature,
                             image=image if self.config.lane.detail_channels > 0 else None)
        if self.config.lane.embedding_dim > 0:
            return out  # (logits, embeddings)
        return out, None

    def _compute_temporal_context(self, past_frames: torch.Tensor, condition: ConditionPrediction,
                                   has_temporal_context: Optional[torch.Tensor]) -> torch.Tensor:
        """temporal-ctx: past_frames [B, K, 3, H, W] -- K real, UNLABELED frames
        preceding BDD100K's labeled keyframe (see scripts/extract_temporal_frames.py).
        Runs the SAME backbone+pyramid (weight-shared, zero new params) on each
        past frame under torch.no_grad() -- detection_head/drivable_head/lane_head
        never see them, only self.backbone/self.pyramid do. Reuses the CURRENT
        frame's condition embedding for all K past frames (weather/timeofday
        don't meaningfully change within ~1s; re-running condition_encoder K
        times adds cost for no real signal).

        Hard no_grad, no escape hatch: letting gradient flow through K extra
        full DINOv2 passes would mean storing K extra backward graphs through
        this model's dominant memory cost -- a (1+K)x jump, not a knob to
        expose casually (unlike drivctx-lane's --lane_context_allow_grad, which
        only gates a small head's gradient)."""
        B, K, _, Hf, Wf = past_frames.shape
        with torch.no_grad():
            flat = self._pad_to_patch_multiple(self._normalize(past_frames.reshape(B * K, 3, Hf, Wf)),
                                                patch_size=self.backbone.patch_size)
            cond_rep = condition.embedding.unsqueeze(1).expand(-1, K, -1).reshape(B * K, -1)
            past_finest = self.pyramid(self.backbone(flat, cond_emb=cond_rep))[0]
        C, Hp, Wp = past_finest.shape[1:]
        ctx = self.temporal_aggregator(past_finest.reshape(B, K, C, Hp, Wp))
        if has_temporal_context is not None:
            # Zeroes out context for samples with no cached video (partial
            # data-acquisition is the expected state, see IDEAS_BACKLOG.md) --
            # correctness comes from this mask, not from the placeholder
            # frames' content being meaningful.
            ctx = ctx * has_temporal_context.to(ctx.dtype).view(B, 1, 1, 1)
        return ctx

    def _compute_detection_context(self, detect_outputs: dict, anchors: list,
                                    out_hw: tuple, pyramid_hw: tuple) -> torch.Tensor:
        """detctx: rasterizes the model's OWN detected boxes (matching real
        inference conditions exactly -- no train/inference mismatch from using
        ground-truth boxes instead) into a confidence-weighted occupancy map
        at the lane head's own spatial resolution, then projects it via
        DetectionContextEncoder. The decode+rasterize step is under
        torch.no_grad() (a hard geometric op -- NMS/thresholding has no useful
        gradient anyway, and this must not back-propagate into and perturb
        detection training, same reasoning as drivable-context's
        detach-by-default from drivctx-lane); DetectionContextEncoder itself runs
        OUTSIDE that block and stays fully trainable.

        (detctx-perclass tried a per-class occupancy variant here -- reverted after
        it came back null-to-slightly-negative; see TRIAL_LOG.md row 32 and
        detection_context_encoder.py's own docstring.)"""
        Hp, Wp = pyramid_hw
        Hf, Wf = out_hw
        with torch.no_grad():
            preds = self.detection_head.decode(
                detect_outputs, anchors, score_thresh=self.config.lane.detection_context_score_thresh
            )
            sx, sy = Wp / Wf, Hp / Hf
            scale = torch.tensor([sx, sy, sx, sy], device=detect_outputs["cls_logits"].device)
            B = len(preds)
            occupancy = detect_outputs["cls_logits"].new_zeros(B, 1, Hp, Wp)
            for b, pred in enumerate(preds):
                for box, score in zip(pred["boxes"], pred["scores"]):
                    x1, y1, x2, y2 = (box * scale).round().long().tolist()
                    x1, x2 = max(0, min(x1, Wp - 1)), max(0, min(x2, Wp - 1))
                    y1, y2 = max(0, min(y1, Hp - 1)), max(0, min(y2, Hp - 1))
                    occupancy[b, 0, y1:y2 + 1, x1:x2 + 1] = torch.maximum(
                        occupancy[b, 0, y1:y2 + 1, x1:x2 + 1], score
                    )
        return self.detection_context_encoder(occupancy)

    def forward(self, x: torch.Tensor, past_frames: Optional[torch.Tensor] = None,
                has_temporal_context: Optional[torch.Tensor] = None) -> WATFNetOutput:
        B, _, H, W = x.shape
        condition = self.condition_encoder(x)  # on the raw [0,1] image, resolution-agnostic

        # lowlight: enhancement runs AFTER condition classification (so
        # weather/timeofday always sees the true scene) but BEFORE
        # normalization/backbone (so detection/lane/drivable all see the
        # corrected image) -- reuses condition.embedding, doesn't recompute it.
        if self.low_light_enhancer is not None:
            x = self.low_light_enhancer(x, condition.embedding)

        x_norm = self._normalize(x)
        x_pad = self._pad_to_patch_multiple(x_norm, patch_size=self.backbone.patch_size)
        padded_hw = x_pad.shape[-2:]

        depth_features = self.backbone(x_pad, cond_emb=condition.embedding)
        pyramid = self.pyramid(depth_features)  # 4 levels, fine-to-coarse

        detect_outputs, anchors = self.detection_head(pyramid, padded_hw)

        finest = pyramid[0]

        # Fixed concat order [drivable_context, temporal_context, detection_context]
        # -- newest appended last (temporal-ctx established this rule for temporal
        # after drivable, detctx continues it). _adapt_resume_state_dict's
        # growth-transplant only ever needs to APPEND: every checkpoint this
        # project has produced so far has all three at 0, so growing to any
        # subset of them from here is a pure append. NOT safe for a
        # hypothetical later resume that reorders which ones are already
        # active (would silently relabel weights) -- not building general
        # support for that since the actual data doesn't require it.
        context_parts = []

        if self.config.lane.drivable_context_channels > 0:
            # drivctx-lane: drivable_head must compute first so its intermediate
            # decoded feature can condition lane_head -- a real new data-flow
            # edge, not present when the flag is off (see LaneSegHead's docstring).
            drivable_logits, drivable_context = self.drivable_head(
                finest, out_hw=(H, W), return_intermediate=True, coarse_features=pyramid[1:],
                image=x_norm if self.config.drivable.detail_channels > 0 else None
            )
            if self.config.lane.drivable_context_detach:
                drivable_context = drivable_context.detach()
            context_parts.append(drivable_context)
        else:
            drivable_logits = self.drivable_head(finest, out_hw=(H, W), coarse_features=pyramid[1:],
                                                 image=x_norm if self.config.drivable.detail_channels > 0 else None)

        if self.config.lane.temporal_context_channels > 0:
            assert past_frames is not None, "temporal_context_channels > 0 but no past_frames passed"
            context_parts.append(self._compute_temporal_context(past_frames, condition, has_temporal_context))

        if self.config.lane.detection_context_channels > 0:
            context_parts.append(self._compute_detection_context(detect_outputs, anchors, (H, W), finest.shape[2:]))

        context_feature = torch.cat(context_parts, dim=1) if context_parts else None
        # resa: RESA operates on a lane-specific copy of finest, taken
        # AFTER drivable_head/_compute_temporal_context/_compute_detection_context
        # have already read the original -- those branches are unaffected.
        lane_finest = self.lane_resa(finest) if self.lane_resa is not None else finest
        lane_logits, lane_embeddings = self._lane_head_forward(lane_finest, (H, W), context_feature=context_feature,
                                                               image=x_norm)

        return WATFNetOutput(
            detection_head_outputs=detect_outputs,
            detection_anchors=anchors,
            lane_logits=lane_logits,
            drivable_logits=drivable_logits,
            condition=condition,
            lane_embeddings=lane_embeddings,
        )

    def compute_loss(self, output: WATFNetOutput, targets: Dict, loss_weights: Optional[Dict] = None):
        weights = {"detect": 1.0, "lane": 1.0, "drivable": 1.0, "condition": 0.3}
        if output.lane_embeddings is not None:
            weights["embed"] = self.config.lane.embed_loss_weight
            weights["cross_vehicle_sep"] = self.config.lane.cross_vehicle_sep_weight
        if loss_weights:
            weights.update(loss_weights)

        all_losses = {}

        det_targets = [
            {"boxes": b.to(output.lane_logits.device), "labels": l.to(output.lane_logits.device)}
            for b, l in zip(targets["boxes"], targets["box_labels"])
        ]
        # culane-mix: has_det_labels -- a dataset like CULane has real lane
        # labels but no detection annotations at all (None -> all samples
        # have real labels, same convention as has_seg_labels below).
        has_det_labels = targets.get("has_det_labels")
        all_losses.update(self.detection_head.compute_loss(
            det_targets, output.detection_head_outputs, output.detection_anchors,
            has_labels=has_det_labels
        ))
        has_seg_labels = targets.get("has_seg_labels")  # specifically: has LANE labels
        all_losses.update(self.lane_loss_fn(output.lane_logits, targets["lane_mask"], has_seg_labels,
                                             sample_weight=targets.get("lane_sample_weight")))
        if output.lane_embeddings is not None:
            all_losses.update(self.embed_loss_fn(
                output.lane_embeddings, targets["lane_instance_mask"], has_seg_labels
            ))
            # cves: reuses the SAME no-grad decode detctx's detection-
            # context already computes (zero extra inference cost) -- a pure
            # geometric op, no useful gradient, same reasoning as
            # _compute_detection_context's own no_grad block.
            with torch.no_grad():
                cv_detections = self.detection_head.decode(
                    output.detection_head_outputs, output.detection_anchors,
                    score_thresh=self.config.lane.detection_context_score_thresh,
                )
            all_losses.update(self.cross_vehicle_sep_fn(
                output.lane_embeddings, targets["lane_mask"], cv_detections, has_seg_labels
            ))
        # culane-mix: has_drivable_labels -- split out from has_seg_labels since
        # CULane has lane labels but no drivable-area annotation (previously
        # a single flag covered lane+drivable together, which every dataset
        # up to now happened to need identically).
        has_drivable_labels = targets.get("has_drivable_labels")
        all_losses.update(self.drivable_loss_fn(output.drivable_logits, targets["drivable_mask"],
                                                  has_drivable_labels))
        all_losses.update(self.condition_loss_fn(
            output.condition, targets["weather_label"], targets["timeofday_label"]
        ))

        # Iterate over the WEIGHTS dict (not the losses dict) so a naming mismatch
        # between a task's loss keys and this dict raises KeyError immediately,
        # rather than silently defaulting to weight 1.0 the way WAL-Former's
        # LaneDetectionLoss does for its bezier_coarse/bezier_fine terms.
        total = sum(weights[name] * all_losses[f"{name}_total"] for name in weights)
        all_losses["total"] = total
        return all_losses

    def count_parameters(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}

    def save_checkpoint(self, path: str, epoch: int, optimizer_state=None):
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.state_dict(),
            "optimizer_state_dict": optimizer_state,
            "config": self.config.to_dict(),
        }, path)
