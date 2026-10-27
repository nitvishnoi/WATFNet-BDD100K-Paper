"""
WATF-Net V1 configuration.

Pattern follows the WAL-Former project's WALFormerConfig (flat dataclass per
component, __post_init__ for derived defaults, dataclasses.asdict for checkpoint
round-tripping) -- but composed as one dataclass per architectural piece rather than
one flat dataclass, since V1 already has five independently-tunable components
(backbone, condition encoder, three task heads). Unlike WAL-Former's configs/default.yaml
(confirmed decorative and never actually parsed by its own trainer), there is
deliberately no YAML layer here yet -- CLI args + these dataclass defaults are enough
until the config surface actually grows.
"""
from dataclasses import dataclass, field, asdict
from typing import List, Optional


@dataclass
class BackboneConfig:
    name: str = "dinov2_small"  # smaller than WAL-Former's dinov2_large default --
                                  # V1 also carries 3 task heads + a condition encoder
                                  # in the same 16GB budget, unlike a lane-only model.
    pretrained: bool = True
    freeze_backbone: bool = False
    extract_layers: Optional[List[int]] = None  # derived in __post_init__ if unset
    fpn_out_channels: int = 256
    # lora (IDEAS_BACKLOG.md item 7): real LoRA adaptation on the
    # backbone's attention/MLP Linear layers, disabled by default (rank=0 =
    # exact same architecture as every prior trial). See models/backbone/lora.py.
    lora_rank: int = 0
    lora_alpha: float = 16.0
    lora_targets: List[str] = field(default_factory=lambda: ["query", "value"])

    def __post_init__(self):
        if self.extract_layers is None:
            num_layers = {"dinov2_small": 12, "dinov2_base": 12, "dinov2_large": 24,
                          "dinov3_base": 12, "dinov3_large": 24}
            n = num_layers.get(self.name, 12)
            self.extract_layers = [n // 4, n // 2, 3 * n // 4, n]


@dataclass
class ConditionEncoderConfig:
    """BDD100K's own attribute taxonomy (confirmed directly from the label JSONs,
    not assumed): weather has 7 values (clear/partly cloudy/overcast/rainy/snowy/
    foggy/undefined), timeofday has 4 (daytime/night/dawn-dusk/undefined). Unlike
    CULane's weather_labels bug (test-split-only, silently "clear" for train/val),
    BDD100K provides both attributes for every image in every split -- so this
    encoder gets a real supervised signal from day one."""
    num_weather_classes: int = 7
    num_timeofday_classes: int = 4
    embed_dim: int = 64


@dataclass
class DetectionHeadConfig:
    # BDD100K's 10 detection categories, confirmed from the label JSONs.
    class_names: List[str] = field(default_factory=lambda: [
        "bike", "bus", "car", "motor", "person",
        "rider", "traffic light", "traffic sign", "train", "truck",
    ])
    # det-1232: RetinaNet box-regression loss ("l1" = torchvision default, every prior trial;
    # "giou" = IoU-based, as modern detectors use).
    box_loss: str = "l1"
    # atss: anchor assignment, "iou" (fixed 0.5/0.4 Matcher, every prior trial) or "atss".
    assigner: str = "iou"


@dataclass
class LaneHeadConfig:
    # V1 rasterizes all lane/* categories (crosswalk, double white/yellow, road
    # curb, single other/white/yellow) into one binary "is lane pixel" mask --
    # matches the YOLOP-style formulation referenced in the plan. Per-category
    # lane-type classification is a V2+ extension, not V1 scope.
    binary: bool = True
    # lane-tversky: optional focal-Tversky loss term, disabled by default (weight=0
    # reproduces every prior trial's exact loss exactly). See LaneSegLoss's
    # docstring for the motivation -- asymmetric FP/FN weighting at the loss
    # level, not sampling (hardcat-sampling) or a per-sample scalar (hardcat-lossweight).
    tversky_weight: float = 0.0
    tversky_alpha: float = 0.7
    tversky_beta: float = 0.3
    tversky_gamma: float = 1.0
    # drivctx-lane (IDEAS_BACKLOG.md item 16b): optional drivable-area context
    # conditioning, disabled by default (0 channels = exact same architecture
    # as every prior trial). See LaneSegHead's docstring.
    drivable_context_channels: int = 0
    drivable_context_detach: bool = True
    # lane-decoder-width: decoder capacity, previously hardcoded as LaneSegHead's default
    # arg. Direct analogue of the backbone-capacity lever (dinov2_small ->
    # dinov2_base, dinov2b-base/dinov2b-cont) that gave this project's two biggest wins --
    # tests whether the SEGMENTATION DECODERS specifically are also capacity-
    # limited, independent of the no_line/curve-targeted mechanisms tried in
    # hardcat-sampling/hardcat-lossweight/lane-tversky/drivctx-lane and two other lane-loss runs (all null-to-negative). Default 128 reproduces
    # every prior trial's exact architecture.
    mid_channels: int = 128
    # lane-embed: optional LaneNet-style (Neven et al. 2018) instance-embedding
    # branch, disabled by default (embedding_dim=0 -- embed_conv isn't
    # constructed at all, exact same architecture/forward path as every prior
    # trial). Addresses a confirmed instance-SEPARATION bottleneck, not
    # localization: analysis/dilated_lane_iou.py showed the binary lane_mask
    # is well-located (81.8% dilated whole-mask IoU, at/above the CULane-style
    # target table), but analysis/culane_style_lane_f1.py's real per-lane
    # matching found the model only recovers ~3.87 distinct blobs/image via
    # connectedComponents vs BDD100K's real ~7.57 separate lane objects/image.
    # See models/heads/lane_head.py's DiscriminativeEmbeddingLoss docstring
    # for the loss and hyperparameter rationale.
    embedding_dim: int = 0
    embed_loss_weight: float = 1.0
    embed_delta_v: float = 0.5
    embed_delta_d: float = 1.5
    embed_var_weight: float = 1.0
    embed_dist_weight: float = 1.0
    embed_reg_weight: float = 0.001
    # embed-detach: cuts the discriminative loss's gradient path into the shared
    # decode/upsample trunk (out_conv's own path is unaffected). False
    # (default) reproduces lane-embed exactly. See LaneSegHead's docstring for
    # the real tradeoff -- not a strict improvement.
    embed_detach_trunk: bool = False
    # coordconv: CoordConv-style zero-init residual refiner in front of
    # embed_conv (see LaneSegHead). False (default) reproduces lane-embed/detctx.
    embed_coord_refine: bool = False
    # lane-detail: high-res detail branch feeding the lane head (see LaneSegHead). 0 = off.
    detail_channels: int = 0
    # temporal-ctx: optional temporal video-context branch, disabled by default
    # (temporal_context_channels=0 -- temporal_aggregator isn't constructed
    # at all, exact same architecture/forward path as every prior trial).
    # BDD100K's 100k labeled images are each the 10th-second keyframe of a
    # real 40s/30fps video clip -- ~9s of real preceding video exists for
    # every image already used for training, just not used yet. Feeds K past
    # (unlabeled) frames through the SAME weight-shared backbone+pyramid
    # under torch.no_grad(), aggregates them via TemporalContextAggregator
    # (models/backbone/temporal_aggregator.py) into a context tensor injected
    # into LaneSegHead via the same context_channels mechanism drivctx-lane's
    # drivable-context already uses. See scripts/extract_temporal_frames.py
    # and datasets/temporal_context.py for the offline frame-caching pipeline
    # this depends on.
    temporal_context_channels: int = 0
    temporal_frames: int = 4
    temporal_hidden_channels: int = 64
    # detctx: optional detection-context branch, disabled by default
    # (detection_context_channels=0 -- detection_context_encoder isn't
    # constructed at all, exact same architecture/forward path as every
    # prior trial). Rasterizes the model's OWN detected vehicle boxes
    # (detached, no_grad) into a confidence-weighted occupancy map, fed into
    # LaneSegHead via the same context_channels mechanism as drivable/temporal
    # context. Hypothesis: other vehicles' positions are a geometric hint for
    # where lanes are, especially useful in no_line/occluded scenes that
    # still have traffic. See models/backbone/detection_context_encoder.py.
    detection_context_channels: int = 0
    detection_context_hidden_channels: int = 16
    detection_context_score_thresh: float = 0.35
    # resa: optional RESA (Zheng et al., AAAI 2021) long-range feature
    # propagation inside the lane head, disabled by default (resa_iters=0 --
    # not constructed, exact same architecture/forward path as every prior
    # trial). See models/heads/resa.py.
    resa_iters: int = 0
    # cves: optional Cross-Vehicle Embedding Separation (CVES) -- a
    # genuinely original auxiliary loss for this project, disabled by
    # default (cross_vehicle_sep_weight=0.0 -- exact zero contribution,
    # byte-identical total loss to every prior trial). See
    # models/heads/cross_vehicle_separation.py.
    cross_vehicle_sep_weight: float = 0.0
    cross_vehicle_sep_margin: float = 1.5
    cross_vehicle_sep_min_gap: float = 20.0
    cross_vehicle_sep_band: float = 15.0
    cross_vehicle_sep_max_pairs: int = 8


@dataclass
class EnhancerConfig:
    """lowlight (SAE paper's "Proposed Extension" section): optional learned
    low-light enhancement module, disabled by default (hidden_channels=0 --
    low_light_enhancer not constructed at all, exact same architecture/
    forward path as every prior trial). See
    models/backbone/low_light_enhancer.py."""
    hidden_channels: int = 0


@dataclass
class DrivableHeadConfig:
    # background=0, direct=1 (area/drivable), alternative=2 (area/alternative) --
    # matches BDD100K's own official 3-class drivable-area protocol.
    num_classes: int = 3
    # Previously hardcoded as DrivableSegHead's default arg; explicit here so
    # WATFNetConfig has one source of truth to size LaneSegHead's
    # drivable_context_channels against (must match when context is enabled).
    mid_channels: int = 128
    # driv-multiscale: multi-scale context fusion (number of coarser pyramid levels), high-res
    # detail branch channels, binary soft-Dice weight. All 0 = original head.
    multiscale_levels: int = 0
    detail_channels: int = 0
    dice_weight: float = 0.0


@dataclass
class WATFNetConfig:
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    condition: ConditionEncoderConfig = field(default_factory=ConditionEncoderConfig)
    detection: DetectionHeadConfig = field(default_factory=DetectionHeadConfig)
    lane: LaneHeadConfig = field(default_factory=LaneHeadConfig)
    drivable: DrivableHeadConfig = field(default_factory=DrivableHeadConfig)
    enhancer: EnhancerConfig = field(default_factory=EnhancerConfig)

    # 518 = 14 * 37 -- an exact multiple of DINOv2's patch_size (14), so no
    # reflect-padding is needed by default (padding logic still exists in the
    # model for other resolutions, but the default avoids exercising it).
    img_h: int = 518
    img_w: int = 518

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "WATFNetConfig":
        return cls(
            backbone=BackboneConfig(**d.get("backbone", {})),
            condition=ConditionEncoderConfig(**d.get("condition", {})),
            detection=DetectionHeadConfig(**d.get("detection", {})),
            lane=LaneHeadConfig(**d.get("lane", {})),
            drivable=DrivableHeadConfig(**d.get("drivable", {})),
            enhancer=EnhancerConfig(**d.get("enhancer", {})),
            img_h=d.get("img_h", 512),
            img_w=d.get("img_w", 512),
        )
