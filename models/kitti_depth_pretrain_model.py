"""
Standalone model for WATF-Net's KITTI depth-pretraining stage -- see
the project design notes for the full rationale.

Deliberately NOT wired into models/watfnet.py / WATFNet at all. A new task
head bolted onto WATFNet itself (even config-gated) would change
count_parameters()'s printed value and the optimizer's param grouping for
EVERY future trial whether depth is used or not -- real bookkeeping/behavior
drift on the file with this project's entire trial history, for a subsystem
that's never meant to run jointly with BDD100K training.

Instead, this model names its backbone/pyramid submodules identically to
WATFNet's own (self.backbone, self.pyramid) -- so its checkpoint's
model_state_dict is a pure subset of WATFNet's key namespace, and train.py's
EXISTING `--resume` path (`model.load_state_dict(ckpt["model_state_dict"],
strict=False)`, already used to tolerate lane-upsample's architecture change)
loads it with zero new code: backbone.*/pyramid.* transfer, depth_head.*
lands in the already-printed "unexpected keys" list, everything else WATFNet
has (condition encoder, detection/lane/drivable heads) lands in "missing
keys" and starts randomly initialized -- exactly the desired transfer.

One subtlety worth knowing (does not affect correctness, just don't mistake
it for a bug): DINOv2Backbone always constructs FiLM gates shaped by
cond_dim regardless of whether cond_emb is ever passed (see
models/backbone/dinov2_backbone.py). Since this model calls
self.backbone(x_pad, cond_emb=None) throughout pretraining, those
film_gates.* weights DO transfer on --resume (matching shapes, part of
backbone.*) but received zero gradient the entire pretraining run and stay
at their random __init__ values -- harmless, but not real transfer for that
specific sub-module, and it won't show up in --resume's "missing" list the
way an honestly-new module would.
"""
from dataclasses import dataclass, field, asdict

import torch
import torch.nn as nn

from configs import BackboneConfig
from models.backbone.dinov2_backbone import DINOv2Backbone
from models.backbone.simple_fpn import SimpleFeaturePyramid
from models.heads.depth_head import DepthHead, DepthLoss


@dataclass
class DepthPretrainConfig:
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    # MUST equal WATFNetConfig's ConditionEncoderConfig.embed_dim (default
    # 64): DINOv2Backbone's FiLM gates are shaped by cond_dim regardless of
    # whether cond_emb is ever passed, and a shape mismatch on a key present
    # in BOTH state dicts makes strict=False RAISE, not skip (unlike a
    # missing/unexpected key, which it tolerates). Verified by the mandatory
    # resume-compatibility smoke test before any real launch, not just this
    # comment -- see train_depth_pretrain.py.
    cond_dim: int = 64
    si_log_lambda: float = 0.5
    min_depth: float = 1e-3
    max_depth: float = 80.0
    img_h: int = 518
    img_w: int = 518

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "DepthPretrainConfig":
        return cls(
            backbone=BackboneConfig(**d.get("backbone", {})),
            cond_dim=d.get("cond_dim", 64),
            si_log_lambda=d.get("si_log_lambda", 0.5),
            min_depth=d.get("min_depth", 1e-3),
            max_depth=d.get("max_depth", 80.0),
            img_h=d.get("img_h", 518),
            img_w=d.get("img_w", 518),
        )


class KittiDepthPretrainModel(nn.Module):
    def __init__(self, config: DepthPretrainConfig):
        super().__init__()
        self.config = config

        self.backbone = DINOv2Backbone(
            model_name=config.backbone.name,
            pretrained=config.backbone.pretrained,
            freeze_backbone=config.backbone.freeze_backbone,
            extract_layers=config.backbone.extract_layers,
            cond_dim=config.cond_dim,
        )
        self.pyramid = SimpleFeaturePyramid(
            in_channels=self.backbone.embed_dim,
            num_scales=len(self.backbone.extract_layers),
            out_channels=config.backbone.fpn_out_channels,
        )
        self.depth_head = DepthHead(in_channels=config.backbone.fpn_out_channels)
        self.depth_loss_fn = DepthLoss(
            si_lambda=config.si_log_lambda,
            min_depth=config.min_depth,
            max_depth=config.max_depth,
        )

        # Duplicated from WATFNet._normalize/_pad_to_patch_multiple/img_mean/
        # img_std (models/watfnet.py) rather than extracted into a shared
        # base class -- deliberate, keeps the "zero diff to watfnet.py"
        # property intact. ~15 lines; revisit only if this pattern gets
        # reused a 3rd time.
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        x_pad = self._pad_to_patch_multiple(self._normalize(x), patch_size=self.backbone.patch_size)
        multi_scale = self.backbone(x_pad, cond_emb=None)  # no condition encoder/labels needed for KITTI
        pyramid = self.pyramid(multi_scale)
        return self.depth_head(pyramid[0], out_hw=(H, W))  # [B,1,H,W] raw log-depth

    def compute_loss(self, log_depth_pred: torch.Tensor, target_depth: torch.Tensor,
                      valid_mask: torch.Tensor) -> dict:
        return self.depth_loss_fn(log_depth_pred, target_depth, valid_mask)

    def count_parameters(self) -> dict:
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
