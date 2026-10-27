"""
Depth-estimation head for WATF-Net's KITTI depth-pretraining stage -- see
the project design notes. Not part of the main
WATFNet model (models/watfnet.py) at all; used only by
models/kitti_depth_pretrain_model.py.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthHead(nn.Module):
    """Exact architectural copy of DrivableSegHead's decode/upsample/out_conv
    shape (models/heads/drivable_head.py), out_channels=1. Outputs RAW
    log-depth -- no exp()/softplus() inside the model. This project already
    hit a real fp16-overflow/NaN failure mode under autocast (train.py's
    _accumulate_finite, nan-guard's isfinite-before-backward fix); an exp() on
    a not-yet-converged head's raw output is a textbook way to reintroduce
    that, avoided entirely by comparing two log-space numbers in the loss."""

    def __init__(self, in_channels: int = 256, mid_channels: int = 128):
        super().__init__()
        self.decode = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 3, padding=1),
            nn.GroupNorm(32, mid_channels), nn.GELU(),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.GroupNorm(32, mid_channels), nn.GELU(),
        )
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(mid_channels, mid_channels, kernel_size=2, stride=2),
            nn.GroupNorm(32, mid_channels), nn.GELU(),
            nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            nn.GroupNorm(32, mid_channels), nn.GELU(),
        )
        self.out_conv = nn.Conv2d(mid_channels, 1, 1)

    def forward(self, finest_feature: torch.Tensor, out_hw: tuple) -> torch.Tensor:
        """Returns raw log-depth logits [B,1,H,W] at out_hw -- unbounded, no
        activation. Deliberately not calling the input 'depth_features'
        anywhere in this file -- that name is already taken in
        models/watfnet.py:105 for something unrelated (transformer-depth
        features, not depth estimation)."""
        x = self.decode(finest_feature)
        x = self.upsample(x)
        x = self.out_conv(x)
        return F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)


class DepthLoss(nn.Module):
    """Masked scale-invariant log-depth loss (Eigen et al. 2014), not plain
    L1 -- monocular depth has an unrecoverable global scale ambiguity, and
    more importantly for THIS use case: a plain metric loss would calibrate
    the backbone to KITTI's specific camera height/pitch/depth range
    (different vehicle/mount than BDD100K's dashcams). Scale-invariant loss
    factors that global scale out, so what transfers into the BDD100K
    fine-tune is relative/ordinal 3D structure -- the part actually useful
    for a backbone that will never see depth supervision again after this
    pretraining stage."""

    def __init__(self, si_lambda: float = 0.5, min_depth: float = 1e-3,
                 max_depth: float = 80.0, min_valid_pixels: int = 10):
        super().__init__()
        self.si_lambda = si_lambda
        self.min_depth, self.max_depth = min_depth, max_depth
        self.min_valid_pixels = min_valid_pixels

    def forward(self, log_depth_pred: torch.Tensor, target_depth: torch.Tensor,
                valid_mask: torch.Tensor) -> dict:
        """log_depth_pred: [B,1,H,W] raw head output. target_depth: [B,H,W]
        meters, 0=invalid. valid_mask: [B,H,W] bool."""
        pred = log_depth_pred.squeeze(1)
        log_target = torch.zeros_like(target_depth)
        log_target[valid_mask] = torch.log(target_depth[valid_mask].clamp(min=self.min_depth))

        per_sample = []
        for b in range(pred.shape[0]):
            m = valid_mask[b]
            if m.sum() < self.min_valid_pixels:
                continue
            d = pred[b][m] - log_target[b][m]
            si = (d ** 2).mean() - self.si_lambda * (d.mean() ** 2)
            per_sample.append(si)
        if not per_sample:
            zero = pred.sum() * 0.0
            return {"depth_si_log": zero, "depth_total": zero}
        si_log = torch.stack(per_sample).mean()
        return {"depth_si_log": si_log, "depth_total": si_log}
