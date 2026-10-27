"""
Drivable-area segmentation head for WATF-Net V1 -- 3-class per-pixel
classification (background / direct / alternative), matching BDD100K's own
official drivable-area protocol. Same FCN-decoder shape as the lane head,
including lane-upsample's added learned upsampling stage (see lane_head.py's
docstring for the rationale -- detection kept improving with more data in
the scaleup and weather-consist runs while both segmentation heads plateaued).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DrivableSegHead(nn.Module):
    def __init__(self, in_channels: int = 256, mid_channels: int = 128, num_classes: int = 3,
                 multiscale_levels: int = 0, detail_channels: int = 0):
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
        self.out_conv = nn.Conv2d(mid_channels, num_classes, 1)

        # driv-multiscale: the head only ever saw the FINEST pyramid level, while drivable
        # area is a large-region task that needs global context ("is this whole
        # region road?") -- the published leaders (UMT-Net, YOLOPv2) use multi-scale
        # necks. Project each of the coarser pyramid levels, upsample to the finest
        # grid, and add into the decode output through a zero-init conv (identity at
        # init, so resuming a pre-Trial-67 checkpoint is exact). 0 = off.
        self.multiscale_levels = multiscale_levels
        if multiscale_levels > 0:
            self.ms_proj = nn.ModuleList(nn.Sequential(nn.Conv2d(in_channels, mid_channels, 1),
                                                       nn.GroupNorm(32, mid_channels), nn.GELU())
                                         for _ in range(multiscale_levels))
            self.ms_fuse = nn.Conv2d(mid_channels, mid_channels, 3, padding=1)
            nn.init.zeros_(self.ms_fuse.weight)
            nn.init.zeros_(self.ms_fuse.bias)
        # driv-multiscale: high-res detail branch for road EDGES (same design as
        # LaneSegHead's lane-detail branch): conv stem on the raw normalized image at
        # 1/2 resolution, zero-init residual fusion after the learned upsample. 0 = off.
        self.detail_channels = detail_channels
        if detail_channels > 0:
            self.detail_stem = nn.Sequential(
                nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
                nn.Conv2d(32, detail_channels, 3, padding=1), nn.GroupNorm(8, detail_channels), nn.GELU(),
            )
            self.detail_fuse = nn.Sequential(
                nn.Conv2d(mid_channels + detail_channels, mid_channels, 3, padding=1),
                nn.GroupNorm(32, mid_channels), nn.GELU(),
                nn.Conv2d(mid_channels, mid_channels, 3, padding=1),
            )
            nn.init.zeros_(self.detail_fuse[-1].weight)
            nn.init.zeros_(self.detail_fuse[-1].bias)

    def forward(self, finest_feature: torch.Tensor, out_hw: tuple, return_intermediate: bool = False,
                coarse_features=None, image: torch.Tensor = None):
        """return_intermediate: drivctx-lane addition -- also returns decode's own
        output (pre-upsample, same spatial resolution as finest_feature since
        decode is stride-1/padding-1 throughout), for LaneSegHead's optional
        drivable-area context conditioning (see WATFNet.forward). Default False
        preserves the original return type and every existing call site."""
        feat = self.decode(finest_feature)
        if self.multiscale_levels > 0:
            ctx = sum(F.interpolate(proj(c), size=feat.shape[-2:], mode="bilinear", align_corners=False)
                      for proj, c in zip(self.ms_proj, coarse_features[:self.multiscale_levels]))
            feat = feat + self.ms_fuse(ctx)
        x = self.upsample(feat)
        if self.detail_channels > 0:
            d = self.detail_stem(image)
            x = F.interpolate(x, size=d.shape[-2:], mode="bilinear", align_corners=False)
            x = x + self.detail_fuse(torch.cat([x, d], dim=1))
        x = self.out_conv(x)
        logits = F.interpolate(x, size=out_hw, mode="bilinear", align_corners=False)
        return (logits, feat) if return_intermediate else logits


class DrivableSegLoss(nn.Module):
    def __init__(self, dice_weight: float = 0.0):
        super().__init__()
        # driv-multiscale: soft-Dice on the BINARY drivable probability p(direct)+p(alt),
        # the quantity the published BDD100K drivable mIoU scores. 0 = off.
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, target_mask: torch.Tensor,
                has_labels: torch.Tensor = None) -> dict:
        """has_labels: see LaneSegLoss -- same rationale (DAWN has no drivable-area
        annotations; an all-zero/background mask would be false, not just missing)."""
        if has_labels is not None:
            if not has_labels.any():
                # culane-mix: fp32-safe zero, same rationale as detection_head.py.
                zero = (logits.float().sum() * 0.0).to(logits.dtype)
                return {"drivable_ce": zero, "drivable_total": zero}
            logits = logits[has_labels]
            target_mask = target_mask[has_labels]
        ce = F.cross_entropy(logits, target_mask)
        if self.dice_weight <= 0:
            return {"drivable_ce": ce, "drivable_total": ce}
        p = F.softmax(logits.float(), 1)
        pd = p[:, 1:].sum(1)
        gd = (target_mask > 0).float()
        dice = 1 - (2 * (pd * gd).sum((1, 2)) + 1) / (pd.sum((1, 2)) + gd.sum((1, 2)) + 1)
        dice = dice.mean().to(ce.dtype)
        return {"drivable_ce": ce, "drivable_dice": dice, "drivable_total": ce + self.dice_weight * dice}
