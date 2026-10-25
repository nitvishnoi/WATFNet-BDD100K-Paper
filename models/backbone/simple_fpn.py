"""
ViTDet-style "simple feature pyramid" for WATF-Net V1.

Important correctness note found while implementing this (not present in the
approved plan text, but directly affects it): DINOv2Backbone extracts hidden
states from several TRANSFORMER DEPTHS, all at the SAME patch-grid spatial
resolution (H/14 x W/14) -- a ViT's patch tokens don't spatially downsample
across depth the way a CNN's stages do. WAL-Former's own FPN (and a naive
top-down FPN ported here) implicitly assumes genuinely different input
resolutions per level; feeding it four same-resolution inputs makes its
top-down "upsample and add" a same-size no-op, so it would never actually
produce a real multi-scale pyramid. Detection (RetinaNet) genuinely needs one
(different-resolution levels get different anchor sizes, for small vs. large
objects), so this module builds one properly: fuse the four depth-wise features
into one, then create real different resolutions via strided conv/deconv,
exactly as ViTDet's SimpleFeaturePyramid does (Li et al., "Exploring Plain
Vision Transformer Backbones for Object Detection", 2022).
"""
from typing import List

import torch
import torch.nn as nn


class SimpleFeaturePyramid(nn.Module):
    def __init__(self, in_channels: int, num_scales: int, out_channels: int = 256):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(in_channels * num_scales, out_channels, kernel_size=1),
            nn.GroupNorm(32, out_channels),
            nn.GELU(),
        )
        # Four levels relative to the native patch-grid resolution: 2x up, native,
        # 2x down, 4x down -- matches ViTDet's stage list [2.0, 1.0, 0.5, 0.25].
        self.up2x = nn.Sequential(
            nn.ConvTranspose2d(out_channels, out_channels, kernel_size=2, stride=2),
            nn.GroupNorm(32, out_channels), nn.GELU(),
        )
        self.native = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.down2x = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
        self.down4x = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(32, out_channels), nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1),
        )

    def forward(self, depth_features: List[torch.Tensor]) -> List[torch.Tensor]:
        """depth_features: list of [B, C, H_p, W_p] at the SAME resolution (different
        transformer depths). Returns 4 levels, fine-to-coarse, at real different
        resolutions: [2*H_p, H_p, H_p/2, H_p/4]."""
        fused = self.fuse(torch.cat(depth_features, dim=1))
        return [self.up2x(fused), self.native(fused), self.down2x(fused), self.down4x(fused)]
