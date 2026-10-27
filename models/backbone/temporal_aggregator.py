"""
temporal-ctx: temporal video-context aggregation for WATF-Net's lane head.

BDD100K's 100,000 labeled images are each the 10th-second keyframe of a real
40-second/30fps video clip (confirmed against BDD100K's own documentation) --
~9 seconds of real preceding video already exists for every image WATF-Net
trains on, unused until this trial. Published video-lane methods (e.g.
SIGMA-Lane on VIL-100/OpenLane-V) show real gains from multi-frame temporal
context specifically for recovering lane markings that are TEMPORARILY hidden
(occluding vehicle, glare, shadow) -- not for genuinely-unmarked roads, since
no amount of memory reveals paint that was never there in any frame.

This module aggregates K past frames' already-extracted finest pyramid
feature (weight-shared backbone+pyramid, see WATFNet._compute_temporal_context)
into a single spatial context tensor, fed into LaneSegHead via the same
context_channels mechanism drivctx-lane's drivable-context conditioning already
uses -- no changes needed to LaneSegHead itself.
"""
import torch
import torch.nn as nn


class TemporalContextAggregator(nn.Module):
    """Per-position learned softmax-attention pooling over K past frames'
    finest pyramid feature. Deliberately NOT a ConvGRU/ConvLSTM: K is small
    and fixed per batch, no state needs to persist across batches, and this
    project's own convention (drivable-context, LoRA, the embedding branch)
    is to prove the smallest mechanism that could plausibly work before
    reaching for recurrence. Softmax attention over K directly matches the
    goal here: down-weight a blurred/occluded frame's contribution in favor
    of a cleaner one, with no assumption about temporal ordering baked in."""

    def __init__(self, in_channels: int = 256, out_channels: int = 64, hidden_channels: int = 64):
        super().__init__()
        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.GroupNorm(min(32, hidden_channels), hidden_channels), nn.GELU(),
        )
        self.attn_score = nn.Conv2d(hidden_channels, 1, 1)
        self.project = nn.Sequential(
            nn.Conv2d(hidden_channels, out_channels, 3, padding=1),
            nn.GroupNorm(min(32, out_channels), out_channels), nn.GELU(),
        )

    def forward(self, past_features: torch.Tensor) -> torch.Tensor:
        """past_features: [B, K, C_in, H, W] (K past frames' finest pyramid
        feature, already computed under torch.no_grad() by the caller).
        Returns [B, out_channels, H, W]."""
        B, K, C, H, W = past_features.shape
        reduced = self.reduce(past_features.reshape(B * K, C, H, W))
        scores = self.attn_score(reduced).reshape(B, K, 1, H, W)
        weights = scores.softmax(dim=1)
        pooled = (weights * reduced.reshape(B, K, -1, H, W)).sum(dim=1)
        return self.project(pooled)
