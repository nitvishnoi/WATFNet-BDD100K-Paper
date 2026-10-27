"""
detctx: detection-context conditioning for WATF-Net's lane head.

Hypothesis: other vehicles' positions and orientations are a strong geometric
cue for where lanes are (cars travel within lanes, parked cars align with the
road edge) -- exactly the kind of contextual inference a human uses when lane
paint is faded, occluded, or genuinely absent (CLRerNet's own published
finding: no_line is hard "because there are no visual markings on the road").
Architecturally similar to drivctx-lane's drivable-context conditioning (feed
another task's output into the lane head as a hint), which came back null --
this is a distinct hypothesis (explicit detected-object geometry rather than
a learned dense drivable-area feature), tested honestly, not assumed to work.

detctx-perclass tried extending this to one occupancy channel PER detected class
(10 BDD100K categories) instead of one pooled channel -- came back
null-to-slightly-negative on every focus category, including the Crowded/
Curve categories it specifically targeted (TRIAL_LOG.md row 32). Reverted
back to this single-pooled-channel version, the one that's actually part of
the reference-best checkpoint (detctx), so later trials build on the
architecture that's confirmed to help, not the one that didn't.
"""
import torch
import torch.nn as nn


class DetectionContextEncoder(nn.Module):
    """Projects a raw single-channel confidence-weighted vehicle-occupancy
    map (see WATFNet._compute_detection_context) into a richer learned
    context tensor for LaneSegHead. Small and simple by design (2 convs) --
    the input signal itself is low-dimensional (one rasterized density map,
    not a full feature map), matching this project's "prove the smallest
    mechanism first" convention."""

    def __init__(self, out_channels: int = 16, hidden_channels: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, hidden_channels, 3, padding=1),
            nn.GroupNorm(min(32, hidden_channels), hidden_channels), nn.GELU(),
            nn.Conv2d(hidden_channels, out_channels, 3, padding=1),
            nn.GroupNorm(min(32, out_channels), out_channels), nn.GELU(),
        )

    def forward(self, occupancy: torch.Tensor) -> torch.Tensor:
        """occupancy: [B, 1, H, W]. Returns [B, out_channels, H, W]."""
        return self.net(occupancy)
