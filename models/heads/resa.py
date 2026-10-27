"""
resa: RESA (Recurrent Feature-Shift Aggregator), Zheng et al., AAAI 2021
("RESA: Recurrent Feature-Shift Aggregator for Lane Detection"). A genuinely
new architectural family for this project -- not a variant of the embedding/
clustering mechanism (lane-embed, embed-detach, grad-instab, embed-reinit, embed-warmup) or the detection-context
conditioning mechanism (detctx, 32) already tried, borrowed instead from
the lane-detection literature's own specific answer to a problem generic
segmentation architectures don't have.

Motivation: lane markings are long, thin, continuous structures, frequently
occluded by other vehicles (exactly BDD100K's "Crowded" category) or sharply
curving (the "Curve" category) -- both are the two LARGEST remaining true-
per-lane-F1 gaps to published accuracy even in this project's best trial
(detctx: Crowded -10.3pp, Curve -8.6pp, both larger than every other
evaluated condition except Overall itself). An ordinary convolution has a
small, local receptive field per layer; a lane segment hidden behind a truck
has no direct path to "borrow" information from the visible segment of the
SAME lane 200 pixels away without an impractically deep or heavily-dilated
stack. RESA instead iteratively SHIFTS the whole feature map by an
exponentially shrinking stride in each of 4 directions (down/up/right/left)
and adds back a small convolution of the shifted version -- after just
num_iters steps (~log2 of the spatial extent), every pixel has aggregated
information from the entire row/column, letting the visible part of an
occluded lane directly inform the hidden part's prediction, and letting a
sharply curving lane's far-apart segments inform each other despite never
being locally adjacent within any single conv's receptive field.

Zero-initialized (every per-iteration conv starts at exactly zero weight):
at construction, RESA is the exact identity function -- same "prove the
smallest mechanism first, verify identity at init" convention as every
other optional module in this project (detection_context_encoder.py,
low_light_enhancer.py, temporal_aggregator.py). Uses GELU, not the original
paper's ReLU, specifically BECAUSE of this zero-init convention: ReLU's
gradient at exactly 0 is 0 (confirmed directly), so a zero-weight conv
feeding into a ReLU would be a permanently dead mechanism that can never
learn, not merely a delayed-unlock one -- GELU's gradient at 0 is 0.5
(confirmed directly), avoiding the trap while matching the activation
already used everywhere else in this codebase (LaneSegHead's own
decode/upsample, DetectionContextEncoder, LowLightEnhancer).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _shift(x: torch.Tensor, amount: int, dim: int) -> torch.Tensor:
    """Non-circular (zero-padded) shift -- unlike torch.roll, content that
    falls off one edge is dropped, not wrapped to the opposite edge (a lane
    image's top row (horizon) and bottom row (near the car) are not
    spatially related, so wraparound would inject nonsense context)."""
    if amount == 0:
        return x
    if dim == 2:  # height: positive = content moves toward larger row index ("down")
        if amount > 0:
            return F.pad(x, (0, 0, amount, 0))[:, :, :x.shape[2], :]
        return F.pad(x, (0, 0, 0, -amount))[:, :, -amount:, :]
    else:  # width: positive = content moves toward larger column index ("right")
        if amount > 0:
            return F.pad(x, (amount, 0, 0, 0))[:, :, :, :x.shape[3]]
        return F.pad(x, (0, -amount, 0, 0))[:, :, :, -amount:]


class RESALayer(nn.Module):
    def __init__(self, channels: int, num_iters: int = 4, kernel_size: int = 9):
        super().__init__()
        self.num_iters = num_iters
        pad = kernel_size // 2

        def make_convs(kh, kw, ph, pw):
            convs = nn.ModuleList([
                nn.Conv2d(channels, channels, (kh, kw), padding=(ph, pw), groups=channels, bias=False)
                for _ in range(num_iters)
            ])
            for c in convs:
                nn.init.zeros_(c.weight)
            return convs

        # Depthwise (groups=channels): the shift direction itself already
        # provides spatial mixing across position -- each channel only needs
        # to learn how much of its own shifted self to re-inject, matching
        # the original paper's lightweight per-direction design.
        self.conv_down = make_convs(kernel_size, 1, pad, 0)
        self.conv_up = make_convs(kernel_size, 1, pad, 0)
        self.conv_right = make_convs(1, kernel_size, 0, pad)
        self.conv_left = make_convs(1, kernel_size, 0, pad)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        for i in range(self.num_iters):
            stride_h = max(1, H // (2 ** (i + 1)))
            stride_w = max(1, W // (2 ** (i + 1)))
            x = x + F.gelu(self.conv_down[i](_shift(x, stride_h, dim=2)))
            x = x + F.gelu(self.conv_up[i](_shift(x, -stride_h, dim=2)))
            x = x + F.gelu(self.conv_right[i](_shift(x, stride_w, dim=3)))
            x = x + F.gelu(self.conv_left[i](_shift(x, -stride_w, dim=3)))
        return x
