"""
lowlight (the SAE paper's "Proposed Extension" section, now actually built):
learned low-light enhancement module targeting the Night condition gap
specifically (detctx's Night true per-lane F1 trails published CULane
accuracy by only 2.02 points -- the smallest gap of any evaluated condition
besides the two already matched/exceeded, see TRIAL_LOG.md row 29).

Motivation: this project's two prior attempts at the Night gap both ADDED
synthetic photometric degradation to training images (Flare7K++ compositing,
flare-flat flat-probability and flare-night night-only) -- both came back
null-to-negative (TRIAL_LOG.md rows 30/33), including on Night itself. This
module takes the mechanistically opposite approach: explicitly learn to
REMOVE or normalize degradation before the shared backbone ever sees the
image, rather than teaching the backbone to tolerate more of it. In the
spirit of published low-light / adverse-condition image enhancement work
(AllWeatherNet, arXiv:2409.02045), but implemented as a small, jointly
trained module rather than a separately pretrained network.

Placement (see WATFNet.forward): inserted between the raw [0,1] image and
WATFNet._normalize -- deliberately AFTER condition_encoder, not before it,
so weather/timeofday classification always sees the true, unmodified scene
(an accurate "this is night" signal matters more than a self-consistent one
computed on an already-enhanced view). The module then reuses that SAME
condition embedding via FiLM to decide its own correction -- closing the
loop the other direction instead of running in series beforehand.

Residual and zero-initialized (conv_out's weight AND bias start at exactly
zero): at construction this module is the exact identity function, so a
fresh resume with enhancer_hidden_channels=0 in the checkpoint but >0 here
is numerically unchanged until training actually moves conv_out's weights --
same "prove the smallest mechanism first, verify identity at init"
convention as detection_context_encoder.py / temporal_aggregator.py.

Known, benign consequence of this design (confirmed directly, see
analysis/verify_low_light_enhancer.py): at the exact point of
initialization, conv1/norm1/film/conv2/norm2 all receive an exactly-ZERO
(not None) gradient, because the only path from them to the loss runs
through conv_out, whose zero weight blocks backward gradient through its
OWN input just as it blocks the forward signal. Only conv_out itself has a
nonzero gradient at step 0. This is identical to how this project's own
LoRA implementation's lora_A behaves relative to lora_B's zero-init
(models/backbone/lora.py) -- self-unlocking, not stuck: as soon as
conv_out's weight takes its first nonzero optimizer step, gradient begins
flowing to every upstream layer on the very next forward/backward pass.

**Found and fixed after a real training instability (first launch, PID
920899, killed by hand -- see TRIAL_LOG.md row 35)**: epoch 1 trained
cleanly (skip=11/23676, normal baseline) but epoch 2 jumped to 56.7%
skipped batches and epoch 3 cascaded to ~100% within its first ~60% --
the exact same `detect_classification`-goes-non-finite signature as
culane-mix/grad-instab's own instabilities, and the ONLY new variable versus Trial
29's proven-stable recipe was this module. Root cause candidate: gain/
offset were architecturally UNBOUNDED before the final `.clamp(0, 1)` --
once conv_out's weight takes its first nonzero step (which can be a
disproportionately large step under Adam's adaptive per-parameter LR, even
from a small gradient), the correction applied to `h` (whose own scale is
set by an ordinarily-initialized, not zero-init, FiLM gate) could in
principle swing arbitrarily large before being clamped, destabilizing the
shared backbone's input distribution early in training. Fixed by hard-
bounding gain/offset via `tanh` (still exactly 0 at conv_out=0, preserving
the identity-at-init property byte-for-byte) to a physically reasonable
range: gain in [-0.5, 0.5] (the image can be scaled 0.5x-1.5x), offset in
[-0.25, 0.25] -- the correction can never again produce a forward blowup
regardless of how large conv_out's weights grow.
"""
import torch
import torch.nn as nn


class LowLightEnhancer(nn.Module):
    # Hard caps on the correction magnitude (see module docstring for why) --
    # image can be scaled 0.5x-1.5x (gain) and shifted +/-0.25 (offset) in
    # [0, 1] space, never more, regardless of how large conv_out's weights grow.
    MAX_GAIN = 0.5
    MAX_OFFSET = 0.25

    def __init__(self, cond_dim: int, hidden_channels: int = 16):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.conv1 = nn.Conv2d(3, hidden_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(min(8, hidden_channels), hidden_channels)
        self.film = nn.Linear(cond_dim, hidden_channels * 2)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(min(8, hidden_channels), hidden_channels)
        self.act = nn.GELU()
        # 6 output channels: [:3] per-pixel multiplicative gain, [3:] per-pixel
        # additive offset. Zero-init -> gain=0, offset=0 -> output == input
        # exactly, regardless of what the (ordinarily-initialized) layers
        # upstream of this one produce.
        self.conv_out = nn.Conv2d(hidden_channels, 6, 3, padding=1)
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, x: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        """x: [B, 3, H, W] raw image in [0, 1]. cond_emb: [B, cond_dim] --
        the SAME embedding condition_encoder already produced for FiLM-gating
        the backbone. Returns a corrected image, same shape/range as x."""
        B = x.shape[0]
        h = self.act(self.norm1(self.conv1(x)))
        gamma, beta = self.film(cond_emb).chunk(2, dim=1)
        h = h * (1.0 + gamma.view(B, -1, 1, 1)) + beta.view(B, -1, 1, 1)
        h = self.act(self.norm2(self.conv2(h)))
        correction = self.conv_out(h)
        raw_gain, raw_offset = correction[:, :3], correction[:, 3:]
        gain = self.MAX_GAIN * torch.tanh(raw_gain)
        offset = self.MAX_OFFSET * torch.tanh(raw_offset)
        return (x * (1.0 + gain) + offset).clamp(0.0, 1.0)
