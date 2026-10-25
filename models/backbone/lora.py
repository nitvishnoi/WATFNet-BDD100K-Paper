"""
Real LoRA (low-rank adaptation) injection for DINOv2's attention/MLP Linear
layers -- see the project design notes.

Unlike WAL-Former's own "WC-LoRA" (see dinov2_backbone.py's module
docstring for the full audit), the delta computed here is part of the SAME
nn.Linear.forward() call that DINOv2's own Dinov2SelfAttention/
Dinov2SelfOutput/Dinov2MLP invoke directly as part of the transformer's
real forward pass (verified against transformers' modeling_dinov2.py:
self.query(hidden_states), self.dense(hidden_states), self.fc1(...) are
called literally) -- not a residual bolted onto an already-materialized
hidden state afterward.
"""
import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Linear):
    """Drop-in replacement for nn.Linear -- subclasses nn.Linear directly
    (rather than wrapping a separate frozen nn.Linear submodule, the more
    common peft-style pattern) so .weight/.bias keep the EXACT parameter
    names and shapes of the Linear being replaced. train.py's existing
    --resume path (_adapt_resume_state_dict + load_state_dict(strict=False))
    transfers them with zero shape/key changes -- only lora_A/lora_B are new
    parameter names, showing up as ordinary missing keys (new, randomly
    initialized) exactly like every other architecture change this project
    has made."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 r: int = 8, alpha: float = 16.0, device=None, dtype=None):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # lora_B stays zero -- the LoRA branch contributes exactly 0 at init,
        # same "new capacity starts at zero contribution" convention as
        # FiLMGate's own zero-init (dinov2_backbone.py) and
        # _adapt_resume_state_dict's zero-init of grown channels (train.py).
        # Note: since lora_B==0, dL/dA is also exactly zero on step 0 -- only
        # B moves first, A starts moving once B is nonzero. Standard LoRA
        # cold-start behavior, not a bug.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = super().forward(x)  # frozen pretrained path
        lora = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base + lora

    @classmethod
    def from_linear(cls, linear: nn.Linear, r: int, alpha: float) -> "LoRALinear":
        new = cls(linear.in_features, linear.out_features, bias=linear.bias is not None,
                   r=r, alpha=alpha, device=linear.weight.device, dtype=linear.weight.dtype)
        with torch.no_grad():
            new.weight.copy_(linear.weight)
            if linear.bias is not None:
                new.bias.copy_(linear.bias)
        new.weight.requires_grad_(False)
        if new.bias is not None:
            new.bias.requires_grad_(False)
        return new


# Verified against transformers' real Dinov2Model/Dinov2Encoder/
# Dinov2SelfAttention/Dinov2Attention/Dinov2MLP source, not guessed.
_TARGET_GETTERS = {
    "query":        lambda layer: (layer.attention.attention, "query"),
    "key":          lambda layer: (layer.attention.attention, "key"),
    "value":        lambda layer: (layer.attention.attention, "value"),
    "output.dense": lambda layer: (layer.attention.output, "dense"),
    "mlp.fc1":      lambda layer: (layer.mlp, "fc1"),
    "mlp.fc2":      lambda layer: (layer.mlp, "fc2"),
}


def inject_lora_into_dinov2(dinov2_model: nn.Module, r: int, alpha: float,
                             targets: List[str]) -> int:
    """Walks every encoder layer of a loaded HF Dinov2Model
    (dinov2_model.encoder.layer, an nn.ModuleList[Dinov2Layer], one per
    config.num_hidden_layers) and replaces each named Linear IN PLACE with
    LoRALinear.from_linear(...). Because Dinov2SelfAttention/Dinov2SelfOutput/
    Dinov2MLP call these attributes directly inside their own forward(), this
    makes the LoRA delta part of the real attention/FFN computation.

    targets: subset of {"query","key","value","output.dense","mlp.fc1","mlp.fc2"}.
    Returns the count of Linear layers replaced."""
    unknown = set(targets) - set(_TARGET_GETTERS)
    assert not unknown, f"unknown lora_targets: {unknown}"

    n_replaced = 0
    for layer in dinov2_model.encoder.layer:
        for name in targets:
            parent, attr = _TARGET_GETTERS[name](layer)
            orig = getattr(parent, attr)
            assert isinstance(orig, nn.Linear), f"{name}: expected nn.Linear, got {type(orig)}"
            setattr(parent, attr, LoRALinear.from_linear(orig, r=r, alpha=alpha))
            n_replaced += 1
    return n_replaced
