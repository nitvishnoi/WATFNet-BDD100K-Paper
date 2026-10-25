"""
DINOv2 backbone with condition-gated (FiLM) feature modulation, for WATF-Net V1.

Adapted from WAL-Former's DINOv2Backbone (models/backbone/dinov2_backbone.py
there): multi-scale feature extraction from a pretrained HuggingFace DINOv2 ViT,
extracting hidden states at several transformer depths and projecting them into
a feature pyramid.

Deliberately NOT copying that project's WC-LoRA mechanism. The codebase survey
done for the WATF-Net plan found it isn't real integrated LoRA: it computes an
ordinary frozen/unfrozen forward pass through the whole ViT first (fully
materializing all hidden states), and only afterward adds a LoRA-shaped additive
delta onto the ALREADY-COMPUTED hidden state for each extracted layer -- the delta
never feeds back into the transformer's own attention/FFN computation, so it isn't
parameter-efficient fine-tuning of the backbone's real forward pass, just a
post-hoc residual bolted onto the outputs. It also has a dead-code branch
(ffn_A/ffn_B constructed, never used).

This version uses a straightforward, standard FiLM (Feature-wise Linear
Modulation) gate instead: `feat = feat * (1 + gamma(cond_emb)) + beta(cond_emb)`,
applied to each extracted layer's patch tokens right before projection. Simpler,
well-established, and enough to test whether condition-aware modulation helps at
all before investing in real adapter injection (a V2 refinement if V1 shows promise).

Trial 24 addition: that V2 refinement, done properly this time -- see
models/backbone/lora.py's own docstring. Optional (lora_rank=0 by default,
exact same architecture as every prior trial), and orthogonal to FiLM (both
can be active together; FiLM modulates already-computed patch-token features
downstream, LoRA adapts the attention/FFN weights themselves upstream of that).
"""
from typing import List, Optional

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig

from models.backbone.lora import inject_lora_into_dinov2


class FiLMGate(nn.Module):
    """Produces per-channel scale (gamma) and shift (beta) from a condition
    embedding, applied as feat * (1 + gamma) + beta."""

    def __init__(self, cond_dim: int, feat_dim: int):
        super().__init__()
        self.to_gamma = nn.Linear(cond_dim, feat_dim)
        self.to_beta = nn.Linear(cond_dim, feat_dim)
        nn.init.zeros_(self.to_gamma.weight)
        nn.init.zeros_(self.to_gamma.bias)
        nn.init.zeros_(self.to_beta.weight)
        nn.init.zeros_(self.to_beta.bias)

    def forward(self, feat: torch.Tensor, cond_emb: torch.Tensor) -> torch.Tensor:
        """feat: [B, N, C] patch tokens; cond_emb: [B, cond_dim]."""
        gamma = self.to_gamma(cond_emb).unsqueeze(1)  # [B, 1, C]
        beta = self.to_beta(cond_emb).unsqueeze(1)    # [B, 1, C]
        return feat * (1.0 + gamma) + beta


class DINOv2Backbone(nn.Module):
    DINOV2_MODELS = {
        "dinov2_small": ("facebook/dinov2-small", 384, 12),
        "dinov2_base": ("facebook/dinov2-base", 768, 12),
        "dinov2_large": ("facebook/dinov2-large", 1024, 24),
        # DINOv3 (gated on HF): 16px patches, CLS + 4 register tokens, RoPE.
        "dinov3_base": ("facebook/dinov3-vitb16-pretrain-lvd1689m", 768, 12),
        "dinov3_large": ("facebook/dinov3-vitl16-pretrain-lvd1689m", 1024, 24),
    }

    def __init__(
        self,
        model_name: str = "dinov2_small",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        extract_layers: Optional[List[int]] = None,
        cond_dim: int = 64,
        lora_rank: int = 0,
        lora_alpha: float = 16.0,
        lora_targets: Optional[List[str]] = None,
    ):
        super().__init__()
        hf_name, embed_dim, num_layers = self.DINOV2_MODELS[model_name]
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        is_v3 = model_name.startswith("dinov3")
        self.patch_size = 16 if is_v3 else 14
        self.num_prefix_tokens = 5 if is_v3 else 1  # CLS (+ 4 registers for v3)
        self.extract_layers = extract_layers or [
            num_layers // 4, num_layers // 2, 3 * num_layers // 4, num_layers,
        ]

        if pretrained:
            self.dinov2 = AutoModel.from_pretrained(hf_name)
        else:
            self.dinov2 = AutoModel.from_config(AutoConfig.from_pretrained(hf_name))

        if freeze_backbone:
            for p in self.dinov2.parameters():
                p.requires_grad = False

        # Trial 24: LoRA injection, deliberately NOT gated by freeze_backbone
        # above -- that's a coarse, whole-backbone switch (embeddings,
        # layernorms, everything); LoRA's own freeze is narrower (only the
        # specific wrapped Linear layers) and a different variable. Runs
        # after the freeze_backbone block so the two remain composable but
        # independent; every trial so far (and the first LoRA trial) leaves
        # freeze_backbone=False.
        self.lora_rank = lora_rank
        if lora_rank > 0:
            assert not is_v3, "LoRA injection targets DINOv2 module names only"
            targets = lora_targets or ["query", "value"]
            n_replaced = inject_lora_into_dinov2(self.dinov2, r=lora_rank, alpha=lora_alpha, targets=targets)
            expected = len(targets) * num_layers
            assert n_replaced == expected, f"LoRA: expected {expected} replacements, got {n_replaced}"
            print(f"LoRA injected: rank={lora_rank} alpha={lora_alpha} targets={targets} "
                  f"({n_replaced} Linear layers across {num_layers} encoder layers)")

        # One FiLM gate + projection per extracted layer (not per transformer layer --
        # simpler than WAL-Former's every-layer LoRA, and cheaper).
        self.film_gates = nn.ModuleList([
            FiLMGate(cond_dim, embed_dim) for _ in self.extract_layers
        ])
        self.scale_projections = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim), nn.GELU())
            for _ in self.extract_layers
        ])

    @property
    def output_channels(self) -> List[int]:
        return [self.embed_dim] * len(self.extract_layers)

    def _reshape_patch_tokens(self, tokens: torch.Tensor, h_p: int, w_p: int) -> torch.Tensor:
        B, N, C = tokens.shape
        assert N == h_p * w_p, f"token count {N} != {h_p}x{w_p}"
        return tokens.reshape(B, h_p, w_p, C).permute(0, 3, 1, 2).contiguous()

    def forward(self, x: torch.Tensor, cond_emb: Optional[torch.Tensor] = None) -> List[torch.Tensor]:
        B, _, H, W = x.shape
        assert H % self.patch_size == 0 and W % self.patch_size == 0, \
            f"H,W ({H},{W}) must be divisible by patch_size {self.patch_size}"
        h_p, w_p = H // self.patch_size, W // self.patch_size

        outputs = self.dinov2(pixel_values=x, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states  # tuple of [B, 1+N, C], includes CLS

        multi_scale = []
        scale_idx = 0
        for layer_idx, hs in enumerate(hidden_states[1:], start=1):
            if layer_idx not in self.extract_layers:
                continue
            patch_tokens = hs[:, self.num_prefix_tokens:, :]  # drop CLS (+ registers)
            if cond_emb is not None:
                patch_tokens = self.film_gates[scale_idx](patch_tokens, cond_emb)
            refined = self.scale_projections[scale_idx](patch_tokens)
            multi_scale.append(self._reshape_patch_tokens(refined, h_p, w_p))
            scale_idx += 1

        return multi_scale
