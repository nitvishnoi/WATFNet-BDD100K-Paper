"""
Condition encoder for WATF-Net V1.

Adapted from WAL-Former's WeatherEstimator (models/modules/weather_estimator.py
there): a small, standalone, input-resolution-agnostic CNN that produces a
conditioning embedding plus classification logits. Simplified from the original's
hand-designed fog/rain/night spectral/streak/luminance branches down to one shared
depthwise-separable-conv trunk with two classification heads (weather, timeofday)
branching off a shared embedding -- appropriate for a first working version;
the original's more elaborate physics-inspired branches are a reasonable V2
refinement once this shape is confirmed to help at all.

Unlike WeatherEstimator (which was trained on CULane's condition labels -- confirmed
broken for two entire splits, see the codebase survey in the WATF-Net plan), this
encoder is trained on BDD100K's weather/timeofday attributes, which exist for every
image in every split -- so it gets a real, non-degenerate supervised signal from
the start.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ConditionPrediction:
    weather_logits: torch.Tensor      # [B, num_weather_classes]
    timeofday_logits: torch.Tensor    # [B, num_timeofday_classes]
    embedding: torch.Tensor           # [B, embed_dim] -- conditioning vector for FiLM gating


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(in_c, in_c, 3, stride=stride, padding=1, groups=in_c, bias=False)
        self.pw = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pw(self.dw(x))))


class ConditionEncoder(nn.Module):
    def __init__(
        self,
        num_weather_classes: int = 7,
        num_timeofday_classes: int = 4,
        embed_dim: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.GELU(),
            DepthwiseSeparableConv(32, 64, stride=2),
            DepthwiseSeparableConv(64, 128, stride=2),
            DepthwiseSeparableConv(128, 256, stride=2),
            DepthwiseSeparableConv(256, 256, stride=2),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.trunk = nn.Sequential(
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, embed_dim),
            nn.GELU(),
            nn.LayerNorm(embed_dim),
        )

        self.weather_head = nn.Linear(embed_dim, num_weather_classes)
        self.timeofday_head = nn.Linear(embed_dim, num_timeofday_classes)

    def forward(self, x: torch.Tensor) -> ConditionPrediction:
        feat = self.features(x)
        pooled = torch.cat([self.avg_pool(feat).flatten(1), self.max_pool(feat).flatten(1)], dim=1)
        embedding = self.trunk(pooled)
        return ConditionPrediction(
            weather_logits=self.weather_head(embedding),
            timeofday_logits=self.timeofday_head(embedding),
            embedding=embedding,
        )


class ConditionClassificationLoss(nn.Module):
    def __init__(self, weather_weight: float = 1.0, timeofday_weight: float = 1.0):
        super().__init__()
        self.weather_weight = weather_weight
        self.timeofday_weight = timeofday_weight

    def forward(self, pred: ConditionPrediction, weather_label: torch.Tensor,
                timeofday_label: torch.Tensor):
        weather_loss = F.cross_entropy(pred.weather_logits, weather_label, label_smoothing=0.1)
        timeofday_loss = F.cross_entropy(pred.timeofday_logits, timeofday_label, label_smoothing=0.1)
        total = self.weather_weight * weather_loss + self.timeofday_weight * timeofday_loss
        return {"condition_weather": weather_loss, "condition_timeofday": timeofday_loss,
                "condition_total": total}
