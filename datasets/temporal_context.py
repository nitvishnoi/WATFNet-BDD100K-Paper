"""
temporal-ctx: temporal video-context data loading for WATF-Net.

Wraps a BDD100KDataset without modifying it, following the exact
WeatherPairDataset precedent (datasets/weather_consistency.py) -- all other
target fields (boxes, masks, condition labels) are untouched, shared as-is.

Past frames come from scripts/extract_temporal_frames.py's offline cache
(video decoding is too slow to do per-epoch inside the live dataloader).
Only the labeled keyframe itself ever has ground truth -- past frames are
supervision-free context only. This dataset does not, and structurally
cannot, leak them into any target: it only ever adds "past_frames" and
"has_temporal_context" keys, which WATFNet.compute_loss never reads.
"""
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class TemporalContextDataset(Dataset):
    """base: any Dataset whose .samples[i]["img_path"] identifies the sample
    by filename stem (matches BDD100KDataset's own convention) and whose
    __getitem__ returns a dict with an "image" tensor [3,H,W].

    cache_root/split/index.json (written by scripts/extract_temporal_frames.py)
    maps each sample's stem to {"status": "ok"|"video_missing"|"decode_error"|
    "video_too_short", ...}. Only "ok" samples have real cached frames on disk.

    require_available=True (default) filters the dataset down to cache-available
    samples only -- the right default while coverage is sparse (a partial
    video download, the expected state for a while): gives an honest pilot
    subset instead of a mostly-placeholder one, and avoids spending no_grad
    backbone compute on batches that are mostly masked out anyway. Pass False
    to keep the full dataset and rely on has_temporal_context masking instead
    (WATFNet._compute_temporal_context) -- intended for later, higher-coverage
    runs once more video has been downloaded."""

    def __init__(self, base: Dataset, cache_root: str, split: str, num_frames: int,
                 require_available: bool = True):
        self.base = base
        index_path = Path(cache_root) / split / "index.json"
        if not index_path.exists():
            raise FileNotFoundError(
                f"{index_path} missing -- run scripts/extract_temporal_frames.py first."
            )
        self.index = json.loads(index_path.read_text())
        self.cache_dir = Path(cache_root) / split
        self.num_frames = num_frames
        if require_available:
            self._keep = [i for i in range(len(base))
                          if self.index.get(self._name(i), {}).get("status") == "ok"]
        else:
            self._keep = list(range(len(base)))

    def _name(self, i: int) -> str:
        return Path(self.base.samples[i]["img_path"]).stem

    def __len__(self) -> int:
        return len(self._keep)

    def __getitem__(self, i: int):
        real_i = self._keep[i]
        sample = dict(self.base[real_i])
        entry = self.index.get(self._name(real_i), {})
        if entry.get("status") == "ok":
            frames = []
            for k in range(self.num_frames):
                img = cv2.imread(str(self.cache_dir / self._name(real_i) / f"{k:03d}.jpg"))
                frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            past = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous().float() / 255.0
            sample["has_temporal_context"] = torch.tensor(True)
        else:
            # Numerically-safe placeholder only -- correctness comes from the
            # has_temporal_context mask zeroing the aggregator's OUTPUT in
            # WATFNet._compute_temporal_context, not from this content being
            # meaningful in any way.
            H, W = sample["image"].shape[1:]
            past = torch.zeros(self.num_frames, 3, H, W)
            sample["has_temporal_context"] = torch.tensor(False)
        sample["past_frames"] = past
        return sample


def temporal_collate_fn(batch):
    """Same as datasets.base.perception_collate_fn, plus stacking the extra
    "past_frames"/"has_temporal_context" fields -- mirrors weather_pair_collate_fn."""
    from datasets.base import perception_collate_fn
    out = perception_collate_fn(batch)
    out["past_frames"] = torch.stack([b["past_frames"] for b in batch])
    out["has_temporal_context"] = torch.stack([b["has_temporal_context"] for b in batch])
    return out
