"""
Self-supervised weather-consistency training for WATF-Net (weather-consist).

Directly answers the user's question about self-supervised learning: WATF-Net's
task heads (detection/lane/drivable) are otherwise fully supervised from
BDD100K's human labels, but this trains an ADDITIONAL objective that needs no
new labels at all -- for each real training image, synthesize a photometrically
weather-perturbed sibling (same scene, same objects/lanes/drivable-area, just
different appearance) and penalize the model for predicting anything different
between the two. This is the same technique validated on the (now paused)
WAL-Former project (its night/shadow run: a confirmed, real night/shadow accuracy
improvement) and matches the user's own original WATF-Net proposal's
"Counterfactual Weather Training" idea (#12: "the model should understand the
scene is the same even though the image appearance changed").

Because the perturbation is purely photometric (no geometric change), the
clean and weather-perturbed branches' outputs are already pixel/anchor-aligned
-- no need to warp/resample anything to compare them directly.

Stop-gradient (mean-teacher style) design from the start: the weather branch
runs under torch.no_grad() and is used only as a frozen consistency TARGET.
WAL-Former's own first attempt at this (its night/shadow run) OOM'd with both branches
differentiable; using the lesson it already learned rather than re-discovering
the same crash here.
"""
import torch
from torch.utils.data import Dataset

from utils.weather_augmentation import WeatherAugmentor


class WeatherPairDataset(Dataset):
    """Wraps a BDD100KDataset (or any dataset returning an "image" tensor
    [3,H,W] float32 in [0,1]). Adds an "image_weather" sibling: the same
    content passed through physics-based weather synthesis. All other target
    fields (boxes, masks, condition labels) are untouched and shared by both
    branches, since weather is purely photometric and doesn't move objects,
    lanes, or drivable-area boundaries."""

    def __init__(self, base: Dataset):
        self.base = base
        self.augmentor = WeatherAugmentor()

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        sample = dict(self.base[i])
        img = sample["image"]
        img_np = img.permute(1, 2, 0).contiguous().numpy()
        weather_np, _condition, _intensity = self.augmentor(img_np)
        sample["image_weather"] = torch.from_numpy(weather_np).permute(2, 0, 1).contiguous().float()
        return sample


def weather_pair_collate_fn(batch):
    """Same as datasets.base.perception_collate_fn, plus stacking the extra
    "image_weather" field."""
    from datasets.base import perception_collate_fn
    out = perception_collate_fn(batch)
    out["image_weather"] = torch.stack([b["image_weather"] for b in batch])
    return out
