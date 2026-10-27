"""
cves: Cross-Vehicle Embedding Separation (CVES) -- a genuinely original
mechanism designed for this project, not borrowed from any published
lane-detection method.

Motivation, combining two things this project has independently confirmed
but never combined: (1) other vehicles' lateral positions are a real
geometric cue for lane structure -- detctx's detection-context
conditioning improved every evaluated condition, concentrated hardest on
Crowded (+1.4pp) and Curve (+0.9pp), exactly the categories where multiple
vehicles are simultaneously visible; (2) the instance-embedding space
(lane-embed's LaneNet-style branch) is this project's current bottleneck, and
it is UNDER-CONSTRAINED, not under-capacity -- embed-reinit/embed-warmup showed that
simply giving it more raw dimensions to work with made clustering
substantially WORSE, not better (two independent confirmations, -13pp+),
meaning the problem is the STRUCTURE the embedding space learns, not how
much of it there is. Crowded and Curve remain the two LARGEST true-per-
lane-F1 gaps to published accuracy even in detctx, the best result so far.

Mechanism: at training time, take the model's OWN currently-decoded vehicle
boxes (reuses the exact same no-grad decode already computed for detctx's
detection-context, zero extra inference cost, and the SAME already-
calibrated score threshold from score-calib). For each pair of laterally-
adjacent, simultaneously-visible vehicles (consecutive by x-center), their
midpoint x-position at a representative y-band is a free, weak, zero-extra-
label hint that a lane boundary likely passes between them -- two vehicles
side by side on a multi-lane road are usually travelling in DIFFERENT
lanes, not the same one. Sample REAL lane-pixel embeddings (confirmed by
the ground-truth lane mask -- this never invents lane geometry, only adds a
"these two real lane pixels are probably different instances" hint)
immediately to the left and right of that midpoint, and apply a one-sided
hinge: if their embedding distance is below a margin, push them apart.

A single additional, auxiliary loss term, weight defaults to 0 (exact zero
contribution, byte-identical to every prior trial) and added ON TOP of the
existing ground-truth-instance discriminative loss, never replacing it.
Stateless (no learnable parameters of its own, same "wrapper of scalar
hyperparameters" pattern as LaneSegLoss/ConditionClassificationLoss) -- a
pure loss-computation addition with no new model parameters at all, so it
carries none of the architecture/resume-compatibility risk of a new module
(confirmed directly: resuming from any embedding-branch checkpoint needs 0
missing/0 unexpected keys, since nothing here is an nn.Module parameter).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossVehicleSeparationLoss(nn.Module):
    def __init__(self, margin: float = 1.5, min_vehicle_gap_px: float = 20.0,
                 sample_band_px: float = 15.0, max_pairs_per_image: int = 8):
        super().__init__()
        self.margin = margin
        self.min_vehicle_gap_px = min_vehicle_gap_px
        self.sample_band_px = sample_band_px
        self.max_pairs_per_image = max_pairs_per_image

    def forward(self, embeddings: torch.Tensor, lane_mask: torch.Tensor,
                detections: list, has_labels: torch.Tensor = None) -> dict:
        """embeddings: [B, D, H, W] at full out_hw resolution (same as
        lane_mask/lane_logits -- NOT the coarser pyramid resolution).
        lane_mask: [B, H, W] ground-truth binary lane mask, same resolution.
        detections: list of length B, each {"boxes": [N,4] x1y1x2y2, ...} at
        the SAME out_hw resolution -- the direct output of
        DetectionHead.decode(), reused as-is, never rescaled (unlike
        _compute_detection_context, which projects down to the coarser
        pyramid resolution for a different purpose).
        has_labels: optional [B] bool, same convention as the other lane
        losses -- samples with no real lane annotation are excluded."""
        device = embeddings.device
        B, D, H, W = embeddings.shape
        mask = lane_mask.squeeze(1) if lane_mask.dim() == 4 else lane_mask
        if has_labels is None:
            has_labels = torch.ones(B, dtype=torch.bool, device=device)

        terms = []
        for b in range(B):
            if not bool(has_labels[b]):
                continue
            boxes = detections[b]["boxes"]
            if boxes.shape[0] < 2:
                continue
            centers_x = (boxes[:, 0] + boxes[:, 2]) / 2
            centers_y = (boxes[:, 1] + boxes[:, 3]) / 2
            order = torch.argsort(centers_x)
            cx, cy = centers_x[order], centers_y[order]
            n_pairs = 0
            for i in range(cx.shape[0] - 1):
                if n_pairs >= self.max_pairs_per_image:
                    break
                gap = (cx[i + 1] - cx[i]).item()
                if gap < self.min_vehicle_gap_px:
                    continue  # too close -- likely the same lane, not a reliable boundary hint
                mid_x = float((cx[i] + cx[i + 1]) / 2)
                mid_y = float((cy[i] + cy[i + 1]) / 2)  # representative row-band
                yi = int(min(max(mid_y, 0), H - 1))
                x_left = int(min(max(mid_x - self.sample_band_px, 0), W - 1))
                x_right = int(min(max(mid_x + self.sample_band_px, 0), W - 1))
                if x_left == x_right:
                    continue  # degenerate (image too narrow for the band) -- skip, not a real sample
                if mask[b, yi, x_left] <= 0 or mask[b, yi, x_right] <= 0:
                    continue  # only act where BOTH sides are confirmed real lane pixels
                e_left = embeddings[b, :, yi, x_left]
                e_right = embeddings[b, :, yi, x_right]
                dist = (e_left - e_right).norm()
                terms.append(F.relu(self.margin - dist).pow(2))
                n_pairs += 1

        if not terms:
            zero = (embeddings.float().sum() * 0.0).to(embeddings.dtype)
            return {"cross_vehicle_sep": zero, "cross_vehicle_sep_total": zero}
        total = torch.stack(terms).mean()
        return {"cross_vehicle_sep": total, "cross_vehicle_sep_total": total}
