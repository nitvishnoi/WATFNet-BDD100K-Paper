"""
Detection head for WATF-Net V1 -- built from torchvision's proven RetinaNet
building blocks (anchor generation, box matching, focal + smooth-L1 loss),
rather than wrapping torchvision's full monolithic `RetinaNet` model class.

Why not just `RetinaNet(backbone, num_classes)` directly: that class owns its
own image preprocessing (`GeneralizedRCNNTransform`) and calls `self.backbone(x)`
internally as part of its own forward pass. WATF-Net's backbone is SHARED across
three task heads (detection + lane + drivable-area) computed from one forward
pass -- handing backbone ownership to RetinaNet would mean either running the
backbone twice (once inside RetinaNet, once for the other two heads) or fighting
its internals to extract intermediate features. Instead, this module takes the
already-computed shared feature pyramid and reuses torchvision's `RetinaNetHead`
(classification + regression subnets and their loss) plus `AnchorGenerator` and
`Matcher` (box-to-anchor IoU matching) directly -- the proven, hard-to-get-right
parts of a detector -- while WATF-Net's own trainer owns the backbone forward pass.
"""
from typing import Dict, List

import torch
import torch.nn as nn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.retinanet import RetinaNetHead
from torchvision.models.detection.image_list import ImageList
from torchvision.models.detection._utils import Matcher
from torchvision.ops import box_iou, nms


class DetectionHead(nn.Module):
    def __init__(self, in_channels: int = 256, num_classes: int = 10, assigner: str = "iou",
                 atss_topk: int = 9):
        super().__init__()
        self.num_classes = num_classes
        # Trial 85: "iou" = fixed 0.5/0.4 IoU Matcher (every prior trial); "atss" = Adaptive
        # Training Sample Selection (Zhang et al. 2020): per GT, the atss_topk anchors closest to
        # its center on each level are candidates, positives = candidates with IoU >= mean+std of
        # the candidate IoUs and center inside the GT.
        self.assigner = assigner
        self.atss_topk = atss_topk
        self._anchors_per_level: List[int] = []

        # Anchor sizes roughly double per level, matching each level's pixel
        # stride (7/14/28/56 for the up2x/native/down2x/down4x pyramid levels).
        sizes = ((16, 24), (32, 48), (64, 96), (128, 192))
        aspect_ratios = ((0.5, 1.0, 2.0),) * len(sizes)
        self.anchor_generator = AnchorGenerator(sizes=sizes, aspect_ratios=aspect_ratios)
        num_anchors = self.anchor_generator.num_anchors_per_location()[0]

        self.head = RetinaNetHead(in_channels, num_anchors, num_classes)
        self.matcher = Matcher(high_threshold=0.5, low_threshold=0.4, allow_low_quality_matches=True)

    def forward(self, pyramid: List[torch.Tensor], image_hw: tuple):
        """pyramid: 4 feature maps from WATFNet's shared trunk. image_hw: (H, W)
        of the (padded) input the pyramid was computed from."""
        B = pyramid[0].shape[0]
        device = pyramid[0].device
        image_list = ImageList(
            tensors=torch.zeros(B, 3, *image_hw, device=device),  # only shapes matter here
            image_sizes=[image_hw] * B,
        )
        anchors = self.anchor_generator(image_list, pyramid)
        num_anchors = self.anchor_generator.num_anchors_per_location()[0]
        self._anchors_per_level = [f.shape[-2] * f.shape[-1] * num_anchors for f in pyramid]
        head_outputs = self.head(pyramid)
        return head_outputs, anchors

    def compute_loss(self, targets: List[Dict[str, torch.Tensor]], head_outputs, anchors,
                      has_labels: torch.Tensor = None):
        """has_labels: Trial 31 addition. A dataset like CULane has real lane
        labels but NO detection annotations at all -- training on its empty
        `boxes` list as-is would silently teach the detector "zero objects
        exist here", which is false (CULane scenes have real, just-unlabeled,
        traffic), not just missing. When given, filters targets/head_outputs/
        anchors down to the True entries before matching+loss, same
        "exact-zero loss if the whole batch lacks labels" convention already
        used by LaneSegLoss/DrivableSegLoss."""
        if has_labels is not None:
            if not has_labels.any():
                # Trial 31 diagnostic: cls_logits.sum() was directly observed
                # reaching magnitude ~1.6e7 on real CULane batches under fp16
                # autocast (out-of-domain for this never-trained-on-CULane
                # detection head) -- comfortably inside fp32's range but a
                # real latent risk if it ever landed in fp16 arithmetic
                # (inf*0.0 = nan). .float() forces the reduction to fp32
                # before the *0.0, closing that risk regardless of whether
                # it was the actual cause of this trial's elevated skip rate.
                zero = (head_outputs["cls_logits"].float().sum() * 0.0).to(head_outputs["cls_logits"].dtype)
                return {"detect_classification": zero, "detect_bbox_regression": zero, "detect_total": zero}
            keep = has_labels.tolist()
            targets = [t for t, k in zip(targets, keep) if k]
            anchors = [a for a, k in zip(anchors, keep) if k]
            head_outputs = {"cls_logits": head_outputs["cls_logits"][has_labels],
                             "bbox_regression": head_outputs["bbox_regression"][has_labels]}
        matched_idxs = []
        for anchors_per_image, targets_per_image in zip(anchors, targets):
            if targets_per_image["boxes"].numel() == 0:
                matched_idxs.append(
                    torch.full((anchors_per_image.size(0),), -1, dtype=torch.int64,
                               device=anchors_per_image.device)
                )
                continue
            if self.assigner == "atss":
                matched_idxs.append(self._atss_match(targets_per_image["boxes"], anchors_per_image))
                continue
            match_quality_matrix = box_iou(targets_per_image["boxes"], anchors_per_image)
            matched_idxs.append(self.matcher(match_quality_matrix))
        losses = self.head.compute_loss(targets, head_outputs, anchors, matched_idxs)
        # RetinaNetHead.compute_loss returns {"classification": ..., "bbox_regression": ...}
        total = losses["classification"] + losses["bbox_regression"]
        return {"detect_classification": losses["classification"],
                "detect_bbox_regression": losses["bbox_regression"],
                "detect_total": total}

    @torch.no_grad()
    def _atss_match(self, gt_boxes: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
        """Returns [A] int64: matched GT index for positives, -1 for negatives (no ignore band)."""
        num_gt = gt_boxes.size(0)
        ious = box_iou(gt_boxes, anchors)  # [G, A]
        gt_c = (gt_boxes[:, :2] + gt_boxes[:, 2:]) / 2
        an_c = (anchors[:, :2] + anchors[:, 2:]) / 2
        dist = torch.cdist(gt_c, an_c)  # [G, A]

        candidates = []
        start = 0
        for n in self._anchors_per_level:
            k = min(self.atss_topk, n)
            _, idx = dist[:, start:start + n].topk(k, dim=1, largest=False)
            candidates.append(idx + start)
            start += n
        candidates = torch.cat(candidates, dim=1)  # [G, L*k]

        cand_ious = ious.gather(1, candidates)
        thresh = cand_ious.mean(1, keepdim=True) + cand_ious.std(1, keepdim=True)
        is_pos = cand_ious >= thresh
        cx, cy = an_c[candidates, 0], an_c[candidates, 1]  # [G, L*k]
        inside = ((cx > gt_boxes[:, None, 0]) & (cx < gt_boxes[:, None, 2]) &
                  (cy > gt_boxes[:, None, 1]) & (cy < gt_boxes[:, None, 3]))
        is_pos &= inside

        # an anchor positive for several GTs goes to the one it overlaps most
        pos_ious = torch.full_like(ious, -1.0)
        gt_idx = torch.arange(num_gt, device=ious.device)[:, None].expand_as(candidates)
        pos_ious[gt_idx[is_pos], candidates[is_pos]] = cand_ious[is_pos]
        best_iou, best_gt = pos_ious.max(0)
        return torch.where(best_iou >= 0, best_gt, torch.full_like(best_gt, -1))

    @torch.no_grad()
    def decode(self, head_outputs, anchors, score_thresh: float = 0.35, nms_thresh: float = 0.5,
               max_detections: int = 100):
        """Minimal decode + per-class NMS for V1's own lightweight eval proxy --
        not a byte-for-byte reproduction of RetinaNet.postprocess_detections
        (which is a method on the full RetinaNet class, not RetinaNetHead), but
        the same standard decode->threshold->NMS shape."""
        from torchvision.models.detection._utils import BoxCoder
        box_coder = BoxCoder(weights=(1.0, 1.0, 1.0, 1.0))

        cls_logits = head_outputs["cls_logits"]      # [B, sum(A_l*H_l*W_l), num_classes]
        bbox_reg = head_outputs["bbox_regression"]    # [B, sum(A_l*H_l*W_l), 4]
        scores_all = cls_logits.sigmoid()

        results = []
        for b in range(cls_logits.shape[0]):
            boxes = box_coder.decode_single(bbox_reg[b], anchors[b])
            scores, labels = scores_all[b].max(dim=-1)
            keep = scores > score_thresh
            boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
            if boxes.numel() == 0:
                results.append({"boxes": boxes, "scores": scores, "labels": labels})
                continue
            keep_idx = nms(boxes, scores, nms_thresh)[:max_detections]
            results.append({"boxes": boxes[keep_idx], "scores": scores[keep_idx], "labels": labels[keep_idx]})
        return results
