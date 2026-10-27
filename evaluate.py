"""
Real evaluation metrics for WATF-Net V1 -- deliberately not a stub, and
deliberately stratified by condition (weather / time-of-day), not just reported
as one aggregate number.

WAL-Former's train.py::evaluate() always scored against an empty ground-truth
list, so its reported metrics during production training were meaningless for
that project's entire history. These functions actually decode predictions and
compare them against real batch ground truth:

- evaluate_detection: IoU-matched precision/recall/F1 at a fixed threshold (a
  proxy for mAP, not full COCO-style mAP averaged over IoU thresholds/recall
  points -- good enough to tell whether the pipeline is learning anything at
  all, and whether it's learning it EVENLY across conditions; wiring up full
  COCO mAP or the official bdd100k toolkit is real, valuable follow-up work).
  score_thresh default recalibrated 0.3->0.35 (analysis/calibrate_detection_threshold.py,
  swept on dawn-fullscale's full val predictions): +0.015 F1 on the
  ALL bucket, broad-based across most classes (not one lucky class), no class
  got meaningfully worse. Honest caveat, same one the SAE V2X paper that
  prompted this check makes about its own DEV/FINAL split: this was tuned and
  measured on the SAME val set WATF-Net has always reported against -- there is
  no genuinely held-out third split here to confirm it generalizes beyond this
  set, unlike a true deployment-distribution check. The early runs' (scaleup through dawn-fullscale) reported
  mAP_proxy numbers all used the old 0.3 threshold; anything from this point on
  uses 0.35 -- not directly comparable without accounting for that shift, same
  as lane-categories's category-axis change.
- evaluate_segmentation: per-class IoU for the binary lane mask and the 3-class
  drivable-area mask.

Per-sample results are additionally bucketed by BDD100K's own `weather` and
`timeofday` attributes (the same axes the project's own proposed benchmark
table specified), because an aggregate number over a mixed validation set
hides exactly the thing a weather-adaptive architecture is meant to
demonstrate: whether accuracy holds up across conditions, not just on average.
Small buckets (e.g. "foggy" is rare in BDD100K) are reported with their sample
count alongside the metric -- do not trust a bucket's number without checking
its count first, the same fast-proxy-reliability lesson learned the hard way
in the WAL-Former project.

Also stratifies by four derived CULane-style scenario categories (crowded,
no_line, curve, dazzle) computed per-sample in datasets/base.py from BDD100K's
own ground truth (see datasets/category_derivation.py for calibrated
thresholds and honest caveats about how these proxies differ from CULane's
human-annotated categories). "Night" is covered by the existing timeofday
axis; "Shadow" and "Arrow" have no BDD100K equivalent at all and are not
reported here -- see BRIEF.md.
"""
from collections import defaultdict
from typing import Dict, List

import torch
from torchvision.ops import box_iou

from datasets.base import WEATHER_CLASSES, TIMEOFDAY_CLASSES

# Each entry: axis_name -> function(batch, b) -> bucket-name string for sample b.
# no_line/curve are only meaningful when has_seg_labels is True (see
# datasets/category_derivation.py) -- guarded with an "n/a" bucket instead of a
# misleading label for samples without real lane ground truth (e.g. DAWN, which
# never appears in the current BDD100K-only validation loader, but this stays
# correct if that ever changes).
CONDITION_AXES = {
    "weather": lambda batch, b: WEATHER_CLASSES[batch["weather_label"][b].item()],
    "timeofday": lambda batch, b: TIMEOFDAY_CLASSES[batch["timeofday_label"][b].item()],
    "crowded": lambda batch, b: "crowded" if batch["crowded"][b].item() else "not_crowded",
    "no_line": lambda batch, b: (
        "n/a" if not batch["has_seg_labels"][b].item()
        else "no_line" if batch["no_line"][b].item() else "has_line"
    ),
    "curve": lambda batch, b: (
        "n/a" if not batch["has_seg_labels"][b].item()
        else "curve" if batch["curve"][b].item() else "straight"
    ),
    "dazzle": lambda batch, b: "dazzle" if batch["dazzle"][b].item() else "normal_light",
}


class ConditionAccumulator:
    """Accumulates arbitrary named numeric stats per condition-attribute value
    (e.g. weather='rainy') plus an 'ALL' aggregate bucket, then reports a
    ratio-style metric (like precision = tp/(tp+fp)) per bucket with its
    sample/instance count."""

    def __init__(self):
        self.counts = defaultdict(lambda: defaultdict(float))
        self.samples = defaultdict(int)

    def add(self, bucket: str, **stats):
        for k, v in stats.items():
            self.counts[bucket][k] += v
        self.samples[bucket] += 1

    def add_all(self, **stats):
        self.add("ALL", **stats)


@torch.no_grad()
def _temporal_kwargs(batch: dict, device: str) -> dict:
    """temporal-ctx: threads past_frames/has_temporal_context into model(...) only
    when TemporalContextDataset actually put them in the batch -- keeps every
    non-temporal caller (the vast majority of trials) byte-identical."""
    if "past_frames" not in batch:
        return {}
    return {"past_frames": batch["past_frames"].to(device),
            "has_temporal_context": batch["has_temporal_context"].to(device)}


@torch.no_grad()
def evaluate_detection(model, loader, device: str, class_names: List[str],
                        score_thresh: float = 0.35, iou_thresh: float = 0.5,
                        max_batches: int = None) -> Dict:
    model.eval()
    axis_accs = {axis: ConditionAccumulator() for axis in CONDITION_AXES}

    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        images = batch["image"].to(device)
        gt_boxes_list = [b.to(device) for b in batch["boxes"]]
        gt_labels_list = [l.to(device) for l in batch["box_labels"]]

        output = model(images, **_temporal_kwargs(batch, device))
        preds = model.detection_head.decode(
            output.detection_head_outputs, output.detection_anchors, score_thresh=score_thresh
        )

        for b, (pred, gt_boxes, gt_labels) in enumerate(zip(preds, gt_boxes_list, gt_labels_list)):
            if gt_boxes.numel() == 0:
                tp_i, fp_i, fn_i = 0, pred["boxes"].shape[0], 0
            elif pred["boxes"].numel() == 0:
                tp_i, fp_i, fn_i = 0, 0, gt_boxes.shape[0]
            else:
                order = pred["scores"].argsort(descending=True)
                matched_gt = torch.zeros(gt_boxes.shape[0], dtype=torch.bool, device=device)
                ious = box_iou(pred["boxes"][order], gt_boxes)
                tp_i, fp_i = 0, 0
                for row, pi in enumerate(order):
                    candidate = ious[row].clone()
                    candidate[matched_gt] = 0.0
                    candidate[~(gt_labels == pred["labels"][pi])] = 0.0
                    best_iou, best_j = candidate.max(dim=0)
                    if best_iou.item() >= iou_thresh:
                        matched_gt[best_j] = True
                        tp_i += 1
                    else:
                        fp_i += 1
                fn_i = (~matched_gt).sum().item()

            stats = {"tp": tp_i, "fp": fp_i, "fn": fn_i}
            for axis, bucket_fn in CONDITION_AXES.items():
                bucket = bucket_fn(batch, b)
                if bucket == "n/a":
                    continue
                axis_accs[axis].add(bucket, **stats)
                axis_accs[axis].add_all(**stats)

    return {f"by_{axis}": _summarize_detection(acc) for axis, acc in axis_accs.items()}


def _summarize_detection(acc: ConditionAccumulator) -> Dict[str, Dict]:
    out = {}
    for bucket, c in acc.counts.items():
        precision = c["tp"] / max(c["tp"] + c["fp"], 1)
        recall = c["tp"] / max(c["tp"] + c["fn"], 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        out[bucket] = {"mAP_proxy": f1, "precision": precision, "recall": recall,
                       "n_images": acc.samples[bucket], "tp": c["tp"], "fp": c["fp"], "fn": c["fn"]}
    return out


@torch.no_grad()
def evaluate_segmentation(model, loader, device: str, max_batches: int = None) -> Dict:
    model.eval()
    num_drivable = model.config.drivable.num_classes
    axis_accs = {axis: ConditionAccumulator() for axis in CONDITION_AXES}

    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        images = batch["image"].to(device)
        lane_gt = batch["lane_mask"].to(device)
        drivable_gt = batch["drivable_mask"].to(device)

        output = model(images, **_temporal_kwargs(batch, device))
        lane_pred = (output.lane_logits.sigmoid() > 0.5).long().squeeze(1)
        drivable_pred = output.drivable_logits.argmax(dim=1)

        for b in range(images.shape[0]):
            lane_inter = ((lane_pred[b] == 1) & (lane_gt[b] == 1)).sum().item()
            lane_union = ((lane_pred[b] == 1) | (lane_gt[b] == 1)).sum().item()

            drivable_inter = torch.zeros(num_drivable)
            drivable_union = torch.zeros(num_drivable)
            for c in range(num_drivable):
                drivable_inter[c] = ((drivable_pred[b] == c) & (drivable_gt[b] == c)).sum().item()
                drivable_union[c] = ((drivable_pred[b] == c) | (drivable_gt[b] == c)).sum().item()

            stats = {"lane_inter": lane_inter, "lane_union": lane_union,
                     **{f"drivable_inter_{c}": drivable_inter[c].item() for c in range(num_drivable)},
                     **{f"drivable_union_{c}": drivable_union[c].item() for c in range(num_drivable)}}
            for axis, bucket_fn in CONDITION_AXES.items():
                bucket = bucket_fn(batch, b)
                if bucket == "n/a":
                    continue
                axis_accs[axis].add(bucket, **stats)
                axis_accs[axis].add_all(**stats)

    return {f"by_{axis}": _summarize_segmentation(acc, num_drivable) for axis, acc in axis_accs.items()}


def _summarize_segmentation(acc: ConditionAccumulator, num_drivable: int) -> Dict[str, Dict]:
    out = {}
    for bucket, c in acc.counts.items():
        lane_iou = c["lane_inter"] / max(c["lane_union"], 1)
        per_class_iou = [c[f"drivable_inter_{i}"] / max(c[f"drivable_union_{i}"], 1) for i in range(num_drivable)]
        out[bucket] = {"lane_iou": lane_iou, "drivable_miou": sum(per_class_iou) / num_drivable,
                       "n_images": acc.samples[bucket]}
    return out


def print_condition_table(det_metrics: Dict, seg_metrics: Dict, axis: str = "by_weather"):
    """axis: any 'by_<name>' key returned from evaluate_detection/evaluate_segmentation
    (by_weather, by_timeofday, by_crowded, by_no_line, by_curve, by_dazzle)."""
    det = det_metrics[axis]
    seg = seg_metrics[axis]
    buckets = sorted(set(det.keys()) | set(seg.keys()), key=lambda b: (b != "ALL", b))
    header = axis.replace("by_", "")
    print(f"\n{header:16s} {'n':>6s} {'detect_mAP':>11s} {'lane_iou':>9s} {'drivable_mIoU':>14s}")
    for b in buckets:
        n = det.get(b, seg.get(b, {})).get("n_images", 0)
        m = det.get(b, {}).get("mAP_proxy", float("nan"))
        li = seg.get(b, {}).get("lane_iou", float("nan"))
        dm = seg.get(b, {}).get("drivable_miou", float("nan"))
        print(f"{b:16s} {n:6d} {m:11.3f} {li:9.3f} {dm:14.3f}")


def print_all_condition_tables(det_metrics: Dict, seg_metrics: Dict):
    """Prints every stratification axis (weather, timeofday, crowded, no_line,
    curve, dazzle) in one call -- the standard full report used after every
    trial per BRIEF.md's reporting standard (never just an aggregate number)."""
    for axis in CONDITION_AXES:
        print_condition_table(det_metrics, seg_metrics, axis=f"by_{axis}")
