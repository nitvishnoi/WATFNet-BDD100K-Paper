"""
Diagnostic, not a new leaderboard metric: tests whether the ~25-30 point gap
between WATF-Net's reported `lane_iou` and the user's CULane-derived target
F1 table (BRIEF.md, "Specific per-category target table") is mostly a metric-
definition mismatch rather than a modeling deficiency.

The target table's numbers come from CULane's own official per-category F1,
which is computed very differently from what `evaluate.py::evaluate_segmentation`
reports here:
  - CULane draws each lane marking (GT and predicted alike) as a 30px-wide
    band at CULane's native 1640x590 resolution, matches predicted-to-GT
    lanes by IoU>=0.5 per lane instance, and reports F1 over those per-lane
    TP/FP/FN counts.
  - WATF-Net's `lane_iou` is dense, whole-image, pixel-exact IoU between a
    3px-thick rasterized GT mask (`datasets/base.py::lane_line_thickness`)
    and the model's raw thresholded prediction -- no tolerance, no per-lane
    accounting.

A 3px-vs-30px difference in matching tolerance alone can easily account for
most of a large IoU gap on thin curved structures: a prediction that is
visually excellent but off by a few pixels scores near-zero on the strict
metric while it would be a full CULane "hit". This script isolates that one
variable -- matching tolerance -- while changing nothing else (same model,
same checkpoint, same val images, same dense/whole-image IoU formula, no
per-lane instance separation yet). It dilates BOTH the GT and predicted
binary masks by the same fixed kernel before computing IoU, sized so the GT
line reaches ~30px at CULane's own resolution, scaled by height ratio to
whatever WATFNetConfig.img_h this checkpoint was evaluated at:
    target_width_px = 30 * (img_h / 590)
    kernel_size k solves: 3 (GT's own rasterized thickness) + k - 1 = target_width_px

This is deliberately NOT the real CULane per-lane F1 (that needs instance
separation -- connected-component or curve-fit splitting of the predicted
mask into individual lanes, then bipartite IoU>=0.5 matching, then
precision/recall/F1). It's a cheaper first check: if dilated dense IoU closes
most of the gap to the target table, that's strong evidence the real
per-lane F1 (the actual apples-to-apples number) would be close to target
too, and building it properly becomes worth the extra engineering. If dilated
IoU barely moves, the gap is a real modeling problem, not a metric artifact,
and building the full per-lane F1 would mostly confirm that without changing
the answer.

Same checkpoint-loading pattern as eval_by_condition.py (strict=False,
reads lora_rank/etc from the checkpoint's own saved config).

Usage:
    python analysis/dilated_lane_iou.py --checkpoint checkpoints/trial15_dinov2base_continued/best_model.pth
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import WATFNetConfig
from models.watfnet import WATFNet
from datasets.bdd100k import BDD100KDataset
from datasets.base import build_dataloader
from evaluate import CONDITION_AXES, ConditionAccumulator


def dilate_binary(mask: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """mask: (B, H, W) {0,1} long/bool tensor. Morphological dilation via
    max_pool2d with a square structuring element -- equivalent to cv2.dilate
    with a (kernel_size, kernel_size) kernel, but batched and on-GPU."""
    if kernel_size <= 1:
        return mask
    x = mask.float().unsqueeze(1)  # (B, 1, H, W)
    pad = kernel_size // 2
    x = F.max_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad)
    if kernel_size % 2 == 0:
        # even kernel: max_pool2d's symmetric padding overshoots by one pixel
        # on the bottom/right edge -- crop back to the input's own H, W.
        x = x[:, :, :mask.shape[-2], :mask.shape[-1]]
    return (x.squeeze(1) > 0.5).long()


@torch.no_grad()
def evaluate_dilated_lane_iou(model, loader, device: str, kernel_size: int,
                               gt_thickness: int, max_batches: int = None) -> dict:
    model.eval()
    axis_accs_raw = {axis: ConditionAccumulator() for axis in CONDITION_AXES}
    axis_accs_dilated = {axis: ConditionAccumulator() for axis in CONDITION_AXES}

    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        images = batch["image"].to(device)
        lane_gt = batch["lane_mask"].to(device)

        output = model(images)
        lane_pred = (output.lane_logits.sigmoid() > 0.5).long().squeeze(1)

        lane_gt_dil = dilate_binary(lane_gt, kernel_size)
        lane_pred_dil = dilate_binary(lane_pred, kernel_size)

        for b in range(images.shape[0]):
            raw_inter = ((lane_pred[b] == 1) & (lane_gt[b] == 1)).sum().item()
            raw_union = ((lane_pred[b] == 1) | (lane_gt[b] == 1)).sum().item()
            dil_inter = ((lane_pred_dil[b] == 1) & (lane_gt_dil[b] == 1)).sum().item()
            dil_union = ((lane_pred_dil[b] == 1) | (lane_gt_dil[b] == 1)).sum().item()

            for axis, bucket_fn in CONDITION_AXES.items():
                bucket = bucket_fn(batch, b)
                if bucket == "n/a":
                    continue
                axis_accs_raw[axis].add(bucket, inter=raw_inter, union=raw_union)
                axis_accs_raw[axis].add_all(inter=raw_inter, union=raw_union)
                axis_accs_dilated[axis].add(bucket, inter=dil_inter, union=dil_union)
                axis_accs_dilated[axis].add_all(inter=dil_inter, union=dil_union)

    def summarize(accs):
        out = {}
        for axis, acc in accs.items():
            out[f"by_{axis}"] = {
                bucket: {"lane_iou": c["inter"] / max(c["union"], 1), "n_images": acc.samples[bucket]}
                for bucket, c in acc.counts.items()
            }
        return out

    return {"raw": summarize(axis_accs_raw), "dilated": summarize(axis_accs_dilated)}


def print_comparison(results: dict, kernel_size: int, target_width_px: float, gt_thickness: int):
    print(f"\nDilation kernel size: {kernel_size} (GT thickness {gt_thickness}px -> "
          f"~{gt_thickness + kernel_size - 1}px; target width {target_width_px:.1f}px)")
    for axis in CONDITION_AXES:
        key = f"by_{axis}"
        raw = results["raw"][key]
        dil = results["dilated"][key]
        buckets = sorted(set(raw.keys()) | set(dil.keys()), key=lambda b: (b != "ALL", b))
        print(f"\n{axis:16s} {'n':>6s} {'raw_iou':>9s} {'dilated_iou':>12s} {'delta':>8s}")
        for b in buckets:
            n = raw.get(b, dil.get(b, {})).get("n_images", 0)
            r = raw.get(b, {}).get("lane_iou", float("nan"))
            d = dil.get(b, {}).get("lane_iou", float("nan"))
            print(f"{b:16s} {n:6d} {r:9.3f} {d:12.3f} {d - r:8.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_root", default="data/bdd100k")
    ap.add_argument("--max_val_samples", type=int, default=None, help="None = full val set (10,000 images)")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--culane_native_height", type=int, default=590,
                     help="CULane's own image height (1640x590) -- the 30px line "
                          "width its evaluation tool uses is defined at this resolution.")
    ap.add_argument("--culane_line_width", type=float, default=30.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = WATFNetConfig.from_dict(ckpt["config"])
    model = WATFNet(cfg).to(args.device)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    print(f"Loaded checkpoint from epoch {ckpt['epoch']} -- "
          f"{len(missing)} missing keys, {len(unexpected)} unexpected keys")

    gt_thickness = 3  # datasets/base.py's PerceptionDatasetBase default lane_line_thickness
    target_width_px = args.culane_line_width * (cfg.img_h / args.culane_native_height)
    kernel_size = max(1, round(target_width_px - gt_thickness + 1))
    if kernel_size % 2 == 0:
        kernel_size += 1  # odd kernel keeps dilation symmetric around each pixel

    val_ds = BDD100KDataset(root=args.data_root, split="val", img_h=cfg.img_h, img_w=cfg.img_w,
                             augment=False, max_samples=args.max_val_samples)
    val_loader = build_dataloader(val_ds, batch_size=args.batch_size, shuffle=False)
    print(f"Evaluating on {len(val_ds)} validation images...")

    results = evaluate_dilated_lane_iou(model, val_loader, args.device, kernel_size, gt_thickness)
    print_comparison(results, kernel_size, target_width_px, gt_thickness)


if __name__ == "__main__":
    main()
