"""
Real per-lane CULane-style F1 -- the follow-up to `analysis/dilated_lane_iou.py`'s
diagnostic, which showed that scaling matching tolerance to CULane's own 30px
(at 1640x590) protocol closes most of the gap to the user's target F1 table
using dense whole-image IoU. This script builds the actual official-style
metric: per-LANE instance matching, not whole-image dense overlap.

CULane's real protocol, reproduced here:
  1. Each lane marking (GT and predicted) is an individual instance, drawn as
     a `line_width`-px-wide band.
  2. Predicted instances are matched to GT instances within the same image by
     IoU, using optimal (Hungarian) bipartite assignment -- not greedy --
     maximizing total matched IoU.
  3. A match counts as a hit (TP) only if IoU >= 0.5. Unmatched GT = FN.
     Unmatched predictions = FP.
  4. Precision/recall/F1 computed over TP/FP/FN pooled across the whole eval
     set (matches this project's own `evaluate_detection`'s existing
     TP/FP/FN-then-F1 pattern in evaluate.py).

Two structural differences from a plug-and-play "official" number, stated
plainly rather than hidden:
  - GROUND TRUTH instances are BDD100K's own real per-lane polylines
    (`sample['lane_polylines']`, one array per lane, resized into the same
    pixel space the model was evaluated at) -- these are genuine separate
    instances, not synthesized.
  - PREDICTED instances are NOT genuine separate instances -- WATF-Net's
    LaneSegHead outputs one merged binary mask, not per-lane detections (that
    would need a structurally different head, e.g. row-anchor classification
    like UFLD or anchor-based like LaneATT). This script recovers instances
    from the merged mask via connected-component labeling on the RAW
    (undilated) prediction, which is a reasonable approximation when lanes
    are spatially separated in the image but will under-count precision if
    two adjacent predicted lanes visually merge into one blob (they'd count
    as one predicted instance where CULane's protocol would want two) -- a
    conservative bias (hurts the model's score, never flatters it).

Both GT and predicted instance masks are widened to the same CULane-scaled
target width via the same `dilate_binary` used in the whole-image diagnostic,
for direct methodological continuity with that result.

Usage:
    python analysis/culane_style_lane_f1.py --checkpoint checkpoints/dinov2b-cont/best_model.pth
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MeanShift
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import WATFNetConfig
from models.watfnet import WATFNet
from datasets.bdd100k import BDD100KDataset
from datasets.base import build_dataloader
from evaluate import CONDITION_AXES, ConditionAccumulator
from analysis.dilated_lane_iou import dilate_binary


MIN_COMPONENT_PIXELS = 20  # drop tiny predicted specks before they count as phantom "lanes"


def gt_instances_resized(dataset: BDD100KDataset, idx: int) -> list:
    """Returns this sample's lane polylines rescaled into the (img_h, img_w)
    space the model was evaluated at -- same sx/sy scaling PerceptionDatasetBase._resize
    applies internally, recomputed here from the original image's own size
    (a cheap header-only read, not a full re-decode)."""
    sample = dataset.samples[idx]
    with Image.open(sample["img_path"]) as im:
        W_orig, H_orig = im.size
    sx, sy = dataset.img_w / W_orig, dataset.img_h / H_orig
    return [np.column_stack([np.asarray(p)[:, 0] * sx, np.asarray(p)[:, 1] * sy])
            for p in sample["lane_polylines"] if len(p) >= 2]


def rasterize_instance(polyline: np.ndarray, h: int, w: int, thickness: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = polyline.round().astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(mask, [pts], isClosed=False, color=1, thickness=thickness)
    return mask


def predicted_instances(pred_mask: np.ndarray) -> list:
    """Connected-component split of the model's raw binary prediction into
    individual lane-instance masks (uint8 HxW arrays), dropping specks."""
    n_labels, labels = cv2.connectedComponents(pred_mask.astype(np.uint8), connectivity=8)
    instances = []
    for label in range(1, n_labels):  # 0 = background
        comp = (labels == label)
        if comp.sum() >= MIN_COMPONENT_PIXELS:
            instances.append(comp.astype(np.uint8))
    return instances


MEANSHIFT_MAX_FIT_POINTS = 1200  # see predicted_instances_embedding's docstring


def predicted_instances_embedding(pred_mask: np.ndarray, embeddings: np.ndarray,
                                   bandwidth: float, min_pixels: int = MIN_COMPONENT_PIXELS,
                                   rng: np.random.Generator = None, n_jobs: int = -1,
                                   split_gap: int = 0, split_min_pixels: int = 0) -> list:
    """lane-embed: embedding-based replacement for predicted_instances() -- mean-
    shift clustering over foreground-pixel embeddings, no fixed K, using
    LaneSegHead's optional embedding branch instead of connected-components on
    the raw binary mask. embeddings: [D, H, W], already at pred_mask's
    resolution (LaneSegHead upsamples both logits and embeddings to the same
    out_hw). bandwidth is derived from the checkpoint's own embed_delta_v (a
    converged cluster's points lie within ~delta_v of their mean -- bandwidth
    is set on THAT scale, not delta_d, which governs the gap BETWEEN different
    clusters, a different quantity) -- see main().

    MeanShift's own cost scales with point count well beyond linearly (measured:
    ~0.5-0.6s per 1000 points on 8-dim features with bin_seeding=True) --
    running it on every foreground pixel directly (raw predictions commonly
    have 4,000-13,000 lane pixels/image, measured on real checkpoints) makes a
    single 10,000-image eval pass take on the order of HOURS, discovered the
    hard way running this exact function unbounded. Fix: fit MeanShift on a
    bounded random subsample (MEANSHIFT_MAX_FIT_POINTS), then assign every
    remaining foreground pixel to its nearest fitted cluster CENTER (a fast
    vectorized argmin, not another MeanShift call) -- this bounds per-image
    cost to a small, predictable constant regardless of how many pixels the
    model predicts as foreground, while still using every pixel for the final
    instance masks (only the CLUSTERING step is subsampled, not the output)."""
    ys, xs = np.nonzero(pred_mask)
    if len(ys) < min_pixels:
        return []
    feats = embeddings[:, ys, xs].T  # [N, D]

    subsampled = len(feats) > MEANSHIFT_MAX_FIT_POINTS
    if subsampled:
        rng = rng or np.random.default_rng()
        fit_idx = rng.choice(len(feats), size=MEANSHIFT_MAX_FIT_POINTS, replace=False)
        fit_feats = feats[fit_idx]
    else:
        fit_feats = feats

    ms = MeanShift(bandwidth=bandwidth, bin_seeding=True, cluster_all=True, n_jobs=n_jobs)
    try:
        ms.fit(fit_feats)
    except ValueError:
        # detctx-perclass: hit once in ~6,360 images across every trial this
        # session (bin_seeding's grid-binned candidate seeds can all land
        # outside `bandwidth` of every actual point, for some embedding
        # distributions) -- bin_seeding=False uses every point as its own
        # seed instead, slower but can't hit this specific failure, and this
        # is rare enough that the slowdown only ever applies to a handful of
        # images per 10,000-image eval.
        ms = MeanShift(bandwidth=bandwidth, bin_seeding=False, cluster_all=True, n_jobs=n_jobs)
        ms.fit(fit_feats)
    if subsampled:
        # nearest-center assignment for every pixel, not just the fitted subsample
        centers = ms.cluster_centers_  # [K, D]
        dists = ((feats[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)  # [N, K]
        labels = dists.argmin(axis=1)
    else:
        labels = ms.labels_

    h, w = pred_mask.shape
    instances = []
    for lbl in np.unique(labels):
        sel = labels == lbl
        if sel.sum() < min_pixels:
            continue
        m = np.zeros((h, w), dtype=np.uint8)
        m[ys[sel], xs[sel]] = 1
        if split_gap > 0:
            instances.extend(_split_disjoint(m, split_gap, max(min_pixels, split_min_pixels)))
        else:
            instances.append(m)
    return instances


def _split_disjoint(mask: np.ndarray, gap: int, min_pixels: int) -> list:
    """Post-49: analysis/diagnose_missed_lanes.py found 69.5% of missed GT lanes
    were covered by the mask but lost to clustering (merge/split). One mean-
    shift cluster can hold two lane lines whose embeddings collided even though
    they're spatially far apart. Split a cluster into its connected pieces,
    where pieces closer than `gap` px are bridged first (dilating by `gap`
    before labeling) so dashed markings within one lane stay together."""
    bridged = cv2.dilate(mask, np.ones((2 * gap + 1, 2 * gap + 1), np.uint8))
    n, comp = cv2.connectedComponents(bridged, connectivity=8)
    if n <= 2:
        return [mask]  # one piece: keep as-is, the size floor only applies to split-off pieces
    out = []
    for c in range(1, n):
        piece = ((comp == c) & (mask > 0)).astype(np.uint8)
        if piece.sum() >= min_pixels:
            out.append(piece)
    return out


def match_instances(gt_masks: list, pred_masks: list, iou_thresh: float = 0.5):
    """Optimal (Hungarian) one-to-one matching by IoU. Returns (tp, fp, fn) for
    this one image."""
    if len(gt_masks) == 0:
        return 0, len(pred_masks), 0
    if len(pred_masks) == 0:
        return 0, 0, len(gt_masks)

    iou_matrix = np.zeros((len(gt_masks), len(pred_masks)), dtype=np.float32)
    for i, g in enumerate(gt_masks):
        for j, p in enumerate(pred_masks):
            inter = np.logical_and(g, p).sum()
            union = np.logical_or(g, p).sum()
            iou_matrix[i, j] = inter / max(union, 1)

    row_ind, col_ind = linear_sum_assignment(-iou_matrix)  # maximize total IoU
    tp = 0
    matched_gt, matched_pred = set(), set()
    for r, c in zip(row_ind, col_ind):
        if iou_matrix[r, c] >= iou_thresh:
            tp += 1
            matched_gt.add(r)
            matched_pred.add(c)
    fn = len(gt_masks) - len(matched_gt)
    fp = len(pred_masks) - len(matched_pred)
    return tp, fp, fn


def _init_score_worker():
    # each worker is single-threaded; parallelism comes from the pool itself
    torch.set_num_threads(1)


def _merge_twin_gt(gt_masks: list, iou_thresh: float = 0.5) -> list:
    """CULane-convention GT view (culane-gt-view, reported ALONGSIDE the strict
    metric, never instead of it). BDD100K often traces one painted marking as
    two parallel polylines (both edges, or both lines of a double line);
    analysis/diagnose_missed_lanes.py found 57.6% of GT lanes have such a
    "twin" whose dilated mask overlaps at IoU>=0.5, and twin merges were 42%
    of all missed lanes on detctx. CULane annotates ONE line per marking.
    Groups lanes connected by IoU>=iou_thresh (union-find) and unions each
    group into one instance. Applied to BOTH GT and predictions (the model was
    trained on BDD100K's convention and often does emit both edges -- merging
    only GT would turn its second edge into a false positive)."""
    n = len(gt_masks)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a in range(n):
        for c in range(a + 1, n):
            inter = np.logical_and(gt_masks[a], gt_masks[c]).sum()
            if inter and inter / max(np.logical_or(gt_masks[a], gt_masks[c]).sum(), 1) >= iou_thresh:
                parent[find(a)] = find(c)
    groups = {}
    for a in range(n):
        groups.setdefault(find(a), []).append(a)
    return [np.bitwise_or.reduce([gt_masks[a] for a in g]) for g in groups.values()]


def _score_one_image(gt_polylines, pred_np, emb_np, line_thickness, kernel_size,
                     use_embeddings, cluster_bandwidth, seed, mean_shift_jobs=1, split_gap=0,
                     split_min_pixels=0, merge_twin_gt=False, curve_fit=False,
                     curve_split=0.0):
    """Per-image CPU work of evaluate_culane_f1 (GT rasterize+dilate, instance
    extraction, dilation, Hungarian matching) as a standalone, picklable
    function so it can run in a worker process. Returns (tp, fp, fn)."""
    h, w = pred_np.shape
    gt_masks = [dilate_binary(torch.from_numpy(rasterize_instance(p, h, w, line_thickness)).unsqueeze(0),
                              kernel_size).squeeze(0).numpy().astype(np.uint8)
                for p in gt_polylines]
    if merge_twin_gt:
        gt_masks = _merge_twin_gt(gt_masks)
    if use_embeddings:
        raw = predicted_instances_embedding(pred_np, emb_np, bandwidth=cluster_bandwidth,
                                            rng=np.random.default_rng(seed), n_jobs=mean_shift_jobs,
                                            split_gap=split_gap, split_min_pixels=split_min_pixels)
    else:
        raw = predicted_instances(pred_np)
    if curve_split > 0:
        from analysis.geometric_postprocess import split_by_curve_residual
        rng = np.random.default_rng(seed)
        raw = [piece for m in raw for piece in
               split_by_curve_residual(m, max_width=curve_split, rng=rng)]
    if curve_fit:
        from analysis.geometric_postprocess import fit_lane_curve
        raw = [fit_lane_curve(m) for m in raw]
    pred_masks = [dilate_binary(torch.from_numpy(m).unsqueeze(0), kernel_size)
                  .squeeze(0).numpy().astype(np.uint8) for m in raw]
    if merge_twin_gt:
        # symmetric: predictions follow the same one-line-per-marking convention
        pred_masks = _merge_twin_gt(pred_masks)
    return match_instances(gt_masks, pred_masks)


def _score_one_image_v2(gt_polylines, prob, emb, drivable, boxes, pp, line_thickness, kernel_size,
                        cluster_bandwidth, seed, split_gap, split_min_pixels, merge_twin_gt, lane_thresh):
    """postproc-v2: like _score_one_image, but instance extraction goes through
    analysis/postprocess_v2.instances_v2 with the probability map (and optional
    drivable mask / vehicle boxes) so the ten --pp techniques can act on it."""
    from analysis.postprocess_v2 import instances_v2
    prob = prob.astype(np.float32)
    h, w = prob.shape
    gt_masks = [dilate_binary(torch.from_numpy(rasterize_instance(p, h, w, line_thickness)).unsqueeze(0),
                              kernel_size).squeeze(0).numpy().astype(np.uint8)
                for p in gt_polylines]
    raw = instances_v2(prob, emb, pp, cluster_bandwidth, seed, split_gap, split_min_pixels,
                       drivable=drivable, boxes=boxes, thr=lane_thresh)
    pred_masks = [dilate_binary(torch.from_numpy(m).unsqueeze(0), kernel_size)
                  .squeeze(0).numpy().astype(np.uint8) for m in raw]
    if merge_twin_gt:
        gt_masks, pred_masks = _merge_twin_gt(gt_masks), _merge_twin_gt(pred_masks)
    return match_instances(gt_masks, pred_masks)


@torch.no_grad()
def evaluate_culane_f1(model, dataset, loader, device: str, kernel_size: int,
                        line_thickness: int, max_batches: int = None,
                        use_embeddings: bool = False, cluster_bandwidth: float = None,
                        tta_flip: bool = False, workers: int = 0, split_gap: int = 0,
                        split_min_pixels: int = 0, merge_twin_gt: bool = False,
                        ms_sizes: tuple = (), lane_thresh: float = 0.5,
                        curve_fit: bool = False, curve_split: float = 0.0, pp: dict = None,
                        ens_model=None) -> dict:
    """workers: 0 (default) runs the original serial loop below, byte-for-byte
    unchanged (mean-shift subsample RNG unseeded, as in every result logged
    through serial-eval). workers >= 1 routes each image's CPU work through
    _score_one_image with a per-image seeded RNG (seed = dataset index), so
    results are identical for any worker count -- workers=1 inline, >1 via a
    process pool while the GPU keeps producing the next batches. Mean-shift
    clustering, one image at a time, was ~90% of a 4-5h full-val eval."""
    assert (split_gap == 0 and not merge_twin_gt and not ms_sizes) or workers >= 1, "split_gap/merge_twin_gt need workers>=1"
    if workers >= 1:
        return _evaluate_culane_f1_pooled(model, dataset, loader, device, kernel_size, line_thickness,
                                          max_batches, use_embeddings, cluster_bandwidth, tta_flip, workers,
                                          split_gap, split_min_pixels, merge_twin_gt, ms_sizes,
                                          lane_thresh, curve_fit, curve_split, pp, ens_model)
    """tta_flip: horizontal-flip test-time augmentation. Each image is also run
    through the model mirrored (images.flip(-1)); that pass's own detection
    boxes condition its own lane head within that flipped frame (a fully
    self-consistent forward pass, nothing cross-wired), then its lane-mask
    probability is flipped back and averaged with the normal pass's before
    thresholding. Instance clustering still uses only the NORMAL pass's
    embeddings -- averaging two forward passes' embeddings directly doesn't
    make sense (the embedding head has no guaranteed flip-equivariance, so
    the two passes aren't in a shared coordinate space), so only the binary
    foreground mask gets the TTA treatment, not instance identity. Zero
    training, no new model state -- pure inference-time technique, never
    tried in this project's history despite 42 trials of architecture/loss/
    data changes."""
    model.eval()
    axis_accs = {axis: ConditionAccumulator() for axis in CONDITION_AXES}
    global_idx = 0

    for i, batch in enumerate(tqdm(loader, desc="CULane-style F1 eval", total=len(loader))):
        if max_batches is not None and i >= max_batches:
            break
        images = batch["image"].to(device)
        output = model(images)
        if tta_flip:
            output_flip = model(images.flip(-1))
            lane_prob = output.lane_logits.sigmoid()
            lane_prob_flip = output_flip.lane_logits.flip(-1).sigmoid()
            lane_pred = ((lane_prob + lane_prob_flip) / 2 > 0.5).long().squeeze(1)  # (B, H, W)
        else:
            lane_pred = (output.lane_logits.sigmoid() > 0.5).long().squeeze(1)  # (B, H, W)

        bsz = images.shape[0]
        for b in range(bsz):
            idx = global_idx + b
            h, w = lane_pred.shape[-2], lane_pred.shape[-1]

            gt_polylines = gt_instances_resized(dataset, idx)
            gt_masks_thin = [torch.from_numpy(rasterize_instance(p, h, w, line_thickness))
                              for p in gt_polylines]
            gt_masks = [dilate_binary(m.unsqueeze(0), kernel_size).squeeze(0).numpy().astype(np.uint8)
                        for m in gt_masks_thin]

            pred_np = lane_pred[b].cpu().numpy().astype(np.uint8)
            if use_embeddings:
                emb_np = output.lane_embeddings[b].cpu().numpy()
                pred_instances_raw = predicted_instances_embedding(pred_np, emb_np, bandwidth=cluster_bandwidth)
            else:
                pred_instances_raw = predicted_instances(pred_np)
            pred_masks = [dilate_binary(torch.from_numpy(m).unsqueeze(0), kernel_size)
                          .squeeze(0).numpy().astype(np.uint8) for m in pred_instances_raw]

            tp, fp, fn = match_instances(gt_masks, pred_masks)

            for axis, bucket_fn in CONDITION_AXES.items():
                bucket = bucket_fn(batch, b)
                if bucket == "n/a":
                    continue
                axis_accs[axis].add(bucket, tp=tp, fp=fp, fn=fn)
                axis_accs[axis].add_all(tp=tp, fp=fp, fn=fn)

        global_idx += bsz

    return _summarize(axis_accs)


@torch.no_grad()
def _evaluate_culane_f1_pooled(model, dataset, loader, device, kernel_size, line_thickness,
                               max_batches, use_embeddings, cluster_bandwidth, tta_flip, workers,
                               split_gap=0, split_min_pixels=0, merge_twin_gt=False, ms_sizes=(),
                               lane_thresh=0.5, curve_fit=False, curve_split=0.0, pp=None, ens_model=None):
    import concurrent.futures as cf
    import multiprocessing as mp

    model.eval()
    axis_accs = {axis: ConditionAccumulator() for axis in CONDITION_AXES}

    # CULane-style "Normal": a scene in none of the hard categories we can derive
    # (night, crowded, no_line, curve, dazzle). Pooled path only; extra axis.
    axis_accs["culane_normal"] = ConditionAccumulator()

    def record(buckets, tp, fp, fn):
        for axis, bucket in buckets.items():
            if bucket == "n/a":
                continue
            axis_accs[axis].add(bucket, tp=tp, fp=fp, fn=fn)
            axis_accs[axis].add_all(tp=tp, fp=fp, fn=fn)
        hard = (buckets["timeofday"] == "night" or buckets["crowded"] == "crowded"
                or buckets["no_line"] != "has_line" or buckets["curve"] != "straight"
                or buckets["dazzle"] == "dazzle")
        axis_accs["culane_normal"].add("hard" if hard else "normal", tp=tp, fp=fp, fn=fn)
        axis_accs["culane_normal"].add_all(tp=tp, fp=fp, fn=fn)

    # spawn, not fork: the parent has an initialized CUDA context
    pool = (cf.ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                                   initializer=_init_score_worker) if workers > 1 else None)
    pending = {}
    max_in_flight = 4 * workers  # bounds RAM held by queued embedding maps (~8.6MB each)
    global_idx = 0
    try:
        for i, batch in enumerate(tqdm(loader, desc="CULane-style F1 eval", total=len(loader))):
            if max_batches is not None and i >= max_batches:
                break
            images = batch["image"].to(device)
            output = model(images)
            if tta_flip:
                output_flip = model(images.flip(-1))
                lane_prob = (output.lane_logits.sigmoid() + output_flip.lane_logits.flip(-1).sigmoid()) / 2
            else:
                lane_prob = output.lane_logits.sigmoid()
            if ms_sizes:
                # lane-multiscale: multi-scale lane-probability averaging. Extra passes at other
                # input sizes, probabilities resized back to this resolution and averaged;
                # instance embeddings still come from the main-resolution pass only.
                probs = [lane_prob]
                embs = [output.lane_embeddings]
                for sz in ms_sizes:
                    out_s = model(torch.nn.functional.interpolate(images, size=(sz, sz), mode="bilinear",
                                                                  align_corners=False))
                    probs.append(torch.nn.functional.interpolate(out_s.lane_logits.sigmoid(),
                                                                 size=lane_prob.shape[-2:], mode="bilinear",
                                                                 align_corners=False))
                    if pp and pp.get("emb_ms") and out_s.lane_embeddings is not None:
                        embs.append(torch.nn.functional.interpolate(out_s.lane_embeddings,
                                                                    size=lane_prob.shape[-2:], mode="bilinear",
                                                                    align_corners=False))
                lane_prob = torch.stack(probs).mean(0)
                if len(embs) > 1:
                    output.lane_embeddings = torch.stack(embs).mean(0)
            if pp and (pp.get("gamma") or ens_model is not None):
                extra = [lane_prob]
                for g in pp.get("gamma", []):
                    extra.append(model(images.clamp(0, 1) ** g).lane_logits.sigmoid())
                if ens_model is not None:
                    es = pp.get("ens_size", images.shape[-1])
                    o2 = ens_model(torch.nn.functional.interpolate(images, size=(es, es), mode="bilinear",
                                                                   align_corners=False))
                    extra.append(torch.nn.functional.interpolate(o2.lane_logits.sigmoid(), size=lane_prob.shape[-2:],
                                                                 mode="bilinear", align_corners=False))
                lane_prob = torch.stack(extra).mean(0)
            lane_pred = (lane_prob > lane_thresh).squeeze(1).cpu().numpy().astype(np.uint8)
            emb = output.lane_embeddings.cpu().numpy() if use_embeddings else None

            if pp:
                prob_np = lane_prob.squeeze(1).cpu().numpy().astype(np.float16)
                driv_np = (output.drivable_logits.argmax(1) > 0).cpu().numpy().astype(np.uint8) \
                    if pp.get("horizon") is not None else None
                box_list = None
                if pp.get("vehicle_mask"):
                    from analysis.postprocess_v2 import VEHICLE_CLASS_IDS
                    dets = model.detection_head.decode(output.detection_head_outputs, output.detection_anchors)
                    box_list = [d["boxes"][torch.isin(d["labels"], torch.tensor(VEHICLE_CLASS_IDS, device=d["labels"].device))]
                                .cpu().numpy() for d in dets]
            for b in range(images.shape[0]):
                idx = global_idx + b
                buckets = {axis: fn(batch, b) for axis, fn in CONDITION_AXES.items()}
                if pp:
                    fut = pool.submit(_score_one_image_v2, gt_instances_resized(dataset, idx), prob_np[b], emb[b],
                                      driv_np[b] if driv_np is not None else None,
                                      box_list[b] if box_list is not None else None, pp, line_thickness,
                                      kernel_size, cluster_bandwidth, idx, split_gap, split_min_pixels,
                                      merge_twin_gt, lane_thresh)
                    pending[fut] = buckets
                    while len(pending) >= max_in_flight:
                        done, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                        for f in done:
                            record(pending.pop(f), *f.result())
                    continue
                job = (gt_instances_resized(dataset, idx), lane_pred[b],
                       emb[b] if use_embeddings else None, line_thickness, kernel_size,
                       use_embeddings, cluster_bandwidth, idx, 1, split_gap, split_min_pixels, merge_twin_gt,
                       curve_fit, curve_split)
                if pool is None:
                    record(buckets, *_score_one_image(*job))
                    continue
                pending[pool.submit(_score_one_image, *job)] = buckets
                while len(pending) >= max_in_flight:
                    done, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                    for fut in done:
                        record(pending.pop(fut), *fut.result())
            global_idx += images.shape[0]
        for fut in cf.as_completed(list(pending)):
            record(pending.pop(fut), *fut.result())
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    return _summarize(axis_accs)


def _summarize(axis_accs) -> dict:
    out = {}
    for axis, acc in axis_accs.items():
        summary = {}
        for bucket, c in acc.counts.items():
            precision = c["tp"] / max(c["tp"] + c["fp"], 1)
            recall = c["tp"] / max(c["tp"] + c["fn"], 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-8)
            summary[bucket] = {"f1": f1, "precision": precision, "recall": recall,
                               "tp": c["tp"], "fp": c["fp"], "fn": c["fn"],
                               "n_images": acc.samples[bucket]}
        out[f"by_{axis}"] = summary
    return out


def print_f1_table(results: dict):
    for axis in list(CONDITION_AXES) + (["culane_normal"] if "by_culane_normal" in results else []):
        key = f"by_{axis}"
        buckets = sorted(results[key].keys(), key=lambda b: (b != "ALL", b))
        print(f"\n{axis:16s} {'n':>6s} {'F1':>8s} {'prec':>8s} {'recall':>8s} "
              f"{'tp':>7s} {'fp':>7s} {'fn':>7s}")
        for b in buckets:
            r = results[key][b]
            print(f"{b:16s} {r['n_images']:6d} {r['f1']:8.3f} {r['precision']:8.3f} "
                  f"{r['recall']:8.3f} {r['tp']:7.0f} {r['fp']:7.0f} {r['fn']:7.0f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data_root", default="data/bdd100k")
    ap.add_argument("--max_val_samples", type=int, default=None, help="None = full val set (10,000 images)")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--culane_native_height", type=int, default=590)
    ap.add_argument("--culane_line_width", type=float, default=30.0)
    ap.add_argument("--iou_thresh", type=float, default=0.5)
    ap.add_argument("--force_connected_components", action="store_true",
                     help="Even if the checkpoint has an active embedding branch, use the old "
                          "connected-components extraction instead -- isolates how much of any F1 "
                          "change is from embedding clustering specifically vs. just continued "
                          "fine-tuning changing the binary mask's own blob shape.")
    ap.add_argument("--cluster_bandwidth", type=float, default=None,
                     help="Mean-shift bandwidth for embedding clustering. None derives "
                          "1.5 * cfg.lane.embed_delta_v from the checkpoint's own saved config -- "
                          "a STARTING GUESS ONLY, not validated. For lane-embed, a real "
                          "bandwidth sweep (0.5 to 2.5) found the formula's 0.75 badly "
                          "over-segments (precision 0.538, recall 0.794); the actual optimum was "
                          "1.25 (F1 64.1%%->75.3%% on the full val set) -- converged cluster "
                          "tightness can differ meaningfully from the nominal training-time "
                          "delta_v margin. Sweep this on a small subset (a few hundred images, "
                          "cheap, no retraining) for any new embedding-branch checkpoint rather "
                          "than trusting the formula.")
    ap.add_argument("--tta_flip", action="store_true",
                     help="Horizontal-flip test-time augmentation: averages each image's normal "
                          "and mirrored-pass lane-mask probability before thresholding (instance "
                          "clustering still uses only the normal pass's embeddings). Zero training "
                          "cost, pure inference-time technique -- never tried in this project before.")
    ap.add_argument("--workers", type=int, default=0,
                     help="Parallel CPU workers for per-image clustering/matching. 0 (default) = "
                          "original serial loop, unchanged. >=1 = per-image seeded RNG, results "
                          "identical for any worker count; e.g. 24 on this 32-core machine.")
    ap.add_argument("--split_gap", type=int, default=0,
                     help="Split each mean-shift cluster into spatially disjoint pieces (pieces "
                          "closer than this many px are bridged). 0 = off. Requires --workers >= 1.")
    ap.add_argument("--split_min_pixels", type=int, default=0,
                     help="With --split_gap: minimum size of a split-off piece (fragments below it "
                          "are dropped). A cluster that doesn't split is never filtered by this.")
    ap.add_argument("--merge_twin_gt", action="store_true",
                     help="CULane-convention view: merge GT lanes (and, symmetrically, predicted lanes) whose dilated masks overlap at "
                          "IoU>=0.5 (BDD100K's two polylines for one marking) into one. Report "
                          "ALONGSIDE the default strict metric, never instead of it. Needs --workers>=1.")
    ap.add_argument("--img_size", type=int, default=None,
                     help="Override the checkpoint's input resolution (must be divisible by 14).")
    ap.add_argument("--ms_sizes", type=int, nargs="*", default=[],
                     help="Extra input sizes (divisible by 14) whose lane probabilities are averaged with "
                          "the main pass. Embeddings come from the main pass. Needs --workers>=1.")
    ap.add_argument("--lane_thresh", type=float, default=0.5,
                     help="Lane-probability threshold (pooled path only; serial path stays at 0.5).")
    ap.add_argument("--curve_fit", action="store_true",
                     help="Replace each predicted lane instance with a fitted quadratic curve at its "
                          "own stroke width (analysis/geometric_postprocess.py). Needs --workers>=1.")
    ap.add_argument("--curve_split", type=float, default=0.0,
                     help="If >0: split instances whose single-curve fit implies a stroke wider than "
                          "this many px into two RANSAC-fitted curves (geometric_postprocess). 0 = off.")
    ap.add_argument("--skip_val_samples", type=int, default=0,
                     help="Skip the first N val images (e.g. report on val[1000:] when val[:1000] was "
                          "used for checkpoint/setting selection).")
    ap.add_argument("--pp", type=str, default="{}",
                     help="postproc-v2: JSON dict of post-processing techniques (analysis/postprocess_v2.py), "
                          'e.g. \'{"hyst_lo": 0.3}\'. Needs --workers>=2.')
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = WATFNetConfig.from_dict(ckpt["config"])
    if args.img_size:
        # evaluate at a different input resolution than the checkpoint was trained at
        # (DINOv2 interpolates its position embeddings; anchors are generated per input)
        cfg.img_h = cfg.img_w = args.img_size
        print(f"input resolution OVERRIDDEN to {args.img_size}x{args.img_size}")
    model = WATFNet(cfg).to(args.device)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    print(f"Loaded checkpoint from epoch {ckpt['epoch']} -- "
          f"{len(missing)} missing keys, {len(unexpected)} unexpected keys")

    # lane-embed: auto-detect from the checkpoint's own saved config -- old
    # checkpoints (embedding_dim==0, e.g. pre-embed-best's reference-best) keep
    # using connected-components automatically, so the existing 48.9% F1
    # baseline stays byte-reproducible.
    import json as _json
    pp = _json.loads(args.pp) or None
    ens_model = None
    if pp and pp.get("ens_ckpt"):
        ck2 = torch.load(pp["ens_ckpt"], map_location="cpu", weights_only=False)
        ens_model = WATFNet(WATFNetConfig.from_dict(ck2["config"])).to(args.device).eval()
        ens_model.load_state_dict(ck2["model_state_dict"], strict=False)
        print(f"ensemble partner loaded: {pp['ens_ckpt']}")
    if pp:
        print(f"post-processing v2 ACTIVE: {pp}")
    use_embeddings = cfg.lane.embedding_dim > 0 and not args.force_connected_components
    cluster_bandwidth = args.cluster_bandwidth
    if use_embeddings and cluster_bandwidth is None:
        cluster_bandwidth = 1.5 * cfg.lane.embed_delta_v
    print(f"instance extraction: "
          f"{'EMBEDDING mean-shift (bandwidth=%.3f)' % cluster_bandwidth if use_embeddings else 'connected-components'}")

    gt_thickness = 3
    target_width_px = args.culane_line_width * (cfg.img_h / args.culane_native_height)
    kernel_size = max(1, round(target_width_px - gt_thickness + 1))
    if kernel_size % 2 == 0:
        kernel_size += 1

    val_ds = BDD100KDataset(root=args.data_root, split="val", img_h=cfg.img_h, img_w=cfg.img_w,
                             augment=False, max_samples=args.max_val_samples,
                             skip_samples=args.skip_val_samples)
    # shuffle MUST be False -- evaluate_culane_f1 tracks a running global_idx to
    # pair each batch item back to dataset.samples[idx] for its raw polylines.
    val_loader = build_dataloader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"Evaluating on {len(val_ds)} validation images "
          f"(dilation kernel={kernel_size}, target lane width={target_width_px:.1f}px, "
          f"IoU threshold={args.iou_thresh})...")

    if args.tta_flip:
        print("horizontal-flip TTA ACTIVE: each image also run mirrored, lane-mask "
              "probability averaged before thresholding (2x inference cost)")
    results = evaluate_culane_f1(model, val_ds, val_loader, args.device, kernel_size,
                                  gt_thickness, max_batches=None,
                                  use_embeddings=use_embeddings, cluster_bandwidth=cluster_bandwidth,
                                  tta_flip=args.tta_flip, workers=args.workers,
                                  split_gap=args.split_gap, split_min_pixels=args.split_min_pixels,
                                  merge_twin_gt=args.merge_twin_gt, ms_sizes=tuple(args.ms_sizes),
                                  lane_thresh=args.lane_thresh, curve_fit=args.curve_fit,
                                  curve_split=args.curve_split, pp=pp, ens_model=ens_model)
    print_f1_table(results)


if __name__ == "__main__":
    main()
