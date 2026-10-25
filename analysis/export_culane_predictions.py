"""
Trial 31, Track B: export WATF-Net's own lane predictions in CULane's native
submission format, so they can be scored by the REAL official CULane
evaluator (vendored from XingangPan/SCNN, already compiled at
third_party/culane_evaluator/evaluate)
-- this project's first genuine, apples-to-apples comparison against the
CULane-derived target table, instead of the BDD100K-proxy metric
(analysis/culane_style_lane_f1.py) every prior trial has used.

WATF-Net is a segmentation + instance-embedding model (LaneSegHead + mean-shift
clustering), not CULane's own typical row-anchor/curve-parametric heads (UFLD/
CondLaneNet/CLRNet) -- there's no dedicated "emit ordered lane points" output.
This script bridges that gap: reuse predicted_instances_embedding's mean-shift
clustering (analysis/culane_style_lane_f1.py) to get per-image clustered
instance masks, then for each cluster extract an ordered centerline point list
(one point per occupied mask row -- the mean x of that row's cluster pixels),
rescale from WATF-Net's own processing resolution back to CULane's native
1640x590, and write "<rel_path>.lines.txt" mirroring CULane's own directory
structure -- the exact format XingangPan/SCNN's evaluate.cpp expects on both
the annotation (-a) and detection (-d) sides (verified directly against its
source: same whitespace-separated "x1 y1 x2 y2 ..." format, same relative-path
join logic).

Usage:
    python analysis/export_culane_predictions.py \\
        --checkpoint checkpoints/trial31_culane/best_model.pth \\
        --culane_root data/culane \\
        --cluster_bandwidth 1.25 \\
        --output_dir predictions/trial31_culane
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import WATFNetConfig
from models.watfnet import WATFNet
from datasets.culane import CULaneDataset
from datasets.base import build_dataloader
from analysis.culane_style_lane_f1 import predicted_instances_embedding, predicted_instances

CULANE_IM_W = 1640
CULANE_IM_H = 590


def mask_to_ordered_points(mask: np.ndarray) -> list:
    """One (x, y) point per occupied row -- mean x of that row's foreground
    pixels -- sorted by y. A simple, defensible centerline extraction: the
    official evaluator itself just re-rasterizes these points into a 30px-wide
    band and does IoU matching, so it doesn't need sub-pixel curve fidelity,
    just a reasonable trace of the cluster's own shape."""
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return []
    pts = []
    for y in np.unique(ys):
        pts.append((float(xs[ys == y].mean()), float(y)))
    pts.sort(key=lambda p: p[1])
    return pts


def write_lines_file(path: Path, lanes_native: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for lane in lanes_native:
            if len(lane) < 2:
                continue
            coords = []
            for x, y in lane:
                x = min(max(x, 0.0), CULANE_IM_W - 1)
                y = min(max(y, 0.0), CULANE_IM_H - 1)
                coords.append(f"{x:.2f} {y:.2f}")
            f.write(" ".join(coords) + "\n")


def _init_worker():
    torch.set_num_threads(1)


def _instances_to_lanes(pred_np, emb_np, use_embeddings, cluster_bandwidth, seed, split_gap,
                        split_min_pixels, curve_split, sx, sy):
    """Per-image CPU work (clustering + post-processing + centerline trace),
    picklable for the worker pool. Returns lanes in CULane's native 1640x590."""
    if use_embeddings:
        instances = predicted_instances_embedding(pred_np, emb_np, bandwidth=cluster_bandwidth,
                                                  rng=np.random.default_rng(seed), n_jobs=1,
                                                  split_gap=split_gap, split_min_pixels=split_min_pixels)
    else:
        instances = predicted_instances(pred_np)
    if curve_split > 0:
        from analysis.geometric_postprocess import split_by_curve_residual
        rng = np.random.default_rng(seed)
        instances = [p for m in instances for p in split_by_curve_residual(m, max_width=curve_split, rng=rng)]
    return [[(x * sx, y * sy) for x, y in mask_to_ordered_points(m)] for m in instances]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--culane_root", required=True)
    ap.add_argument("--split", default="test", help="CULane list file to run inference on (test.txt by default)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--cluster_bandwidth", type=float, default=None,
                     help="Mean-shift bandwidth -- pass the value found by a fresh bandwidth "
                          "sweep on this exact checkpoint (analysis/culane_style_lane_f1.py), "
                          "never assumed to transfer from a different checkpoint.")
    ap.add_argument("--force_connected_components", action="store_true")
    ap.add_argument("--img_size", type=int, default=None, help="Override input resolution (divisible by 14).")
    ap.add_argument("--ms_sizes", type=int, nargs="*", default=[],
                     help="Extra input sizes whose lane probabilities are averaged with the main pass.")
    ap.add_argument("--split_gap", type=int, default=0)
    ap.add_argument("--split_min_pixels", type=int, default=0)
    ap.add_argument("--curve_split", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=24, help="Parallel CPU workers for clustering.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = WATFNetConfig.from_dict(ckpt["config"])
    if args.img_size:
        cfg.img_h = cfg.img_w = args.img_size
    model = WATFNet(cfg).to(args.device)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    print(f"Loaded checkpoint from epoch {ckpt['epoch']} -- {len(missing)} missing, {len(unexpected)} unexpected keys")
    model.eval()

    use_embeddings = cfg.lane.embedding_dim > 0 and not args.force_connected_components
    cluster_bandwidth = args.cluster_bandwidth
    if use_embeddings and cluster_bandwidth is None:
        cluster_bandwidth = 1.5 * cfg.lane.embed_delta_v
    print(f"instance extraction: {'EMBEDDING mean-shift (bandwidth=%.3f)' % cluster_bandwidth if use_embeddings else 'connected-components'}")

    ds = CULaneDataset(root=args.culane_root, split=args.split, img_h=cfg.img_h, img_w=cfg.img_w,
                        augment=False, max_samples=args.max_samples)
    loader = build_dataloader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    print(f"running inference on {len(ds)} CULane '{args.split}' images -> {args.output_dir}")

    culane_root = Path(args.culane_root)
    output_dir = Path(args.output_dir)
    sx, sy = CULANE_IM_W / cfg.img_w, CULANE_IM_H / cfg.img_h

    import concurrent.futures as cf
    import multiprocessing as mp
    import torch.nn.functional as F
    pool = cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                                  initializer=_init_worker)
    pending = {}
    global_idx = 0
    n_written = 0

    def flush(done):
        nonlocal n_written
        for fut in done:
            write_lines_file(pending.pop(fut), fut.result())
            n_written += 1

    with torch.no_grad():
        for batch in tqdm(loader, desc="Exporting CULane predictions"):
            images = batch["image"].to(args.device)
            output = model(images)
            prob = output.lane_logits.sigmoid()
            if args.ms_sizes:
                probs = [prob]
                for sz in args.ms_sizes:
                    o = model(F.interpolate(images, size=(sz, sz), mode="bilinear", align_corners=False))
                    probs.append(F.interpolate(o.lane_logits.sigmoid(), size=prob.shape[-2:],
                                               mode="bilinear", align_corners=False))
                prob = torch.stack(probs).mean(0)
            lane_pred = (prob > 0.5).squeeze(1).cpu().numpy().astype(np.uint8)
            emb = output.lane_embeddings.cpu().numpy() if use_embeddings else None

            for b in range(images.shape[0]):
                idx = global_idx + b
                img_path = Path(ds.samples[idx]["img_path"])
                out_path = output_dir / img_path.relative_to(culane_root).with_suffix(".lines.txt")
                fut = pool.submit(_instances_to_lanes, lane_pred[b], emb[b] if use_embeddings else None,
                                  use_embeddings, cluster_bandwidth, idx, args.split_gap,
                                  args.split_min_pixels, args.curve_split, sx, sy)
                pending[fut] = out_path
                while len(pending) >= 4 * args.workers:
                    done, _ = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                    flush(done)
            global_idx += images.shape[0]
    flush(list(cf.as_completed(list(pending))))
    pool.shutdown()

    print(f"wrote {n_written} prediction files under {output_dir}")


if __name__ == "__main__":
    main()
