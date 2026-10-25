"""
Official TuSimple lane evaluation of a WATF-Net checkpoint: Accuracy / FP / FN exactly as the
TuSimple benchmark's LaneEval (tusimple-benchmark/evaluate/lane.py) computes them, plus the
count-based F1 that recent papers (e.g. CLRNet) also report.

Pipeline: inference on test_label.json (2,782 images) -> per-image lane instances via the same
embedding mean-shift + centerline trace as the CULane exporter
(analysis/export_culane_predictions.py::_instances_to_lanes) -> each lane sampled at that image's
h_samples rows (linear interpolation inside the lane's own y-range, -2 outside) -> LaneEval.

LaneEval rules reproduced (verified against the reference implementation): per GT lane, the
threshold is 20px / cos(angle of a linear fit x(y)); a prediction "matches" a GT lane when at
least 85% of the GT's h_samples rows are within threshold (-2 entries are mapped to -100 on both
sides, so a missing point only matches a missing point); per image accuracy = sum of each GT
lane's best accuracy / max(min(4, #GT), 1), dropping the worst lane when there are more than 4 GT
lanes; FN likewise forgives one miss when #GT > 4; an image with more than #GT + 2 predictions
scores accuracy 0, FP 0, FN 1. Reported numbers are means over images.

Usage:
    python analysis/eval_tusimple_official.py \\
        --checkpoint checkpoints/trial82_drivhead_on81/epoch1.pth \\
        --tusimple_root data/tusimple \\
        --output_json predictions/trial82_tusimple.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs import WATFNetConfig
from models.watfnet import WATFNet
from datasets.tusimple import TuSimpleDataset
from analysis.export_culane_predictions import _instances_to_lanes, _init_worker

TUSIMPLE_IM_W = 1280
TUSIMPLE_IM_H = 720
PIXEL_THRESH = 20
PT_THRESH = 0.85


def sample_at_rows(lane_pts: list, h_samples: list) -> list:
    """lane_pts: [(x, y)] in native pixels, sorted by y. Returns one x per h_sample, -2 where the
    row is outside the lane's own vertical extent (or the x falls outside the image)."""
    if len(lane_pts) < 2:
        return [-2] * len(h_samples)
    xs = np.array([p[0] for p in lane_pts])
    ys = np.array([p[1] for p in lane_pts])
    out = []
    for h in h_samples:
        if h < ys[0] or h > ys[-1]:
            out.append(-2)
            continue
        x = float(np.interp(h, ys, xs))
        out.append(x if 0 <= x < TUSIMPLE_IM_W else -2)
    return out


def _angle(xs: np.ndarray, ys: np.ndarray) -> float:
    valid = xs >= 0
    xs, ys = xs[valid], ys[valid]
    if len(xs) > 1:
        k = np.polyfit(ys, xs, 1)[0]  # same slope as LaneEval's LinearRegression on (y -> x)
        return float(np.arctan(k))
    return 0.0


def _line_accuracy(pred: np.ndarray, gt: np.ndarray, thresh: float) -> float:
    pred = np.where(pred >= 0, pred, -100.0)
    gt = np.where(gt >= 0, gt, -100.0)
    return float(np.sum(np.abs(pred - gt) < thresh)) / len(gt)


def lane_eval(pred: list, gt: list, y_samples: list):
    """One image. Returns (accuracy, fp_rate, fn_rate, n_matched, n_pred, n_gt)."""
    y = np.array(y_samples, dtype=np.float64)
    if len(gt) + 2 < len(pred):
        return 0.0, 0.0, 1.0, 0, len(pred), len(gt)
    threshs = [PIXEL_THRESH / np.cos(_angle(np.array(g, dtype=np.float64), y)) for g in gt]
    line_accs, fn, matched = [], 0.0, 0.0
    for g, t in zip(gt, threshs):
        accs = [_line_accuracy(np.array(p, dtype=np.float64), np.array(g, dtype=np.float64), t) for p in pred]
        best = max(accs) if accs else 0.0
        if best < PT_THRESH:
            fn += 1
        else:
            matched += 1
        line_accs.append(best)
    fp = len(pred) - matched
    if len(gt) > 4 and fn > 0:
        fn -= 1
    s = sum(line_accs)
    if len(gt) > 4:
        s -= min(line_accs)
    denom = max(min(4.0, len(gt)), 1.0)
    return (s / denom, fp / len(pred) if pred else 0.0, fn / denom,
            int(matched), len(pred), len(gt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tusimple_root", default="data/tusimple")
    ap.add_argument("--label_file", default="test_label.json")
    ap.add_argument("--output_json", default=None, help="Write per-image predictions in TuSimple submission format.")
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--img_size", type=int, default=None)
    ap.add_argument("--lane_thresh", type=float, default=0.5)
    ap.add_argument("--cluster_bandwidth", type=float, default=None)
    ap.add_argument("--min_points", type=int, default=2, help="Drop predicted lanes with fewer valid h_sample points.")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = WATFNetConfig.from_dict(ckpt["config"])
    if args.img_size:
        cfg.img_h = cfg.img_w = args.img_size
    model = WATFNet(cfg).to(args.device)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    print(f"Loaded {args.checkpoint} -- {len(missing)} missing, {len(unexpected)} unexpected keys")
    model.eval()

    use_embeddings = cfg.lane.embedding_dim > 0
    bandwidth = args.cluster_bandwidth if args.cluster_bandwidth is not None else 1.5 * cfg.lane.embed_delta_v

    ds = TuSimpleDataset(root=args.tusimple_root, label_files=[args.label_file], split="test",
                         img_h=cfg.img_h, img_w=cfg.img_w, augment=False, max_samples=args.max_samples)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    print(f"TuSimple '{args.label_file}': {len(ds)} images @ {cfg.img_h}x{cfg.img_w}, "
          f"{'embedding mean-shift bw=%.3f' % bandwidth if use_embeddings else 'connected components'}")
    sx, sy = TUSIMPLE_IM_W / cfg.img_w, TUSIMPLE_IM_H / cfg.img_h

    import concurrent.futures as cf
    import multiprocessing as mp
    pool = cf.ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                                  initializer=_init_worker)
    futures = {}
    idx = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc="TuSimple inference"):
            images = batch["image"].to(args.device)
            out = model(images)
            lane_pred = (out.lane_logits.sigmoid() > args.lane_thresh).squeeze(1).cpu().numpy().astype(np.uint8)
            emb = out.lane_embeddings.cpu().numpy() if use_embeddings else None
            for b in range(images.shape[0]):
                futures[pool.submit(_instances_to_lanes, lane_pred[b], emb[b] if use_embeddings else None,
                                    use_embeddings, bandwidth, idx, 0, 0, 0.0, sx, sy)] = idx
                idx += 1
    lanes_by_idx = {}
    for fut in tqdm(cf.as_completed(futures), total=len(futures), desc="clustering"):
        lanes_by_idx[futures[fut]] = fut.result()
    pool.shutdown()

    accs, fps, fns = [], [], []
    tp = n_pred = n_gt = 0
    submission = []
    for i, s in enumerate(ds.samples):
        h = s["h_samples"]
        pred = [sample_at_rows(l, h) for l in lanes_by_idx[i]]
        pred = [p for p in pred if sum(x >= 0 for x in p) >= args.min_points]
        a, fp, fn, m, npred, ngt = lane_eval(pred, s["lanes"], h)
        accs.append(a); fps.append(fp); fns.append(fn)
        # LaneEval lets one prediction match two near-duplicate GT lanes (so its FP can dip below
        # 0, kept as-is for the official numbers); the count-based F1 caps TP at #predictions
        tp += min(m, npred); n_pred += npred; n_gt += ngt
        submission.append({"raw_file": str(Path(s["img_path"]).relative_to(args.tusimple_root)),
                           "lanes": pred, "h_samples": h, "run_time": 0})

    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gt if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    print(f"\n== {args.checkpoint} on TuSimple {args.label_file} ({len(ds)} images)")
    print(f"  Accuracy {100 * np.mean(accs):.2f}  FP {100 * np.mean(fps):.2f}  FN {100 * np.mean(fns):.2f}  "
          f"F1 {100 * f1:.2f}  (P {100 * precision:.2f} / R {100 * recall:.2f})")
    if args.output_json:
        Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_json, "w") as f:
            for r in submission:
                f.write(json.dumps(r) + "\n")
        print(f"  wrote {args.output_json}")


if __name__ == "__main__":
    main()
