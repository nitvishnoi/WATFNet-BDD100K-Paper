"""postproc-v2: ten inference-time techniques on top of the lane-multiscale recipe, each
aimed at a failure mode measured by analysis/diagnose_missed_lanes.py
(68% of misses = clustering merges, 16% partial masks, 16% mask misses; 21% of
false positives = hallucinations). Selected via a `pp` dict (CLI --pp JSON in
analysis/culane_style_lane_f1.py); an empty dict is never routed here.

Per-image (worker-side) techniques, applied in pipeline order:
  hyst_lo      (1) hysteresis threshold: keep p>lo regions connected to a p>thr seed
  horizon      (4) clip predicted lane pixels above the drivable-area top (margin px)
  vehicle_mask (5) drop lane pixels inside detected vehicle boxes (shrunk by 15%)
  pos_lambda   (6) mean-shift on [embedding, lambda * x/W] -- position-aware clustering
  fit_conf     (7) fit mean-shift only on pixels with p>fit_conf, assign the rest
  conf_min     (3) drop clusters whose mean probability is below conf_min
  extend_lo    (2) extend each lane along its fitted curve while p>extend_lo
Main-process techniques (in culane_style_lane_f1.py): emb_ms (8), gamma (9),
ens_ckpt (10).
"""
import cv2
import numpy as np
from sklearn.cluster import MeanShift

from analysis.culane_style_lane_f1 import _split_disjoint, MIN_COMPONENT_PIXELS

VEHICLE_CLASS_IDS = (1, 2, 8, 9)  # bus, car, train, truck in the BDD100K class list


def hysteresis(prob: np.ndarray, hi: float, lo: float) -> np.ndarray:
    weak = (prob > lo).astype(np.uint8)
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    if n <= 1:
        return np.zeros_like(weak)
    seeded = np.unique(lab[prob > hi])
    return np.isin(lab, seeded[seeded > 0]).astype(np.uint8)


def horizon_row(drivable: np.ndarray) -> int:
    rows = np.nonzero(drivable.any(axis=1))[0]
    return int(np.percentile(rows, 2)) if len(rows) else 0


def mask_boxes(fg: np.ndarray, boxes: np.ndarray, shrink: float = 0.15) -> np.ndarray:
    fg = fg.copy()
    h, w = fg.shape
    for x1, y1, x2, y2 in boxes:
        dx, dy = (x2 - x1) * shrink, (y2 - y1) * shrink
        a, b = int(max(0, x1 + dx)), int(min(w, x2 - dx))
        c, d = int(max(0, y1 + dy)), int(min(h, y2 - dy))
        if b > a and d > c:
            fg[c:d, a:b] = 0
    return fg


def cluster(fg, emb, prob, bandwidth, rng, pos_lambda=0.0, fit_conf=0.0, max_fit=1200):
    ys, xs = np.nonzero(fg)
    if len(ys) < MIN_COMPONENT_PIXELS:
        return [], ys, xs
    feats = emb[:, ys, xs].T
    if pos_lambda > 0:
        feats = np.concatenate([feats, pos_lambda * (xs[:, None] / fg.shape[1])], axis=1)
    pool = np.nonzero(prob[ys, xs] > fit_conf)[0] if fit_conf > 0 else np.arange(len(ys))
    if len(pool) < MIN_COMPONENT_PIXELS:
        pool = np.arange(len(ys))
    if len(pool) > max_fit:
        pool = rng.choice(pool, size=max_fit, replace=False)
    try:
        ms = MeanShift(bandwidth=bandwidth, bin_seeding=True, cluster_all=True, n_jobs=1).fit(feats[pool])
    except ValueError:
        ms = MeanShift(bandwidth=bandwidth, bin_seeding=False, cluster_all=True, n_jobs=1).fit(feats[pool])
    c = ms.cluster_centers_
    labels = ((feats[:, None, :] - c[None]) ** 2).sum(axis=2).argmin(axis=1)
    return labels, ys, xs


def extend_along_curve(mask, prob, lo, max_steps=200):
    ys, xs = np.nonzero(mask)
    if len(ys) < 30:
        return mask
    pts = np.column_stack([xs, ys]).astype(np.float64)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    ax, nr = vt[0], vt[1]
    t = (pts - c) @ ax
    if t.max() - t.min() < 30:
        return mask
    coef = np.polyfit(t, (pts - c) @ nr, 2)
    width = max(3, int(round(2 * np.median(np.abs((pts - c) @ nr - np.polyval(coef, t))) + 1)))
    h, w = mask.shape
    out = mask.copy()
    for start, step in ((t.max(), 1.0), (t.min(), -1.0)):
        path = []
        for k in range(1, max_steps):
            tt = start + step * k
            x, y = c + tt * ax + np.polyval(coef, tt) * nr
            xi, yi = int(round(x)), int(round(y))
            if not (0 <= xi < w and 0 <= yi < h) or prob[yi, xi] <= lo:
                break
            path.append((xi, yi))
        if len(path) >= 2:
            cv2.polylines(out, [np.array(path, np.int32).reshape(-1, 1, 2)], False, 1, width)
    return out


def instances_v2(prob, emb, pp, bandwidth, seed, split_gap=0, split_min_pixels=0,
                 drivable=None, boxes=None, thr=0.5):
    rng = np.random.default_rng(seed)
    fg = hysteresis(prob, thr, pp["hyst_lo"]) if pp.get("hyst_lo") else (prob > thr).astype(np.uint8)
    if pp.get("horizon") is not None and drivable is not None:
        fg[: max(0, horizon_row(drivable) - int(pp["horizon"]))] = 0
    if pp.get("vehicle_mask") and boxes is not None and len(boxes):
        fg = mask_boxes(fg, boxes)
    labels, ys, xs = cluster(fg, emb, prob, bandwidth, rng, pp.get("pos_lambda", 0.0), pp.get("fit_conf", 0.0))
    out = []
    h, w = fg.shape
    for lbl in np.unique(labels) if len(ys) else []:
        sel = labels == lbl
        if sel.sum() < MIN_COMPONENT_PIXELS:
            continue
        if pp.get("conf_min") and prob[ys[sel], xs[sel]].mean() < pp["conf_min"]:
            continue
        m = np.zeros((h, w), np.uint8)
        m[ys[sel], xs[sel]] = 1
        pieces = _split_disjoint(m, split_gap, max(MIN_COMPONENT_PIXELS, split_min_pixels)) if split_gap else [m]
        out.extend(pieces)
    if pp.get("curve_split"):
        from analysis.geometric_postprocess import split_by_curve_residual
        out = [p for m in out for p in split_by_curve_residual(m, max_width=pp["curve_split"], rng=rng)]
    if pp.get("extend_lo"):
        out = [extend_along_curve(m, prob, pp["extend_lo"]) for m in out]
    return out
