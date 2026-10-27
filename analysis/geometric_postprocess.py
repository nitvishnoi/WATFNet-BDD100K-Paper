"""Geometric post-processing for WATF-Net predictions -- techniques adapted
from a classical camera-perception pipeline (ground-plane drivable space,
curve+width lane models, segmentation-checked detections), kept in this
separate module so the main eval path (analysis/culane_style_lane_f1.py)
only calls in behind explicit flags.

What transfers to single-frame BDD100K and what doesn't:
  - Per-lane curve + width model fit (fit_lane_curve): YES, in image space.
    Each predicted instance is replaced by a quadratic fitted along its own
    principal axis and re-drawn at its estimated stroke width.
  - Detection filtering against segmentation (detection_drivable_support):
    PARTLY -- WATF-Net has a drivable-area mask, not full semantics.
  - Ground-plane fit / lanes in metres / obstacle distance: need per-pixel
    metric depth + intrinsics. BDD100K has neither; flat_ground_lane_metrics
    gives an approximate flat-ground estimate under an ASSUMED camera, for
    display only -- there is no metric ground truth to score it against.
  - Kalman lane tracking: needs video; BDD100K's eval is single frames.
"""
import cv2
import numpy as np


def fit_lane_curve(mask: np.ndarray, degree: int = 2, min_extent: int = 15,
                   width_percentile: float = 50.0) -> np.ndarray:
    """mask: HxW uint8 {0,1}, one predicted lane instance. Returns a new mask
    with the instance replaced by a smooth polynomial curve of the
    instance's own median stroke width. The curve is fit as offset = poly(t)
    along the pixels' principal axis (PCA), so near-horizontal and
    near-vertical lanes are both handled. Instances too short to fit a curve
    reliably (principal extent < min_extent px) are returned unchanged."""
    ys, xs = np.nonzero(mask)
    if len(ys) < 3 * (degree + 1):
        return mask
    pts = np.column_stack([xs, ys]).astype(np.float64)
    center = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
    axis, normal = vt[0], vt[1]
    t = (pts - center) @ axis
    off = (pts - center) @ normal
    if t.max() - t.min() < min_extent:
        return mask
    deg = degree if t.max() - t.min() >= 3 * min_extent else 1
    coef = np.polyfit(t, off, deg)
    resid = np.abs(off - np.polyval(coef, t))
    # "width model": stroke width from the perpendicular spread around the curve
    width = max(1, int(round(2 * np.percentile(resid, width_percentile) + 1)))

    ts = np.linspace(t.min(), t.max(), max(2, int(t.max() - t.min()) + 1))
    curve = center + np.outer(ts, axis) + np.outer(np.polyval(coef, ts), normal)
    out = np.zeros_like(mask)
    cv2.polylines(out, [curve.round().astype(np.int32).reshape(-1, 1, 2)], isClosed=False,
                  color=1, thickness=width)
    return out


def _curve_fit_points(pts: np.ndarray, degree: int):
    """Fit offset = poly(t) along the points' principal axis. Returns
    (residuals, center, axis, normal, coef, t)."""
    center = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - center, full_matrices=False)
    axis, normal = vt[0], vt[1]
    t = (pts - center) @ axis
    off = (pts - center) @ normal
    coef = np.polyfit(t, off, degree)
    return np.abs(off - np.polyval(coef, t)), center, axis, normal, coef, t


def split_by_curve_residual(mask: np.ndarray, max_width: float = 12.0, inlier_px: float = 4.0,
                            min_pixels: int = 200, iters: int = 30,
                            rng: np.random.Generator = None) -> list:
    """Curve+width model misfit as a merge detector. If one quadratic can't
    explain the instance (stroke width from residuals > max_width px), it
    likely holds two lanes that touch or converge (36% of remaining cluster
    errors are merges of DISTINCT lanes, culane-gt-view). RANSAC: repeatedly fit a
    curve to a random subset, take its inliers (< inlier_px), fit the
    remainder with a second curve; accept the best split only if both parts
    have >= min_pixels and are each thin (width <= max_width). Otherwise the
    instance is returned unchanged."""
    ys, xs = np.nonzero(mask)
    if len(ys) < 2 * min_pixels:
        return [mask]
    pts = np.column_stack([xs, ys]).astype(np.float64)
    resid, *_ = _curve_fit_points(pts, 2)
    if 2 * np.median(resid) + 1 <= max_width:
        return [mask]
    rng = rng or np.random.default_rng(0)
    best, best_score = None, -1
    k = min(len(pts), max(40, len(pts) // 10))
    for _ in range(iters):
        # seed from one LOCAL stretch (k nearest pixels to a random pixel) -- a
        # global random subset of a merged pair fits a curve between the lanes
        seed = pts[rng.integers(len(pts))]
        sub = pts[np.argsort(((pts - seed) ** 2).sum(axis=1))[:k]]
        try:
            _, c, a, nrm, coef, _ = _curve_fit_points(sub, 1)
            inl = np.abs((pts - c) @ nrm - np.polyval(coef, (pts - c) @ a)) < inlier_px
            if inl.sum() < 3 * 3:
                continue
            for _ in range(2):  # extend: refit a quadratic on the inliers
                _, c, a, nrm, coef, _ = _curve_fit_points(pts[inl], 2)
                inl = np.abs((pts - c) @ nrm - np.polyval(coef, (pts - c) @ a)) < inlier_px
        except (np.linalg.LinAlgError, ValueError):
            continue
        if inl.sum() < min_pixels or (~inl).sum() < min_pixels:
            continue
        r2, *_ = _curve_fit_points(pts[~inl], 2)
        thin = 2 * np.median(r2) + 1 <= max_width
        score = inl.sum() + (np.sum(r2 < inlier_px) if thin else 0)
        if thin and score > best_score:
            best, best_score = inl, score
    if best is None:
        return [mask]
    out = []
    for sel in (best, ~best):
        m = np.zeros_like(mask)
        m[ys[sel], xs[sel]] = 1
        out.append(m)
    return out


def detection_drivable_support(boxes: np.ndarray, drivable_mask: np.ndarray,
                               band_frac: float = 0.15, dilate_px: int = 15) -> np.ndarray:
    """boxes: [N, 4] x1,y1,x2,y2 in drivable_mask's pixel space. drivable_mask:
    HxW {0,1}. Returns per-box support in [0, 1]: the fraction of the box's
    bottom band (where a road vehicle touches the ground) lying on a slightly
    dilated drivable area. The 2D analogue of cross-checking boxes against
    semantic segmentation; meant to down-weight, not hard-reject (parked cars
    legitimately sit just off the drivable area)."""
    h, w = drivable_mask.shape
    road = cv2.dilate(drivable_mask.astype(np.uint8), np.ones((2 * dilate_px + 1,) * 2, np.uint8))
    support = np.zeros(len(boxes), dtype=np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1, x2 = int(max(0, x1)), int(min(w, x2))
        yb2 = int(min(h, y2))
        yb1 = int(max(0, yb2 - max(1, (y2 - y1) * band_frac)))
        if x2 <= x1 or yb2 <= yb1:
            continue
        support[i] = road[yb1:yb2, x1:x2].mean()
    return support


def flat_ground_lane_metrics(curve_pts_px: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                             cam_height_m: float) -> np.ndarray:
    """Flat-ground ray-plane intersection: image points (u, v) below the
    horizon -> ground-plane (X lateral, Z forward) in metres, for a level
    camera at cam_height_m. Intrinsics/height must be ASSUMED for BDD100K
    (not provided per image) -- outputs are approximate, display-only."""
    u, v = curve_pts_px[:, 0], curve_pts_px[:, 1]
    below = v > cy + 1e-3
    z = np.full(len(u), np.nan)
    x = np.full(len(u), np.nan)
    z[below] = fy * cam_height_m / (v[below] - cy)
    x[below] = (u[below] - cx) * z[below] / fx
    return np.column_stack([x, z])
