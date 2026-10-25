"""
Derives CULane-style scenario categories (crowded, no_line, curve, dazzle) from
BDD100K's own ground truth, so WATF-Net's stratified evaluation can be compared
against the user's per-category F1 target table even though BDD100K doesn't
natively label these scenarios the way CULane does.

Thresholds below are NOT guessed -- they were calibrated against the real
BDD100K val-split distribution via analysis/calibrate_categories.py (run
2026-09-19, full 10,000-image val set for object/lane counts and curvature,
a 2,000-image random sample for brightness/overexposure). Each threshold is
chosen near the p90 of its underlying distribution, so each derived category
flags roughly the top ~10% of images along that axis -- a deliberate, if
imperfect, attempt to keep prevalence in the same ballpark as CULane's own
category split rather than an arbitrary cutoff. Re-run the calibration script
and update these constants if the underlying data distribution changes
(e.g. after adding a new data source).

Two categories from the user's table (Shadow, Arrow) are NOT derivable at all
from BDD100K -- there is no shadow label and no road-painted-arrow annotation
anywhere in the dataset. Do not add heuristics for those here; report them as
explicitly unmeasurable rather than faking a number (see BRIEF.md).

Important caveat, stated honestly rather than glossed over: these are proxies,
not the same measurement CULane's human annotators made.
  - "no_line" here means "few/no lane polylines in BDD100K's OWN ground
    truth" -- it approximates CULane's "no line" scenario (faded/absent
    paint that a human still infers lanes for) but is not identical: some
    BDD100K images with <=1 polyline may simply not show much road at all,
    not necessarily an unmarked-but-driveable scene.
  - "curve" is a purely geometric measure of the ground-truth lane
    polylines' deviation from straight -- it will not catch a curving road
    that happens to have no annotated lanes (that case falls under no_line
    instead).
  - "dazzle" measures overexposed-pixel fraction (glare/sun-spot proxy), not
    a labeled glare event.
Samples with has_seg_labels=False (e.g. DAWN) have empty lane_polylines by
construction, which would trivially mark them "no_line=True, curve=False" for
a reason that has nothing to do with the actual scene (DAWN was never
lane-annotated at all) -- callers must exclude has_seg_labels=False samples
from the no_line/curve axes. In the current pipeline this never actually
comes up (validation always runs on pure BDD100K, DAWN is train-only), but
the exclusion is enforced defensively in evaluate.py regardless.
"""
from typing import List

import numpy as np

# --- calibrated thresholds (see module docstring) ---------------------------
CROWDED_OBJ_COUNT_THRESH = 31          # p90 of per-image detection-box count
NO_LINE_MAX_POLYLINES = 1              # <=1 lane polyline in ground truth (p10-ish)
CURVE_MAX_CURVATURE_THRESH = 0.31      # p90 of max per-image lane curvature ratio
DAZZLE_OVEREXPOSED_FRAC_THRESH = 0.036  # p90 of fraction of pixels >250/255
MIN_LINE_LEN_PX = 15.0                 # below this, curvature ratio is unstable/degenerate


def polyline_curvature(pts: np.ndarray) -> float:
    """Max perpendicular deviation from the straight line joining a polyline's
    endpoints, normalized by that line's length -- scale-independent, 0 =
    perfectly straight, larger = more curved. Must be computed in the SAME
    (original, pre-resize) pixel space the calibration script used -- BDD100K
    images get resized non-uniformly (1280x720 -> e.g. 518x518), which would
    distort this ratio if computed post-resize."""
    if len(pts) < 3:
        return 0.0
    p0, p1 = pts[0], pts[-1]
    line_vec = p1 - p0
    line_len = np.linalg.norm(line_vec)
    if line_len < MIN_LINE_LEN_PX:
        return 0.0
    line_unit = line_vec / line_len
    rel = pts - p0
    proj_len = rel @ line_unit
    perp = rel - np.outer(proj_len, line_unit)
    return float(np.linalg.norm(perp, axis=1).max() / line_len)


def derive_geometry_categories(boxes: np.ndarray, lane_polylines: List[np.ndarray]) -> dict:
    """boxes/lane_polylines must be in ORIGINAL (pre-resize) pixel coordinates."""
    crowded = len(boxes) >= CROWDED_OBJ_COUNT_THRESH
    no_line = len(lane_polylines) <= NO_LINE_MAX_POLYLINES
    max_curv = max((polyline_curvature(p) for p in lane_polylines), default=0.0)
    curve = max_curv >= CURVE_MAX_CURVATURE_THRESH
    return {"crowded": crowded, "no_line": no_line, "curve": curve}


def derive_dazzle(img_rgb: np.ndarray) -> bool:
    """img_rgb: HxWx3 uint8, RGB. Should be the ORIGINAL (pre-resize) image to
    match calibration, though the metric is fairly resize-insensitive since
    it's a coarse percentile-based fraction, not a fine spatial measurement."""
    gray = img_rgb.mean(axis=2)  # cheap RGB->intensity, matches cv2 closely enough for a threshold
    overexposed_frac = float((gray > 250).mean())
    return overexposed_frac >= DAZZLE_OVEREXPOSED_FRAC_THRESH
