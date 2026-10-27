"""
Base class for WATF-Net perception datasets.

Follows the WAL-Former project's base/subclass split (datasets/base.py's
LaneDatasetBase there): the base class owns image IO, resizing, augmentation, and
target-tensor construction; a subclass only has to enumerate raw per-image
annotations. Everything about target construction below is new for WATF-Net's
three tasks (detection + lane + drivable-area) plus the weather/timeofday
condition labels -- none of WAL-Former's Bezier/row-anchor/polynomial lane
encoding carries over, since that was CULane-specific.

Unlike CULane's condition_map bug (labels only existed for the test split, so
train/val silently defaulted to "clear" for that project's entire history),
BDD100K provides real weather/timeofday attributes for every image in every
split -- _load_samples() is expected to surface those directly from the source
labels, not synthesize or default them.
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from datasets.category_derivation import derive_dazzle, derive_geometry_categories

WEATHER_CLASSES = ["clear", "partly cloudy", "overcast", "rainy", "snowy", "foggy", "undefined"]
TIMEOFDAY_CLASSES = ["daytime", "night", "dawn/dusk", "undefined"]
WEATHER_INDEX = {c: i for i, c in enumerate(WEATHER_CLASSES)}
TIMEOFDAY_INDEX = {c: i for i, c in enumerate(TIMEOFDAY_CLASSES)}

# lane-embed: BDD100K lane/* sub-categories excluded from the per-instance
# embedding-loss ground truth (datasets/base.py::_rasterize_lane_instance_mask)
# -- checked against real data (200 val labels): "crosswalk" objects average
# 2.38 poly2d points, short line-segment-shaped strokes like everything else
# here, not visually distinct once rasterized, but excluded anyway because the
# CULane-derived target table this project tracks has no pedestrian-crossing
# category at all. "road curb" deliberately STAYS included (~20% of instances,
# geometrically a thin curve exactly like a real lane line, and one of the most
# common "line immediately adjacent to a real lane" hard case) -- excluding it
# would leave curb pixels (still part of the unchanged binary lane_mask)
# unsupervised for the embedding branch, contaminating mean-shift clustering
# at inference. This never touches _rasterize_lane_mask's own scope/output.
DEFAULT_LANE_INSTANCE_EXCLUDE_CATEGORIES = frozenset({"crosswalk"})


class PerceptionDatasetBase(Dataset):
    """
    Abstract base for WATF-Net perception datasets.

    Subclasses must implement:
        _load_samples() -> List[dict], each with keys:
            'img_path'   : str
            'boxes'      : List[List[float]]   each [x1,y1,x2,y2] in ORIGINAL pixel coords
            'box_labels' : List[int]           class index per box, into class_names
            'lane_polylines'    : List[np.ndarray[N,2]]  pixel (x,y), any lane sub-type pooled
            'drivable_polygons' : List[Tuple[str, np.ndarray[N,2]]]  ("drivable"|"alternative", pts)
            'weather'    : str  (one of WEATHER_CLASSES)
            'timeofday'  : str  (one of TIMEOFDAY_CLASSES)
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        img_h: int = 512,
        img_w: int = 512,
        augment: bool = False,
        lane_line_thickness: int = 3,
        flare_compositor=None,
        flare_always: bool = False,
        flare_night_only: bool = False,
        lane_instance_exclude_categories=DEFAULT_LANE_INSTANCE_EXCLUDE_CATEGORIES,
        merge_twin_instances: bool = False,
        drivable_map_root: Optional[str] = None,
    ):
        self.root = Path(root)
        self.split = split
        self.img_h = img_h
        self.img_w = img_w
        self.augment = augment
        self.lane_line_thickness = lane_line_thickness
        self.lane_instance_exclude_categories = lane_instance_exclude_categories
        self.merge_twin_instances = merge_twin_instances
        # drivmap-896: BDD100K's OFFICIAL drivable maps (<root>/<name>_drivable_id.png,
        # 0 bg / 1 direct / 2 alternative). Our poly2d rasterization draws Bezier 'C'
        # control points as straight corners and agrees with the official maps at
        # only 95.0% binary IoU (direct 93.8%) on 300 val images -- an error larger
        # than the gap to the published leaders, who train and evaluate on these
        # maps. None = original polygon rasterization.
        self.drivable_map_root = drivable_map_root
        # flare-night: flare-flat's flat per-image flare probability applied
        # uniformly across ALL conditions, including daytime scenes where
        # real lens flare is physically rare -- diluting whatever signal a
        # night-targeted version might give. When True, maybe_apply() below
        # is only ever reached for samples whose own `timeofday` is "night",
        # same per-image probability as before but now only spent where the
        # premise actually applies.
        self.flare_night_only = flare_night_only
        # flare_always: unconditionally composite a flare onto EVERY sample,
        # regardless of split/augment -- distinct from the training-time
        # flare_compositor.maybe_apply() path below (probabilistic, train-only).
        # Built for analysis/eval_glare_condition.py: a dedicated "how does
        # this checkpoint do when every image has real glare" eval axis,
        # not a training augmentation.
        self.flare_always = flare_always
        self.flare_compositor = flare_compositor  # utils.flare_augmentation.FlareCompositor, optional
        self.samples: List[dict] = self._load_samples()

        if len(self.samples) == 0:
            raise FileNotFoundError(
                f"[{self.__class__.__name__}] No samples found under {root}. "
                "Check the dataset path and split name."
            )

    def _load_samples(self) -> List[dict]:
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.samples)

    def _read_image(self, path: str) -> np.ndarray:
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f"Image not found: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _resize(
        self, img: np.ndarray, boxes: np.ndarray, polylines: List[np.ndarray],
        drivable_polys: List[Tuple[str, np.ndarray]],
    ):
        H_orig, W_orig = img.shape[:2]
        img = cv2.resize(img, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)
        sx, sy = self.img_w / W_orig, self.img_h / H_orig

        if len(boxes) > 0:
            boxes = boxes.copy()
            boxes[:, [0, 2]] *= sx
            boxes[:, [1, 3]] *= sy

        polylines = [np.column_stack([p[:, 0] * sx, p[:, 1] * sy]) for p in polylines]
        drivable_polys = [(cat, np.column_stack([p[:, 0] * sx, p[:, 1] * sy]))
                           for cat, p in drivable_polys]
        return img, boxes, polylines, drivable_polys

    def _augment_flip(
        self, img: np.ndarray, boxes: np.ndarray, polylines: List[np.ndarray],
        drivable_polys: List[Tuple[str, np.ndarray]],
    ):
        """Horizontal flip only, matching WAL-Former's established (deliberately
        simple) baseline augmentation -- a fuller photometric+geometric pipeline
        is real follow-up work, not needed to validate V1's pipeline."""
        if np.random.random() < 0.5:
            img = np.fliplr(img).copy()
            W = img.shape[1]
            if len(boxes) > 0:
                boxes = boxes.copy()
                x1 = W - 1 - boxes[:, 2]
                x2 = W - 1 - boxes[:, 0]
                boxes[:, 0], boxes[:, 2] = x1, x2
            polylines = [np.column_stack([W - 1 - p[:, 0], p[:, 1]]) for p in polylines]
            drivable_polys = [(cat, np.column_stack([W - 1 - p[:, 0], p[:, 1]]))
                               for cat, p in drivable_polys]
        return img, boxes, polylines, drivable_polys

    def _rasterize_lane_mask(self, polylines: List[np.ndarray]) -> np.ndarray:
        mask = np.zeros((self.img_h, self.img_w), dtype=np.uint8)
        for pts in polylines:
            if len(pts) < 2:
                continue
            pts_i = pts.round().astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(mask, [pts_i], isClosed=False, color=1,
                          thickness=self.lane_line_thickness)
        return mask

    def _rasterize_lane_instance_mask(self, polylines: List[np.ndarray],
                                       categories: Optional[List[str]] = None) -> np.ndarray:
        """lane-embed: sibling to _rasterize_lane_mask, but each polyline gets a
        UNIQUE instance id (1..C) instead of a shared binary value -- ground
        truth for LaneSegHead's optional embedding branch
        (models/heads/lane_head.py::DiscriminativeEmbeddingLoss). Additive-only:
        never affects _rasterize_lane_mask's own output/scope.

        categories: optional, same order/length as polylines (BDD100K's own
        lane/* sub-type per object). A polyline whose category is in
        self.lane_instance_exclude_categories is skipped for THIS mask only --
        it still counts toward the merged lane_mask, unaffected. categories=None
        (e.g. a future dataset with no per-object category info) disables
        filtering entirely -- every polyline becomes its own instance, the
        safe/conservative fallback.

        Same-pixel overlap between two instances: unlike _rasterize_lane_mask
        (where last-wins is harmless, same value either way), here last-wins
        changes which instance id a pixel gets -- resolved by drawing in the
        fixed order polylines were loaded (BDD100K's own object order), for
        determinism. uint8 capacity (ids 1-255) comfortably covers the observed
        max (~15-17/image); asserted rather than silently wrapped."""
        mask = np.zeros((self.img_h, self.img_w), dtype=np.uint8)
        kept = [pts for i, pts in enumerate(polylines) if len(pts) >= 2
                and not (categories is not None and categories[i] in self.lane_instance_exclude_categories)]
        ids = list(range(1, len(kept) + 1))
        if self.merge_twin_instances and len(kept) > 1:
            ids = self._twin_group_ids(kept)
        assert max(ids, default=0) <= 255, "more than 255 lane instances in one image -- uint8 capacity exceeded"
        for pts, inst_id in zip(kept, ids):
            pts_i = pts.round().astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(mask, [pts_i], isClosed=False, color=int(inst_id),
                          thickness=self.lane_line_thickness)
        return mask

    def _twin_group_ids(self, polylines: List[np.ndarray]) -> List[int]:
        """lane-twins: BDD100K often traces one painted marking as two parallel
        polylines (both edges / both lines of a double line) -- 57.6% of GT lanes
        have such a "twin", a median 3.7px apart at 518 (culane-gt-view). As separate
        instances they ask the discriminative loss to pull apart embeddings the
        model physically can't resolve. Group polylines whose CULane-width-dilated
        masks overlap at IoU>=0.5 (exactly the eval's own twin rule) under one
        instance id. Only the embedding targets change; lane_mask is untouched."""
        k = max(1, round(30.0 * self.img_h / 590 - self.lane_line_thickness + 1))
        k += (k % 2 == 0)
        kernel = np.ones((k, k), np.uint8)
        dil = []
        for pts in polylines:
            m = np.zeros((self.img_h, self.img_w), dtype=np.uint8)
            cv2.polylines(m, [pts.round().astype(np.int32).reshape(-1, 1, 2)], isClosed=False, color=1,
                          thickness=self.lane_line_thickness)
            dil.append(cv2.dilate(m, kernel).astype(bool))
        parent = list(range(len(polylines)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        for a in range(len(polylines)):
            for c in range(a + 1, len(polylines)):
                inter = np.logical_and(dil[a], dil[c]).sum()
                if inter and inter / max(np.logical_or(dil[a], dil[c]).sum(), 1) >= 0.5:
                    parent[find(a)] = find(c)
        roots = {}
        return [roots.setdefault(find(a), len(roots) + 1) for a in range(len(polylines))]

    def _rasterize_drivable_mask(self, drivable_polys: List[Tuple[str, np.ndarray]]) -> np.ndarray:
        """background=0, direct=1 (area/drivable), alternative=2 (area/alternative) --
        matches BDD100K's own official 3-class drivable-area protocol. Draws
        'drivable' after 'alternative' so overlapping polygons prefer the
        primary/direct class, which is the more safety-relevant label."""
        mask = np.zeros((self.img_h, self.img_w), dtype=np.uint8)
        for cat, pts in drivable_polys:
            if cat != "alternative" or len(pts) < 3:
                continue
            cv2.fillPoly(mask, [pts.round().astype(np.int32)], color=2)
        for cat, pts in drivable_polys:
            if cat != "drivable" or len(pts) < 3:
                continue
            cv2.fillPoly(mask, [pts.round().astype(np.int32)], color=1)
        return mask

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        img = self._read_image(sample["img_path"])
        boxes = np.array(sample["boxes"], dtype=np.float32).reshape(-1, 4)
        box_labels = np.array(sample["box_labels"], dtype=np.int64)
        polylines = [np.asarray(p, dtype=np.float32) for p in sample["lane_polylines"]]
        drivable_polys = [(cat, np.asarray(p, dtype=np.float32))
                           for cat, p in sample["drivable_polygons"]]

        # Derived CULane-style category flags -- MUST be computed here, before
        # _resize, since resize is non-uniform (aspect ratio changes) and would
        # distort curvature/overexposure measurements calibrated on original
        # pixel space (see datasets/category_derivation.py).
        geo_cats = derive_geometry_categories(boxes, polylines)
        dazzle = derive_dazzle(img)

        img, boxes, polylines, drivable_polys = self._resize(img, boxes, polylines, drivable_polys)
        official_drivable = None
        if self.drivable_map_root is not None:
            f = Path(self.drivable_map_root) / f"{Path(sample['img_path']).stem}_drivable_id.png"
            m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) if f.exists() else None
            if m is not None:
                official_drivable = cv2.resize(m, (self.img_w, self.img_h), interpolation=cv2.INTER_NEAREST)
        if self.augment and self.split == "train":
            img_before_flip = img
            img, boxes, polylines, drivable_polys = self._augment_flip(
                img, boxes, polylines, drivable_polys
            )
            # _augment_flip returns a NEW array only when it flips
            if official_drivable is not None and img is not img_before_flip:
                official_drivable = np.ascontiguousarray(official_drivable[:, ::-1])
            if self.flare_compositor is not None:
                if not self.flare_night_only or sample["timeofday"] == "night":
                    img = self.flare_compositor.maybe_apply(img)
        if self.flare_always and self.flare_compositor is not None:
            img = self.flare_compositor.apply(img)

        img_f32 = img.astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(img_f32).permute(2, 0, 1).contiguous()

        lane_mask = self._rasterize_lane_mask(polylines)
        lane_instance_mask = self._rasterize_lane_instance_mask(
            polylines, categories=sample.get("lane_categories")
        )
        drivable_mask = (official_drivable if official_drivable is not None
                         else self._rasterize_drivable_mask(drivable_polys))

        weather_idx = WEATHER_INDEX.get(sample["weather"], WEATHER_INDEX["undefined"])
        timeofday_idx = TIMEOFDAY_INDEX.get(sample["timeofday"], TIMEOFDAY_INDEX["undefined"])

        return {
            "image": image_tensor,
            "boxes": torch.from_numpy(boxes).float(),          # [M, 4], VARIABLE length
            "box_labels": torch.from_numpy(box_labels).long(),  # [M],   VARIABLE length
            "lane_mask": torch.from_numpy(lane_mask).long(),    # [H, W]
            # lane-embed: 0=background, 1..C=instance id -- ground truth for
            # LaneSegHead's optional embedding branch. Always populated (even
            # when embedding_dim==0 and nothing reads it) -- same convention
            # as every other always-present condition/category field below.
            "lane_instance_mask": torch.from_numpy(lane_instance_mask).long(),  # [H, W]
            "drivable_mask": torch.from_numpy(drivable_mask).long(),  # [H, W]
            "weather_label": torch.tensor(weather_idx, dtype=torch.long),
            "timeofday_label": torch.tensor(timeofday_idx, dtype=torch.long),
            # False for datasets with no real lane/drivable-area annotations (e.g.
            # DAWN, detection-only) -- an all-zero mask from an unlabeled image would
            # otherwise silently teach the model "no lane/drivable area here", which
            # is false, not just missing. compute_loss excludes such samples from the
            # lane/drivable loss terms entirely rather than training against a wrong
            # empty mask.
            "has_seg_labels": torch.tensor(sample.get("has_seg_labels", True), dtype=torch.bool),
            # culane-mix: has_seg_labels above now specifically means "has LANE
            # labels" -- these two are the analogous flags for the other two
            # tasks, split out because CULane is the first dataset with real
            # lane labels but NO drivable-area or detection annotations (the
            # inverse of DAWN, which has neither). Same rationale as
            # has_seg_labels: an all-zero/empty target from an unlabeled image
            # is false, not just missing, so compute_loss excludes these
            # samples from the corresponding loss term entirely.
            "has_drivable_labels": torch.tensor(sample.get("has_drivable_labels", True), dtype=torch.bool),
            "has_det_labels": torch.tensor(sample.get("has_det_labels", True), dtype=torch.bool),
            # Derived CULane-style scenario flags (see datasets/category_derivation.py
            # for thresholds/calibration and important caveats). no_line/curve are only
            # meaningful when has_seg_labels is True -- see that module's docstring.
            "crowded": torch.tensor(geo_cats["crowded"], dtype=torch.bool),
            "no_line": torch.tensor(geo_cats["no_line"], dtype=torch.bool),
            "curve": torch.tensor(geo_cats["curve"], dtype=torch.bool),
            "dazzle": torch.tensor(dazzle, dtype=torch.bool),
            "img_path": sample["img_path"],  # non-tensor, filtered by collate/training code
        }


def perception_collate_fn(batch: List[Dict]) -> Dict:
    """Stacks fixed-shape fields normally; keeps variable-length detection targets
    (boxes/box_labels) as a per-image list, matching what torchvision detection
    models expect for `targets` (List[Dict[str, Tensor]]) rather than forcing them
    into a single stacked tensor."""
    out = {
        "image": torch.stack([b["image"] for b in batch]),
        "lane_mask": torch.stack([b["lane_mask"] for b in batch]),
        "lane_instance_mask": torch.stack([b["lane_instance_mask"] for b in batch]),
        "drivable_mask": torch.stack([b["drivable_mask"] for b in batch]),
        "weather_label": torch.stack([b["weather_label"] for b in batch]),
        "timeofday_label": torch.stack([b["timeofday_label"] for b in batch]),
        "has_seg_labels": torch.stack([b["has_seg_labels"] for b in batch]),
        "has_drivable_labels": torch.stack([b["has_drivable_labels"] for b in batch]),
        "has_det_labels": torch.stack([b["has_det_labels"] for b in batch]),
        "crowded": torch.stack([b["crowded"] for b in batch]),
        "no_line": torch.stack([b["no_line"] for b in batch]),
        "curve": torch.stack([b["curve"] for b in batch]),
        "dazzle": torch.stack([b["dazzle"] for b in batch]),
        "boxes": [b["boxes"] for b in batch],
        "box_labels": [b["box_labels"] for b in batch],
        "img_path": [b["img_path"] for b in batch],
    }
    return out


def build_dataloader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int = 4,
                      collate_fn=None, sampler=None):
    if sampler is not None:
        shuffle = False  # DataLoader forbids passing both
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
        num_workers=num_workers, collate_fn=collate_fn or perception_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
