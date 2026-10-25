"""
TuSimple lane-detection dataset loader for WATF-Net's stage-3 lane fine-tune
-- see TRIAL_LOG.md / BRIEF.md for the reasoning (targets `no_line`/`curve`
specifically, the two categories every other lever has failed to move).

Reads from the user's existing local copy (already used for the paused
WAL-Former project) rather than re-downloading -- TuSimple's original
hosting is dead (verified: the canonical S3 URL 404s) and the only current
mirror requires a Kaggle login this agent doesn't have. Read-only access to
the local dataset copy -- that project stays untouched per
BRIEF.md's standing rule; this loader only reads its data files.

Standard TuSimple format (verified directly against the real files, not
assumed): each line of label_data_*.json / test_label.json is one JSON
object `{"raw_file": "clips/{date}/{clip}/20.jpg", "h_samples": [y, ...],
"lanes": [[x or -2 per h_sample], ...]}` -- x=-2 means "no lane point at
this row for this lane". h_samples varies in length/start between files
(48 rows from y=240 in one, 56 rows from y=160 in others) -- read per-sample,
never hardcoded. Images are natively 1280x720, the SAME aspect ratio as
BDD100K's own 1280x720 -- unlike KITTI, no aspect-ratio distortion concern.

Deliberately NOT a PerceptionDatasetBase subclass, same reasoning as
datasets/kitti_depth.py: TuSimple has no boxes/drivable-area/weather/
timeofday, and has_seg_labels-style multi-task masking is only needed inside
WATFNet's own shared training loop -- train_tusimple_finetune.py never calls
detection_head/drivable_head's loss at all, so there's nothing to mask.
"""
import json
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

DEFAULT_TRAIN_LABEL_FILES = ["label_data_0313.json", "label_data_0531.json", "label_data_0601.json"]
DEFAULT_VAL_LABEL_FILES = ["test_label.json"]


class TuSimpleDataset(Dataset):
    def __init__(self, root: str, label_files: Optional[List[str]] = None, split: str = "train",
                 img_h: int = 518, img_w: int = 518, augment: bool = False,
                 lane_line_thickness: int = 3, max_samples: Optional[int] = None):
        self.root = Path(root)
        self.split = split
        self.img_h, self.img_w = img_h, img_w
        self.augment = augment
        self.lane_line_thickness = lane_line_thickness

        if label_files is None:
            label_files = DEFAULT_TRAIN_LABEL_FILES if split == "train" else DEFAULT_VAL_LABEL_FILES

        self.samples = []
        for lf in label_files:
            path = self.root / lf
            if not path.exists():
                raise FileNotFoundError(f"{path} not found -- expected TuSimple's label_data_*.json "
                                         f"under {self.root}")
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    d = json.loads(line)
                    self.samples.append({
                        "img_path": self.root / d["raw_file"],
                        "lanes": d["lanes"],
                        "h_samples": d["h_samples"],
                    })
                    if max_samples is not None and len(self.samples) >= max_samples:
                        return

    def __len__(self) -> int:
        return len(self.samples)

    def _rasterize_lane_mask(self, lanes, h_samples, H: int, W: int) -> np.ndarray:
        """Draws each lane as a thin polyline through its valid (x != -2)
        points, matching datasets/base.py's PerceptionDatasetBase's own
        lane_line_thickness convention (default 3px) for consistency with
        how WATF-Net's BDD100K masks are rasterized."""
        mask = np.zeros((H, W), dtype=np.uint8)
        for lane_xs in lanes:
            pts = [(x, y) for x, y in zip(lane_xs, h_samples) if x >= 0]
            if len(pts) < 2:
                continue
            pts_arr = np.array(pts, dtype=np.int32)
            cv2.polylines(mask, [pts_arr], isClosed=False, color=1,
                           thickness=self.lane_line_thickness)
        return mask

    def __getitem__(self, idx: int) -> dict:
        sample = self.samples[idx]
        img_bgr = cv2.imread(str(sample["img_path"]))
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        H_orig, W_orig = img.shape[:2]

        lane_mask_orig = self._rasterize_lane_mask(sample["lanes"], sample["h_samples"], H_orig, W_orig)

        img_resized = cv2.resize(img, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)
        # Nearest-neighbor for the mask -- it's a small binary raster, not a
        # continuous signal; bilinear would blur 0/1 edges into fractional
        # values that need re-thresholding for no real benefit here (images
        # are already the same 1280x720 aspect as BDD100K, so this resize is
        # a mild uniform scale, not the aggressive KITTI-style stretch).
        mask_resized = cv2.resize(lane_mask_orig, (self.img_w, self.img_h), interpolation=cv2.INTER_NEAREST)

        if self.augment and self.split == "train" and np.random.random() < 0.5:
            img_resized = np.ascontiguousarray(img_resized[:, ::-1, :])
            mask_resized = np.ascontiguousarray(mask_resized[:, ::-1])

        img_f32 = img_resized.astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(img_f32).permute(2, 0, 1).contiguous()

        return {
            "image": image_tensor,
            "lane_mask": torch.from_numpy(mask_resized.astype(np.int64)),
        }


from datasets.base import PerceptionDatasetBase  # noqa: E402  (joint-training class below only)


class TuSimpleJointDataset(PerceptionDatasetBase):
    """Lane-only TuSimple as a PerceptionDatasetBase constituent, for mixing into WATF-Net's shared
    multi-task training (train.py --tusimple_root), the same way datasets/culane.py does it: each
    TuSimple lane (its valid x != -2 points at the h_samples rows) becomes one polyline, so the base
    class rasterizes lane_mask / lane_instance_mask exactly as for BDD100K and CULane. No detection
    or drivable-area labels (has_det_labels = has_drivable_labels = False); weather/timeofday
    "undefined", never guessed. TuSimpleDataset above stays the stage-3 fine-tune loader."""

    def __init__(self, root: str, split: str = "train", label_files: Optional[List[str]] = None,
                 max_samples: Optional[int] = None, **kwargs):
        if label_files is None:
            label_files = DEFAULT_TRAIN_LABEL_FILES if split == "train" else DEFAULT_VAL_LABEL_FILES
        self.label_files = label_files
        self.max_samples = max_samples
        super().__init__(root=root, split=split, **kwargs)

    def _load_samples(self) -> List[dict]:
        samples = []
        for lf in self.label_files:
            path = self.root / lf
            if not path.exists():
                raise FileNotFoundError(f"{path} not found -- expected TuSimple label JSON under {self.root}")
            for line in open(path):
                if not line.strip():
                    continue
                d = json.loads(line)
                polylines = []
                for lane_xs in d["lanes"]:
                    pts = [(x, y) for x, y in zip(lane_xs, d["h_samples"]) if x >= 0]
                    if len(pts) >= 2:
                        polylines.append(np.array(pts, dtype=np.float32))
                samples.append({
                    "img_path": str(self.root / d["raw_file"]),
                    "boxes": [],
                    "box_labels": [],
                    "lane_polylines": polylines,
                    "drivable_polygons": [],
                    "weather": "undefined",
                    "timeofday": "undefined",
                    "has_seg_labels": True,
                    "has_drivable_labels": False,
                    "has_det_labels": False,
                })
                if self.max_samples is not None and len(samples) >= self.max_samples:
                    return samples
        return samples
