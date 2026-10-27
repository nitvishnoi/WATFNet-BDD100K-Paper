"""
CULane lane-detection dataset loader for WATF-Net, culane-mix.

Reads the user's existing local copy of the official CULane release (already
extracted and used for the paused, separate WAL-Former project) --
the local dataset copy stays READ-ONLY, same precedent already
established by datasets/tusimple.py: this loader only reads data files from
that tree, never writes to it.

Unlike WAL-Former's own datasets/culane.py (Bezier/row-anchor/polynomial
targets built on the fly, no rasterization), this is a thin
PerceptionDatasetBase subclass -- WATF-Net's segmentation + instance-embedding
architecture wants a lane_polylines list, which the shared base class already
knows how to rasterize into lane_mask/lane_instance_mask exactly the way it
does for BDD100K. Each `.lines.txt` line becomes its own lane, in file order --
since CULane has no lane sub-type taxonomy (unlike BDD100K's lane/* categories),
`categories=None` is passed through unchanged, which
_rasterize_lane_instance_mask already treats as "every polyline is its own
instance" -- exactly right for CULane's real up-to-4-lanes structure.

CULane has no detection or drivable-area annotations at all -- the mirror
image of DAWN (detection-only, no lane/drivable). has_det_labels=False and
has_drivable_labels=False so WATFNet.compute_loss excludes this dataset from
those two loss terms entirely, rather than training against a wrong "nothing
here" empty target.

Deliberately does NOT guess weather/timeofday from filename or from CULane's
own test-only condition splits (list/test_split/*.txt) -- those attributes
exist only for the test split in CULane's own official release, and
defaulting train/val to a guessed value is the exact "condition_map bug"
already called out by name in datasets/base.py's own module docstring, from
this project's sibling WAL-Former's real history. "undefined" is a real class
in both WEATHER_CLASSES/TIMEOFDAY_CLASSES already (same precedent as DAWN's
own timeofday="undefined").
"""
from pathlib import Path
from typing import List, Optional

import numpy as np

from datasets.base import PerceptionDatasetBase


class CULaneDataset(PerceptionDatasetBase):
    def __init__(self, root: str, split: str = "train", max_samples: Optional[int] = None, **kwargs):
        self.culane_split = split  # "train" or "val" -- selects list/<split>.txt
        self.max_samples = max_samples
        super().__init__(root=root, split=split, **kwargs)

    def _load_samples(self) -> List[dict]:
        list_file = self.root / "list" / f"{self.culane_split}.txt"
        if not list_file.exists():
            raise FileNotFoundError(
                f"{list_file} not found -- expected CULane's own list/{self.culane_split}.txt "
                f"under {self.root}"
            )
        samples = []
        with open(list_file) as f:
            for line in f:
                rel = line.strip().split()[0].lstrip("/") if line.strip() else ""
                if not rel:
                    continue
                img_path = self.root / rel
                ann_path = img_path.with_suffix(".lines.txt")
                lane_polylines = self._parse_lines_txt(ann_path)
                samples.append({
                    "img_path": str(img_path),
                    "boxes": [],
                    "box_labels": [],
                    "lane_polylines": lane_polylines,
                    "drivable_polygons": [],
                    "weather": "undefined",
                    "timeofday": "undefined",
                    "has_seg_labels": True,        # real lane labels
                    "has_drivable_labels": False,  # CULane has no drivable-area annotation
                    "has_det_labels": False,       # CULane has no detection annotation
                })
                if self.max_samples is not None and len(samples) >= self.max_samples:
                    break
        return samples

    @staticmethod
    def _parse_lines_txt(path: Path) -> List[np.ndarray]:
        """CULane format: one line per lane, "x1 y1 x2 y2 ..." whitespace-
        separated. A missing file (some CULane scenes genuinely have zero
        visible lanes, e.g. the official "cross" category) means a real
        empty list, not a missing label -- has_seg_labels stays True."""
        if not path.exists():
            return []
        lanes = []
        for line in open(path):
            nums = [float(v) for v in line.split()]
            if len(nums) < 4:
                continue
            pts = np.array(nums, dtype=np.float32).reshape(-1, 2)
            lanes.append(pts)
        return lanes
