"""
BDD100K dataset loader for WATF-Net V1.

Parses BDD100K's original combined label format (one JSON per image, containing
detection boxes, lane polylines, drivable-area polygons, and weather/scene/
timeofday attributes all together) -- confirmed directly against the actual
downloaded label files, not assumed from documentation. Expects data laid out by
scripts/extract_bdd100k.sh:
    data/bdd100k/labels/100k/{train,val}/*.json
    data/bdd100k/images_100k/100k/{train,val}/*.jpg

Lane and drivable-area geometry ('poly2d') is stored as [x, y, 'L'|'C'] triples,
where 'C' marks a Bezier curve control point. V1 treats all poly2d points as
ordinary polyline/polygon vertices (ignoring the curve semantics) -- a piecewise-
linear approximation of the true curve, close enough for a first rasterized-mask
version; fitting the actual Bezier segments is a reasonable V2 refinement, not
required to validate the pipeline.
"""
import json
from pathlib import Path
from typing import List, Optional

import numpy as np

from datasets.base import PerceptionDatasetBase

# Matches configs.py's DetectionHeadConfig.class_names order exactly.
DETECTION_CLASSES = [
    "bike", "bus", "car", "motor", "person",
    "rider", "traffic light", "traffic sign", "train", "truck",
]
DETECTION_INDEX = {c: i for i, c in enumerate(DETECTION_CLASSES)}


class BDD100KDataset(PerceptionDatasetBase):
    def __init__(
        self,
        root: str,
        split: str = "train",
        img_h: int = 512,
        img_w: int = 512,
        augment: bool = False,
        max_samples: Optional[int] = None,
        flare_compositor=None,
        flare_always: bool = False,
        flare_night_only: bool = False,
        skip_samples: int = 0,
        merge_twin_instances: bool = False,
        drivable_map_root: Optional[str] = None,
        lane_line_thickness: int = 3,
    ):
        self._max_samples = max_samples
        self._skip_samples = skip_samples
        super().__init__(root=root, split=split, img_h=img_h, img_w=img_w, augment=augment,
                          flare_compositor=flare_compositor, flare_always=flare_always,
                          flare_night_only=flare_night_only,
                          merge_twin_instances=merge_twin_instances,
                          drivable_map_root=drivable_map_root,
                          lane_line_thickness=lane_line_thickness)

    def _load_samples(self) -> List[dict]:
        root = Path(self.root)
        label_dir = root / "labels" / "100k" / self.split
        image_dir = root / "images_100k" / "100k" / self.split

        label_files = sorted(label_dir.glob("*.json"))
        if self._skip_samples:
            label_files = label_files[self._skip_samples:]
        if self._max_samples is not None:
            label_files = label_files[: self._max_samples]

        samples = []
        for lf in label_files:
            with open(lf) as f:
                d = json.load(f)

            img_path = image_dir / f"{d['name']}.jpg"
            if not img_path.exists():
                continue

            attrs = d.get("attributes", {})
            weather = attrs.get("weather", "undefined")
            timeofday = attrs.get("timeofday", "undefined")

            boxes, box_labels = [], []
            lane_polylines = []
            lane_categories = []  # same order/length as lane_polylines -- e.g. "single white", "road curb"
            drivable_polygons = []

            for obj in d["frames"][0]["objects"]:
                cat = obj["category"]
                if cat in DETECTION_INDEX:
                    b = obj.get("box2d")
                    if b is None:
                        continue
                    boxes.append([b["x1"], b["y1"], b["x2"], b["y2"]])
                    box_labels.append(DETECTION_INDEX[cat])
                elif cat.startswith("lane/"):
                    poly = obj.get("poly2d")
                    if poly and len(poly) >= 2:
                        pts = np.array([[p[0], p[1]] for p in poly], dtype=np.float32)
                        lane_polylines.append(pts)
                        lane_categories.append(cat.split("/", 1)[1])
                elif cat.startswith("area/"):
                    poly = obj.get("poly2d")
                    if poly and len(poly) >= 3:
                        pts = np.array([[p[0], p[1]] for p in poly], dtype=np.float32)
                        area_type = cat.split("/", 1)[1]  # "drivable" | "alternative"
                        drivable_polygons.append((area_type, pts))

            samples.append({
                "img_path": str(img_path),
                "boxes": boxes,
                "box_labels": box_labels,
                "lane_polylines": lane_polylines,
                "lane_categories": lane_categories,
                "drivable_polygons": drivable_polygons,
                "weather": weather,
                "timeofday": timeofday,
            })

        return samples
