"""
DAWN (Detection in Adverse Weather Nature) dataset loader.

Real-world vehicle-detection images under genuine fog/rain/snow/sandstorm
conditions (Kenk & Hassaballah, 2020, arXiv:2008.05402) -- downloaded directly
from the paper's own Mendeley Data repository (data.mendeley.com/datasets/
766ygrbt8y, public API, no login required; 1,027 images total: 300 fog, 200
rain, 204 snow, 323 sandstorm). License note from the dataset itself: rights
reserved, non-commercial research use only -- appropriate for this project.

Downloaded specifically to address a confirmed, severe gap: BDD100K has only
13 foggy images in its entire 10,000-image validation set (see TRIAL_LOG.md),
making fog-specific evaluation there pure noise. DAWN's 300 real fog images
are a genuine fix for that, plus real supplementary rain/snow data.

Detection-only: DAWN has no lane or drivable-area annotations (unlike BDD100K's
unified label format), so every sample here sets has_seg_labels=False --
compute_loss excludes these samples from the lane/drivable loss terms
entirely rather than training against a false all-empty mask (see
datasets/base.py and models/heads/*.py for the masking mechanism).

Class mapping: DAWN's YOLO-format class IDs were reverse-engineered by
cross-referencing every image's YOLO .txt against its paired PASCAL VOC .xml
(same box order in both formats) -- confirmed to be the standard COCO class
indices shifted +1 (1=person, 2=bicycle, 3=car, 4=motorcycle, 6=bus, 7=train,
8=truck; 5=airplane never appears, a driving dataset). These map directly onto
7 of BDD100K's 10 detection classes (bike, bus, car, motor, person, train,
truck) -- DAWN has no "rider" or "traffic light"/"traffic sign" annotations.

Weather mapping: Fog->foggy, Rain->rainy, Snow->snowy. Sandstorm has no BDD100K
weather-class equivalent, so it's labeled "undefined" (contributes to detection
and the condition encoder's general robustness, without asserting a wrong
weather class). Timeofday is not labeled in DAWN at all -- always "undefined"
rather than guessed.
"""
from pathlib import Path
from typing import List

import numpy as np

from datasets.base import PerceptionDatasetBase

# DAWN's YOLO class id -> BDD100K detection class name (see module docstring
# for how this mapping was verified).
DAWN_ID_TO_BDD_NAME = {
    1: "person",
    2: "bike",       # DAWN "bicycle"
    3: "car",
    4: "motor",      # DAWN "motorcycle"
    6: "bus",
    7: "train",
    8: "truck",
}

CONDITION_TO_WEATHER = {
    "Fog": "foggy",
    "Rain": "rainy",
    "Snow": "snowy",
    "Sand": "undefined",
}


class DAWNDataset(PerceptionDatasetBase):
    """root: path to the extracted DAWN data (contains Fog/, Rain/, Snow/, Sand/
    subdirectories, each with a *_YOLO_darknet/ folder of annotations)."""

    def __init__(self, root: str, img_h: int = 518, img_w: int = 518,
                 augment: bool = False, class_names: List[str] = None,
                 conditions: List[str] = ("Fog", "Rain", "Snow", "Sand")):
        self._conditions = conditions
        self._class_index = {name: i for i, name in enumerate(class_names)}
        super().__init__(root=root, split="train", img_h=img_h, img_w=img_w, augment=augment)

    def _load_samples(self) -> List[dict]:
        root = Path(self.root)
        samples = []

        for cond in self._conditions:
            cond_dir = root / cond
            yolo_dir = cond_dir / f"{cond}_YOLO_darknet"
            if not yolo_dir.exists():
                continue

            for txt_path in sorted(yolo_dir.glob("*.txt")):
                img_path = cond_dir / f"{txt_path.stem}.jpg"
                if not img_path.exists():
                    continue

                from PIL import Image
                with Image.open(img_path) as im:
                    W, H = im.size

                boxes, box_labels = [], []
                for line in open(txt_path):
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    cls_id = int(parts[0])
                    name = DAWN_ID_TO_BDD_NAME.get(cls_id)
                    if name is None or name not in self._class_index:
                        continue  # class not in our detection taxonomy (e.g. airplane, never seen anyway)
                    xc, yc, bw, bh = (float(p) for p in parts[1:5])
                    x1, y1 = (xc - bw / 2) * W, (yc - bh / 2) * H
                    x2, y2 = (xc + bw / 2) * W, (yc + bh / 2) * H
                    boxes.append([x1, y1, x2, y2])
                    box_labels.append(self._class_index[name])

                samples.append({
                    "img_path": str(img_path),
                    "boxes": boxes,
                    "box_labels": box_labels,
                    "lane_polylines": [],
                    "drivable_polygons": [],
                    "weather": CONDITION_TO_WEATHER.get(cond, "undefined"),
                    "timeofday": "undefined",
                    "has_seg_labels": False,
                    # culane-mix: made explicit now that has_seg_labels and
                    # has_drivable_labels are independent flags -- DAWN has
                    # neither, so this stays functionally identical to before
                    # (has_seg_labels=False already excluded drivable loss too,
                    # implicitly, prior to this split).
                    "has_drivable_labels": False,
                })

        return samples
