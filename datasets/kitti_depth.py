"""
KITTI raw-data loader for WATF-Net's depth-pretraining stage -- see
the project design notes for the full rationale.

Deliberately NOT a PerceptionDatasetBase subclass (datasets/base.py): that
base class's contract requires boxes/lane_polylines/drivable_polygons/
weather/timeofday per sample, none of which have an honest KITTI value --
this project's own rule is to never fabricate ground truth for something
that isn't really there (see BDD100K/DAWN's has_seg_labels precedent for the
same principle applied the other direction).

Projects each frame's Velodyne point cloud onto the image_02 (left color)
camera plane using the standard KITTI calibration chain
(Tr_velo_to_cam -> R0_rect -> P2) to produce a SPARSE depth map (~5% pixel
coverage), used as supervision for a monocular (RGB-only at inference)
depth-estimation pretraining objective.
"""
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# All 2011_09_26 -- one calibration download covers every drive here.
# City/Residential category drives (closest domain match to BDD100K's own
# urban dashcam footage), split at the DRIVE level (not frame level --
# consecutive frames in one drive are near-duplicates, a per-frame split
# would leak). Mirrors datasets/dawn.py's DAWNDataset default-conditions
# constant pattern.
DEFAULT_TRAIN_DRIVES = [
    "2011_09_26_drive_0048", "2011_09_26_drive_0002", "2011_09_26_drive_0001",
    "2011_09_26_drive_0013", "2011_09_26_drive_0005", "2011_09_26_drive_0011",
    "2011_09_26_drive_0059", "2011_09_26_drive_0051", "2011_09_26_drive_0035",
    "2011_09_26_drive_0079", "2011_09_26_drive_0057", "2011_09_26_drive_0039",
    "2011_09_26_drive_0019",
]
DEFAULT_VAL_DRIVES = ["2011_09_26_drive_0017", "2011_09_26_drive_0020"]


def _parse_calib_file(path: Path) -> Dict[str, np.ndarray]:
    """KITTI calib files have one non-numeric metadata line
    ("calib_time: 09-Jan-2012 13:57:47") mixed in with the numeric matrix
    lines -- skip whatever doesn't parse as floats rather than crash on it;
    none of the numeric keys this module actually reads (R, T, R_rect_00,
    P_rect_02) are affected either way."""
    out = {}
    for line in path.read_text().splitlines():
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        vals = val.strip().split()
        if not vals:
            continue
        try:
            out[key.strip()] = np.array([float(v) for v in vals], dtype=np.float64)
        except ValueError:
            continue
    return out


def load_kitti_calib(calib_dir: Path) -> Dict[str, np.ndarray]:
    """calib_dir: e.g. data/kitti_raw/2011_09_26/ (contains calib_cam_to_cam.txt
    and calib_velo_to_cam.txt). Returns Tr_velo_to_cam [4,4], R0_rect [4,4], P2 [3,4]."""
    cam = _parse_calib_file(calib_dir / "calib_cam_to_cam.txt")
    velo = _parse_calib_file(calib_dir / "calib_velo_to_cam.txt")

    Tr_velo_to_cam = np.eye(4)
    Tr_velo_to_cam[:3, :3] = velo["R"].reshape(3, 3)
    Tr_velo_to_cam[:3, 3] = velo["T"]

    # R_rect_00, NOT R_rect_02: all P_rect_0X matrices share the common
    # rectified cam0 frame -- using the wrong rectification rotation doesn't
    # crash, it silently shifts every projected point by roughly the
    # cam0<->cam2 baseline (~54cm). Flagged prominently, this is the single
    # most likely silent-correctness bug in this file.
    R0_rect = np.eye(4)
    R0_rect[:3, :3] = cam["R_rect_00"].reshape(3, 3)

    P2 = cam["P_rect_02"].reshape(3, 4)

    return {"Tr_velo_to_cam": Tr_velo_to_cam, "R0_rect": R0_rect, "P2": P2}


def project_velodyne_to_depth(
    velo_points: np.ndarray,
    Tr_velo_to_cam: np.ndarray,
    R0_rect: np.ndarray,
    P2: np.ndarray,
    out_h: int,
    out_w: int,
    min_depth: float = 1e-3,
    max_depth: float = 80.0,
):
    """velo_points: [N,4] (x,y,z,reflectance) in the Velodyne frame.
    P2 should already be scaled for (out_h, out_w) if resizing -- see
    KittiDepthDataset.__getitem__ (scaling the projection matrix and
    rasterizing directly at the target resolution is mathematically exact,
    unlike resizing an already-rasterized sparse map afterward).
    Returns (depth [out_h,out_w] float32 meters, valid_mask [out_h,out_w] bool)."""
    pts = velo_points[velo_points[:, 0] >= 0]  # drop points behind the sensor (x-forward)
    if pts.shape[0] == 0:
        return (np.zeros((out_h, out_w), dtype=np.float32),
                np.zeros((out_h, out_w), dtype=bool))

    pts_h = np.concatenate([pts[:, :3], np.ones((pts.shape[0], 1))], axis=1)  # [N,4]
    cam0 = (Tr_velo_to_cam @ pts_h.T)  # [4,N]
    cam0_rect = R0_rect @ cam0  # [4,N]
    pix_hom = P2 @ cam0_rect  # [3,N]

    depth = pix_hom[2]
    valid = depth > min_depth
    u = pix_hom[0, valid] / depth[valid]
    v = pix_hom[1, valid] / depth[valid]
    d = depth[valid]

    in_bounds = (u >= 0) & (u < out_w) & (v >= 0) & (v < out_h) & (d <= max_depth)
    u, v, d = u[in_bounds], v[in_bounds], d[in_bounds]
    ui, vi = u.astype(np.int64), v.astype(np.int64)

    depth_map = np.zeros((out_h, out_w), dtype=np.float32)
    valid_mask = np.zeros((out_h, out_w), dtype=bool)
    # Collision handling: multiple LiDAR points can round to the same pixel
    # (more so after resize-via-scaled-P2, since horizontal compression
    # increases collisions). Keep the CLOSEST point per pixel -- sort
    # farthest-first so the nearest point's write happens last and wins,
    # matching the standard KITTI depth-completion convention (avoids
    # mixing foreground/background returns on thin structures/object edges).
    order = np.argsort(-d)
    ui, vi, d = ui[order], vi[order], d[order]
    depth_map[vi, ui] = d
    valid_mask[vi, ui] = True
    return depth_map, valid_mask


class KittiDepthDataset(Dataset):
    def __init__(self, root: str, drives: Optional[List[str]] = None, split: str = "train",
                 img_h: int = 518, img_w: int = 518, augment: bool = False,
                 min_depth: float = 1e-3, max_depth: float = 80.0):
        self.root = Path(root)
        self.split = split
        self.img_h, self.img_w = img_h, img_w
        self.augment = augment
        self.min_depth, self.max_depth = min_depth, max_depth

        if drives is None:
            drives = DEFAULT_TRAIN_DRIVES if split == "train" else DEFAULT_VAL_DRIVES
        self.drives = drives

        self._calib_cache: Dict[str, Dict[str, np.ndarray]] = {}
        self.samples: List[Dict] = []
        for drive in drives:
            date = "_".join(drive.split("_")[:3])  # "2011_09_26_drive_0048" -> "2011_09_26"
            drive_dir = self.root / date / f"{drive}_sync"
            img_dir = drive_dir / "image_02" / "data"
            velo_dir = drive_dir / "velodyne_points" / "data"
            if not img_dir.is_dir():
                raise FileNotFoundError(
                    f"{img_dir} not found -- run scripts/download_kitti.sh first "
                    f"(expected root/{date}/{drive}_sync/image_02/data/*.png)"
                )
            if date not in self._calib_cache:
                self._calib_cache[date] = load_kitti_calib(self.root / date)
            for img_path in sorted(img_dir.glob("*.png")):
                velo_path = velo_dir / f"{img_path.stem}.bin"
                if velo_path.exists():
                    self.samples.append({"img_path": img_path, "velo_path": velo_path, "date": date})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        img_bgr = cv2.imread(str(sample["img_path"]))
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        H_orig, W_orig = img.shape[:2]

        velo = np.fromfile(str(sample["velo_path"]), dtype=np.float32).reshape(-1, 4)

        img_resized = cv2.resize(img, (self.img_w, self.img_h), interpolation=cv2.INTER_LINEAR)

        calib = self._calib_cache[sample["date"]]
        sx, sy = self.img_w / W_orig, self.img_h / H_orig
        # Scale P2 by the resize ratio and rasterize directly at the target
        # resolution -- mathematically exact, no intermediate full-res sparse
        # map that would need a second (corrupting) resize afterward.
        scale = np.diag([sx, sy, 1.0])
        P2_scaled = scale @ calib["P2"]
        depth, valid_mask = project_velodyne_to_depth(
            velo, calib["Tr_velo_to_cam"], calib["R0_rect"], P2_scaled,
            out_h=self.img_h, out_w=self.img_w,
            min_depth=self.min_depth, max_depth=self.max_depth,
        )

        if self.augment and self.split == "train" and np.random.random() < 0.5:
            # Pure horizontal mirror is geometrically valid for monocular
            # depth -- values unchanged, just x-flipped.
            img_resized = np.ascontiguousarray(img_resized[:, ::-1, :])
            depth = np.ascontiguousarray(depth[:, ::-1])
            valid_mask = np.ascontiguousarray(valid_mask[:, ::-1])

        img_f32 = img_resized.astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(img_f32).permute(2, 0, 1).contiguous()

        return {
            "image": image_tensor,
            "depth": torch.from_numpy(depth),
            "valid_mask": torch.from_numpy(valid_mask),
        }
