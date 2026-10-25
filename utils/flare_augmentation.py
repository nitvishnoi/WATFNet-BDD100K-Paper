"""
Real-flare compositing augmentation for WATF-Net.

Distinct from utils/weather_augmentation.py's `add_glare` (a simple procedural
radial-gradient glare synthesized from scratch, only ever used inside the
weather-CONSISTENCY branch, never as a direct training augmentation -- see
IDEAS_BACKLOG.md item 12). This module instead composites REAL captured/
phenomenologically-modeled flare textures from the Flare7K/Flare7K++ dataset
(Dai et al., NeurIPS 2022 + PAMI 2024, https://github.com/ykdai/Flare7K,
S-Lab License 1.0, non-commercial research use) directly onto training images
as a primary augmentation, applied during normal supervised training (not
just the consistency pair).

Flare7K is NOT a driving-scene dataset -- it provides ~7,000 isolated flare/
glare patterns (rendered on a black background) meant to be composited onto
arbitrary photos, not complete labeled scenes. That's exactly the form used
here: `Scattering_Flare/Compound_Flare` (5,000, synthetic full flare incl.
core+streak+shimmer+light-source) and `Reflective_Flare` (2,000, lens-
reflection artifacts) -- both rendered on near-black backgrounds, suitable
for simple additive compositing. Purely photometric (no geometry change), so
existing detection/lane/drivable-area labels stay valid unchanged, matching
the same principle WeatherAugmentor's fog/rain/snow/glare synthesis already
relies on.
"""
from pathlib import Path
from typing import List

import cv2
import numpy as np


class FlareCompositor:
    def __init__(self, flare_root: str, probability: float = 0.15,
                 intensity_range=(0.3, 1.0)):
        """flare_root: path to the extracted Flare7K++ data, containing
        Flare7Kpp/Flare7K/{Reflective_Flare, Scattering_Flare/Compound_Flare}.
        probability: chance of applying a flare to any given training image
        (checked once per __getitem__ call, matching _augment_flip's pattern).
        intensity_range: uniform range for how strongly the flare is blended
        in -- gives a spread from subtle glare to a fully blown-out light
        source, rather than one fixed severity."""
        self.probability = probability
        self.intensity_range = intensity_range

        root = Path(flare_root)
        self.paths: List[Path] = []
        for sub in ("Flare7Kpp/Flare7K/Reflective_Flare",
                    "Flare7Kpp/Flare7K/Scattering_Flare/Compound_Flare"):
            self.paths.extend(sorted((root / sub).glob("*.png")))
        if not self.paths:
            raise FileNotFoundError(
                f"No flare patterns found under {flare_root} -- expected "
                f"Flare7Kpp/Flare7K/{{Reflective_Flare,Scattering_Flare/Compound_Flare}}"
            )

    def maybe_apply(self, img_uint8: np.ndarray) -> np.ndarray:
        """img_uint8: HxWx3 RGB uint8. Returns unchanged with probability
        (1 - self.probability), otherwise returns a flare-composited copy."""
        if np.random.random() > self.probability:
            return img_uint8
        return self.apply(img_uint8)

    def apply(self, img_uint8: np.ndarray) -> np.ndarray:
        H, W = img_uint8.shape[:2]
        path = self.paths[np.random.randint(len(self.paths))]

        flare_bgr = cv2.imread(str(path))
        if flare_bgr is None:
            return img_uint8  # corrupt/unreadable file -- skip rather than crash training
        flare = cv2.cvtColor(flare_bgr, cv2.COLOR_BGR2RGB)

        # Random rotation (flares are roughly radially symmetric around the
        # light source, so this adds real variety without looking wrong).
        angle = np.random.uniform(0, 360)
        fh, fw = flare.shape[:2]
        M = cv2.getRotationMatrix2D((fw / 2, fh / 2), angle, 1.0)
        flare = cv2.warpAffine(flare, M, (fw, fh))

        flare = cv2.resize(flare, (W, H), interpolation=cv2.INTER_LINEAR)

        intensity = np.random.uniform(*self.intensity_range)
        flare_f = flare.astype(np.float32) / 255.0 * intensity
        base_f = img_uint8.astype(np.float32) / 255.0
        composite = np.clip(base_f + flare_f, 0.0, 1.0)
        return (composite * 255).astype(np.uint8)
