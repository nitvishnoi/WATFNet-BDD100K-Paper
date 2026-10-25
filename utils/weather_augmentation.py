"""
Physics-based weather augmentation, ported from the (now paused) WAL-Former
project's utils/weather_augmentation.py -- a standalone, task-agnostic image
utility (works on any [H,W,3] float32 [0,1] image, no CULane-specific
assumptions), reused here as-is except for import ordering. Synthesizes
realistic adverse weather conditions using physical models, used to build
self-supervised consistency pairs (same scene, different photometric
appearance) for WATF-Net's weather-consistency training.

Physical models:
  FOG:    Koschmieder atmospheric scattering model
           I(x) = J(x) * t(x) + A * (1 - t(x)); t(x) = exp(-beta * d(x))
  RAIN:   Additive rain layer with directional streaks
  NIGHT:  Gamma darkening + Poisson-like sensor noise
  SNOW:   Bright circular blobs + reduced contrast
  GLARE:  Overexposure in regions near light sources
"""
import math
import random
from typing import Optional, Tuple

import cv2
import numpy as np


class WeatherAugmentor:
    """Physically-accurate weather augmentation for training data. All methods
    work on numpy images in [0, 1] float32 range."""

    def __call__(
        self,
        image: np.ndarray,
        condition: Optional[str] = None,
        intensity: Optional[float] = None,
    ) -> Tuple[np.ndarray, str, float]:
        conditions = ["clear", "fog", "rain", "night", "snow", "glare"]
        weights = [0.35, 0.20, 0.20, 0.15, 0.05, 0.05]

        if condition is None:
            condition = random.choices(conditions, weights=weights, k=1)[0]
        if intensity is None:
            intensity = random.uniform(0.3, 0.9)

        if condition == "clear":
            return image, condition, 0.0
        elif condition == "fog":
            return self.add_fog(image, intensity), condition, intensity
        elif condition == "rain":
            return self.add_rain(image, intensity), condition, intensity
        elif condition == "night":
            return self.add_night(image, intensity), condition, intensity
        elif condition == "snow":
            return self.add_snow(image, intensity), condition, intensity
        elif condition == "glare":
            return self.add_glare(image, intensity), condition, intensity
        return image, "clear", 0.0

    def add_fog(self, image: np.ndarray, intensity: float = 0.5) -> np.ndarray:
        H, W, C = image.shape
        y_coords = np.linspace(0, 1, H)[:, np.newaxis]
        depth = np.exp(3 * y_coords)
        beta = intensity * 2.5
        t = np.exp(-beta * depth).astype(np.float32)
        t = np.tile(t, (1, W))[:, :, np.newaxis]
        noise = np.random.normal(0, 0.05, (H, W, 1)).astype(np.float32)
        t = np.clip(t + noise, 0.05, 1.0)
        A = np.array([[[0.95, 0.95, 0.92]]], dtype=np.float32)
        foggy = image * t + A * (1 - t)
        return np.clip(foggy, 0, 1).astype(np.float32)

    def add_rain(self, image: np.ndarray, intensity: float = 0.5,
                 angle_deg: float = -80.0, drop_length: int = 20) -> np.ndarray:
        H, W, C = image.shape
        rain_layer = np.zeros((H, W), dtype=np.float32)
        n_drops = int(intensity * H * W / 400)
        drop_thickness = 1
        angle_rad = math.radians(angle_deg)
        dx = int(drop_length * math.cos(angle_rad))
        dy = int(drop_length * math.sin(angle_rad))

        for _ in range(n_drops):
            x = random.randint(0, W - 1)
            y = random.randint(0, H - 1)
            x2 = np.clip(x + dx, 0, W - 1)
            y2 = np.clip(y + dy, 0, H - 1)
            brightness = random.uniform(0.6, 1.0)
            cv2.line(rain_layer, (x, y), (x2, y2), brightness, drop_thickness)

        rain_layer = cv2.GaussianBlur(rain_layer, (3, 3), 0)
        rain_rgb = np.stack([rain_layer * 0.9, rain_layer * 0.95, rain_layer], axis=-1)
        dark_factor = 1.0 - intensity * 0.3
        result = image * dark_factor + rain_rgb * intensity * 0.5
        return np.clip(result, 0, 1).astype(np.float32)

    def add_night(self, image: np.ndarray, intensity: float = 0.7,
                  add_headlights: bool = True) -> np.ndarray:
        gamma = 1.0 + intensity * 3.5
        night = np.power(np.clip(image, 1e-6, 1.0), gamma)
        noise_level = intensity * 0.05
        noise = np.random.normal(0, noise_level, image.shape).astype(np.float32)
        night = np.clip(night + noise, 0, 1)
        night[:, :, 2] *= 1.1
        if add_headlights and random.random() < 0.6:
            night = self._add_headlights(night, intensity)
        return np.clip(night, 0, 1).astype(np.float32)

    def _add_headlights(self, image: np.ndarray, intensity: float) -> np.ndarray:
        H, W, _ = image.shape
        overlay = np.zeros_like(image)
        for offset in [-W // 6, W // 6]:
            center_x = W // 2 + offset
            center_y = H
            y_coords, x_coords = np.mgrid[0:H, 0:W].astype(np.float32)
            dx = x_coords - center_x
            dy = y_coords - center_y
            dist = np.sqrt(dx**2 + dy**2 + 1)
            angle = np.abs(np.arctan2(dy, dx) - np.pi / 2)
            cone_mask = (angle < 0.35) & (dy < 0)
            headlight = (1 - intensity * 0.6) * np.exp(-dist / (H * 0.4))
            headlight *= cone_mask.astype(np.float32)
            headlight = np.stack([headlight * 0.95, headlight * 0.95, headlight], axis=-1)
            overlay += headlight
        return np.clip(image + overlay, 0, 1)

    def add_snow(self, image: np.ndarray, intensity: float = 0.5) -> np.ndarray:
        H, W, C = image.shape
        snow_layer = np.zeros((H, W), dtype=np.float32)
        n_flakes = int(intensity * H * W / 200)
        for _ in range(n_flakes):
            x = random.randint(0, W - 1)
            y = random.randint(0, H - 1)
            r = random.randint(1, 3)
            brightness = random.uniform(0.7, 1.0)
            cv2.circle(snow_layer, (x, y), r, brightness, -1)
        snow_layer = cv2.GaussianBlur(snow_layer, (5, 5), 0)
        snow_rgb = np.stack([snow_layer] * 3, axis=-1)
        gray = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_RGB2GRAY)
        gray = np.stack([gray] * 3, axis=-1)
        desaturated = gray * intensity * 0.3 + image * (1 - intensity * 0.3)
        result = desaturated * (1 - snow_layer[:, :, np.newaxis] * 0.5) + snow_rgb * 0.5
        return np.clip(result, 0, 1).astype(np.float32)

    def add_glare(self, image: np.ndarray, intensity: float = 0.5) -> np.ndarray:
        H, W, _ = image.shape
        glare_layer = np.zeros((H, W), dtype=np.float32)
        gx = random.randint(W // 4, 3 * W // 4)
        gy = random.randint(0, H // 2)
        y_coords, x_coords = np.mgrid[0:H, 0:W].astype(np.float32)
        dist = np.sqrt((x_coords - gx) ** 2 + (y_coords - gy) ** 2)
        glare = intensity * np.exp(-dist / (W * 0.15))
        angle = random.uniform(0, np.pi)
        streak_len = W // 3
        for d in np.linspace(-streak_len, streak_len, 100):
            px = int(gx + d * np.cos(angle))
            py = int(gy + d * np.sin(angle))
            if 0 <= px < W and 0 <= py < H:
                glare[py, px] = min(1.0, glare[py, px] + intensity * 0.3)
        glare = cv2.GaussianBlur(glare, (31, 31), 0)
        glare_rgb = np.stack([glare * 1.0, glare * 0.95, glare * 0.7], axis=-1)
        result = np.clip(image + glare_rgb, 0, 1)
        return result.astype(np.float32)
