"""Deterministic sensor degradation utilities for robustness stress-testing."""

import os
from typing import Optional

import numpy as np


def darken_image_array(image: np.ndarray, brightness_factor: float = 0.30) -> np.ndarray:
    """Scale image brightness to simulate low-light / nighttime driving.

    Args:
        image: uint8 or float image array (H, W, C).
        brightness_factor: Multiplier in [0, 1]; 0.30 means 70% darker.
    """
    if not (0.0 <= brightness_factor <= 1.0):
        raise ValueError("brightness_factor must be in [0, 1].")
    if image.dtype == np.uint8:
        scaled = np.clip(image.astype(np.float32) * brightness_factor, 0.0, 255.0)
        return scaled.astype(np.uint8)
    return np.clip(image * brightness_factor, 0.0, 1.0).astype(image.dtype)


def subsample_lidar_points(
    points: np.ndarray,
    keep_ratio: float = 0.50,
    seed: Optional[int] = 42,
) -> np.ndarray:
    """Randomly subsample LiDAR point cloud rows deterministically.

    Args:
        points: Array of shape (N, D), e.g., nuScenes D=5 (x, y, z, intensity, ring).
        keep_ratio: Fraction of points to keep in (0, 1].
        seed: Random seed for reproducibility.
    """
    if not (0.0 < keep_ratio <= 1.0):
        raise ValueError("keep_ratio must be in (0, 1].")
    num_points = points.shape[0]
    if num_points == 0 or keep_ratio == 1.0:
        return points.copy()
    keep_count = max(1, int(round(num_points * keep_ratio)))
    rng = np.random.RandomState(seed)
    indices = np.sort(rng.choice(num_points, size=keep_count, replace=False))
    return points[indices].copy()


def create_darkened_image_file(
    src_path: str,
    dst_path: str,
    brightness_factor: float = 0.30,
) -> str:
    """Load an image from disk, darken it, and save to dst_path."""
    from PIL import Image

    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    img = np.array(Image.open(src_path).convert("RGB"))
    dark = darken_image_array(img, brightness_factor=brightness_factor)
    Image.fromarray(dark).save(dst_path, quality=95)
    return dst_path


def create_thinned_lidar_file(
    src_bin_path: str,
    dst_bin_path: str,
    keep_ratio: float = 0.50,
    seed: int = 42,
    num_features: int = 5,
) -> str:
    """Load a nuScenes LiDAR .pcd.bin file, keep a subset of points, and save."""
    os.makedirs(os.path.dirname(dst_bin_path), exist_ok=True)
    pts = np.fromfile(src_bin_path, dtype=np.float32).reshape(-1, num_features)
    thinned = subsample_lidar_points(pts, keep_ratio=keep_ratio, seed=seed)
    thinned.astype(np.float32).tofile(dst_bin_path)
    return dst_bin_path
