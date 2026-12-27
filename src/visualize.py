"""Visualization helpers for BEV plots, 4-panel comparison figures, and demo MP4 video."""

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


CLASS_COLORS = {
    "car": "#1f77b4",
    "truck": "#ff7f0e",
    "bus": "#2ca02c",
    "trailer": "#8c564b",
    "construction_vehicle": "#bcbd22",
    "pedestrian": "#d62728",
    "motorcycle": "#9467bd",
    "bicycle": "#e377c2",
    "barrier": "#7f7f7f",
    "traffic_cone": "#17becf",
}


def _box_corners_bev(
    cx: float,
    cy: float,
    width: float,
    length: float,
    yaw: float,
) -> np.ndarray:
    """Return 5x2 closed polygon vertices for a rotated rectangle in BEV."""
    dx = length * 0.5
    dy = width * 0.5
    local = np.array(
        [[dx, dy], [dx, -dy], [-dx, -dy], [-dx, dy], [dx, dy]], dtype=np.float64
    )
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local.dot(rot.T) + np.array([cx, cy])


def _quat_to_yaw(q: List[float]) -> float:
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _global_to_ego(
    translation: List[float],
    rotation: List[float],
    ego_translation: List[float],
    ego_rotation: List[float],
) -> Tuple[float, float, float]:
    """Transform global nuScenes box center and yaw into ego frame XY + yaw."""
    ego_yaw = _quat_to_yaw(ego_rotation)
    box_yaw = _quat_to_yaw(rotation)
    dx = translation[0] - ego_translation[0]
    dy = translation[1] - ego_translation[1]
    c, s = math.cos(-ego_yaw), math.sin(-ego_yaw)
    ex = c * dx - s * dy
    ey = s * dx + c * dy
    return ex, ey, box_yaw - ego_yaw


def plot_bev_panel(
    ax: Any,
    boxes: List[Dict[str, Any]],
    ego_translation: List[float],
    ego_rotation: List[float],
    title: str,
    score_thresh: float = 0.25,
    bev_range: float = 50.0,
) -> None:
    """Draw a clean 2D Bird's-Eye-View panel of 3D boxes in ego coordinates."""
    ax.set_facecolor("#f7f9fc")
    ax.set_xlim(-bev_range, bev_range)
    ax.set_ylim(-bev_range, bev_range)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)

    for radius in [20, 40]:
        circle = plt.Circle(
            (0.0, 0.0), radius, fill=False, color="#b0bec5", linestyle=":", linewidth=0.9
        )
        ax.add_patch(circle)

    ax.scatter([0.0], [0.0], s=60, c="#111111", marker="^", zorder=5, label="Ego")

    drawn = 0
    for b in boxes:
        if float(b.get("detection_score", 1.0)) < score_thresh:
            continue
        ex, ey, eyaw = _global_to_ego(
            b["translation"], b["rotation"], ego_translation, ego_rotation
        )
        if abs(ex) > bev_range or abs(ey) > bev_range:
            continue
        # nuScenes size = [width, length, height]
        width, length = float(b["size"][0]), float(b["size"][1])
        poly = _box_corners_bev(ex, ey, width, length, eyaw)
        color = CLASS_COLORS.get(b["detection_name"], "#333333")
        ax.plot(poly[:, 0], poly[:, 1], color=color, linewidth=1.6)
        # Heading line
        hx = ex + 0.6 * length * math.cos(eyaw)
        hy = ey + 0.6 * length * math.sin(eyaw)
        ax.plot([ex, hx], [ey, hy], color=color, linewidth=1.2)
        drawn += 1

    ax.set_title("{} ({} boxes)".format(title, drawn), fontsize=10, fontweight="bold")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")


def save_four_panel_bev_comparison(
    nusc: Any,
    sample_token: str,
    gt_boxes: List[Dict[str, Any]],
    cam_boxes: List[Dict[str, Any]],
    lidar_boxes: List[Dict[str, Any]],
    fusion_boxes: List[Dict[str, Any]],
    output_path: str,
    score_thresh: float = 0.25,
    bev_range: float = 50.0,
    dpi: int = 300,
) -> str:
    """Export a 4-column BEV figure: GT | Camera-only | LiDAR-only | Fusion."""
    sample = nusc.get("sample", sample_token)
    lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    ego_pose = nusc.get("ego_pose", lidar_sd["ego_pose_token"])

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8))
    panels = [
        ("Ground Truth", gt_boxes, 0.0),
        ("Camera-only (FCOS3D)", cam_boxes, score_thresh),
        ("LiDAR-only (PointPillars)", lidar_boxes, score_thresh),
        ("Late Fusion (WBF-3D)", fusion_boxes, score_thresh),
    ]
    for ax, (title, boxes, thresh) in zip(axes, panels):
        plot_bev_panel(
            ax,
            boxes,
            ego_pose["translation"],
            ego_pose["rotation"],
            title=title,
            score_thresh=thresh,
            bev_range=bev_range,
        )

    fig.suptitle("nuScenes BEV Comparison — sample {}".format(sample_token[:8]), fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output_path


def load_results_map(json_path: str) -> Dict[str, List[Dict[str, Any]]]:
    """Load `results` dictionary from a nuScenes submission JSON file."""
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)["results"]


def build_demo_video_from_frames(
    frame_paths: List[str],
    output_mp4_path: str,
    fps: float = 4.0,
) -> str:
    """Assemble ordered PNG frames into an MP4 demo video using OpenCV."""
    import cv2

    if not frame_paths:
        raise ValueError("frame_paths must be non-empty.")
    first = cv2.imread(frame_paths[0])
    if first is None:
        raise RuntimeError("Failed to read frame: {}".format(frame_paths[0]))
    height, width = first.shape[:2]

    os.makedirs(os.path.dirname(output_mp4_path), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_mp4_path, fourcc, fps, (width, height))
    try:
        for path in frame_paths:
            img = cv2.imread(path)
            if img is None:
                continue
            if img.shape[0] != height or img.shape[1] != width:
                img = cv2.resize(img, (width, height))
            writer.write(img)
    finally:
        writer.release()
    return output_mp4_path
