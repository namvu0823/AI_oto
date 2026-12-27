"""Decision-level Camera-LiDAR Late Fusion for nuScenes 3D detection results.

Combines 3D bounding box predictions exported in the official nuScenes
submission JSON format (e.g., FCOS3D camera-only + PointPillars LiDAR-only)
using:
  1. Per-class Hungarian assignment on 2D BEV center distance.
  2. Confidence-weighted 3D box merging (with circular yaw averaging via atan2).
  3. Consensus confidence boost for matched pairs and asymmetric retention
     rules for LiDAR-only vs. Camera-only detections.
  4. Lightweight per-class BEV center-distance NMS.
"""

import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def quaternion_to_yaw(q: List[float]) -> float:
    """Convert a nuScenes quaternion [w, x, y, z] to yaw angle (radians)."""
    w, x, y, z = q
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def yaw_to_quaternion(yaw: float) -> List[float]:
    """Convert a yaw angle (radians) around Z axis to quaternion [w, x, y, z]."""
    half = 0.5 * yaw
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


def weighted_average_yaw(yaw_a: float, yaw_b: float, w_a: float, w_b: float) -> float:
    """Compute circular weighted average of two yaw angles (handles +-pi wrap)."""
    sin_sum = w_a * math.sin(yaw_a) + w_b * math.sin(yaw_b)
    cos_sum = w_a * math.cos(yaw_a) + w_b * math.cos(yaw_b)
    return math.atan2(sin_sum, cos_sum)


def _bev_center_distance(box_a: Dict[str, Any], box_b: Dict[str, Any]) -> float:
    dx = box_a["translation"][0] - box_b["translation"][0]
    dy = box_a["translation"][1] - box_b["translation"][1]
    return math.hypot(dx, dy)


def _merge_matched_pair(
    box_l: Dict[str, Any],
    box_c: Dict[str, Any],
    weight_lidar: float,
    score_boost: float,
) -> Dict[str, Any]:
    """Merge a matched (LiDAR, Camera) box pair using weighted 3D fusion."""
    score_l = float(box_l["detection_score"])
    score_c = float(box_c["detection_score"])

    w_l = max(0.0, weight_lidar) * max(score_l, 1e-4)
    w_c = max(0.0, 1.0 - weight_lidar) * max(score_c, 1e-4)
    w_sum = w_l + w_c
    if w_sum <= 0.0:
        w_l, w_c = 0.5, 0.5
    else:
        w_l, w_c = w_l / w_sum, w_c / w_sum

    translation = [
        w_l * box_l["translation"][i] + w_c * box_c["translation"][i]
        for i in range(3)
    ]
    size = [
        w_l * box_l["size"][i] + w_c * box_c["size"][i]
        for i in range(3)
    ]
    yaw_l = quaternion_to_yaw(box_l["rotation"])
    yaw_c = quaternion_to_yaw(box_c["rotation"])
    merged_yaw = weighted_average_yaw(yaw_l, yaw_c, w_l, w_c)

    vel_l = box_l.get("velocity", [0.0, 0.0])
    vel_c = box_c.get("velocity", [0.0, 0.0])
    velocity = [
        w_l * vel_l[i] + w_c * vel_c[i]
        for i in range(2)
    ]

    base_score = weight_lidar * score_l + (1.0 - weight_lidar) * score_c
    fused_score = min(1.0, max(0.0, base_score + score_boost))

    return {
        "sample_token": box_l["sample_token"],
        "translation": translation,
        "size": size,
        "rotation": yaw_to_quaternion(merged_yaw),
        "velocity": velocity,
        "detection_name": box_l["detection_name"],
        "detection_score": float(fused_score),
        "attribute_name": box_l.get("attribute_name", ""),
    }


def bev_center_nms(
    boxes: List[Dict[str, Any]],
    dist_thresh: float = 0.6,
) -> List[Dict[str, Any]]:
    """Apply per-class greedy BEV center-distance NMS sorted by score."""
    if not boxes or dist_thresh <= 0.0:
        return list(boxes)

    by_class = {}  # type: Dict[str, List[Dict[str, Any]]]
    for box in boxes:
        by_class.setdefault(box["detection_name"], []).append(box)

    kept = []  # type: List[Dict[str, Any]]
    for cls_boxes in by_class.values():
        sorted_boxes = sorted(
            cls_boxes, key=lambda b: float(b["detection_score"]), reverse=True
        )
        cls_kept = []  # type: List[Dict[str, Any]]
        for cand in sorted_boxes:
            if all(_bev_center_distance(cand, prev) >= dist_thresh for prev in cls_kept):
                cls_kept.append(cand)
        kept.extend(cls_kept)
    return kept


def fuse_sample_boxes(
    lidar_boxes: List[Dict[str, Any]],
    camera_boxes: List[Dict[str, Any]],
    weight_lidar: float = 0.75,
    dist_thresh: float = 1.5,
    score_boost: float = 0.10,
    lidar_only_decay: float = 0.95,
    camera_only_thresh: float = 0.35,
    camera_only_decay: float = 0.85,
    nms_dist_thresh: float = 0.6,
    max_boxes_per_sample: int = 500,
) -> List[Dict[str, Any]]:
    """Fuse LiDAR and Camera 3D predictions for a single nuScenes sample."""
    lidar_by_cls = {}  # type: Dict[str, List[Dict[str, Any]]]
    cam_by_cls = {}  # type: Dict[str, List[Dict[str, Any]]]

    for b in lidar_boxes:
        lidar_by_cls.setdefault(b["detection_name"], []).append(b)
    for b in camera_boxes:
        cam_by_cls.setdefault(b["detection_name"], []).append(b)

    fused = []  # type: List[Dict[str, Any]]
    all_classes = set(lidar_by_cls.keys()) | set(cam_by_cls.keys())

    for cls_name in sorted(all_classes):
        l_list = lidar_by_cls.get(cls_name, [])
        c_list = cam_by_cls.get(cls_name, [])

        if l_list and c_list:
            cost = np.zeros((len(l_list), len(c_list)), dtype=np.float64)
            for i, bl in enumerate(l_list):
                for j, bc in enumerate(c_list):
                    cost[i, j] = _bev_center_distance(bl, bc)

            row_ind, col_ind = linear_sum_assignment(cost)
            matched_l = set()
            matched_c = set()

            for i, j in zip(row_ind, col_ind):
                if cost[i, j] <= dist_thresh:
                    fused.append(
                        _merge_matched_pair(
                            l_list[i], c_list[j], weight_lidar, score_boost
                        )
                    )
                    matched_l.add(i)
                    matched_c.add(j)

            for i, bl in enumerate(l_list):
                if i not in matched_l:
                    copy_b = dict(bl)
                    copy_b["detection_score"] = float(
                        min(1.0, max(0.0, bl["detection_score"] * lidar_only_decay))
                    )
                    fused.append(copy_b)

            for j, bc in enumerate(c_list):
                if j not in matched_c and bc["detection_score"] >= camera_only_thresh:
                    copy_b = dict(bc)
                    copy_b["detection_score"] = float(
                        min(1.0, max(0.0, bc["detection_score"] * camera_only_decay))
                    )
                    fused.append(copy_b)
        elif l_list:
            for bl in l_list:
                copy_b = dict(bl)
                copy_b["detection_score"] = float(
                    min(1.0, max(0.0, bl["detection_score"] * lidar_only_decay))
                )
                fused.append(copy_b)
        else:
            for bc in c_list:
                if bc["detection_score"] >= camera_only_thresh:
                    copy_b = dict(bc)
                    copy_b["detection_score"] = float(
                        min(1.0, max(0.0, bc["detection_score"] * camera_only_decay))
                    )
                    fused.append(copy_b)

    fused = bev_center_nms(fused, dist_thresh=nms_dist_thresh)
    fused.sort(key=lambda b: float(b["detection_score"]), reverse=True)
    return fused[:max_boxes_per_sample]


def fuse_nuscenes_results(
    lidar_json_path: str,
    camera_json_path: str,
    output_json_path: str,
    fusion_params: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Dict[str, int]]:
    """Run late fusion across two nuScenes submission JSON files.

    Returns (output_json_path, summary_stats).
    """
    params = fusion_params or {}
    with open(lidar_json_path, "r", encoding="utf-8") as f:
        lidar_data = json.load(f)
    with open(camera_json_path, "r", encoding="utf-8") as f:
        cam_data = json.load(f)

    lidar_results = lidar_data["results"]
    cam_results = cam_data["results"]
    sample_tokens = sorted(set(lidar_results.keys()) | set(cam_results.keys()))

    fused_results = {}  # type: Dict[str, List[Dict[str, Any]]]
    total_lidar = 0
    total_cam = 0
    total_fused = 0

    for token in sample_tokens:
        l_boxes = lidar_results.get(token, [])
        c_boxes = cam_results.get(token, [])
        total_lidar += len(l_boxes)
        total_cam += len(c_boxes)

        merged = fuse_sample_boxes(
            l_boxes,
            c_boxes,
            weight_lidar=float(params.get("weight_lidar", 0.75)),
            dist_thresh=float(params.get("dist_thresh", 1.5)),
            score_boost=float(params.get("score_boost", 0.10)),
            lidar_only_decay=float(params.get("lidar_only_decay", 0.95)),
            camera_only_thresh=float(params.get("camera_only_thresh", 0.35)),
            camera_only_decay=float(params.get("camera_only_decay", 0.85)),
            nms_dist_thresh=float(params.get("nms_dist_thresh", 0.6)),
            max_boxes_per_sample=int(params.get("max_boxes_per_sample", 500)),
        )
        fused_results[token] = merged
        total_fused += len(merged)

    submission = {
        "meta": {
            "use_camera": True,
            "use_lidar": True,
            "use_radar": False,
            "use_map": False,
            "use_external": False,
        },
        "results": fused_results,
    }
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(submission, f)

    stats = {
        "num_samples": len(sample_tokens),
        "total_lidar_boxes": total_lidar,
        "total_camera_boxes": total_cam,
        "total_fused_boxes": total_fused,
    }
    return output_json_path, stats
