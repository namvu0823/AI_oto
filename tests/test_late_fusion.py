"""Unit tests for src/late_fusion.py (CPU-only, no GPU or nuScenes needed)."""

import json
import math
import os
import tempfile

from src.late_fusion import (
    bev_center_nms,
    fuse_nuscenes_results,
    fuse_sample_boxes,
    quaternion_to_yaw,
    weighted_average_yaw,
    yaw_to_quaternion,
)


def _make_box(
    x,
    y,
    z=0.0,
    w=2.0,
    l=4.5,
    h=1.6,
    yaw=0.0,
    cls="car",
    score=0.8,
    sample_token="tok_001",
):
    return {
        "sample_token": sample_token,
        "translation": [x, y, z],
        "size": [w, l, h],
        "rotation": yaw_to_quaternion(yaw),
        "velocity": [1.0, 0.0],
        "detection_name": cls,
        "detection_score": score,
        "attribute_name": "vehicle.moving",
    }


def test_yaw_roundtrip_and_wraparound():
    yaw = math.radians(175.0)
    recovered = quaternion_to_yaw(yaw_to_quaternion(yaw))
    assert abs(recovered - yaw) < 1e-6

    avg = weighted_average_yaw(math.radians(179.0), math.radians(-179.0), 0.5, 0.5)
    assert abs(abs(avg) - math.pi) < 1e-3


def test_matched_pair_fuses_and_boosts_score():
    lidar = [_make_box(10.0, 5.0, score=0.70, cls="car")]
    cam = [_make_box(10.4, 5.2, score=0.60, cls="car")]
    fused = fuse_sample_boxes(lidar, cam, weight_lidar=0.75, dist_thresh=1.5, score_boost=0.10)
    assert len(fused) == 1
    assert 10.0 < fused[0]["translation"][0] < 10.4
    assert fused[0]["detection_score"] <= 1.0
    assert fused[0]["detection_score"] > 0.70


def test_unmatched_retention_rules():
    lidar = [_make_box(10.0, 0.0, score=0.80, cls="car")]
    cam = [
        _make_box(30.0, 0.0, score=0.50, cls="pedestrian"),
        _make_box(40.0, 0.0, score=0.20, cls="pedestrian"),  # filtered below thresh
    ]
    fused = fuse_sample_boxes(
        lidar,
        cam,
        dist_thresh=1.5,
        lidar_only_decay=0.95,
        camera_only_thresh=0.35,
        camera_only_decay=0.85,
    )
    assert len(fused) == 2
    scores = {b["detection_name"]: b["detection_score"] for b in fused}
    assert abs(scores["car"] - 0.80 * 0.95) < 1e-6
    assert abs(scores["pedestrian"] - 0.50 * 0.85) < 1e-6


def test_empty_inputs():
    assert fuse_sample_boxes([], []) == []
    lidar = [_make_box(1.0, 2.0, score=0.5)]
    fused = fuse_sample_boxes(lidar, [])
    assert len(fused) == 1


def test_bev_nms_suppresses_duplicates():
    boxes = [
        _make_box(5.0, 5.0, score=0.9, cls="car"),
        _make_box(5.2, 5.1, score=0.6, cls="car"),
        _make_box(5.2, 5.1, score=0.7, cls="truck"),  # different class kept
    ]
    kept = bev_center_nms(boxes, dist_thresh=0.6)
    assert len(kept) == 2


def test_fuse_nuscenes_results_schema():
    with tempfile.TemporaryDirectory() as tmpdir:
        l_path = os.path.join(tmpdir, "lidar.json")
        c_path = os.path.join(tmpdir, "cam.json")
        o_path = os.path.join(tmpdir, "fused.json")

        payload_l = {"meta": {}, "results": {"tok_001": [_make_box(10.0, 2.0, score=0.8)]}}
        payload_c = {"meta": {}, "results": {"tok_001": [_make_box(10.2, 2.1, score=0.7)]}}
        with open(l_path, "w", encoding="utf-8") as f:
            json.dump(payload_l, f)
        with open(c_path, "w", encoding="utf-8") as f:
            json.dump(payload_c, f)

        _, stats = fuse_nuscenes_results(l_path, c_path, o_path)
        assert stats["num_samples"] == 1
        assert stats["total_fused_boxes"] == 1

        with open(o_path, "r", encoding="utf-8") as f:
            out = json.load(f)
        assert out["meta"]["use_camera"] is True
        assert out["meta"]["use_lidar"] is True
        assert "tok_001" in out["results"]
