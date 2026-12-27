"""Evaluation helpers wrapping nuscenes-devkit for fair comparison & distance analysis."""

import csv
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple


NUSCENES_DEFAULT_CLASSES = [
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
]


def check_mini_split_overlap() -> Dict[str, Any]:
    """Check whether mini_train/mini_val overlap official nuScenes train/val splits."""
    from nuscenes.utils import splits

    mini_train = set(splits.mini_train)
    mini_val = set(splits.mini_val)
    official_train = set(splits.train)
    official_val = set(splits.val)

    return {
        "mini_train_count": len(mini_train),
        "mini_val_count": len(mini_val),
        "mini_val_scenes": sorted(mini_val),
        "mini_val_in_official_train": sorted(mini_val & official_train),
        "mini_val_in_official_val": sorted(mini_val & official_val),
        "mini_train_in_official_train": len(mini_train & official_train),
        "mini_train_in_official_val": len(mini_train & official_val),
    }


def export_ground_truth_submission(
    nusc: Any,
    eval_set: str,
    output_json_path: str,
) -> str:
    """Export ground-truth annotations as a submission JSON for Oracle Check (expect mAP=1.0, NDS=1.0)."""
    from nuscenes.eval.detection.utils import category_to_detection_name
    from nuscenes.utils import splits

    scene_names = set(getattr(splits, eval_set))
    results = {}  # type: Dict[str, List[Dict[str, Any]]]

    for sample in nusc.sample:
        scene = nusc.get("scene", sample["scene_token"])
        if scene["name"] not in scene_names:
            continue
        token = sample["token"]
        boxes = []  # type: List[Dict[str, Any]]
        for ann_token in sample["anns"]:
            ann = nusc.get("sample_annotation", ann_token)
            det_name = category_to_detection_name(ann["category_name"])
            if det_name is None:
                continue
            attr_name = ""
            if ann["attribute_tokens"]:
                attr_name = nusc.get("attribute", ann["attribute_tokens"][0])["name"]
            vel = nusc.box_velocity(ann_token)[:2]
            vel_list = [
                0.0 if math.isnan(float(vel[0])) else float(vel[0]),
                0.0 if math.isnan(float(vel[1])) else float(vel[1]),
            ]
            boxes.append(
                {
                    "sample_token": token,
                    "translation": [float(v) for v in ann["translation"]],
                    "size": [float(v) for v in ann["size"]],
                    "rotation": [float(v) for v in ann["rotation"]],
                    "velocity": vel_list,
                    "detection_name": det_name,
                    "detection_score": 1.0,
                    "attribute_name": attr_name,
                }
            )
        results[token] = boxes

    submission = {
        "meta": {
            "use_camera": True,
            "use_lidar": True,
            "use_radar": False,
            "use_map": False,
            "use_external": False,
        },
        "results": results,
    }
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(submission, f)
    return output_json_path


def run_nuscenes_eval(
    nusc: Any,
    result_path: str,
    output_dir: str,
    eval_set: str = "mini_val",
    eval_version: str = "detection_cvpr_2019",
    verbose: bool = False,
) -> Dict[str, Any]:
    """Run official NuScenesEval and return compact summary dictionary."""
    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.evaluate import NuScenesEval

    os.makedirs(output_dir, exist_ok=True)
    cfg = config_factory(eval_version)
    nusc_eval = NuScenesEval(
        nusc,
        config=cfg,
        result_path=result_path,
        eval_set=eval_set,
        output_dir=output_dir,
        verbose=verbose,
    )
    metrics_summary = nusc_eval.main(render_curves=False)
    tp_errors = metrics_summary.get("tp_errors", {})
    return {
        "mAP": float(metrics_summary["mean_ap"]),
        "NDS": float(metrics_summary["nd_score"]),
        "mATE": float(tp_errors.get("trans_err", float("nan"))),
        "mASE": float(tp_errors.get("scale_err", float("nan"))),
        "mAOE": float(tp_errors.get("orient_err", float("nan"))),
        "mAVE": float(tp_errors.get("vel_err", float("nan"))),
        "mAAE": float(tp_errors.get("attr_err", float("nan"))),
        "label_aps": metrics_summary.get("label_aps", {}),
        "mean_dist_aps": metrics_summary.get("mean_dist_aps", {}),
    }


def _ego_distance_xy(nusc: Any, sample_token: str, translation: List[float]) -> float:
    sample = nusc.get("sample", sample_token)
    lidar_sd = nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
    ego_pose = nusc.get("ego_pose", lidar_sd["ego_pose_token"])
    dx = translation[0] - ego_pose["translation"][0]
    dy = translation[1] - ego_pose["translation"][1]
    return math.hypot(dx, dy)


def compute_recall_precision_by_distance(
    nusc: Any,
    result_path: str,
    eval_set: str = "mini_val",
    distance_bins: Optional[List[Tuple[float, float]]] = None,
    match_dist_thresh: float = 2.0,
    score_thresh: float = 0.25,
) -> List[Dict[str, Any]]:
    """Compute per-distance-band greedy precision/recall/F1 and mean center error.

    Fast diagnostic breakdown complementing official NuScenesEval.
    """
    from nuscenes.eval.detection.utils import category_to_detection_name
    from nuscenes.utils import splits

    bins = distance_bins or [(0.0, 20.0), (20.0, 40.0), (40.0, 100.0)]
    scene_names = set(getattr(splits, eval_set))

    with open(result_path, "r", encoding="utf-8") as f:
        preds_all = json.load(f)["results"]

    rows = []  # type: List[Dict[str, Any]]
    for d_min, d_max in bins:
        tp = 0
        fp = 0
        fn = 0
        err_sum = 0.0

        for sample in nusc.sample:
            scene = nusc.get("scene", sample["scene_token"])
            if scene["name"] not in scene_names:
                continue
            token = sample["token"]

            gts = []
            for ann_token in sample["anns"]:
                ann = nusc.get("sample_annotation", ann_token)
                det_name = category_to_detection_name(ann["category_name"])
                if det_name is None:
                    continue
                dist = _ego_distance_xy(nusc, token, ann["translation"])
                if d_min <= dist < d_max:
                    gts.append({"cls": det_name, "xy": ann["translation"][:2], "used": False})

            preds = []
            for b in preds_all.get(token, []):
                if float(b["detection_score"]) < score_thresh:
                    continue
                dist = _ego_distance_xy(nusc, token, b["translation"])
                if d_min <= dist < d_max:
                    preds.append(b)
            preds.sort(key=lambda b: float(b["detection_score"]), reverse=True)

            for p in preds:
                best_idx = -1
                best_d = match_dist_thresh + 1e-9
                for idx, g in enumerate(gts):
                    if g["used"] or g["cls"] != p["detection_name"]:
                        continue
                    d = math.hypot(
                        p["translation"][0] - g["xy"][0],
                        p["translation"][1] - g["xy"][1],
                    )
                    if d <= match_dist_thresh and d < best_d:
                        best_d = d
                        best_idx = idx
                if best_idx >= 0:
                    gts[best_idx]["used"] = True
                    tp += 1
                    err_sum += best_d
                else:
                    fp += 1

            fn += sum(1 for g in gts if not g["used"])

        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        mean_err = err_sum / float(tp) if tp > 0 else float("nan")
        rows.append(
            {
                "range_m": "{:.0f}-{:.0f}".format(d_min, d_max),
                "gt_count": tp + fn,
                "pred_count": tp + fp,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "mean_center_err_m": round(mean_err, 4) if not math.isnan(mean_err) else None,
            }
        )
    return rows


def save_rows_to_csv(rows: List[Dict[str, Any]], csv_path: str) -> str:
    """Write a list of flat dictionaries to CSV."""
    if not rows:
        return csv_path
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def verify_consistent_sample_tokens(json_paths: List[str]) -> Dict[str, Any]:
    """Check that all prediction JSON files share the exact same sample_token set."""
    token_sets = {}  # type: Dict[str, set]
    for path in json_paths:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        token_sets[os.path.basename(path)] = set(data["results"].keys())

    ref_name = os.path.basename(json_paths[0])
    ref_tokens = token_sets[ref_name]
    all_equal = all(tokens == ref_tokens for tokens in token_sets.values())
    counts = {name: len(tokens) for name, tokens in token_sets.items()}
    return {
        "all_equal": all_equal,
        "reference": ref_name,
        "reference_count": len(ref_tokens),
        "counts": counts,
    }
