
# -*- coding: utf-8 -*-
"""
MSATG-Net: Joint Confidence Candidate Selection Evaluation

Three ranking strategies:
1. Geometry-only:
   Rank by candidate-level geometric quality q.

2. Topness-only:
   Rank by instance-level predicted Topness t.
   Use geometric quality q to select candidates within
   instances and break equal-Topness ties.

3. Joint-confidence:
   Rank by 0.6*q + 0.4*t.

All methods use:
- The same exported scene predictions
- The same candidate filtering
- The same global spatial NMS
- The same evaluation ground truth

No training or GPU inference is performed.
"""

import argparse
import csv
from pathlib import Path

import numpy as np


# ============================================================
# Configuration
# ============================================================

ALPHA = 0.6
SCORE_THRESH = 0.05
NMS_RADIUS = 0.02
MAX_GRASPS = 10
MIN_INSTANCE_POINTS = 50


# ============================================================
# Utility functions
# ============================================================

def axial_error_deg(pred, gt):
    """180-degree-periodic orientation error."""

    diff = (pred - gt + np.pi / 2) % np.pi - np.pi / 2

    return float(np.degrees(abs(diff)))


def load_scene(path):

    with np.load(path, allow_pickle=False) as d:

        required = [
            "points",
            "gt_instance_ids",
            "pred_score",
            "pred_angle_rad",
            "pred_width",
            "pred_topness",
            "gt_score",
            "gt_angle",
            "gt_width",
            "gt_instance_topness",
            "instance_ids_sorted"
        ]

        missing = [k for k in required if k not in d.files]

        if missing:
            raise KeyError(
                f"{path.name}: missing fields {missing}"
            )

        data = {
            k: np.asarray(d[k]).copy()
            for k in required
        }

    p = data["points"].astype(float)
    ids = data["gt_instance_ids"].astype(int)

    q = data["pred_score"].astype(float)
    angle = data["pred_angle_rad"].astype(float)
    width = data["pred_width"].astype(float)
    top = data["pred_topness"].astype(float)

    gt_score = data["gt_score"].astype(float)
    gt_angle = data["gt_angle"].astype(float)
    gt_width = data["gt_width"].astype(float)

    instance_ids = data["instance_ids_sorted"].astype(int)
    gt_topness = data["gt_instance_topness"].astype(float)

    n = len(ids)

    if p.shape != (n, 3):
        raise ValueError(
            f"{path.name}: invalid points shape {p.shape}"
        )

    arrays = {
        "pred_score": q,
        "pred_angle_rad": angle,
        "pred_width": width,
        "pred_topness": top,
        "gt_score": gt_score,
        "gt_angle": gt_angle,
        "gt_width": gt_width
    }

    for name, arr in arrays.items():

        if arr.shape != (n,):
            raise ValueError(
                f"{path.name}: {name} shape mismatch"
            )

    all_values = [
        p, q, angle, width, top,
        gt_score, gt_angle, gt_width, gt_topness
    ]

    if not all(np.isfinite(x).all() for x in all_values):
        raise ValueError(
            f"{path.name}: non-finite values"
        )

    actual_ids = np.unique(ids)

    if not np.array_equal(instance_ids, actual_ids):
        raise ValueError(
            f"{path.name}: instance ID mapping mismatch"
        )

    if len(gt_topness) != len(instance_ids):
        raise ValueError(
            f"{path.name}: GT Topness mapping mismatch"
        )

    gt_top_map = dict(
        zip(
            instance_ids.tolist(),
            gt_topness.tolist()
        )
    )

    return {
        "points": p,
        "ids": ids,
        "q": q,
        "angle": angle,
        "width": width,
        "top": top,
        "gt_score": gt_score,
        "gt_angle": gt_angle,
        "gt_width": gt_width,
        "gt_top_map": gt_top_map,
        "instance_ids": instance_ids
    }


# ============================================================
# Candidate generation
# ============================================================

def generate_candidates(data):

    ids = data["ids"]
    q = data["q"]
    top = data["top"]

    candidates = []

    skipped_instances = 0

    for uid in data["instance_ids"]:

        ix = np.flatnonzero(ids == uid)

        if len(ix) < MIN_INSTANCE_POINTS:

            skipped_instances += 1
            continue

        # Instance-level Topness aggregation.
        instance_topness = float(
            np.median(top[ix])
        )

        # Same candidate filtering for all strategies.
        valid = ix[
            q[ix] > SCORE_THRESH
        ]

        # Fallback: retain the highest-quality point.
        if len(valid) == 0:

            valid = np.array([
                ix[np.argmax(q[ix])]
            ])

        for i in valid:

            quality = float(q[i])

            candidates.append({

                "instance_id": int(uid),

                "point_index": int(i),

                "q": quality,

                "topness": instance_topness,

                "joint": (
                    ALPHA * quality
                    + (1.0 - ALPHA) * instance_topness
                )

            })

    return candidates, skipped_instances


# ============================================================
# Ranking and global NMS
# ============================================================

def global_nms(candidates, points, ranking_key):

    """
    Geometry-only:
        q first.

    Topness-only:
        Instance Topness first.
        q is used only for candidate selection within
        instances and tie-breaking.

    Joint-confidence:
        0.6*q + 0.4*t first.
    """

    if ranking_key == "topness":

        ordered = sorted(
            candidates,
            key=lambda x: (
                -x["topness"],
                -x["q"],
                x["point_index"]
            )
        )

    elif ranking_key in ("q", "joint"):

        ordered = sorted(
            candidates,
            key=lambda x: (
                -x[ranking_key],
                x["point_index"]
            )
        )

    else:

        raise ValueError(
            f"Unknown ranking key: {ranking_key}"
        )

    kept = []

    for candidate in ordered:

        idx = candidate["point_index"]

        center = points[idx]

        too_close = any(

            np.linalg.norm(
                center - points[item["point_index"]]
            ) < NMS_RADIUS

            for item in kept

        )

        if not too_close:

            kept.append(candidate)

        if len(kept) >= MAX_GRASPS:

            break

    return kept


# ============================================================
# Evaluate selected candidate
# ============================================================

def evaluate_selected(data, candidate):

    idx = candidate["point_index"]

    uid = candidate["instance_id"]

    return {

        "selected_instance": uid,

        "selected_point": idx,

        "predicted_q": candidate["q"],

        "predicted_topness": candidate["topness"],

        "joint_score": candidate["joint"],

        "selected_gt_topness":
            data["gt_top_map"][uid],

        "selected_gt_score":
            float(data["gt_score"][idx]),

        "angle_error_deg":
            axial_error_deg(
                data["angle"][idx],
                data["gt_angle"][idx]
            ),

        "width_abs_error":
            abs(
                float(data["width"][idx])
                - float(data["gt_width"][idx])
            )

    }


# ============================================================
# CSV
# ============================================================

def write_csv(path, rows):

    if not rows:
        raise ValueError(
            f"No rows to save: {path}"
        )

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()

        writer.writerows(rows)


def mean(rows, key):

    return float(
        np.mean([
            r[key] for r in rows
        ])
    )


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input_dir",
        default=r".\trd_export_A_30\scene_npz"
    )

    parser.add_argument(
        "--output_dir",
        default=r".\joint_confidence_eval_A_30"
    )

    args = parser.parse_args()

    input_dir = Path(args.input_dir)

    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    files = sorted(
        input_dir.glob("*.npz")
    )

    if not files:

        raise FileNotFoundError(
            f"No NPZ files found in {input_dir}"
        )

    scene_rows = []

    skipped_total = 0

    methods = [
        "Geometry-only",
        "Topness-only",
        "Joint-confidence"
    ]

    print("=" * 65)
    print("Joint Confidence Ranking Evaluation")
    print("=" * 65)

    print(f"Scenes: {len(files)}")
    print(f"Alpha: {ALPHA}")
    print(f"Score threshold: {SCORE_THRESH}")
    print(f"Global NMS radius: {NMS_RADIUS}")
    print(f"Maximum candidates: {MAX_GRASPS}")

    print()

    # --------------------------------------------------------
    # Evaluate all scenes
    # --------------------------------------------------------

    for number, path in enumerate(files, 1):

        data = load_scene(path)

        candidates, skipped = generate_candidates(data)

        skipped_total += skipped

        if not candidates:

            raise RuntimeError(
                f"No valid candidates in {path.name}"
            )

        # Three ranking strategies.
        geom_kept = global_nms(
            candidates,
            data["points"],
            "q"
        )

        top_kept = global_nms(
            candidates,
            data["points"],
            "topness"
        )

        joint_kept = global_nms(
            candidates,
            data["points"],
            "joint"
        )

        if not geom_kept or not top_kept or not joint_kept:

            raise RuntimeError(
                f"NMS returned no candidate: {path.name}"
            )

        # Evaluate the highest-ranked candidate.
        geom = evaluate_selected(
            data,
            geom_kept[0]
        )

        top = evaluate_selected(
            data,
            top_kept[0]
        )

        joint = evaluate_selected(
            data,
            joint_kept[0]
        )

        results = [
            ("Geometry-only", geom, geom_kept),
            ("Topness-only", top, top_kept),
            ("Joint-confidence", joint, joint_kept)
        ]

        for method, result, kept in results:

            scene_rows.append({

                "scene": path.stem,

                "method": method,

                **result,

                "candidates_before_nms":
                    len(candidates),

                "candidates_after_nms":
                    len(kept)

            })

        print(

            f"[{number:02d}/{len(files):02d}] "
            f"{path.name} | "

            f"Geometry ID={geom['selected_instance']} | "

            f"Topness ID={top['selected_instance']} | "

            f"Joint ID={joint['selected_instance']}"

        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    method_rows = {

        method: [
            r for r in scene_rows
            if r["method"] == method
        ]

        for method in methods

    }

    metrics = [

        (
            "selected_gt_topness",
            "Selected GT Topness"
        ),

        (
            "selected_gt_score",
            "Selected GT Geometry Score"
        ),

        (
            "angle_error_deg",
            "Selected Angle Error (deg)"
        ),

        (
            "width_abs_error",
            "Selected Width Error"
        )

    ]

    summary = []

    for method in methods:

        rows = method_rows[method]

        result = {

            "method": method,

            "scenes": len(rows)

        }

        for key, label in metrics:

            result[key] = mean(
                rows,
                key
            )

        summary.append(result)

    # --------------------------------------------------------
    # Print final results
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("FINAL RESULTS")
    print("=" * 65)

    for result in summary:

        print(f"\n{result['method']}")

        print(
            f"Scenes: {result['scenes']}"
        )

        for key, label in metrics:

            print(
                f"{label:32s}: "
                f"{result[key]:.6f}"
            )

    # --------------------------------------------------------
    # Selection comparison
    # --------------------------------------------------------

    geom_rows = method_rows["Geometry-only"]

    print("\n" + "=" * 65)
    print("SELECTION COMPARISON")
    print("=" * 65)

    for method in [
        "Topness-only",
        "Joint-confidence"
    ]:

        rows = method_rows[method]

        changed = sum(

            a["selected_instance"]
            != b["selected_instance"]

            for a, b in zip(
                geom_rows,
                rows
            )

        )

        higher = sum(

            b["selected_gt_topness"]
            > a["selected_gt_topness"]

            for a, b in zip(
                geom_rows,
                rows
            )

        )

        print(f"\n{method} vs Geometry-only")

        print(
            f"Changed selected instance: "
            f"{changed}/{len(files)}"
        )

        print(
            f"Higher GT Topness: "
            f"{higher}/{len(files)}"
        )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    write_csv(

        output_dir /
        "joint_confidence_scene_results.csv",

        scene_rows

    )

    write_csv(

        output_dir /
        "joint_confidence_summary.csv",

        summary

    )

    print("\n" + "=" * 65)
    print("[PASS] Evaluation completed.")
    print(
        f"Results saved to: "
        f"{output_dir.resolve()}"
    )
    print("=" * 65)

    print(
        f"Skipped small instances (<"
        f"{MIN_INSTANCE_POINTS} points): "
        f"{skipped_total}"
    )


if __name__ == "__main__":

    main()
