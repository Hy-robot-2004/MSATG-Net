
# -*- coding: utf-8 -*-
import csv
import numpy as np
from pathlib import Path

# ==================================================
# File paths
# ==================================================
ROOT = Path(".")

PRED_FILE = ROOT / "trd_export_A_30" / "instance_predictions.csv"

SELECT_FILE = (
    ROOT / "joint_confidence_eval_A_30"
    / "joint_confidence_scene_results.csv"
)

OUTPUT_FILE = (
    ROOT / "joint_confidence_eval_A_30"
    / "selected_instance_angle_results.csv"
)


def read_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def scene_key(value):
    return Path(str(value)).stem


def weighted_p50(errors, weights):
    """Weighted median, consistent with the previous evaluation."""

    order = np.argsort(errors, kind="stable")

    e = errors[order]
    w = weights[order]

    cumulative = np.cumsum(w)
    index = np.searchsorted(
        cumulative,
        0.5 * np.sum(w),
        side="left"
    )

    return float(e[min(index, len(e) - 1)])


def evaluate(errors, weights):

    valid = (
        np.isfinite(errors)
        & np.isfinite(weights)
        & (weights > 0)
    )

    e = errors[valid]
    w = weights[valid]

    if len(e) == 0 or w.sum() <= 0:
        raise ValueError("No valid positive Topness weights.")

    return {
        "Weighted_P50_deg": weighted_p50(e, w),

        "Weighted_Hit10_pct":
            float(np.sum(w * (e <= 10)) / w.sum() * 100),

        "Weighted_Hit20_pct":
            float(np.sum(w * (e <= 20)) / w.sum() * 100),

        "Mean_angle_error_deg":
            float(np.sum(e * w) / w.sum()),

        "Unweighted_P50_deg":
            float(np.median(e)),

        "Valid_instances": len(e),
        "Weight_sum": float(w.sum())
    }


def main():

    print("=" * 65)
    print("Selected-instance Weighted P50 Evaluation")
    print("=" * 65)

    pred_rows = read_csv(PRED_FILE)
    selected_rows = read_csv(SELECT_FILE)

    # Build instance lookup.
    lookup = {}

    for r in pred_rows:

        key = (
            scene_key(r["scene"]),
            int(r["instance_id"])
        )

        if key in lookup:
            raise ValueError(f"Duplicate instance: {key}")

        lookup[key] = (
            float(r["angle_abs_error_deg"]),
            float(r["gt_topness"])
        )

    methods = [
        "Geometry-only",
        "Topness-only",
        "Joint-confidence"
    ]

    output_rows = []

    for method in methods:

        rows = [
            r for r in selected_rows
            if r["method"] == method
        ]

        if len(rows) != 30:
            raise ValueError(
                f"{method}: expected 30 scenes, "
                f"got {len(rows)}"
            )

        errors = []
        weights = []

        for r in rows:

            key = (
                scene_key(r["scene"]),
                int(r["selected_instance"])
            )

            if key not in lookup:
                raise KeyError(
                    f"Instance not found: {key}"
                )

            angle_error, gt_topness = lookup[key]

            errors.append(angle_error)
            weights.append(gt_topness)

        errors = np.asarray(errors, dtype=float)
        weights = np.asarray(weights, dtype=float)

        result = evaluate(errors, weights)

        output = {
            "Ranking_strategy": method,
            "Scenes": len(rows),
            **result
        }

        output_rows.append(output)

        print("\n" + method)
        for key, value in result.items():
            print(f"{key:28s}: {value:.4f}")

    # Save CSV.
    with open(
        OUTPUT_FILE,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(output_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(output_rows)

    print("\n" + "=" * 65)
    print("[PASS] Evaluation completed.")
    print(f"Saved: {OUTPUT_FILE.resolve()}")
    print("=" * 65)


if __name__ == "__main__":
    main()
