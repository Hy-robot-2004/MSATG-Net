# -*- coding: utf-8 -*-
"""
Robustness evaluation for the current MSA-DGCNN sandbag instance-segmentation model.

Uses the current project pipeline:
  - test_eval1.py: model construction, strict checkpoint loading, input adaptation,
    deterministic dataset wrapper, and Hungarian-matching instance metrics.
  - model5.py / dataloader.py are imported by test_eval1.py.

No training is performed. One checkpoint is loaded once and evaluated under:
  (a) Gaussian noise,
  (b) translation,
  (c) point-cloud downsampling,
  (d) metric retention under the most severe perturbation in each group.

Run from the project directory containing test_eval1.py:
    python robustness_sensitivity_msa.py

Default configuration matches the current MSA-DGCNN experiment.
"""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import test_eval1 as evaluator


# ---------------------------------------------------------------------
# Experiment settings used for the original Figure S2.
# Noise and translation are applied to XYZ only, in normalized
# coordinate units. Normals (if input_dim=6) are left unchanged.
# ---------------------------------------------------------------------
GAUSSIAN_SIGMAS = [0.000, 0.005, 0.010, 0.015, 0.020]
TRANSLATION_BOUNDS = [0.00, 0.02, 0.05, 0.08, 0.10]
DOWNSAMPLE_RATIOS = [1.00, 0.90, 0.80, 0.70, 0.60]

BLUE = "#1f77b4"
RED = "#d62728"
GREY = "#777777"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Robustness evaluation for the current MSA-DGCNN model"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=r"exp_sandbag_Ablation_MS_Attention\best_model.pth",
        help="Current MSA-DGCNN best_model.pth",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=r"C:\zong\msgra\DGCNN\processed_data",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test"],
        help="Use val to reproduce the original synthetic validation-set analysis.",
    )
    parser.add_argument("--input_dim", type=int, default=3, choices=[3, 6])
    parser.add_argument("--num_points", type=int, default=4096)
    parser.add_argument("--k_local", type=int, default=20)
    parser.add_argument("--k_global", type=int, default=50)
    parser.add_argument("--emb_dim", type=int, default=3)
    parser.add_argument("--bandwidth", type=float, default=0.12)
    parser.add_argument("--iou_threshold", type=float, default=0.50)
    parser.add_argument("--ignore_label", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out_dir", type=str, default="robustness_sensitivity")
    parser.add_argument("--translation_repeats", type=int, default=3,
                        help="Number of random translation realizations per severity.")
    return parser.parse_args()


def make_eval_args(a):
    return SimpleNamespace(
        model="msa_dgcnn",
        model_path=a.model_path,
        dataset="sandbag",
        data_path=a.data_path,
        test_list="",
        split=a.split,
        num_classes=1,
        input_dim=a.input_dim,
        num_points=a.num_points,
        k_local=a.k_local,
        k_global=a.k_global,
        emb_dim=a.emb_dim,
        use_ms=True,
        use_att=True,
        use_repsurf=False,
        bandwidth=a.bandwidth,
        iou_threshold=a.iou_threshold,
        ignore_label=a.ignore_label,
        seed=a.seed,
        warmup=2,
        batch_size=1,
    )


def get_scene_points_and_labels(dataset, index, input_dim, device):
    """Read one deterministic scene and adapt it to the trained input size."""
    item = dataset[index]
    points = torch.as_tensor(item[0]).float()

    if points.ndim != 2:
        raise ValueError(
            f"Expected one scene as [C, N], got shape {tuple(points.shape)}"
        )

    points = points.unsqueeze(0)
    points = evaluator.adapt_input_channels(points, input_dim)
    points = points.to(device=device, dtype=torch.float32)

    labels = torch.as_tensor(item[2]).reshape(-1).long()
    if labels.numel() != points.shape[-1]:
        raise ValueError(
            f"Point/label count mismatch in scene {index}: "
            f"{points.shape[-1]} points vs {labels.numel()} labels"
        )
    return points, labels


def perturb_scene(points, labels, mode, severity, scene_index, args, device, repeat_index=0):
    """
    Apply a deterministic, paired perturbation.

    Gaussian noise:
      The same standard-normal noise field is scaled by each sigma.

    Translation:
      The same per-scene direction is scaled by each translation bound;
      each XYZ axis is sampled uniformly from [-s, s].

    Downsampling:
      One per-scene random permutation is reused for every ratio. Lower
      ratios are therefore nested subsets of the higher-ratio point sets.
    """
    points = points.clone()
    labels = labels.clone()
    n_points = points.shape[-1]

    if mode == "gaussian" and severity > 0:
        rng = np.random.default_rng(args.seed + 1000003 * scene_index + 10000019 * repeat_index + 101)
        standard_noise = rng.standard_normal((3, n_points)).astype(np.float32)
        noise = torch.from_numpy(standard_noise).to(device).unsqueeze(0)
        points[:, :3, :] += float(severity) * noise

    elif mode == "translation" and severity > 0:
        rng = np.random.default_rng(args.seed + 1000003 * scene_index + 10000019 * repeat_index + 211)
        unit_translation = rng.uniform(-1.0, 1.0, size=(3, 1)).astype(np.float32)
        translation = (
            torch.from_numpy(unit_translation).to(device).unsqueeze(0)
            * float(severity)
        )
        points[:, :3, :] += translation

    elif mode == "downsample":
        keep_num = max(2, int(round(n_points * float(severity))))
        rng = np.random.default_rng(args.seed + 1000003 * scene_index + 307)
        selected = np.sort(rng.permutation(n_points)[:keep_num])

        point_indices = torch.as_tensor(selected, dtype=torch.long, device=device)
        label_indices = torch.as_tensor(selected, dtype=torch.long)
        points = points.index_select(2, point_indices)
        labels = labels.index_select(0, label_indices)

    return points, labels


def evaluate_condition(model, dataset, args, device, mode=None, severity=0.0, repeat_index=0):
    """Macro-average the current test_eval1.py instance metrics over scenes."""
    scene_miou = []
    scene_precision = []
    scene_recall = []
    scene_recall_75 = []
    scene_f1 = []

    model.eval()
    with torch.no_grad():
        for scene_index in range(len(dataset)):
            points, labels = get_scene_points_and_labels(
                dataset, scene_index, args.input_dim, device
            )

            if mode is not None:
                points, labels = perturb_scene(
                    points, labels, mode, severity, scene_index, args, device, repeat_index=repeat_index
                )

            pred_offsets = model(points)
            pred_centres = points[:, :3, :] + pred_offsets

            shifted_points = (
                pred_centres[0]
                .detach()
                .cpu()
                .numpy()
                .T
                .astype(np.float64, copy=False)
            )
            gt_labels = labels.cpu().numpy().reshape(-1)

            # Same clustering configuration as test_eval1.py.
            pred_labels = evaluator.MeanShift(
                bandwidth=args.bandwidth,
                bin_seeding=True,
                n_jobs=1,
            ).fit_predict(shifted_points)

            metrics = evaluator.instance_metrics(
                pred_labels,
                gt_labels,
                iou_threshold=args.iou_threshold,
                ignore_label=args.ignore_label,
            )
            scene_miou.append(metrics["miou"])
            scene_precision.append(metrics["precision"])
            scene_recall.append(metrics["recall"])
            scene_recall_75.append(metrics["recall_75"])
            scene_f1.append(metrics["f1"])

    if not scene_miou:
        raise RuntimeError("No scenes were evaluated. Check the dataset split/path.")

    return {
        "miou": float(np.mean(scene_miou)),
        "precision_050": float(np.mean(scene_precision)),
        "recall_050": float(np.mean(scene_recall)),
        "recall_075": float(np.mean(scene_recall_75)),
        "f1_050": float(np.mean(scene_f1)),
        "num_scenes": int(len(scene_miou)),
    }


def evaluate_sweep(model, dataset, args, device, mode, severities, baseline, repeats=1):
    rows = []
    for severity in severities:
        # The clean baseline is evaluated only once and reused for all
        # zero-noise / zero-translation / full-point conditions.
        if (
            (mode in ("gaussian", "translation") and float(severity) == 0.0)
            or (mode == "downsample" and float(severity) == 1.0)
        ):
            metrics = dict(baseline)
        else:
            repeated_metrics = [
                evaluate_condition(
                    model, dataset, args, device,
                    mode=mode, severity=severity, repeat_index=repeat_index
                )
                for repeat_index in range(repeats)
            ]
            metric_keys = [
                "miou", "precision_050", "recall_050",
                "recall_075", "f1_050"
            ]
            metrics = {
                key: float(np.mean([item[key] for item in repeated_metrics]))
                for key in metric_keys
            }
            metrics["num_scenes"] = repeated_metrics[0]["num_scenes"]

        row = {"severity": float(severity), **metrics}
        rows.append(row)
        print(
            f"[{mode}] severity={severity:.3f} | "
            f"mIoU={metrics['miou'] * 100:.2f}% | "
            f"Recall@0.50={metrics['recall_050'] * 100:.2f}%"
        )
    return rows


def save_metrics_csv(gaussian_rows, translation_rows, downsample_rows, out_dir):
    path = out_dir / "robustness_metrics.csv"
    fields = [
        "perturbation",
        "severity",
        "miou",
        "precision_050",
        "recall_050",
        "recall_075",
        "f1_050",
        "num_scenes",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for name, rows in (
            ("gaussian_noise", gaussian_rows),
            ("translation", translation_rows),
            ("downsampling", downsample_rows),
        ):
            for row in rows:
                writer.writerow({"perturbation": name, **row})
    return path


def retention_value(perturbed, baseline):
    if baseline <= 0:
        return float("nan")
    return float(perturbed / baseline * 100.0)


def make_retention_rows(baseline, gaussian_rows, translation_rows, downsample_rows):
    # Most severe settings correspond to the last entry in each ordered sweep.
    severe = [
        ("Downsampling\n(1.00 → 0.60)", downsample_rows[-1]),
        ("Gaussian noise\n(0.000 → 0.020)", gaussian_rows[-1]),
        ("Translation\n(0.00 → 0.10)", translation_rows[-1]),
    ]
    rows = []
    for label, metrics in severe:
        rows.append({
            "disturbance": label.replace("\n", " "),
            "miou_retention": retention_value(metrics["miou"], baseline["miou"]),
            "recall_050_retention": retention_value(
                metrics["recall_050"], baseline["recall_050"]
            ),
        })
    return rows


def save_retention_csv(rows, out_dir):
    path = out_dir / "robustness_retention.csv"
    fields = ["disturbance", "miou_retention", "recall_050_retention"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def set_paper_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })


def padded_limits(values, lower_bound=0.0, upper_bound=100.0):
    values = [float(v) for v in values if np.isfinite(v)]
    if not values:
        return lower_bound, upper_bound
    vmin, vmax = min(values), max(values)
    span = max(vmax - vmin, 1.5)
    pad = max(span * 0.14, 0.45)
    lo = max(lower_bound, vmin - pad)
    hi = min(upper_bound, vmax + pad)
    if hi <= lo:
        hi = min(upper_bound, lo + 1.0)
    return lo, hi


def save_curve_figure(
    rows,
    x_label,
    caption,
    filename,
    out_dir,
    reverse_x=False,
    x_format=None,
):
    x = [row["severity"] for row in rows]
    miou = [row["miou"] * 100.0 for row in rows]
    recall = [row["recall_050"] * 100.0 for row in rows]

    fig, ax1 = plt.subplots(figsize=(5.35, 3.15), dpi=160)

    line1, = ax1.plot(
        x, miou,
        color=BLUE, linestyle="-", marker="o",
        linewidth=1.8, markersize=4.4,
        label="Instance mIoU", zorder=3,
    )
    ax1.set_xlabel(x_label, labelpad=5)
    ax1.set_ylabel("Instance mIoU (%)", color=BLUE, labelpad=5)
    ax1.tick_params(axis="y", labelcolor=BLUE, width=0.75, length=3)
    ax1.tick_params(axis="x", width=0.75, length=3)
    ax1.set_xticks(x)
    if x_format is not None:
        ax1.set_xticklabels([x_format(v) for v in x])
    ax1.set_ylim(*padded_limits(miou))
    ax1.grid(True, axis="both", linestyle=":", linewidth=0.65, alpha=0.5)
    ax1.set_axisbelow(True)

    ax2 = ax1.twinx()
    line2, = ax2.plot(
        x, recall,
        color=RED, linestyle="--", marker="s",
        linewidth=1.7, markersize=4.1,
        label="Recall@0.50", zorder=3,
    )
    ax2.set_ylabel("Recall@0.50 (%)", color=RED, labelpad=5)
    ax2.tick_params(axis="y", labelcolor=RED, width=0.75, length=3)
    ax2.set_ylim(*padded_limits(recall))

    if reverse_x:
        ax1.invert_xaxis()

    ax1.legend(
        [line1, line2],
        [line1.get_label(), line2.get_label()],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.19),
        ncol=2,
        frameon=False,
        handlelength=2.0,
        columnspacing=1.1,
        borderaxespad=0.0,
    )

    ax1.text(
        0.5, -0.36, caption,
        transform=ax1.transAxes,
        ha="center", va="top",
        fontsize=9,
    )
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    fig.subplots_adjust(left=0.14, right=0.86, top=0.78, bottom=0.29)
    png_path = out_dir / f"{filename}.png"
    pdf_path = out_dir / f"{filename}.pdf"
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def save_retention_figure(rows, out_dir):
    labels = [
        "Downsampling\n(1.00 → 0.60)",
        "Gaussian noise\n(0.000 → 0.020)",
        "Translation\n(0.00 → 0.10)",
    ]
    miou_values = [row["miou_retention"] for row in rows]
    recall_values = [row["recall_050_retention"] for row in rows]

    x = np.arange(len(labels))
    width = 0.29

    fig, ax = plt.subplots(figsize=(5.35, 3.15), dpi=160)
    bars1 = ax.bar(
        x - width / 2, miou_values, width,
        color=BLUE, label="mIoU Retention", zorder=3,
    )
    bars2 = ax.bar(
        x + width / 2, recall_values, width,
        color=RED, label="Recall@0.50 Retention", zorder=3,
    )

    all_values = [v for v in miou_values + recall_values if np.isfinite(v)]
    lower = 50.0 if all_values and min(all_values) >= 50.0 else 0.0
    upper = min(120.0, max(100.0, max(all_values, default=100.0) + 9.0))
    ax.set_ylim(lower, upper)
    ax.set_ylabel("Retention (%)", labelpad=5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.tick_params(axis="both", width=0.75, length=3)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.5)
    ax.set_axisbelow(True)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        ncol=2,
        frameon=False,
        handlelength=1.5,
        columnspacing=1.0,
    )

    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            if np.isfinite(height):
                ax.annotate(
                    f"{height:.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

    ax.text(
        0.5, -0.34,
        "(d) Performance retention under the most severe disturbances",
        transform=ax.transAxes,
        ha="center", va="top",
        fontsize=9,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.subplots_adjust(left=0.13, right=0.97, top=0.80, bottom=0.29)
    png_path = out_dir / "robustness_retention.png"
    pdf_path = out_dir / "robustness_retention.pdf"
    fig.savefig(png_path, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.k_local <= 0 or args.k_global <= 0:
        raise ValueError("K_local and K_global must be positive.")
    if args.translation_repeats < 1:
        raise ValueError("--translation_repeats must be at least 1.")

    evaluator.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 68)
    print("MSA-DGCNN ROBUSTNESS EVALUATION")
    print(f"Device:       {device}")
    print(f"Checkpoint:   {args.model_path}")
    print(f"Dataset:      {args.data_path} ({args.split})")
    print(f"Input dim:    {args.input_dim}")
    print(f"Points:       {args.num_points}")
    print(f"K_local:      {args.k_local}")
    print(f"K_global:     {args.k_global}")
    print(f"Bandwidth:    {args.bandwidth}")
    print("Training:     disabled")
    print("=" * 68)

    eval_args = make_eval_args(args)

    # Build and load the current model exactly once.
    model = evaluator.build_model(eval_args, device)
    evaluator.load_checkpoint(
        model, args.model_path, eval_args.model, device
    )
    model.eval()

    base_dataset = evaluator.SandbagDataset(
        args.data_path,
        split=args.split,
        num_points=args.num_points,
        use_normal=(args.input_dim == 6),
    )
    dataset = evaluator.DeterministicDataset(
        base_dataset, seed=args.seed
    )

    if len(dataset) == 0:
        raise RuntimeError("The selected dataset split contains no scenes.")

    print(f"[INFO] Number of scenes: {len(dataset)}")
    print("[INFO] Evaluating the clean baseline once...")
    baseline = evaluate_condition(
        model, dataset, args, device, mode=None, severity=0.0
    )
    print(
        f"[baseline] mIoU={baseline['miou'] * 100:.2f}% | "
        f"Recall@0.50={baseline['recall_050'] * 100:.2f}%"
    )

    print("\n[1/3] Gaussian noise robustness")
    gaussian_rows = evaluate_sweep(
        model, dataset, args, device,
        "gaussian", GAUSSIAN_SIGMAS, baseline
    )

    print("\n[2/3] Translation robustness")
    translation_rows = evaluate_sweep(
        model, dataset, args, device,
        "translation", TRANSLATION_BOUNDS, baseline,
        repeats=args.translation_repeats
    )

    print("\n[3/3] Downsampling robustness")
    downsample_rows = evaluate_sweep(
        model, dataset, args, device,
        "downsample", DOWNSAMPLE_RATIOS, baseline
    )

    metrics_csv = save_metrics_csv(
        gaussian_rows, translation_rows, downsample_rows, out_dir
    )

    retention_rows = make_retention_rows(
        baseline, gaussian_rows, translation_rows, downsample_rows
    )
    retention_csv = save_retention_csv(retention_rows, out_dir)

    set_paper_style()

    figures = []
    figures.append(save_curve_figure(
        gaussian_rows,
        x_label="Gaussian noise standard deviation σ (normalized units)",
        caption="(a) Gaussian noise perturbation",
        filename="robustness_gaussian_noise",
        out_dir=out_dir,
        x_format=lambda v: f"{v:.3f}",
    ))
    figures.append(save_curve_figure(
        translation_rows,
        x_label="Translation bound s (normalized units)",
        caption="(b) Translation perturbation",
        filename="robustness_translation",
        out_dir=out_dir,
        x_format=lambda v: f"{v:.2f}",
    ))
    figures.append(save_curve_figure(
        downsample_rows,
        x_label="Sampling ratio",
        caption="(c) Downsampling perturbation",
        filename="robustness_downsampling",
        out_dir=out_dir,
        reverse_x=True,
        x_format=lambda v: f"{v:.2f}",
    ))
    figures.append(save_retention_figure(retention_rows, out_dir))

    print("\n" + "=" * 68)
    print("ROBUSTNESS EVALUATION COMPLETED")
    print(f"Metrics CSV:   {metrics_csv}")
    print(f"Retention CSV: {retention_csv}")
    print("Four independent paper-style figures:")
    for png_path, pdf_path in figures:
        print(f"  PNG: {png_path}")
        print(f"  PDF: {pdf_path}")
    print("=" * 68)
    print(
        "Metric protocol: test_eval1.py Hungarian matching; background label 0 "
        "is ignored; mIoU and Recall@0.50 are macro-averaged over scenes."
    )
    print(
        "Retention = metric under the most severe perturbation / clean-baseline "
        "metric × 100%."
    )


if __name__ == "__main__":
    main()
