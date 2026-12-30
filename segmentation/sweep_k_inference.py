# -*- coding: utf-8 -*-
"""Inference-only K sensitivity sweep for the current MSA-DGCNN checkpoint.

This script DOES NOT train models. It loads one checkpoint once, then changes
k_local / k_global in the current MSEdgeConv modules and evaluates the same
validation scenes for each setting.

IMPORTANT: This is inference-time sensitivity analysis, not a substitute for
independently training every K configuration.
Run it from the project directory containing test_eval1.py, model5.py,
dataloader.py, and the other project modules.
"""

import argparse
import csv
import math
import re
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

import test_eval1 as evaluator


def parse_args():
    p = argparse.ArgumentParser(description="Inference-only MSA-DGCNN K sweep")
    p.add_argument("--model_path", default="", help="Final MSA-DGCNN best_model.pth (not needed with --plot_only)")
    p.add_argument("--plot_only", action="store_true", help="Regenerate figures from an existing CSV; do not load a model or run inference.")
    p.add_argument("--csv_path", default="", help="CSV to plot in --plot_only mode; defaults to <out_dir>/k_sensitivity_results.csv.")
    p.add_argument("--data_path", default=r"C:\zong\msgra\DGCNN\processed_data")
    p.add_argument("--split", default="val", choices=["val", "test"],
                   help="Use val for sensitivity analysis; do not tune on test.")
    p.add_argument("--input_dim", type=int, default=3, choices=[3, 6],
                   help="Must match the trained model: 3=XYZ, 6=XYZ+normals.")
    p.add_argument("--num_points", type=int, default=4096)
    p.add_argument("--bandwidth", type=float, default=0.12)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--iou_threshold", type=float, default=0.50)
    p.add_argument("--ignore_label", type=int, default=0)

    # These are the K values used to instantiate the model before loading.
    # K does not change the learned weight tensor shapes in this MSEdgeConv.
    p.add_argument("--base_k_local", type=int, default=20)
    p.add_argument("--base_k_global", type=int, default=50)

    # Local sweep: vary Klocal while holding Kglobal fixed.
    p.add_argument("--k_local_values", type=int, nargs="+", default=[10, 15, 20, 25, 30])
    p.add_argument("--fixed_k_global", type=int, default=50)
    # Global sweep: vary Kglobal while holding Klocal fixed.
    p.add_argument("--k_global_values", type=int, nargs="+", default=[30, 40, 50, 60, 70])
    p.add_argument("--fixed_k_local", type=int, default=20)
    p.add_argument("--out_dir", default="k_sensitivity_inference")
    return p.parse_args()


def make_eval_args(a):
    return SimpleNamespace(
        model="msa_dgcnn", model_path=a.model_path,
        dataset="sandbag", data_path=a.data_path, test_list="",
        split=a.split, num_classes=1, input_dim=a.input_dim,
        num_points=a.num_points, k_local=a.base_k_local,
        k_global=a.base_k_global, emb_dim=3,
        use_ms=True, use_att=True, use_repsurf=False,
        bandwidth=a.bandwidth, iou_threshold=a.iou_threshold,
        ignore_label=a.ignore_label, seed=a.seed,
        warmup=a.warmup, batch_size=a.batch_size,
    )


def set_model_k(model, k_local, k_global):
    """Update all multi-scale EdgeConv layers for this inference pass."""
    changed = 0
    if hasattr(model, "k_local"):
        model.k_local = int(k_local)
    if hasattr(model, "k_global"):
        model.k_global = int(k_global)

    for module in model.modules():
        if module.__class__.__name__ == "MSEdgeConv":
            module.k_local = int(k_local)
            module.k_global = int(k_global)
            changed += 1

    if changed == 0:
        raise RuntimeError(
            "No MSEdgeConv modules found. This script expects the current "
            "MSA_DGCNN in model5.py, where MSEdgeConv stores k_local/k_global."
        )
    return changed


def get_metric(output, label):
    pattern = re.compile(
        re.escape(label) + r"\s*:\s*([0-9]+(?:\.[0-9]+)?|nan)",
        flags=re.IGNORECASE,
    )
    m = pattern.search(output)
    return float(m.group(1)) if m else float("nan")


def evaluate_one(eval_args, model, loader, device, k_local, k_global):
    set_model_k(model, k_local, k_global)
    eval_args.k_local = int(k_local)
    eval_args.k_global = int(k_global)

    buffer = StringIO()
    with redirect_stdout(buffer):
        evaluator.test_evaluation(eval_args, model, loader, device)
    output = buffer.getvalue()

    row = {
        "k_local": int(k_local),
        "k_global": int(k_global),
        "instance_mIoU": get_metric(output, "Instance mIoU"),
        "precision_050": get_metric(output, "Precision@0.50"),
        "recall_050": get_metric(output, "Recall@0.50"),
        "recall_075": get_metric(output, "Recall@0.75"),
        "f1_050": get_metric(output, "F1@0.50"),
        "foreground_offset_l2": get_metric(output, "Foreground Offset L2"),
        "latency_ms": get_metric(output, "Model forward latency"),
        "fps": get_metric(output, "Model forward FPS"),
    }
    if math.isnan(row["instance_mIoU"]):
        raise RuntimeError(
            f"Could not parse metrics for Klocal={k_local}, Kglobal={k_global}.\n"
            + output[-4000:]
        )
    return row


def make_configs(a):
    configs, seen = [], set()
    for kl in a.k_local_values:
        pair = (int(kl), int(a.fixed_k_global))
        if pair not in seen:
            configs.append(pair)
            seen.add(pair)
    for kg in a.k_global_values:
        pair = (int(a.fixed_k_local), int(kg))
        if pair not in seen:
            configs.append(pair)
            seen.add(pair)
    return configs


def save_csv(rows, path):
    fields = [
        "k_local", "k_global", "instance_mIoU", "precision_050",
        "recall_050", "recall_075", "f1_050",
        "foreground_offset_l2", "latency_ms", "fps",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)



def load_plot_rows(csv_path):
    """Load only the columns needed for plotting an existing sweep CSV."""
    required = ["k_local", "k_global", "instance_mIoU", "f1_050", "fps"]
    rows = []
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [name for name in required if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"CSV is missing required plotting columns: {missing}")
        for raw in reader:
            rows.append({
                "k_local": int(raw["k_local"]),
                "k_global": int(raw["k_global"]),
                "instance_mIoU": float(raw["instance_mIoU"]),
                "f1_050": float(raw["f1_050"]),
                "fps": float(raw["fps"]),
            })
    if not rows:
        raise ValueError(f"No data rows found in CSV: {csv_path}")
    return rows

def plot_results(rows, a, out_dir):
    """Save paper-style K sensitivity plots without changing evaluation logic."""
    local_rows = sorted(
        [r for r in rows if r["k_global"] == a.fixed_k_global],
        key=lambda r: r["k_local"],
    )
    global_rows = sorted(
        [r for r in rows if r["k_local"] == a.fixed_k_local],
        key=lambda r: r["k_global"],
    )

    # Paper-style typography and vector-font embedding.
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
    })

    blue = "#1f77b4"
    red = "#d62728"
    grey = "#555555"

    def padded_limits(values, pad=0.8):
        values = [float(v) for v in values if math.isfinite(float(v))]
        if not values:
            return 0.0, 1.0
        lo = min(values) - pad
        hi = max(values) + pad
        # Keep the tick range neat while retaining a zoomed, readable axis.
        lo = math.floor(lo * 2.0) / 2.0
        hi = math.ceil(hi * 2.0) / 2.0
        if hi <= lo:
            hi = lo + 1.0
        return lo, hi

    # Use percentages and common limits across the two panels for fair visual comparison.
    all_miou = [r["instance_mIoU"] * 100.0 for r in local_rows + global_rows]
    all_f1 = [r["f1_050"] * 100.0 for r in local_rows + global_rows]
    miou_ylim = padded_limits(all_miou)
    f1_ylim = padded_limits(all_f1)

    # ------------------------------------------------------------------
    # Metric sensitivity: blue solid mIoU (left axis), red dashed F1 (right axis).
    # The metric definitions and source values remain those of test_eval1.py.
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.55))
    panels = [
        (axes[0], local_rows, "k_local", a.fixed_k_local,
         "Local neighbourhood size (Klocal)", "(a) Sensitivity to local neighbourhood size"),
        (axes[1], global_rows, "k_global", a.fixed_k_global,
         "Global neighbourhood size (Kglobal)", "(b) Sensitivity to global neighbourhood size"),
    ]

    for ax, panel_rows, x_key, selected_k, xlabel, panel_caption in panels:
        if not panel_rows:
            ax.set_visible(False)
            continue

        x = [r[x_key] for r in panel_rows]
        miou = [r["instance_mIoU"] * 100.0 for r in panel_rows]
        f1 = [r["f1_050"] * 100.0 for r in panel_rows]

        ax2 = ax.twinx()
        line1, = ax.plot(
            x, miou, color=blue, linestyle="-", marker="o",
            linewidth=1.7, markersize=4.5, label="Instance mIoU", zorder=3,
        )
        line2, = ax2.plot(
            x, f1, color=red, linestyle="--", marker="s",
            linewidth=1.6, markersize=4.2, label="F1@0.50", zorder=3,
        )

        ax.axvline(
            selected_k, color=grey, linestyle=(0, (4, 2)),
            linewidth=0.9, alpha=0.8, zorder=1,
        )
        ax.set_xlabel(xlabel, labelpad=5)
        ax.set_ylabel("Instance mIoU (%)", color=blue, labelpad=6)
        ax2.set_ylabel("F1@0.50 (%)", color=red, labelpad=6)
        ax.tick_params(axis="y", colors=blue, width=0.8, length=3)
        ax2.tick_params(axis="y", colors=red, width=0.8, length=3)
        ax.tick_params(axis="x", width=0.8, length=3)
        ax.set_xticks(x)
        ax.set_ylim(*miou_ylim)
        ax2.set_ylim(*f1_ylim)
        ax.grid(True, axis="both", linestyle=":", linewidth=0.65, alpha=0.45)
        ax.set_axisbelow(True)

        # Combined legend above each panel, matching the reference figure style.
        ax.legend(
            [line1, line2], [line1.get_label(), line2.get_label()],
            loc="upper center", bbox_to_anchor=(0.5, 1.23),
            ncol=2, frameon=False, handlelength=2.0,
            columnspacing=1.1, borderaxespad=0.0,
        )
        ax.text(
            0.5, -0.34, panel_caption, transform=ax.transAxes,
            ha="center", va="top", fontsize=8.5,
        )
        ax.spines["top"].set_visible(False)
        ax2.spines["top"].set_visible(False)

    fig.subplots_adjust(left=0.09, right=0.91, top=0.79, bottom=0.29, wspace=0.42)
    fig.savefig(out_dir / "k_sensitivity_metrics.png", dpi=600, bbox_inches="tight")
    fig.savefig(out_dir / "k_sensitivity_metrics.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Runtime sensitivity: model-forward FPS only (MeanShift remains excluded).
    # ------------------------------------------------------------------
    all_fps = [r["fps"] for r in local_rows + global_rows]
    fps_ylim = padded_limits(all_fps, pad=1.0)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.45))
    runtime_panels = [
        (axes[0], local_rows, "k_local", a.fixed_k_local,
         "Local neighbourhood size (Klocal)", "(a) Runtime versus local neighbourhood size"),
        (axes[1], global_rows, "k_global", a.fixed_k_global,
         "Global neighbourhood size (Kglobal)", "(b) Runtime versus global neighbourhood size"),
    ]

    for ax, panel_rows, x_key, selected_k, xlabel, panel_caption in runtime_panels:
        if not panel_rows:
            ax.set_visible(False)
            continue
        x = [r[x_key] for r in panel_rows]
        fps = [r["fps"] for r in panel_rows]
        ax.plot(
            x, fps, color=blue, linestyle="-", marker="o",
            linewidth=1.7, markersize=4.5, label="Model forward FPS", zorder=3,
        )
        ax.axvline(
            selected_k, color=grey, linestyle=(0, (4, 2)),
            linewidth=0.9, alpha=0.8, zorder=1,
        )
        ax.set_xlabel(xlabel, labelpad=5)
        ax.set_ylabel("Model forward FPS", labelpad=6)
        ax.set_xticks(x)
        ax.set_ylim(*fps_ylim)
        ax.grid(True, axis="both", linestyle=":", linewidth=0.65, alpha=0.45)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", width=0.8, length=3)
        ax.legend(loc="upper center", frameon=False, fontsize=8)
        ax.text(
            0.5, -0.34, panel_caption, transform=ax.transAxes,
            ha="center", va="top", fontsize=8.5,
        )
        ax.spines["top"].set_visible(False)

    fig.subplots_adjust(left=0.09, right=0.96, top=0.91, bottom=0.29, wspace=0.30)
    fig.savefig(out_dir / "k_sensitivity_fps.png", dpi=600, bbox_inches="tight")
    fig.savefig(out_dir / "k_sensitivity_fps.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    a = parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Plot-only mode reuses the already-computed CSV. It does not load a
    # checkpoint, build a model, access the dataset, or rerun inference.
    if a.plot_only:
        csv_path = Path(a.csv_path) if a.csv_path else out_dir / "k_sensitivity_results.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Existing sweep CSV not found: {csv_path}")
        rows = load_plot_rows(csv_path)
        plot_results(rows, a, out_dir)
        print("[INFO] Plot-only mode: no checkpoint loading and no inference performed.")
        print(f"[INFO] Source CSV: {csv_path}")
        print(f"Metrics plot: {out_dir / 'k_sensitivity_metrics.png'}")
        print(f"FPS plot: {out_dir / 'k_sensitivity_fps.png'}")
        print(f"Vector figures: {out_dir / 'k_sensitivity_metrics.pdf'}, {out_dir / 'k_sensitivity_fps.pdf'}")
        return

    if not a.model_path:
        raise ValueError("--model_path is required unless --plot_only is specified.")

    if a.split == "test":
        print("[WARNING] You selected test. Use --split val for parameter sensitivity.")
    if a.base_k_local <= 0 or a.base_k_global <= 0:
        raise ValueError("Base K values must be positive.")

    evaluator.set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")
    print("[INFO] No training will be performed; one checkpoint is loaded once.")

    eval_args = make_eval_args(a)
    model = evaluator.build_model(eval_args, device)
    evaluator.load_checkpoint(model, a.model_path, eval_args.model, device)
    model.eval()

    base_dataset = evaluator.SandbagDataset(
        a.data_path,
        split=a.split,
        num_points=a.num_points,
        use_normal=(a.input_dim == 6),
    )
    dataset = evaluator.DeterministicDataset(base_dataset, seed=a.seed)
    loader = DataLoader(
        dataset,
        batch_size=a.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    # Suppress repeated tqdm bars; a concise result is printed for each setting.
    evaluator.tqdm = lambda iterable, *args, **kwargs: iterable

    configs = make_configs(a)
    print(f"[INFO] Validation scenes: {len(dataset)}")
    print(f"[INFO] Unique K configurations: {len(configs)}")

    rows = []
    for i, (kl, kg) in enumerate(configs, start=1):
        print(f"\n[{i}/{len(configs)}] Klocal={kl}, Kglobal={kg}")
        row = evaluate_one(eval_args, model, loader, device, kl, kg)
        rows.append(row)
        print(
            f"  mIoU={row['instance_mIoU']:.4f} | F1@0.50={row['f1_050']:.4f} | "
            f"Recall@0.75={row['recall_075']:.4f} | FPS={row['fps']:.2f}"
        )

    csv_path = out_dir / "k_sensitivity_results.csv"
    save_csv(rows, csv_path)
    plot_results(rows, a, out_dir)

    print("\n" + "=" * 64)
    print("K SENSITIVITY SWEEP COMPLETED")
    print(f"CSV: {csv_path}")
    print(f"Metrics plot: {out_dir / 'k_sensitivity_metrics.png'}")
    print(f"FPS plot: {out_dir / 'k_sensitivity_fps.png'}")
    print("\nThis is inference-time sensitivity using one fixed checkpoint.")
    print("It does not represent independently trained models for each K setting.")


if __name__ == "__main__":
    main()
