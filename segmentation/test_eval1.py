import argparse
import random
import time
from collections import OrderedDict

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MeanShift
from thop import profile
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from dataloader import XA_Dataset, SandbagDataset
from model5 import MSA_DGCNN, DGCNN, PCT, RSCNN, PointWeb, PointNet2
from recent_offset_models_v2 import LitePTDenseOffset, PointeNetMGEOffset


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("true", "yes", "t", "y", "1"):
        return True
    if value in ("false", "no", "f", "n", "0"):
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DeterministicDataset(Dataset):
    """Make random point sampling repeatable for each dataset index.

    SandbagDataset samples points with np.random.choice in __getitem__.
    Each dataset index is assigned a fixed NumPy seed so separate model runs
    evaluate the same sampled points.
    """

    def __init__(self, dataset, seed=1):
        self.dataset = dataset
        self.seed = int(seed)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        # SandbagDataset uses np.random.choice for point sampling.
        # Control only NumPy's RNG and restore it immediately afterwards.
        np_state = np.random.get_state()
        item_seed = (self.seed + int(index)) % (2**32 - 1)
        np.random.seed(item_seed)
        try:
            return self.dataset[index]
        finally:
            np.random.set_state(np_state)


def build_model(args, device):
    if args.model == "msa_dgcnn":
        model = MSA_DGCNN(
            args,
            k_local=args.k_local,
            k_global=args.k_global,
            output_dim=args.emb_dim,
        )
    elif args.model == "dgcnn":
        model = DGCNN(args, k=args.k_local, output_dim=args.emb_dim)
    elif args.model == "pct":
        model = PCT(args, output_dim=args.emb_dim)
    elif args.model == "pointnet2":
        model = PointNet2(output_dim=args.emb_dim)
    elif args.model == "RSCNN":
        model = RSCNN(output_dim=args.emb_dim, k=args.k_local)
    elif args.model == "PointWeb":
        model = PointWeb(args, k=args.k_local, output_dim=args.emb_dim)
    elif args.model == "litept_dense":
        # Match train5.py: LitePTDenseOffset(args, output_dim=args.emb_dim)
        model = LitePTDenseOffset(args, output_dim=args.emb_dim)
    elif args.model == "pointenet_mge":
        # Match train5.py: PointeNetMGEOffset(args, output_dim=args.emb_dim)
        # Its hierarchy defaults are (768, 192, 48), with 20 neighbours.
        model = PointeNetMGEOffset(args, output_dim=args.emb_dim)
    else:
        raise ValueError(f"Unsupported model: {args.model}")

    return model.to(device)


def extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            value = checkpoint.get(key)
            if isinstance(value, dict):
                return value
    if isinstance(checkpoint, dict):
        return checkpoint
    raise TypeError("Checkpoint must be a state_dict or a dictionary containing one.")


def load_checkpoint(model, model_path, model_name, device):
    print(f"\nLoading checkpoint: {model_path}")
    try:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        # Compatibility with older PyTorch versions without weights_only.
        checkpoint = torch.load(model_path, map_location=device)

    raw_state_dict = extract_state_dict(checkpoint)
    state_dict = OrderedDict()

    # Remove DataParallel prefix, if present.
    for key, value in raw_state_dict.items():
        new_key = key[7:] if key.startswith("module.") else key
        state_dict[new_key] = value

    # The decoder-key conversion belongs only to older model checkpoints.
    # Do not apply it to LitePTDenseOffset or PointeNetMGEOffset.
    legacy_mapping = {
        "conv6.0": "decoder.0",
        "conv6.1": "decoder.1",
        "conv7.0": "decoder.3",
        "conv7.1": "decoder.4",
        "conv8.0": "decoder.6",
        "conv8.1": "decoder.7",
        "conv9": "decoder.9",
    }
    new_models = {"litept_dense", "pointenet_mge"}
    if model_name not in new_models:
        if any(key.startswith(tuple(legacy_mapping.keys())) for key in state_dict):
            print("Detected legacy decoder keys; applying the old-to-new key mapping.")
            remapped = OrderedDict()
            for key, value in state_dict.items():
                new_key = key
                for old_prefix, new_prefix in legacy_mapping.items():
                    if key.startswith(old_prefix):
                        new_key = new_prefix + key[len(old_prefix):]
                        break
                remapped[new_key] = value
            state_dict = remapped

    # Load exactly once. A mismatch must stop evaluation rather than continue
    # with randomly initialized or partially loaded weights.
    model.load_state_dict(state_dict, strict=True)
    print("Model weights loaded successfully.")


def instance_metrics(pred_labels, gt_labels, iou_threshold=0.50, ignore_label=0):
    """Per-scene instance metrics using the same matching protocol as utils5.py.

    Background GT label (default 0) is excluded from the GT-instance list.
    Predicted clusters still contain all their points, so background points
    incorrectly absorbed into an object cluster reduce that cluster's IoU.

    One Hungarian assignment maximizes total IoU. The same matched pairs are
    used for mIoU, Precision/Recall/F1 at iou_threshold, and Recall@0.75.
    This deliberately mirrors the original training-validation protocol.
    """
    pred_labels = np.asarray(pred_labels).reshape(-1)
    gt_labels = np.asarray(gt_labels).reshape(-1)

    if pred_labels.shape[0] != gt_labels.shape[0]:
        raise ValueError(
            f"Prediction/GT point counts differ: {pred_labels.shape[0]} vs {gt_labels.shape[0]}"
        )
    if not 0.0 <= float(iou_threshold) <= 1.0:
        raise ValueError(f"iou_threshold must be in [0, 1], got {iou_threshold}")

    pred_ids = np.unique(pred_labels)
    pred_ids = pred_ids[pred_ids >= 0]  # Exclude MeanShift noise labels, if present.
    gt_ids = np.unique(gt_labels)
    gt_ids = gt_ids[gt_ids != ignore_label]

    n_pred = len(pred_ids)
    n_gt = len(gt_ids)

    if n_pred == 0 or n_gt == 0:
        return {
            "miou": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "recall_75": 0.0,
            "f1": 0.0,
            "n_pred": n_pred,
            "n_gt": n_gt,
            "tp": 0,
        }

    iou_matrix = np.zeros((n_gt, n_pred), dtype=np.float64)
    for gi, gt_id in enumerate(gt_ids):
        gt_mask = gt_labels == gt_id
        for pi, pred_id in enumerate(pred_ids):
            pred_mask = pred_labels == pred_id
            intersection = np.logical_and(gt_mask, pred_mask).sum()
            union = np.logical_or(gt_mask, pred_mask).sum()
            iou_matrix[gi, pi] = intersection / union if union > 0 else 0.0

    # Same max-total-IoU Hungarian matching as utils5.evaluate_one_scan.
    matched_gt, matched_pred = linear_sum_assignment(-iou_matrix)
    matched_ious = iou_matrix[matched_gt, matched_pred]

    # Unmatched GT instances contribute zero to mIoU.
    miou = float(matched_ious.sum() / n_gt)

    tp = int(np.sum(matched_ious >= iou_threshold))
    precision = float(tp / n_pred)
    recall = float(tp / n_gt)

    tp_75 = int(np.sum(matched_ious >= 0.75))
    recall_75 = float(tp_75 / n_gt)

    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0 else 0.0
    )

    return {
        "miou": miou,
        "precision": precision,
        "recall": recall,
        "recall_75": recall_75,
        "f1": f1,
        "n_pred": n_pred,
        "n_gt": n_gt,
        "tp": tp,
    }


def adapt_input_channels(points, input_dim):
    """Adapt dataset features to the model's trained input dimension.

    XA_Dataset returns XYZ+normal (6 channels). SandbagDataset is configured
    to return 3 or 6 channels. A 3-channel model receives XYZ only; a
    6-channel model must receive XYZ+normal and is never padded with zeros.
    """
    if points.ndim != 3:
        raise ValueError(f"Expected points with shape [B, C, N], got {tuple(points.shape)}")

    actual_dim = points.shape[1]
    if actual_dim == input_dim:
        return points
    if actual_dim == 6 and input_dim == 3:
        return points[:, :3, :]

    raise ValueError(
        f"Dataset/model input mismatch: dataset has {actual_dim} channels, "
        f"but --input_dim={input_dim}. A 6-channel model requires real XYZ+normal features."
    )


def sync_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def test_evaluation(args, model, test_loader, device):
    model.eval()

    # 1. Model complexity. THOP may not support every custom point operation;
    # parameter count is still reported if FLOPs profiling is unavailable.
    params = sum(parameter.numel() for parameter in model.parameters())
    flops = None
    dummy_input = torch.randn(1, args.input_dim, args.num_points, device=device)
    try:
        with torch.no_grad():
            flops, thop_params = profile(model, inputs=(dummy_input,), verbose=False)
        params = thop_params
    except Exception as exc:
        print(f"Warning: THOP FLOPs profiling was skipped: {exc}")

    print("\n" + "=" * 52)
    print("MODEL COMPLEXITY REPORT")
    print(f"Parameters: {params / 1e6:.3f} M")
    if flops is not None:
        print(f"FLOPs:      {flops / 1e9:.3f} G")
    else:
        print("FLOPs:      unavailable (THOP unsupported for this forward pass)")
    print("=" * 52)

    all_mious = []
    all_precisions = []
    all_recalls = []
    all_recalls_75 = []
    all_f1s = []
    all_offsets_l2 = []
    total_forward_time_ms = 0.0
    timed_samples = 0
    warmed_up = False

    print(
        f"Starting inference: dataset={args.dataset}, split={args.split if args.dataset == 'sandbag' else 'XA-list'}, "
        f"samples={len(test_loader.dataset)}"
    )

    with torch.no_grad():
        for points, gt_offsets, labels, _ in tqdm(test_loader):
            points = adapt_input_channels(points, args.input_dim)
            points = points.to(device, non_blocking=True).float()
            gt_offsets = gt_offsets.to(device, non_blocking=True).float()
            labels = labels.to(device, non_blocking=True).long()

            # Warm up the network without including these calls in latency.
            if not warmed_up:
                for _ in range(args.warmup):
                    _ = model(points)
                warmed_up = True

            sync_if_cuda(device)
            start_time = time.perf_counter()
            pred_offsets = model(points)
            sync_if_cuda(device)
            end_time = time.perf_counter()

            batch_size = points.shape[0]
            total_forward_time_ms += (end_time - start_time) * 1000.0
            timed_samples += batch_size

            # Dense centre-offset error, evaluated only on foreground points.
            # This follows CenterOffsetLoss(mask=labels), where labels > 0
            # denotes valid foreground instances and label 0 is background.
            point_l2 = torch.linalg.vector_norm(pred_offsets - gt_offsets, dim=1)

            # Predicted instance centres: XYZ + predicted centre offsets.
            pred_centres = points[:, :3, :] + pred_offsets

            for batch_index in range(batch_size):
                foreground_mask = labels[batch_index] > 0
                if foreground_mask.any():
                    scene_l2 = point_l2[batch_index][foreground_mask].mean()
                    all_offsets_l2.append(float(scene_l2.item()))

                shifted_points = (
                    pred_centres[batch_index]
                    .detach()
                    .cpu()
                    .numpy()
                    .T
                    .astype(np.float64, copy=False)
                )
                gt_inst = labels[batch_index].detach().cpu().numpy().reshape(-1)

                # Match train5.py/utils5.py clustering settings. n_jobs=1 also
                # avoids the Windows joblib multiprocessing issue in the log.
                mean_shift = MeanShift(
                    bandwidth=args.bandwidth,
                    bin_seeding=True,
                    n_jobs=1,
                )
                pred_inst = mean_shift.fit_predict(shifted_points)

                metrics = instance_metrics(
                    pred_inst,
                    gt_inst,
                    iou_threshold=args.iou_threshold,
                    ignore_label=args.ignore_label,
                )
                all_mious.append(metrics["miou"])
                all_precisions.append(metrics["precision"])
                all_recalls.append(metrics["recall"])
                all_recalls_75.append(metrics["recall_75"])
                all_f1s.append(metrics["f1"])

    if not all_mious:
        raise RuntimeError("The evaluation dataset is empty; no metrics were computed.")

    mean_latency = (
        total_forward_time_ms / timed_samples if timed_samples > 0 else 0.0
    )
    fps = 1000.0 / mean_latency if mean_latency > 0 else 0.0

    print("\n" + "=" * 52)
    print("FINAL PERFORMANCE REPORT")
    print(f"Evaluated scenes:       {len(all_mious)}")
    print(f"Instance mIoU:          {np.mean(all_mious):.4f}")
    print(f"Precision@{args.iou_threshold:.2f}:       {np.mean(all_precisions):.4f}")
    print(f"Recall@{args.iou_threshold:.2f}:          {np.mean(all_recalls):.4f}")
    print(f"Recall@0.75:             {np.mean(all_recalls_75):.4f}")
    print(f"F1@{args.iou_threshold:.2f}:               {np.mean(all_f1s):.4f}")
    if all_offsets_l2:
        print(f"Foreground Offset L2:   {np.mean(all_offsets_l2):.6f}")
        print(f"Offset L2 scenes:       {len(all_offsets_l2)}")
    else:
        print("Foreground Offset L2:   unavailable (no foreground points)")
        print("Offset L2 scenes:       0")
    print(f"Model forward latency:  {mean_latency:.2f} ms / sample")
    print(f"Model forward FPS:      {fps:.2f}")
    print("Note: Instance metrics and foreground Offset L2 are macro-averaged over scenes.")
    print("Note: FPS measures model forward only; MeanShift and other post-processing are excluded.")
    print("Note: AP is not reported because MeanShift outputs hard clusters, not confidence-ranked detections.")
    print("=" * 52)


def parse_args():
    parser = argparse.ArgumentParser(description="Point-cloud instance segmentation evaluation")

    parser.add_argument("--model_path", type=str, required=True, help="Path to best_model.pth")
    parser.add_argument("--dataset", type=str, default="sandbag", choices=["XA", "sandbag"])
    parser.add_argument(
        "--data_path",
        type=str,
        default=r"C:\zong\msgra\DGCNN\processed_data",
        help="Processed sandbag data directory",
    )
    parser.add_argument(
        "--test_list",
        type=str,
        default=r"C:\zong\msgra\DGCNN\val_list.txt",
        help="List file for XA dataset",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["val", "test"],
        help="Sandbag split. Use val to reproduce training validation; use test for held-out evaluation.",
    )
    parser.add_argument("--num_classes", type=int, default=1)
    parser.add_argument(
        "--model",
        type=str,
        default="msa_dgcnn",
        choices=[
            "msa_dgcnn",
            "dgcnn",
            "pct",
            "RSCNN",
            "PointWeb",
            "pointnet2",
            "litept_dense",
            "pointenet_mge",
        ],
    )
    parser.add_argument("--input_dim", type=int, default=6)
    parser.add_argument("--num_points", type=int, default=4096)
    parser.add_argument("--k_local", type=int, default=20)
    parser.add_argument("--k_global", type=int, default=40)
    parser.add_argument("--emb_dim", type=int, default=3)
    parser.add_argument("--use_ms", type=str2bool, default=True)
    parser.add_argument("--use_att", type=str2bool, default=True)
    parser.add_argument("--use_repsurf", type=str2bool, default=False)

    parser.add_argument("--bandwidth", type=float, default=0.12, help="MeanShift bandwidth; keep identical across compared models.")
    parser.add_argument("--iou_threshold", type=float, default=0.50)
    parser.add_argument("--ignore_label", type=int, default=0, help="GT background label; 0 is confirmed as background for this dataset.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=1)

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = build_model(args, device)
    load_checkpoint(model, args.model_path, args.model, device)
    model.eval()

    if args.dataset == "XA":
        base_dataset = XA_Dataset(list_path=args.test_list, num_points=args.num_points)
    else:
        if args.input_dim not in (3, 6):
            raise ValueError("--input_dim must be 3 or 6 for SandbagDataset.")

        base_dataset = SandbagDataset(
            args.data_path,
            split=args.split,
            num_points=args.num_points,
            use_normal=(args.input_dim == 6),
        )

    # Deterministic per-scene point sampling makes separate model runs comparable.
    test_dataset = DeterministicDataset(base_dataset, seed=args.seed)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    test_evaluation(args, model, test_loader, device)


if __name__ == "__main__":
    main()
