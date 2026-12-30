import argparse
import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from model5 import MSA_DGCNN, DGCNN, PCT, RSCNN, PointWeb, PointNet2
from loss import CenterOffsetLoss
from utils5 import get_logger, evaluate_one_scan
import numpy as np
from recent_offset_models_v2 import (LitePTDenseOffset,PointeNetMGEOffset)
def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

def parse_args():
    parser = argparse.ArgumentParser(description='Point Cloud Segmentation Training')
    parser.add_argument('--exp_name', type=str, default='exp_sandbag', help='Experiment name')
    # Dataset options.
    parser.add_argument('--dataset', type=str, default='sandbag', choices=['sandbag', 'XA'], help='Dataset type')
    parser.add_argument('--data_dir', type=str, default='C:/zong/msgra/DGCNN/processed_data', help='Sandbag dataset directory')
    parser.add_argument('--num_points', type=int, default=4096, help='Point number')
    # Model parameters.
    parser.add_argument('--k_local', type=int, default=20, help='K for Local')
    parser.add_argument('--k_global', type=int, default=40, help='K for Global')
    parser.add_argument('--emb_dim', type=int, default=3, help='Embedding dimension')
    # Training parameters.
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=50, help='Epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Weight decay')
    parser.add_argument('--seed', type=int, default=1, help='Random seed')
    parser.add_argument('--input_dim', type=int, default=6, help='Input dimension')
    # Architecture switches.
    parser.add_argument('--use_ms', type=str2bool, default=True, help='Use multi-scale')
    parser.add_argument('--use_att', type=str2bool, default=True, help='Use attention')
    parser.add_argument('--use_repsurf', type=str2bool, default=False, help='Use RepSurf enhancement')
    # Evaluation parameters.
    parser.add_argument('--eval_bandwidth', type=float, default=0.10, help='MeanShift bandwidth')
    # Model selection.
    parser.add_argument('--model', type=str, default='msa_dgcnn', choices=['msa_dgcnn', 'dgcnn', 'pct', 'RSCNN', 'PointWeb', 'pointnet2', 'litept_dense', 'pointenet_mge'], help='Model name')
    return parser.parse_args()

def train(args, model, train_loader, criterion, optimizer, device, epoch, logger):
    model.train()
    total_loss, total_reg, total_dir = 0, 0, 0
    for i, (points, gt_offsets, labels, scale) in enumerate(train_loader):
        points = points.to(device)
        gt_offsets = gt_offsets.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        pred_offsets = model(points)
        loss, l_reg, l_dir = criterion(pred_offsets, gt_offsets, mask=labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_reg += l_reg.item()
        total_dir += l_dir.item()
        if (i + 1) % 10 == 0:
            logger.info(f'Epoch [{epoch}/{args.epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}, Reg: {l_reg.item():.4f}, Dir: {l_dir.item():.4f}')
    avg_loss = total_loss / len(train_loader)
    logger.info(f'Epoch [{epoch}/{args.epochs}] Train Loss: {avg_loss:.4f}')
    return avg_loss

def validate(args, model, val_loader, criterion, device, epoch, logger):
    model.eval()
    total_loss = 0
    total_miou = 0
    total_map = 0
    num_scans = 0
    with torch.no_grad():
        for points, gt_offsets, labels, scale in val_loader:
            points = points.to(device)
            gt_offsets = gt_offsets.to(device)
            labels = labels.to(device)
            pred_offsets = model(points)
            loss, _, _ = criterion(pred_offsets, gt_offsets, mask=labels)
            total_loss += loss.item()
            pred_offsets_np = pred_offsets.cpu().numpy()
            gt_labels_np = labels.cpu().numpy()
            xyz_np = points.cpu().numpy()[:, :3, :]
            for b in range(pred_offsets_np.shape[0]):
                miou, ap = evaluate_one_scan(pred_offsets_np[b], xyz_np[b], gt_labels_np[b], bandwidth=args.eval_bandwidth)
                total_miou += miou
                total_map += ap
                num_scans += 1
    avg_loss = total_loss / len(val_loader)
    avg_miou = total_miou / num_scans if num_scans > 0 else 0
    avg_map = total_map / num_scans if num_scans > 0 else 0
    logger.info(f'Epoch [{epoch}/{args.epochs}] Val Loss: {avg_loss:.4f}, mIoU: {avg_miou:.4f}, AP@0.5: {avg_map:.4f}')
    return avg_loss, avg_miou, avg_map

def main():
    args = parse_args()
    if not os.path.exists(args.exp_name):
        os.makedirs(args.exp_name)
    logger = get_logger(args.exp_name)
    logger.info(str(args))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Load the dataset.
    if args.dataset == 'sandbag':
        logger.info(f"[MODE: SANDBAG] Target Directory: {args.data_dir}")
        from dataloader import SandbagDataset
        if not os.path.exists(args.data_dir):
            logger.error(f"Data directory NOT FOUND: {args.data_dir}")
            raise FileNotFoundError(f'Sandbag dataset directory not found: {args.data_dir}')
        train_dataset = SandbagDataset(args.data_dir, split='train', num_points=args.num_points, use_normal=True)
        val_dataset = SandbagDataset(args.data_dir, split='val', num_points=args.num_points, use_normal=True)
        if len(train_dataset) == 0:
            logger.error("Sandbag train_dataset is EMPTY!")
            raise ValueError('The sandbag training set is empty. Check the processed_data directory.')
        logger.info(f"Sandbag Loaded: {len(train_dataset)} train, {len(val_dataset)} val samples.")
    elif args.dataset == 'XA':
        logger.info("[MODE: XA] Using list-based loading...")
        from dataloader import XA_Dataset
        train_list = r'C:\zong\msgra\DGCNN\train_list.txt'
        val_list = r'C:\zong\msgra\DGCNN\val_list.txt'
        train_dataset = XA_Dataset(list_path=train_list, num_points=args.num_points)
        val_dataset = XA_Dataset(list_path=val_list, num_points=args.num_points)
        logger.info(f"XA Loaded: {len(train_dataset)} train, {len(val_dataset)} val samples.")
    else:
        raise ValueError(f"Unknown dataset type: {args.dataset}")
    logger.info(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")
    # ================= DataLoader =================
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    # Construct the model.
    if args.model == 'msa_dgcnn':
        model = MSA_DGCNN(args, k_local=args.k_local, k_global=args.k_global, output_dim=args.emb_dim).to(device)
    elif args.model == 'dgcnn':
        model = DGCNN(args, k=args.k_local, output_dim=args.emb_dim).to(device)
    elif args.model == 'pct':
        model = PCT(args, output_dim=args.emb_dim).to(device)
    elif args.model == 'pointnet2':
        model = PointNet2(output_dim=args.emb_dim).to(device)
    elif args.model == 'RSCNN':
        model = RSCNN(output_dim=args.emb_dim, k=args.k_local).to(device)
    elif args.model == 'PointWeb':
        model = PointWeb(args, k=args.k_local, output_dim=args.emb_dim).to(device)
    elif args.model == 'litept_dense':
        model = LitePTDenseOffset(args, output_dim=args.emb_dim).to(device)
    elif args.model == 'pointenet_mge':
        model = PointeNetMGEOffset(args, output_dim=args.emb_dim).to(device)
    else:
        raise ValueError('Model not supported')
    # ================= Loss / Optimizer =================
    criterion = CenterOffsetLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    best_val_metric = -1.0
    # ================= Training =================
    for epoch in range(1, args.epochs + 1):
        train_loss = train(args, model, train_loader, criterion, optimizer, device, epoch, logger)
        val_loss, val_miou, val_map = validate(args, model, val_loader, criterion, device, epoch, logger)
        scheduler.step()
        current = {'epoch': epoch, 'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(), 'val_loss': val_loss, 'val_miou': val_miou, 'val_map': val_map, 'best_val_map': best_val_metric}
        torch.save(current, os.path.join(args.exp_name, 'checkpoint.pth'))
        if val_map > best_val_metric:
            best_val_metric = val_map
            best = {'epoch': epoch, 'state_dict': model.state_dict(), 'optimizer': optimizer.state_dict(), 'val_miou': val_miou, 'best_val_map': best_val_metric}
            torch.save(best, os.path.join(args.exp_name, 'best_model.pth'))
            logger.info(f'[New Best] Model saved! AP@0.5: {best_val_metric:.4f}')

if __name__ == '__main__':
    main()