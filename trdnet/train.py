import torch
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
import os
import argparse
from tqdm import tqdm
import logging
import datetime
import glob
import random
import numpy as np

# Import the model, loss and dataset.
from model import MSA_DGCNN_MultiTask, MultiTaskLoss
from dataset import SandbagDataset

def load_checkpoint(model, resume_path, optimizer=None):
    """Load the checkpoint state to resume training."""
    if not os.path.exists(resume_path):
        print(f"Checkpoint not found at {resume_path}")
        return model, optimizer, 0, float('inf')
        
    print(f"Resuming training from: {resume_path}")
    checkpoint = torch.load(resume_path, map_location='cpu')
    
    # Handle state dict
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint
        
    # Handle module prefix
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            new_state_dict[k[7:]] = v
        else:
            new_state_dict[k] = v
            
    model.load_state_dict(new_state_dict, strict=True)
    
    start_epoch = 0
    best_loss = float('inf')
    
    if isinstance(checkpoint, dict):
        if 'epoch' in checkpoint:
            start_epoch = checkpoint['epoch'] + 1
        if 'best_loss' in checkpoint:
            best_loss = checkpoint['best_loss']
        if optimizer is not None and 'optimizer' in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint['optimizer'])
            except:
                print("Warning: Failed to load optimizer state.")
                
    print(f"Checkpoint loaded. Start epoch: {start_epoch}, Best Val loss: {best_loss}")
    return model, optimizer, start_epoch, best_loss

def decode_angle(pred_angle_logit):
    bin_width = torch.pi / 18.0
    pred_cls = pred_angle_logit.argmax(dim=1)
    angle = (pred_cls.float() + 0.5) * bin_width
    return angle

def set_requires_grad(module, requires_grad):
    for p in module.parameters():
        p.requires_grad = requires_grad

def freeze_backbone_layers(model, freeze):
    for name in ['conv1', 'conv2', 'conv3', 'ca1', 'ca2', 'ca3']:
        if hasattr(model, name):
            set_requires_grad(getattr(model, name), not freeze)

def freeze_for_real_warmup(model, freeze=True):
    names = ['conv1','ca1','conv2','ca2','conv3','ca3','conv4','ca4','conv5','relation_module']
    for name in names:
        if hasattr(model, name):
            set_requires_grad(getattr(model, name), not freeze)

def build_loader(file_list, augment, batch_size, num_workers=4, shuffle=True, drop_last=False):
    dataset = SandbagDataset(file_list=file_list, augment=augment, num_points=4096)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, drop_last=drop_last, pin_memory=True)

def run_training_stage(stage_name, model, train_loader, val_loader, optimizer, scheduler, criterion, device, logger, start_epoch, num_epochs, best_pos_ang_mae, save_dir, best_ckpt_name, ckpt_prefix, weight_schedule=None):
    for local_epoch in range(num_epochs):
        epoch = start_epoch + local_epoch
        if weight_schedule is not None:
            if local_epoch < weight_schedule['switch_epoch']:
                criterion.weights['angle'] = weight_schedule['angle_pre']
                criterion.weights['topness'] = weight_schedule['topness_pre']
            else:
                criterion.weights['angle'] = weight_schedule['angle_post']
                criterion.weights['topness'] = weight_schedule['topness_post']
        model.train()
        train_loss = 0.0
        details = {
            'total': 0, 'score':0, 'angle':0, 'width':0, 'topness': 0, 'offset': 0
        }
        with tqdm(train_loader, desc=f"{stage_name} Epoch {local_epoch+1}/{num_epochs} [Train]") as pbar:
            for points, gt_offsets, gt_score, gt_angle, gt_width, gt_topness in pbar:
                points = points.to(device)
                gt_offsets = gt_offsets.to(device)
                gt_score = gt_score.to(device)
                gt_angle = gt_angle.to(device)
                gt_width = gt_width.to(device)
                gt_topness = gt_topness.to(device)
                optimizer.zero_grad()
                preds = model(points)
                loss, loss_dict = criterion(preds, (gt_offsets, gt_score, gt_angle, gt_width, gt_topness))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item()
                for k, v in loss_dict.items():
                    details[k] += v
                pbar.set_postfix({'loss': loss.item(), 'scr': loss_dict['score'], 'top': loss_dict['topness']})
        scheduler.step()
        avg_train_loss = train_loss / len(train_loader)
        val_metrics = validate(model, val_loader, criterion, device)
        avg_score_raw = details['score']/len(train_loader)
        avg_angle_raw = details['angle']/len(train_loader)
        avg_width_raw = details['width']/len(train_loader)
        avg_topness_raw = details['topness']/len(train_loader)
        avg_offset_raw = details['offset']/len(train_loader)
        logger.info(f"{stage_name} Epoch {local_epoch+1} Summary:")
        logger.info(f"  [Train] Loss: {avg_train_loss:.4f} | "
                    f"ScrRaw: {avg_score_raw:.4f} | "
                    f"AngRaw: {avg_angle_raw:.4f} | WidRaw: {avg_width_raw:.4f} | "
                    f"TopRaw: {avg_topness_raw:.4f} | OffRaw: {avg_offset_raw:.4f}")
        logger.info(f"  [Val  ] Loss: {val_metrics['loss']:.4f}")
        logger.info(f"          Score MAE: {val_metrics['score_mae']:.4f}")
        logger.info(f"          Angle MAE: {val_metrics['angle_mae_deg']:.2f}° (PosAngMAE: {val_metrics['pos_angle_mae']:.2f}°)")
        logger.info(f"          Angle MAE Vis: {val_metrics['angle_mae_deg_vis']:.2f}° (PosVisMAE: {val_metrics['pos_angle_mae_vis']:.2f}°)")
        logger.info(f"          Width MAE: {val_metrics['width_mae']:.4f}")
        logger.info(f"          Topns MAE: {val_metrics['topness_mae']:.4f}")
        logger.info(f"          Offset MAE: {val_metrics['offset_mae']:.4f}")
        logger.info(f"          CosLoss:   {val_metrics['angle_loss']:.4f}")
        if val_metrics['pos_angle_mae'] < best_pos_ang_mae:
            best_pos_ang_mae = val_metrics['pos_angle_mae']
            save_dict = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_pos_ang_mae': best_pos_ang_mae,
                'stage': stage_name
            }
            torch.save(save_dict, os.path.join(save_dir, best_ckpt_name))
            logger.info(f">>> Best model saved! (Val PosAngMAE: {best_pos_ang_mae:.2f}°)")
        if (epoch + 1) % 10 == 0:
            save_dict = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_pos_ang_mae': best_pos_ang_mae
            }
            torch.save(save_dict, os.path.join(save_dir, f'{ckpt_prefix}_epoch_{epoch+1}.pth'))
    return best_pos_ang_mae

def validate(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    details = {
        'total': 0, 'score': 0, 'angle': 0, 'width': 0, 'topness': 0, 'offset': 0
    }
    
    # Accumulate additional evaluation metrics.
    score_mae = 0.0
    width_mae = 0.0
    angle_diff_deg = 0.0
    topness_mae = 0.0
    offset_mae = 0.0
    angle_diff_deg_vis_num = 0.0
    angle_diff_deg_vis_den = 0.0
    pos_angle_diff_deg_vis_num = 0.0
    pos_angle_diff_deg_vis_den = 0.0
    
    # Evaluate metrics for positive candidates.
    pos_angle_diff_deg = 0.0
    pos_count = 0
    
    num_batches = len(val_loader)
    if num_batches == 0:
        return {'loss': 0, 'score_mae': 0, 'width_mae': 0, 'angle_mae_deg': 0, 'pos_angle_mae': 0, 'topness_mae': 0, 'offset_mae': 0}
    
    with torch.no_grad():
        for points, gt_offsets, gt_score, gt_angle, gt_width, gt_topness in val_loader:
            points = points.to(device)
            gt_offsets = gt_offsets.to(device)
            gt_score = gt_score.to(device)
            gt_angle = gt_angle.to(device)
            gt_width = gt_width.to(device)
            gt_topness = gt_topness.to(device)
            
            # Run the forward pass.
            preds = model(points)
            pred_score_logit, pred_angle_vec, pred_width, pred_topness_logit, pred_offsets = preds
            pred_score = torch.sigmoid(pred_score_logit) # Convert scores to the interval [0, 1] for evaluation.
            pred_topness = torch.sigmoid(pred_topness_logit)
            
            # Compute the loss.
            # Pass logits to the loss.
            loss, loss_dict = criterion(preds, (gt_offsets, gt_score, gt_angle, gt_width, gt_topness))
            val_loss += loss.item()
            for k, v in loss_dict.items():
                if k in details:
                    details[k] += v
            
            # Compute evaluation metrics.
            # MAE (Mean Absolute Error)
            score_mae += torch.mean(torch.abs(pred_score - gt_score)).item()
            width_mae += torch.mean(torch.abs(pred_width - gt_width)).item()
            
            topness_mae += torch.mean(torch.abs(pred_topness - gt_topness)).item()
            offset_mae += torch.mean(torch.abs(pred_offsets - gt_offsets)).item()
            
            # Angle Error: Classification -> Radian
            # 18 classes for 180 degrees (PI). Each class = 10 degrees (PI/18)
            # Use center of bin: (idx + 0.5) * (PI/18)
            PI = 3.14159265359
            pred_angle_rad = decode_angle(pred_angle_vec)
            
            # Calculate difference (considering PI symmetry)
            # diff = |pred - gt|
            # diff = min(diff, PI - diff)
            angle_diff = torch.abs(pred_angle_rad - gt_angle % PI)
            angle_diff = torch.min(angle_diff, PI - angle_diff)
            
            angle_diff_deg += torch.mean(torch.rad2deg(angle_diff)).item()
            angle_diff_deg_batch = torch.rad2deg(angle_diff)
            vis_w = gt_topness.float()
            angle_diff_deg_vis_num += (angle_diff_deg_batch * vis_w).sum().item()
            angle_diff_deg_vis_den += vis_w.sum().item()
            
            # --- Positive Only Angle Error ---
            mask = (gt_score > 0.5)
            if mask.sum() > 0:
                pos_diff_deg = torch.rad2deg(angle_diff[mask])
                pos_angle_diff_deg += pos_diff_deg.sum().item()
                pos_count += mask.sum().item()
                pos_vis_w = vis_w[mask]
                pos_angle_diff_deg_vis_num += (pos_diff_deg * pos_vis_w).sum().item()
                pos_angle_diff_deg_vis_den += pos_vis_w.sum().item()
            
    avg_loss = val_loss / num_batches
    avg_details = {k: v / num_batches for k, v in details.items()}
    
    pos_angle_mae = pos_angle_diff_deg / pos_count if pos_count > 0 else 0.0
    angle_mae_deg_vis = angle_diff_deg_vis_num / angle_diff_deg_vis_den if angle_diff_deg_vis_den > 0 else 0.0
    pos_angle_mae_vis = pos_angle_diff_deg_vis_num / pos_angle_diff_deg_vis_den if pos_angle_diff_deg_vis_den > 0 else 0.0
    
    metrics = {
        'loss': avg_loss,
        'score_loss': avg_details['score'],
        'angle_loss': avg_details['angle'],
        'width_loss': avg_details['width'],
        'topness_loss': avg_details['topness'],
        'score_mae': score_mae / num_batches,
        'width_mae': width_mae / num_batches,
        'angle_mae_deg': angle_diff_deg / num_batches,
        'pos_angle_mae': pos_angle_mae,
        'angle_mae_deg_vis': angle_mae_deg_vis,
        'pos_angle_mae_vis': pos_angle_mae_vis,
        'topness_mae': topness_mae / num_batches,
        'offset_mae': offset_mae / num_batches
    }
    
    return metrics

def train(args):
    # Logging Setup
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
        
    logger = logging.getLogger("TRAIN")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter('%(asctime)s - %(message)s')
        file_handler = logging.FileHandler(os.path.join(args.save_dir, 'train_log.txt'))
        file_handler.setFormatter(formatter)
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.addHandler(stream_handler)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    sim_files = glob.glob(os.path.join(args.data_root, '*.npz'))
    sim_files.sort()
    
    if not sim_files:
        logger.error(f"No .npz files found in {args.data_root}")
        return

    random.seed(42) 
    random.shuffle(sim_files)
    
    split_ratio = 0.7
    split_idx = int(len(sim_files) * split_ratio)
    sim_train = sim_files[:split_idx]
    sim_val = sim_files[split_idx:]
    
    real_train = []
    real_val = []
    if args.real_data_root:
        real_files = glob.glob(os.path.join(args.real_data_root, '*.npz'))
        real_files.sort()
        if not real_files:
            logger.warning(f"No .npz files found in real root: {args.real_data_root}")
        else:
            # random.shuffle(real_files)
            num_val_real = args.real_val_count
            if len(real_files) <= num_val_real:
                logger.warning(f"Not enough real files ({len(real_files)}) for requested split. Using all for Val.")
                real_val = real_files
            else:
                # Use uniform sampling to ensure coverage over time (different scenarios)
                val_indices = np.linspace(0, len(real_files) - 1, num_val_real).round().astype(int)
                val_indices = np.unique(val_indices) # Ensure uniqueness just in case
                if len(val_indices) < num_val_real:
                     # Fallback if unique indices are fewer (unlikely with 117/27)
                     logger.warning("Uniform sampling produced fewer indices, falling back to random.")
                     random.shuffle(real_files)
                     real_val = real_files[:num_val_real]
                     real_train = real_files[num_val_real:]
                else:
                    real_val = [real_files[i] for i in val_indices]
                    real_train = [f for i, f in enumerate(real_files) if i not in val_indices]
    
    logger.info(f"Sim Data: Total {len(sim_files)}, Train {len(sim_train)}, Val {len(sim_val)}")
    if args.real_data_root:
        logger.info(f"Real Data: Total {len(real_train) + len(real_val)}, Train {len(real_train)}, Val {len(real_val)}")
    
    # Construct the model.
    model = MSA_DGCNN_MultiTask(args).to(device)
    
    start_epoch = 0
    best_pos_ang_mae = float('inf')
    optimizer = None 
    
    if args.resume:
        model, _, start_epoch, _ = load_checkpoint(model, args.resume, optimizer=None)

    criterion = MultiTaskLoss(w_score=1.0, w_angle=0.1, w_width=1.0, w_topness=2.0, w_offset=1.0).to(device)
    
    if args.two_stage and args.real_data_root:
        sim_train_loader = build_loader(sim_train, True, args.batch_size, shuffle=True, drop_last=True)
        sim_val_loader = build_loader(sim_val, False, args.batch_size, shuffle=False, drop_last=False)
        real_train_loader = build_loader(real_train, True, args.batch_size, shuffle=True, drop_last=False) if len(real_train) > 0 else None
        real_val_loader = build_loader(real_val, False, args.batch_size, shuffle=False, drop_last=False) if len(real_val) > 0 else None
        stage1_schedule = {
            'switch_epoch': args.stage1_switch_epoch,
            'angle_pre': args.stage1_angle_pre,
            'topness_pre': args.stage1_topness_pre,
            'angle_post': args.stage1_angle_post,
            'topness_post': args.stage1_topness_post
        }
        stage2a_schedule = {
            'switch_epoch': 0,
            'angle_pre': args.stage2a_angle,
            'topness_pre': args.stage2a_topness,
            'angle_post': args.stage2a_angle,
            'topness_post': args.stage2a_topness
        }
        stage2b_schedule = {
            'switch_epoch': 0,
            'angle_pre': args.stage2b_angle,
            'topness_pre': args.stage2b_topness,
            'angle_post': args.stage2b_angle,
            'topness_post': args.stage2b_topness
        }
        stage2c_schedule = {
            'switch_epoch': 0,
            'angle_pre': args.stage2c_angle,
            'topness_pre': args.stage2c_topness,
            'angle_post': args.stage2c_angle,
            'topness_post': args.stage2c_topness
        }
        
        for param in model.parameters():
            param.requires_grad = True
        optimizer = optim.Adam(model.parameters(), lr=args.stage1_lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.stage1_epochs, eta_min=1e-5, last_epoch=start_epoch-1)
        best_pos_ang_mae = run_training_stage("Stage1-Sim", model, sim_train_loader, sim_val_loader, optimizer, scheduler, criterion, device, logger, start_epoch, args.stage1_epochs, best_pos_ang_mae, args.save_dir, args.stage1_best_name, "stage1_sim", stage1_schedule)
        
        stage2_start = start_epoch + args.stage1_epochs
        if real_train_loader is not None and real_val_loader is not None:
            freeze_for_real_warmup(model, True)
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.stage2_lr)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.stage2a_epochs, eta_min=1e-5, last_epoch=-1)
            best_pos_ang_mae = run_training_stage("Stage2A-Real-Frozen", model, real_train_loader, real_val_loader, optimizer, scheduler, criterion, device, logger, stage2_start, args.stage2a_epochs, best_pos_ang_mae, args.save_dir, args.stage2a_best_name, "stage2a_real", stage2a_schedule)
            
            freeze_for_real_warmup(model, False)
            optimizer = optim.Adam(model.parameters(), lr=args.stage2_lr)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.stage2b_epochs, eta_min=1e-5, last_epoch=-1)
            best_pos_ang_mae = run_training_stage("Stage2B-Real-Unfrozen", model, real_train_loader, real_val_loader, optimizer, scheduler, criterion, device, logger, stage2_start + args.stage2a_epochs, args.stage2b_epochs, best_pos_ang_mae, args.save_dir, args.stage2b_best_name, "stage2b_real", stage2b_schedule)
            
            optimizer = optim.Adam(model.parameters(), lr=args.stage2c_lr)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.stage2c_epochs, eta_min=1e-6, last_epoch=-1)
            best_pos_ang_mae = run_training_stage("Stage2C-Real-Finetune", model, real_train_loader, real_val_loader, optimizer, scheduler, criterion, device, logger, stage2_start + args.stage2a_epochs + args.stage2b_epochs, args.stage2c_epochs, best_pos_ang_mae, args.save_dir, args.stage2c_best_name, "stage2c_real", stage2c_schedule)
    else:
        train_files = sim_train + real_train
        val_files = sim_val + real_val
        logger.info(f"Final Dataset: Train {len(train_files)}, Val {len(val_files)}")
        train_dataset = SandbagDataset(file_list=train_files, augment=True, num_points=4096)
        val_dataset = SandbagDataset(file_list=val_files, augment=False, num_points=4096)
        if args.real_data_root and len(real_train) > 0:
            sample_weights = []
            for fpath in train_files:
                is_real = os.path.commonpath([args.real_data_root, fpath]) == args.real_data_root
                sample_weights.append(args.real_weight if is_real else 1.0)
            sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
            train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=4, drop_last=False, pin_memory=True)
        else:
            train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, drop_last=False, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, drop_last=False, pin_memory=True)
        for param in model.parameters():
            param.requires_grad = True
        optimizer = optim.Adam(model.parameters(), lr=args.lr)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5, last_epoch=start_epoch-1)
        best_pos_ang_mae = run_training_stage("Train", model, train_loader, val_loader, optimizer, scheduler, criterion, device, logger, start_epoch, args.epochs, best_pos_ang_mae, args.save_dir, args.stage2b_best_name, "train_full", None)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='./training_data', help='Simulation dataset directory.')
    parser.add_argument('--real_data_root', type=str, default='', help='Real dataset directory.')
    parser.add_argument('--real_val_count', type=int, default=5, help='Number of real validation scenes.')
    parser.add_argument('--real_weight', type=float, default=10.0, help='Sampling weight for real examples.')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Checkpoint output directory.')
    parser.add_argument('--resume', type=str, default='', help='Path to a checkpoint for resuming training.')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch Size')
    parser.add_argument('--epochs', type=int, default=500, help='Number of training epochs.')
    parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate.')
    parser.add_argument('--two_stage', action='store_true', default=True, help='Enable staged training.')
    parser.add_argument('--no_two_stage', dest='two_stage', action='store_false', help='Disable staged training.')
    parser.add_argument('--stage1_epochs', type=int, default=250, help='Number of stage 1 epochs.')
    parser.add_argument('--stage1_lr', type=float, default=0.0001, help='Stage 1 learning rate.')
    parser.add_argument('--stage1_switch_epoch', type=int, default=50, help='Stage 1 loss-weight switch epoch.')
    parser.add_argument('--stage1_angle_pre', type=float, default=1.0, help='Angle loss weight before the stage 1 switch.')
    parser.add_argument('--stage1_angle_post', type=float, default=1.0, help='Angle loss weight after the stage 1 switch.')
    parser.add_argument('--stage1_topness_pre', type=float, default=2.0, help='Topness loss weight before the stage 1 switch.')
    parser.add_argument('--stage1_topness_post', type=float, default=1.0, help='Topness loss weight after the stage 1 switch.')
    parser.add_argument('--stage1_best_name', type=str, default='best_sim_ckpt.pth', help='Filename of the best stage 1 checkpoint.')
    parser.add_argument('--stage2a_epochs', type=int, default=40, help='Number of stage 2A epochs.')
    parser.add_argument('--stage2b_epochs', type=int, default=160, help='Number of stage 2B epochs.')
    parser.add_argument('--stage2c_epochs', type=int, default=50, help='Number of stage 2C epochs.')
    parser.add_argument('--stage2_lr', type=float, default=0.0001, help='Stage 2 learning rate.')
    parser.add_argument('--stage2c_lr', type=float, default=0.0001, help='Stage 2C learning rate.')
    parser.add_argument('--stage2a_angle', type=float, default=1.0, help='Stage 2A angle loss weight.')
    parser.add_argument('--stage2b_angle', type=float, default=1.0, help='Stage 2B angle loss weight.')
    parser.add_argument('--stage2c_angle', type=float, default=1.0, help='Stage 2C angle loss weight.')
    parser.add_argument('--stage2a_topness', type=float, default=1.5, help='Stage 2A Topness loss weight.')
    parser.add_argument('--stage2b_topness', type=float, default=1.0, help='Stage 2B Topness loss weight.')
    parser.add_argument('--stage2c_topness', type=float, default=1.0, help='Stage 2C Topness loss weight.')
    parser.add_argument('--stage2a_best_name', type=str, default='Stage2A_best.pth', help='Filename of the best stage 2A checkpoint.')
    parser.add_argument('--stage2b_best_name', type=str, default='Stage2B_best.pth', help='Filename of the best stage 2B checkpoint.')
    parser.add_argument('--stage2c_best_name', type=str, default='Stage2C_best.pth', help='Filename of the best stage 2C checkpoint.')
    
    args = parser.parse_args()
    
    train(args)
