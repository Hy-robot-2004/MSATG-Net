import torch
from torch.utils.data import Dataset
import numpy as np
import glob
import os

class SandbagDataset(Dataset):
    def __init__(self, data_root=None, file_list=None, augment=True, num_points=4096):
        if file_list is not None:
            self.file_list = file_list
        elif data_root is not None:
            self.file_list = glob.glob(os.path.join(data_root, '*.npz'))
            self.file_list.sort()
        else:
            raise ValueError("Either data_root or file_list must be provided.")
            
        self.augment = augment
        self.num_points = num_points
        if len(self.file_list) == 0:
            print(f"Warning: No files found in {data_root} or empty file_list provided.")
        else:
            print(f"Dataset loaded: {len(self.file_list)} files (Augment={augment})")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        # Load labelled point samples.
        data = np.load(self.file_list[idx])
        points = data['points'].astype(np.float32)      # (N, 3)
        gt_offsets = data['gt_offsets'].astype(np.float32) # (N, 3)
        gt_score = data['gt_score'].astype(np.float32)     # (N,)
        gt_angle = data['gt_angle'].astype(np.float32)     # (N,)
        gt_width = data['gt_width'].astype(np.float32)     # (N,)

        # Resample when the point count differs from the requested count.
        if points.shape[0] != self.num_points:
            choice = np.random.choice(points.shape[0], self.num_points, replace=True)
            points = points[choice]
            gt_offsets = gt_offsets[choice]
            gt_score = gt_score[choice]
            gt_angle = gt_angle[choice]
            gt_width = gt_width[choice]

        # Apply online data augmentation when enabled.
        if self.augment:
            # Rotate around the vertical axis.
            # Sample rotation angles between -pi and pi.
            theta = np.random.uniform(-np.pi, np.pi) 
            cos_t = np.cos(theta)
            sin_t = np.sin(theta)
            rotation_matrix = np.array([[cos_t, -sin_t, 0],
                                        [sin_t, cos_t, 0],
                                        [0, 0, 1]], dtype=np.float32)
            
            # Rotate the point cloud.
            points = np.dot(points, rotation_matrix.T)
            # Rotate the offset vectors with the point cloud.
            gt_offsets = np.dot(gt_offsets, rotation_matrix.T)
            # Update the grasp angle after rotation.
            gt_angle = gt_angle + theta
            gt_angle = gt_angle % np.pi # Wrap the grasp angle to the interval [0, pi).
            
            # Apply a random scale between 0.9 and 1.1.
            scale = np.random.uniform(0.9, 1.1)
            points *= scale
            gt_offsets *= scale # Scale the offsets as lengths.
            gt_width *= scale   # Scale the gripper widths as lengths.
            
            # Apply point jitter.
            noise = np.random.normal(0, 0.005, points.shape).astype(np.float32) # Use a jitter standard deviation of 5 mm.
            points += noise

        # Centre and scale the input.
        # Move the centroid to the origin and normalise the radius.
        # Match the input distribution used for pretraining.
        centroid = np.mean(points, axis=0)
        points -= centroid
        
        m = np.max(np.sqrt(np.sum(points ** 2, axis=1)))
        if m < 1e-6: m = 1.0
        points = points / m
        
        # Apply the same scale to offsets and widths.
        gt_offsets = gt_offsets / m
        gt_width = gt_width / m

        # Convert the arrays to tensors.
        # Transpose the input to (3, N) for Conv1d.
        points_tensor = torch.from_numpy(points).transpose(0, 1) # (3, N)
        gt_offsets_tensor = torch.from_numpy(gt_offsets).transpose(0, 1) # (3, N)
        gt_score_tensor = torch.from_numpy(gt_score)
        gt_angle_tensor = torch.from_numpy(gt_angle) # Keep angles in radians for the loss.
        gt_width_tensor = torch.from_numpy(gt_width)

        return points_tensor, gt_offsets_tensor, gt_score_tensor, gt_angle_tensor, gt_width_tensor