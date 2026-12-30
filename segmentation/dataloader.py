import os
import numpy as np
import torch
from torch.utils.data import Dataset
import glob
import h5py

class XA_Dataset(Dataset):
    """Load XA industrial-part point clouds in HDF5 format, including ObjectA, ObjectB and ObjectC."""
    def __init__(self, list_path, num_points=4096):
        # The list file contains absolute paths to the HDF5 files.
        if not os.path.exists(list_path):
            raise FileNotFoundError(f'Path list not found: {list_path}')
            
        with open(list_path, 'r') as f:
            self.file_list = [line.strip() for line in f.readlines()]
        self.num_points = num_points

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, index):
        h5_file = self.file_list[index].strip()
        with h5py.File(h5_file, 'r') as f:
            data_raw = f['data'][:].astype('float32')   # Shape: (21, 4096, 6).
            labels_raw = f['pid'][:].astype('int64').flatten() # Shape: (86016,).
            
            # Flatten the three-dimensional point array.
            # Reshaping to (-1, 6) converts (21, 4096, 6) to (86016, 6).
            points = data_raw.reshape(-1, 6) 
            N_pts = points.shape[0] # This flattened example contains 86016 points.
            # ------------------------------------

        # Extract XYZ coordinates and normals.
        xyz_orig = points[:, :3]
        normals = points[:, 3:6]

        # Normalise coordinates.
        centroid = np.mean(xyz_orig, axis=0)
        xyz_norm = xyz_orig - centroid
        m = np.max(np.sqrt(np.sum(xyz_norm ** 2, axis=1)))
        if m < 1e-6: m = 1.0
        xyz_norm /= m 

        # Compute instance-centre offsets.
        gt_offsets_orig = np.zeros_like(xyz_norm)
        unique_labels = np.unique(labels_raw)
        for label in unique_labels:
            mask = (labels_raw == label)
            if np.any(mask):
                inst_xyz = xyz_norm[mask]
                inst_center = np.mean(inst_xyz, axis=0)
                gt_offsets_orig[mask] = inst_center - inst_xyz

        # Sample args.num_points points, typically 4096.
        choice = np.random.choice(N_pts, self.num_points, replace=(N_pts < self.num_points))
        
        xyz_sampled = xyz_norm[choice]
        normals_sampled = normals[choice]
        gt_offsets_sampled = gt_offsets_orig[choice]
        labels_sampled = labels_raw[choice]

        # Assemble the return values.
        points_final = np.concatenate([xyz_sampled, normals_sampled], axis=1) 
        return (torch.from_numpy(points_final).float().permute(1, 0), 
                torch.from_numpy(gt_offsets_sampled).float().permute(1, 0), 
                torch.from_numpy(labels_sampled).long(), 
                torch.tensor(m).float())

class SandbagDataset(Dataset):
    """Load the processed sandbag point clouds in NumPy NPY format."""
    def __init__(self, root_dir, split='train', num_points=4096, use_normal=False):
        self.root_dir = root_dir
        self.split = split
        self.num_points = num_points
        self.use_normal = use_normal
        
        list_file = os.path.join(root_dir, f'{split}_files.txt')
        with open(list_file, 'r') as f:
            self.file_list = [line.strip() for line in f.readlines()]
            
    def __len__(self):
        return len(self.file_list)
    
    def __getitem__(self, idx):
        file_name = self.file_list[idx]
        if not file_name.endswith('.npy'):
            file_name += '.npy'
        file_path = os.path.join(self.root_dir, file_name)
        data = np.load(file_path) 
        
        points_all = data[:, :6]     # (N, 6)
        instance_labels = data[:, 7]  # (N,)
        
        # Sample points.
        N = points_all.shape[0]
        choice = np.random.choice(N, self.num_points, replace=(N < self.num_points))
        points_all = points_all[choice, :]
        instance_labels = instance_labels[choice]
        
        xyz = points_all[:, :3]
        
        # Normalise coordinates.
        centroid = np.mean(xyz, axis=0)
        xyz -= centroid
        m = np.max(np.sqrt(np.sum(xyz ** 2, axis=1)))
        if m < 1e-6: m = 1.0
        xyz /= m

        # Compute instance-centre offsets.
        gt_offsets = np.zeros_like(xyz)
        for label in np.unique(instance_labels):
            mask = (instance_labels == label)
            gt_offsets[mask] = np.mean(xyz[mask], axis=0) - xyz[mask]

        # Arrange the input channels.
        if self.use_normal:
            # The final three columns of points_all contain normals when enabled.
            points_final = np.concatenate([xyz, points_all[:, 3:]], axis=1)
        else:
            points_final = xyz

        return (torch.from_numpy(points_final).float().permute(1, 0), 
                torch.from_numpy(gt_offsets).float().permute(1, 0), 
                torch.from_numpy(instance_labels).long(), 
                torch.tensor(m).float())