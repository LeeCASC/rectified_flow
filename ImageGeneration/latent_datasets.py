#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
隐空间数据集类，用于Flow模型训练
"""

import os
import torch
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path
import random


class LatentDataset(Dataset):
    """隐空间数据集"""
    
    def __init__(self, latent_dir, transform=None):
        self.latent_dir = latent_dir
        self.transform = transform
        
        # 获取所有隐空间文件
        self.latent_files = [f for f in os.listdir(latent_dir) if f.endswith('.npy')]
        self.num_samples = len(self.latent_files)
        
        print(f"Found {self.num_samples} latent files in {latent_dir}")
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # 随机选择文件（数据增强）
        file_idx = random.randint(0, self.num_samples - 1)
        file_name = self.latent_files[file_idx]
        
        # 加载隐空间表示
        latent_path = os.path.join(self.latent_dir, file_name)
        latent = np.load(latent_path)
        
        # 转换为tensor
        latent_tensor = torch.from_numpy(latent).float()
        
        # 应用变换
        if self.transform:
            latent_tensor = self.transform(latent_tensor)
        
        return latent_tensor


class LatentAFHQDataset(Dataset):
    """AFHQ猫咪隐空间数据集"""
    
    def __init__(self, data_dir, category='cat', transform=None):
        self.latent_dir = os.path.join(data_dir, 'latents')
        self.transform = transform
        
        if not os.path.exists(self.latent_dir):
            raise ValueError(f"Latent directory not found: {self.latent_dir}")
        
        # 获取所有隐空间文件
        self.latent_files = [f for f in os.listdir(self.latent_dir) if f.endswith('.npy')]
        self.num_samples = len(self.latent_files)
        
        print(f"Found {self.num_samples} latent files for AFHQ {category}")
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # 随机选择文件
        file_idx = random.randint(0, self.num_samples - 1)
        file_name = self.latent_files[file_idx]
        
        # 加载隐空间表示
        latent_path = os.path.join(self.latent_dir, file_name)
        latent = np.load(latent_path)
        
        # 转换为tensor并调整维度
        # latent shape: (1, 4, 64, 64) -> (4, 64, 64)
        latent_tensor = torch.from_numpy(latent).float().squeeze(0)
        
        # 应用变换
        if self.transform:
            latent_tensor = self.transform(latent_tensor)
        
        return latent_tensor


def get_latent_dataset(config):
    """获取隐空间数据集"""
    if config.data.dataset == 'AFHQ-CAT-Latent':
        from torchvision import transforms
        
        # 隐空间数据变换
        transform = transforms.Compose([
            # 可以添加隐空间特定的变换
            # 例如：归一化、数据增强等
        ])
        
        # 使用config.training.data_dir作为数据路径，与原始配置保持一致
        data_path = config.training.data_dir
        
        return (
            LatentAFHQDataset(data_path, 'cat', transform),
            LatentAFHQDataset(data_path, 'cat', transform)
        )
    else:
        raise ValueError(f"Unknown latent dataset: {config.data.dataset}")


def load_latent_stats(data_dir):
    """加载隐空间统计信息"""
    stats_path = os.path.join(data_dir, 'latent_stats.npy')
    if os.path.exists(stats_path):
        return np.load(stats_path, allow_pickle=True).item()
    else:
        print("Warning: Latent stats not found, using default values")
        return {
            'mean': 0.0,
            'std': 1.0,
            'min': -10.0,
            'max': 10.0,
            'shape': (1, 4, 32, 32)
        }
