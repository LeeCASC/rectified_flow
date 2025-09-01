#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用SD1.5 VAE对AFHQ猫咪图像进行压缩预处理
将图像压缩到隐空间，作为Flow模型的训练目标
"""

import os
import torch
import numpy as np
from pathlib import Path
from diffusers import AutoencoderKL
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm
import argparse


class VAEProcessor:
    def __init__(self, device='cuda'):
        # 如果指定了GPU ID，设置CUDA_VISIBLE_DEVICES
        if device.startswith('cuda:'):
            gpu_id = device.split(':')[1]
            os.environ['CUDA_VISIBLE_DEVICES'] = gpu_id
            self.device = 'cuda:0'  # 重新映射为第一个可见GPU
        else:
            self.device = device
            
        print(f"Loading VAE on {self.device}...")
        
        # 加载SD1.5的VAE - 使用float32避免类型不匹配
        self.vae = AutoencoderKL.from_pretrained(
            "runwayml/stable-diffusion-v1-5", 
            subfolder="vae",
            torch_dtype=torch.float32  # 改为float32
        ).to(self.device)
        
        # 设置为评估模式
        self.vae.eval()
        
        # 图像预处理 - 支持512×512输入
        self.transform = transforms.Compose([
            transforms.Resize(512),  # 调整为512×512
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # 归一化到[-1,1]
        ])
        
        print("VAE loaded successfully!")
    
    def encode_images(self, image_paths, output_dir):
        """将图像编码到隐空间"""
        os.makedirs(output_dir, exist_ok=True)
        
        latents_list = []
        
        for img_path in tqdm(image_paths, desc="Encoding images"):
            try:
                # 加载和预处理图像
                image = Image.open(img_path).convert('RGB')
                image_tensor = self.transform(image).unsqueeze(0).to(self.device)
                # 确保数据类型匹配VAE的float32
                image_tensor = image_tensor.float()  # 确保是float32
                
                # VAE编码 - 使用mean而不是sample，确保确定性
                with torch.no_grad():
                    latent_dist = self.vae.encode(image_tensor).latent_dist
                    latents = latent_dist.mean  # 使用mean而不是sample
                
                # 保存隐空间表示
                img_name = Path(img_path).stem
                latent_path = os.path.join(output_dir, f"{img_name}.npy")
                np.save(latent_path, latents.cpu().numpy())
                
                latents_list.append(latents.cpu())
                
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue
        
        return latents_list
    
    def decode_latents(self, latents):
        """将隐空间表示解码回图像"""
        with torch.no_grad():
            images = self.vae.decode(latents).sample
        return images


def process_afhq_dataset(data_dir, output_dir, device='cuda'):
    """处理AFHQ数据集"""
    processor = VAEProcessor(device)
    
    # 获取所有图像文件
    cat_dir = os.path.join(data_dir, 'cat')
    image_extensions = ['.png', '.jpg', '.jpeg']
    image_paths = []
    
    for ext in image_extensions:
        image_paths.extend(list(Path(cat_dir).glob(f"*{ext}")))
    
    print(f"Found {len(image_paths)} images in {cat_dir}")
    
    # 创建输出目录
    latent_dir = os.path.join(output_dir, 'latents')
    os.makedirs(latent_dir, exist_ok=True)
    
    # 编码图像
    latents = processor.encode_images(image_paths, latent_dir)
    
    # 保存统计信息
    if latents:
        latents_tensor = torch.cat(latents, dim=0)
        stats = {
            'mean': latents_tensor.mean().item(),
            'std': latents_tensor.std().item(),
            'min': latents_tensor.min().item(),
            'max': latents_tensor.max().item(),
            'shape': latents_tensor.shape
        }
        
        print(f"Latent space statistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")
        
        # 保存统计信息
        np.save(os.path.join(output_dir, 'latent_stats.npy'), stats)
    
    print(f"Processing complete! Latents saved to {latent_dir}")
    return latent_dir


def main():
    parser = argparse.ArgumentParser(description="Preprocess AFHQ images with VAE")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to AFHQ dataset")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for latents")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use (cuda/cpu)")
    
    args = parser.parse_args()
    
    # 检查输入目录
    if not os.path.exists(args.data_dir):
        print(f"Error: Data directory {args.data_dir} does not exist!")
        return
    
    # 处理数据集
    process_afhq_dataset(args.data_dir, args.output_dir, args.device)


if __name__ == "__main__":
    main()
