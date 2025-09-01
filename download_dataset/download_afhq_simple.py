#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化的AFHQ猫咪数据集下载脚本
"""

import os
import requests
import zipfile
from pathlib import Path
from tqdm import tqdm

def download_afhq_cat():
    """下载AFHQ猫咪数据集"""
    
    # AFHQ猫咪数据集的官方下载链接
    # 注意：这些链接可能需要更新，因为官方可能会改变链接
    
    # 方法1: 从官方Google Drive下载
    google_drive_links = [
        {
            "name": "AFHQ-Cat (Google Drive)",
            "url": "https://drive.google.com/uc?id=1isc4Yl2Tj1ckjfSPCtCLQtZWpBqY5VUy&export=download",
            "filename": "afhq_cat.zip"
        }
    ]
    
    # 方法2: 备用下载链接
    backup_links = [
        {
            "name": "AFHQ-Cat (备用链接1)",
            "url": "https://huggingface.co/datasets/huggan/afhq/resolve/main/afhq-v2-cat.zip",
            "filename": "afhq_cat.zip"
        }
    ]
    
    print("=" * 60)
    print("AFHQ猫咪数据集下载")
    print("=" * 60)
    
    # 创建输出目录
    output_dir = Path("/data/chenxiaoyu/afhq_dataset")
    output_dir.mkdir(exist_ok=True, parents=True)
    
    cat_dir = output_dir / "cat"
    cat_dir.mkdir(exist_ok=True)
    
    print(f"输出目录: {output_dir}")
    print(f"猫咪图像目录: {cat_dir}")
    
    # 尝试下载
    success = False
    
    # 首先尝试Google Drive链接
    for link in google_drive_links:
        print(f"\n尝试下载: {link['name']}")
        try:
            if download_file(link['url'], link['filename']):
                print(f"下载成功: {link['filename']}")
                success = True
                break
        except Exception as e:
            print(f"下载失败: {e}")
            continue
    
    # 如果Google Drive失败，尝试备用链接
    if not success:
        print("\nGoogle Drive下载失败，尝试备用链接...")
        for link in backup_links:
            print(f"\n尝试下载: {link['name']}")
            try:
                if download_file(link['url'], link['filename']):
                    print(f"下载成功: {link['filename']}")
                    success = True
                    break
            except Exception as e:
                print(f"下载失败: {e}")
                continue
    
    if success:
        # 解压文件
        print(f"\n正在解压: {link['filename']}")
        try:
            extract_zip(link['filename'], output_dir)
            print("解压完成！")
            
            # 验证数据集
            verify_dataset(cat_dir)
            
        except Exception as e:
            print(f"解压失败: {e}")
            print("请手动解压文件到 afhq_dataset 目录")
    else:
        print("\n所有下载方法都失败了。")
        print("请手动下载AFHQ数据集:")
        print("1. 访问: https://github.com/clovaai/stargan-v2")
        print("2. 下载AFHQ数据集")
        print("3. 解压到 afhq_dataset 目录")
        print("4. 确保目录结构为: afhq_dataset/cat/")

def download_file(url, filename):
    """下载文件"""
    print(f"正在下载: {filename}")
    
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(filename, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True, desc=filename) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
        
        return True
        
    except Exception as e:
        print(f"下载错误: {e}")
        return False

def extract_zip(zip_path, extract_to):
    """解压ZIP文件"""
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)

def verify_dataset(cat_dir):
    """验证数据集"""
    print("\n正在验证数据集...")
    
    # 查找图像文件
    image_files = list(cat_dir.glob("*.png")) + list(cat_dir.glob("*.jpg"))
    
    if image_files:
        print(f"数据集验证成功!")
        print(f"找到 {len(image_files)} 张图像")
        print(f"图像目录: {cat_dir}")
        
        # 显示前几个文件
        print("\n前5个图像文件:")
        for i, img_file in enumerate(image_files[:5]):
            print(f"  {i+1}. {img_file.name}")
            
        print(f"\n数据集准备完成！")
        print(f"现在可以在RectifiedFlow训练中使用这个数据集")
        
    else:
        print("警告: 没有找到图像文件")
        print("请检查解压后的目录结构")

if __name__ == "__main__":
    download_afhq_cat()
