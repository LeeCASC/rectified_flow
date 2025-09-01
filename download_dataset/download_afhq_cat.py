#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AFHQ猫咪数据集下载脚本
AFHQ (Animal Faces-HQ) 是一个高质量动物面部数据集

数据集信息：
- 猫咪类别：约5000张高质量图像
- 图像尺寸：512x512像素
- 格式：PNG
- 许可证：Creative Commons BY-NC 4.0

下载方式：
1. 官方Google Drive链接
2. 官方GitHub仓库
3. Hugging Face数据集
"""

import os
import requests
import zipfile
import tarfile
from pathlib import Path
import argparse
from tqdm import tqdm
import hashlib

def download_file(url, filename, chunk_size=8192):
    """下载文件的通用函数"""
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(filename, 'wb') as f:
        with tqdm(total=total_size, unit='B', unit_scale=True, desc=filename) as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))

def download_from_google_drive(file_id, filename):
    """从Google Drive下载文件"""
    print(f"正在从Google Drive下载: {filename}")
    
    # Google Drive直接下载链接
    url = f"https://drive.google.com/uc?id={file_id}&export=download"
    
    try:
        download_file(url, filename)
        print(f"下载完成: {filename}")
        return True
    except Exception as e:
        print(f"Google Drive下载失败: {e}")
        return False

def download_from_huggingface():
    """从Hugging Face下载AFHQ数据集"""
    print("正在从Hugging Face下载AFHQ数据集...")
    
    try:
        from datasets import load_dataset
        
        # 加载AFHQ数据集
        dataset = load_dataset("huggan/afhq")
        
        # 创建输出目录
        output_dir = Path("/data/chenxiaoyu/afhq_dataset")
        output_dir.mkdir(exist_ok=True, parents=True)
        
        # 创建猫咪类别目录
        cat_dir = output_dir / "cat"
        cat_dir.mkdir(exist_ok=True)
        
        print("正在保存猫咪图像...")
        
        # 获取猫咪类别的图像
        cat_images = dataset["train"].filter(lambda x: x["label"] == 0)  # 0表示猫咪类别
        
        for i, example in enumerate(tqdm(cat_images, desc="保存图像")):
            image = example["image"]
            image_path = cat_dir / f"{i:05d}.png"
            image.save(image_path)
        
        print(f"下载完成！图像保存在: {cat_dir}")
        print(f"总共下载了 {len(cat_images)} 张猫咪图像")
        return True
        
    except ImportError:
        print("需要安装datasets库: pip install datasets")
        return False
    except Exception as e:
        print(f"Hugging Face下载失败: {e}")
        return False

def download_from_official_repo():
    """从官方GitHub仓库下载"""
    print("正在从官方GitHub仓库下载...")
    
    # AFHQ官方仓库
    repo_url = "https://github.com/clovaai/stargan-v2"
    
    print(f"请访问官方仓库: {repo_url}")
    print("在README中找到AFHQ数据集的下载链接")
    print("或者按照以下步骤操作：")
    print("1. 访问 https://github.com/clovaai/stargan-v2")
    print("2. 查看README中的数据集下载说明")
    print("3. 下载AFHQ数据集压缩包")
    print("4. 解压到当前目录")
    
    return False

def extract_archive(archive_path, extract_to):
    """解压压缩文件"""
    print(f"正在解压: {archive_path}")
    
    if archive_path.endswith('.zip'):
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
    elif archive_path.endswith('.tar.gz') or archive_path.endswith('.tgz'):
        with tarfile.open(archive_path, 'r:gz') as tar_ref:
            tar_ref.extractall(extract_to)
    elif archive_path.endswith('.tar'):
        with tarfile.open(archive_path, 'r') as tar_ref:
            tar_ref.extractall(extract_to)
    else:
        print(f"不支持的文件格式: {archive_path}")
        return False
    
    print(f"解压完成: {extract_to}")
    return True

def setup_directory_structure():
    """设置目录结构"""
    print("正在创建目录结构...")
    
    # 创建主目录
    main_dir = Path("/data/chenxiaoyu/afhq_dataset")
    main_dir.mkdir(exist_ok=True, parents=True)
    
    # 创建猫咪类别目录
    cat_dir = main_dir / "cat"
    cat_dir.mkdir(exist_ok=True)
    
    print(f"目录结构创建完成:")
    print(f"  {main_dir}")
    print(f"  {cat_dir}")
    
    return main_dir, cat_dir

def verify_download(dataset_dir):
    """验证下载的数据集"""
    print("正在验证数据集...")
    
    cat_dir = dataset_dir / "cat"
    if not cat_dir.exists():
        print("错误: 猫咪类别目录不存在")
        return False
    
    # 统计图像文件
    image_files = list(cat_dir.glob("*.png")) + list(cat_dir.glob("*.jpg"))
    
    if not image_files:
        print("错误: 没有找到图像文件")
        return False
    
    print(f"数据集验证成功!")
    print(f"找到 {len(image_files)} 张图像")
    print(f"图像目录: {cat_dir}")
    
    # 显示前几个文件
    print("前5个图像文件:")
    for i, img_file in enumerate(image_files[:5]):
        print(f"  {i+1}. {img_file.name}")
    
    return True

def main():
    parser = argparse.ArgumentParser(description="下载AFHQ猫咪数据集")
    parser.add_argument("--method", choices=["huggingface", "manual", "verify"], 
                       default="huggingface", help="下载方法")
    parser.add_argument("--archive", type=str, help="手动下载的压缩包路径")
    parser.add_argument("--extract", action="store_true", help="解压压缩包")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("AFHQ猫咪数据集下载脚本")
    print("=" * 60)
    
    if args.method == "huggingface":
        # 从Hugging Face下载
        success = download_from_huggingface()
        if success:
            setup_directory_structure()
            verify_download(Path("/data/chenxiaoyu/afhq_dataset"))
    
    elif args.method == "manual":
        # 手动下载说明
        print("\n手动下载说明:")
        print("1. 访问官方链接: https://github.com/clovaai/stargan-v2")
        print("2. 下载AFHQ数据集压缩包")
        print("3. 将压缩包放在当前目录")
        print("4. 运行: python download_afhq_cat.py --method verify")
        
        if args.archive and args.extract:
            # 解压压缩包
            if os.path.exists(args.archive):
                extract_archive(args.archive, "/data/chenxiaoyu/")
                setup_directory_structure()
                verify_download(Path("/data/chenxiaoyu/afhq_dataset"))
            else:
                print(f"错误: 压缩包不存在: {args.archive}")
    
    elif args.method == "verify":
        # 验证现有数据集
        verify_download(Path("/data/chenxiaoyu/afhq_dataset"))
    
    print("\n" + "=" * 60)
    print("数据集准备完成！")
    print("=" * 60)
    print("现在您可以在RectifiedFlow训练中使用这个数据集:")
    print("1. 修改配置文件中的 data_dir 路径")
    print("2. 运行训练命令")
    print("\n配置文件路径: ImageGeneration/configs/rectified_flow/afhq_cat_pytorch_rf_gaussian.py")

if __name__ == "__main__":
    main()
