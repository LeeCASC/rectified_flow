#!/bin/bash

# 隐空间Flow训练脚本
# 使用AFHQ猫咪的隐空间特征训练Rectified Flow

# 设置环境变量
export CUDA_VISIBLE_DEVICES=1  # 使用第一块GPU，可以改为1使用第二块

# 创建结果目录
mkdir -p /data/chenxiaoyu/results/afhq_experiments

# 训练命令
CUDA_VISIBLE_DEVICES=1 python ./main.py \
  --config ./configs/rectified_flow/afhq_cat_pytorch_rf_gaussian_latent.py \
  --mode train \
  --workdir /data/chenxiaoyu/results/afhq_experiments/latent_flow_512 \
  --config.training.data_dir /data/chenxiaoyu/afhq_latents \
  --config.training.snapshot_freq 10000 \
  --config.training.snapshot_sampling True \
  --config.training.log_freq 100 \
  --config.training.eval_freq 1000 \
  --config.training.batch_size 128 \
  --config.eval.batch_size 64 \
  --config.use_vae_decoder True
