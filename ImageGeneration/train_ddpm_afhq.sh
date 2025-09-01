CUDA_VISIBLE_DEVICES=2 python main.py \
  --config ./configs/rectified_flow/afhq_cat_tf_ddpm_gaussian.py \
  --mode train \
  --workdir /data/chenxiaoyu/results/rf_ahfq_ddpm_tf \
  --config.training.snapshot_freq 10000 \
  --config.training.snapshot_sampling True \
  --config.training.log_freq 50 \
  --config.training.eval_freq 1000 \
  --config.training.batch_size 8 \
  --config.eval.batch_size 16