export CUDA_VISIBLE_DEVICES=3

python ./main.py \
  --config ./configs/rectified_flow/afhq_cat_latent_tf_ddpm_gaussian.py \
  --mode train \
  --workdir /data/chenxiaoyu/results/afhq_experiments/latent_ddpm_512 \
  --config.training.batch_size 16 \
  --config.training.log_freq 100 \
  --config.training.snapshot_freq 5000 \
  --config.model.nf 96