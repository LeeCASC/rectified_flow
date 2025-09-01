# coding=utf-8
"""DDPM (VP-SDE) on AFHQ-CAT latent via TensorFlow pipeline."""

from configs.default_lsun_configs import get_default_configs


def get_config():
  config = get_default_configs()

  # training (TF管线 + VP-SDE, 离散DDPM)
  training = config.training
  training.sde = 'rectified_flow'
  training.continuous = False
  training.reduce_mean = True
  training.snapshot_freq = 10000
  training.eval_freq = 2000
  training.log_freq = 100

  # sampling（使用已实现的采样入口）
  sampling = config.sampling
  sampling.method = 'rectified_flow'
  sampling.init_type = 'gaussian'
  sampling.init_noise_scale = 1.0
  sampling.use_ode_sampler = 'rk45'
  sampling.ode_tol = 1e-5

  # data - latent TF 读取
  data = config.data
  data.dataset = 'AFHQ-CAT-LATENT-TF'
  data.centered = True
  data.image_size = 64
  data.num_channels = 4
  # 指向 latent npy 文件目录，例如 /data/.../afhq_latents/latents
  data.root_path = '/data/chenxiaoyu/afhq_latents/latents'

  # model (与latent分辨率相匹配)
  model = config.model
  model.name = 'ncsnpp'
  model.scale_by_sigma = True
  model.ema_rate = 0.999
  model.normalization = 'GroupNorm'
  model.nonlinearity = 'swish'
  model.nf = 128
  model.ch_mult = (1, 2, 2, 4)
  model.num_res_blocks = 2
  model.attn_resolutions = (16,)
  model.resamp_with_conv = True
  model.conditional = True
  model.fir = True
  model.fir_kernel = [1, 3, 3, 1]
  model.skip_rescale = True
  model.resblock_type = 'biggan'
  model.progressive = 'output_skip'
  model.progressive_input = 'input_skip'
  model.progressive_combine = 'sum'
  model.attention_type = 'ddpm'
  model.init_scale = 0.
  model.embedding_type = 'positional'  # 离散时间
  model.fourier_scale = 16
  model.conv_size = 3

  return config


