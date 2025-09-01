# coding=utf-8
"""DDPM (VP-SDE) on AFHQ-CAT latent space (PyTorch latent pipeline)."""

from configs.default_lsun_configs import get_default_configs


def get_config():
  config = get_default_configs()

  # training
  training = config.training
  training.sde = 'vpsde'            # 使用VP-SDE进行DDPM离散训练
  training.continuous = False       # 离散训练
  training.reduce_mean = True
  training.snapshot_freq = 10000
  training.data_dir = 'DATA_DIR'    # 指向包含latents子目录的路径

  # sampling（使用已实现的ODE采样器以概率流采样latent）
  sampling = config.sampling
  sampling.method = 'rectified_flow'  # 走已有采样入口
  sampling.init_type = 'gaussian'
  sampling.init_noise_scale = 1.0
  sampling.use_ode_sampler = 'rk45'
  sampling.ode_tol = 1e-5

  # data - 隐空间 (512×512输入 -> 64×64×4 latent)
  data = config.data
  data.dataset = 'AFHQ-CAT-Latent'
  data.centered = True
  data.image_size = 64
  data.num_channels = 4

  # model - 针对latent
  model = config.model
  model.name = 'ncsnpp'
  model.scale_by_sigma = True
  model.ema_rate = 0.999
  model.normalization = 'GroupNorm'
  model.nonlinearity = 'swish'
  model.nf = 128
  model.ch_mult = (1, 1, 2, 2, 2, 2)   # 适配64×64
  model.num_res_blocks = 2
  model.attn_resolutions = (32,)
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
  model.embedding_type = 'positional'  # 离散时间用positional，避免fourier断言
  model.fourier_scale = 16
  model.conv_size = 3

  return config


