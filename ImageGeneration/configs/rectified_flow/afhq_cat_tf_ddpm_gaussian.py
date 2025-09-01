# coding=utf-8
"""DDPM (VP-SDE) on AFHQ-CAT via TensorFlow pipeline."""

from configs.default_lsun_configs import get_default_configs


def get_config():
  config = get_default_configs()

  # training (TF管线 + VP-SDE)
  training = config.training
  training.sde = 'rectified_flow'
  training.continuous = False
  training.reduce_mean = True
  training.snapshot_freq = 10000
  training.reduce_mean = True

  # sampling
  sampling = config.sampling
  sampling.method = 'rectified_flow'
  sampling.init_type = 'gaussian'
  sampling.init_noise_scale = 1.0
  sampling.use_ode_sampler = 'rk45'

  # data (TF目录读取)
  data = config.data
  data.dataset = 'AFHQ-CAT-TF'
  data.centered = True
  data.image_size = 256
  data.num_channels = 3
  data.random_flip = True
  # 指向AFHQ cat原图目录，例如 /data/.../afhq_dataset/cat
  data.root_path = '/data/chenxiaoyu/afhq_dataset/cat'

  # model (与AFHQ 256设置一致)
  model = config.model
  model.name = 'ncsnpp'
  model.scale_by_sigma = True
  model.ema_rate = 0.999
  model.normalization = 'GroupNorm'
  model.nonlinearity = 'swish'
  model.nf = 128
  model.ch_mult = (1, 1, 2, 2, 2, 2, 2)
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
  model.fourier_scale = 16
  model.conv_size = 3
  # DDPM/离散时间不使用 fourier 时间嵌入，改为位置式嵌入以通过断言
  model.embedding_type = 'positional'

  return config


