# coding=utf-8
# Copyright 2020 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Lint as: python3
"""Training Rectified Flow on AFHQ-CAT Latent Space."""

from configs.default_lsun_configs import get_default_configs


def get_config():
  config = get_default_configs()
  
  # training 
  training = config.training
  training.sde = 'rectified_flow'
  training.continuous = False
  training.reduce_mean = True
  training.snapshot_freq = 100000
  training.data_dir = 'DATA_DIR'  # 添加这个，与原始配置保持一致
  training.data_dir = 'DATA_DIR'  # 可以通过命令行参数覆盖

  # sampling
  sampling = config.sampling
  sampling.method = 'rectified_flow'
  sampling.init_type = 'gaussian' 
  sampling.init_noise_scale = 1.0
  sampling.use_ode_sampler = 'rk45'

  # data - 隐空间数据 (512×512输入 -> 64×64×4隐空间)
  data = config.data
  data.dataset = 'AFHQ-CAT-Latent'  # 使用隐空间数据集
  data.centered = True
  data.image_size = 64              # 隐空间尺寸：64×64 (512/8)
  data.num_channels = 4             # 隐空间通道数：4
  data.root_path = '/data/chenxiaoyu/afhq_latents'  # 数据路径

  # model - 针对隐空间优化
  model = config.model
  model.name = 'ncsnpp'
  model.scale_by_sigma = True
  model.ema_rate = 0.999
  model.normalization = 'GroupNorm'
  model.nonlinearity = 'swish'
  model.nf = 128
  # 隐空间较大，增加网络深度
  # model.ch_mult = (1, 1, 2, 2, 2, 2)  # 6层分辨率，适合64×64
  model.ch_mult = (1, 1, 2, 4)  # 4层分辨率，适合64×64
  model.num_res_blocks = 2
  # model.attn_resolutions = (32,)    # 注意力在32×32分辨率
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

  # extra - VAE decoder options (可被命令行覆盖)
  config.use_vae_decoder = True
  config.vae_model_path = 'runwayml/stable-diffusion-v1-5'

  return config
