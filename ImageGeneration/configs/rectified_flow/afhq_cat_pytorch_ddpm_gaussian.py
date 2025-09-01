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
"""Training DDPM (Gaussian) on AFHQ-CAT (PyTorch pipeline)."""

from configs.default_lsun_configs import get_default_configs


def get_config():
  config = get_default_configs()

  # training
  training = config.training
  # Note: 当前PyTorch运行管线主要实现了rectified_flow；
  # 如需纯DDPM/SDE训练，请切换到TF管线或扩展PyTorch管线相应分支。
  training.sde = 'vpsde'  # DDPM对应的VP-SDE
  training.continuous = False
  training.reduce_mean = True
  training.snapshot_freq = 100000
  training.data_dir = 'DATA_DIR'

  # sampling
  sampling = config.sampling
  # 典型DDPM采样可使用ODE或PC；这里保留现有入口字段
  sampling.method = 'ddpm'  # 标注用途
  sampling.init_type = 'gaussian'
  sampling.init_noise_scale = 1.0
  sampling.use_ode_sampler = 'rk45'

  # data
  data = config.data
  data.dataset = 'AFHQ-CAT-Pytorch'
  data.centered = True
  data.image_size = 256
  data.num_channels = 3

  # model
  model = config.model
  model.name = 'ncsnpp'
  model.scale_by_sigma = True
  model.ema_rate = 0.999
  model.normalization = 'GroupNorm'
  model.nonlinearity = 'swish'
  model.nf = 128
  # AFHQ 256分辨率设置，参考原AFHQ配置深度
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

  return config


