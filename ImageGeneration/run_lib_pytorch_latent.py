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

# pylint: skip-file
"""Training and evaluation for score-based generative models with latent space support. """

import gc
import io
import os
import time

import numpy as np
import tensorflow as tf
import tensorflow_gan as tfgan
import logging
# Keep the import below for registering all model definitions
from models import ddpm, ncsnv2, ncsnpp
import losses
import sampling
from models import utils as mutils
from models.ema import ExponentialMovingAverage
import datasets
import evaluation
import likelihood
import sde_lib
from absl import flags
import torch
from torch.utils import tensorboard
from torchvision.utils import make_grid, save_image
from utils import save_checkpoint, restore_checkpoint

# 导入VAE解码器
try:
    from vae_decoder import VAEDecoder
    VAE_AVAILABLE = True
except ImportError:
    VAE_AVAILABLE = False
    print("Warning: VAE decoder not available")

FLAGS = flags.FLAGS


def train(config, workdir):
    """Runs the training pipeline for latent space training.

    Args:
        config: Configuration to use.
        workdir: Working directory for checkpoints and TF summaries.
    """
    # Create directories for experimental logs
    sample_dir = os.path.join(workdir, "samples")
    tf.io.gfile.makedirs(sample_dir)

    tb_dir = os.path.join(workdir, "tensorboard")
    tf.io.gfile.makedirs(tb_dir)
    writer = tensorboard.SummaryWriter(tb_dir)

    # Initialize model.
    score_model = mutils.create_model(config)
    ema = ExponentialMovingAverage(score_model.parameters(), decay=config.model.ema_rate)
    optimizer = losses.get_optimizer(config, score_model.parameters())
    state = dict(optimizer=optimizer, model=score_model, ema=ema, step=0)

    # Create checkpoints directory
    checkpoint_dir = os.path.join(workdir, "checkpoints")
    checkpoint_meta_dir = os.path.join(workdir, "checkpoints-meta", "checkpoint.pth")
    tf.io.gfile.makedirs(checkpoint_dir)
    tf.io.gfile.makedirs(os.path.dirname(checkpoint_meta_dir))
    
    # Resume training when intermediate checkpoints are detected
    state = restore_checkpoint(checkpoint_meta_dir, state, config.device)
    initial_step = int(state['step'])

    # Build data iterators
    train_ds, eval_ds = datasets.get_pytorch_dataset(config)

    train_ds_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=config.training.batch_size, shuffle=True, drop_last=True, num_workers=4
    )
    eval_ds_loader = torch.utils.data.DataLoader(
        eval_ds, batch_size=config.training.batch_size, shuffle=True, drop_last=True, num_workers=4
    )

    # Create data normalizer and its inverse
    scaler = datasets.get_data_scaler(config)
    inverse_scaler = datasets.get_data_inverse_scaler(config)

    # Setup SDEs
    if config.training.sde.lower() == 'vpsde':
        sde = sde_lib.VPSDE(beta_min=config.model.beta_min, beta_max=config.model.beta_max, N=config.model.num_scales)
        sampling_eps = 1e-3
    elif config.training.sde.lower() == 'subvpsde':
        sde = sde_lib.subVPSDE(beta_min=config.model.beta_min, beta_max=config.model.beta_max, N=config.model.num_scales)
        sampling_eps = 1e-3
    elif config.training.sde.lower() == 'vesde':
        sde = sde_lib.VESDE(sigma_min=config.model.sigma_min, sigma_max=config.model.sigma_max, N=config.model.num_scales)
        sampling_eps = 1e-5
    elif config.training.sde.lower() == 'rectified_flow':
        sde = sde_lib.RectifiedFlow(
            init_type=config.sampling.init_type,
            noise_scale=config.sampling.init_noise_scale,
            use_ode_sampler=config.sampling.use_ode_sampler
        )
        sampling_eps = 1e-3
    else:
        raise NotImplementedError(f"SDE {config.training.sde} unknown.")

    # Build one-step training and evaluation functions
    optimize_fn = losses.optimization_manager(config)
    continuous = config.training.continuous
    reduce_mean = config.training.reduce_mean

    train_step_fn = losses.get_step_fn(
        sde, train=True, optimize_fn=optimize_fn,
        reduce_mean=reduce_mean, continuous=continuous,
        likelihood_weighting=config.training.likelihood_weighting
    )
    eval_step_fn = losses.get_step_fn(
        sde, train=False, optimize_fn=optimize_fn,
        reduce_mean=reduce_mean, continuous=continuous,
        likelihood_weighting=config.training.likelihood_weighting
    )
    
    # Use snapshot_freq for sampling frequency
    sample_freq = config.training.snapshot_freq

    # Initialize VAE decoder (可选，仅当需要在线解码时)
    vae_decoder = None
    decode_during_sampling = getattr(config, 'decode_during_sampling', False)
    if decode_during_sampling and VAE_AVAILABLE and hasattr(config, 'use_vae_decoder') and config.use_vae_decoder:
        vae_decoder = VAEDecoder(device=config.device)

    # Training loop
    step = initial_step
    while step < config.training.n_iters:
        for batch in train_ds_loader:
            if step >= config.training.n_iters:
                break
                
            # Convert batch to tensor
            if isinstance(batch, dict):
                batch = batch['image']
            elif isinstance(batch, (list, tuple)):
                batch = batch[0]
            
            batch = batch.to(config.device)
            
            # Execute one training step
            loss = train_step_fn(state, batch)
            step += 1

            # Log training loss
            if step % config.training.log_freq == 0:
                logging.info(f"step: {step}, loss: {loss:.4f}")
                writer.add_scalar('train/loss', loss, step)

            # Save a temporary checkpoint to resume training after pre-emption
            if step % config.training.snapshot_freq == 0:
                save_checkpoint(checkpoint_meta_dir, state)

            # Report the loss on an evaluation dataset periodically
            if step % config.training.eval_freq == 0:
                eval_loss = 0.0
                eval_count = 0
                for eval_batch in eval_ds_loader:
                    if isinstance(eval_batch, dict):
                        eval_batch = eval_batch['image']
                    elif isinstance(eval_batch, (list, tuple)):
                        eval_batch = eval_batch[0]
                    
                    eval_batch = eval_batch.to(config.device)
                    eval_loss += eval_step_fn(state, eval_batch).item()
                    eval_count += 1
                    
                    if eval_count >= 10:  # 限制评估batch数量
                        break
                
                eval_loss /= eval_count
                logging.info(f"step: {step}, eval_loss: {eval_loss:.4f}")
                writer.add_scalar('eval/loss', eval_loss, step)

            # Save a checkpoint periodically
            if step % config.training.snapshot_freq == 0:
                save_checkpoint(os.path.join(checkpoint_dir, f'checkpoint_{step}.pth'), state)

            # Generate samples periodically（仅保存latent；如需在线解码请将 config.decode_during_sampling 设为 True）
            if step % sample_freq == 0:
                ema.store(score_model.parameters())
                ema.copy_to(score_model.parameters())
                
                # Generate samples in latent space
                samples = generate_latent_samples(score_model, sde, config, sampling_eps)
                
                # Save latent samples（默认仅保存latent以降低显存峰值）
                sample_path = os.path.join(sample_dir, f'step_{step}_latent.npy')
                np.save(sample_path, samples.cpu().numpy())

                # 如显式开启在线解码，则再解码保存
                if vae_decoder is not None:
                    decoded_samples = vae_decoder.decode_latents(samples)
                    sample_img_path = os.path.join(sample_dir, f'step_{step}_decoded.png')
                    save_image(decoded_samples, sample_img_path, nrow=8, normalize=False)
                    logging.info(f"Saved decoded samples to {sample_img_path}")
                
                ema.restore(score_model.parameters())


def generate_latent_samples(score_model, sde, config, sampling_eps):
    """Generate samples in latent space"""
    score_model.eval()
    
    with torch.no_grad():
        # Initialize with noise
        x = torch.randn(
            config.training.batch_size,
            config.data.num_channels,
            config.data.image_size,
            config.data.image_size,
            device=config.device
        )
        
        # Sample using ODE solver
        if hasattr(sde, 'ode_sampler'):
            samples = sde.ode_sampler(score_model, x, eps=sampling_eps)
        else:
            # Fallback to simple sampling
            samples = x
        
        return samples


def evaluate(config, workdir, eval_folder="eval"):
    """Runs the evaluation pipeline for latent space models.

    Args:
        config: Configuration to use.
        workdir: Working directory for checkpoints and TF summaries.
        eval_folder: The subfolder for storing evaluation results.
    """
    # Create evaluation directory
    eval_dir = os.path.join(workdir, eval_folder)
    tf.io.gfile.makedirs(eval_dir)

    # Initialize model
    score_model = mutils.create_model(config)
    optimizer = losses.get_optimizer(config, score_model.parameters())
    ema = ExponentialMovingAverage(score_model.parameters(), decay=config.model.ema_rate)
    state = dict(optimizer=optimizer, model=score_model, ema=ema, step=0)

    checkpoint_dir = os.path.join(workdir, "checkpoints")

    # Setup SDEs
    if config.training.sde.lower() == 'rectified_flow':
        sde = sde_lib.RectifiedFlow(
            init_type=config.sampling.init_type, 
            noise_scale=config.sampling.init_noise_scale, 
            use_ode_sampler=config.sampling.use_ode_sampler
        )
        sampling_eps = 1e-3
    else:
        raise NotImplementedError(f"SDE {config.training.sde} unknown.")

    # Initialize VAE decoder for evaluation（默认关闭在线解码）
    vae_decoder = None
    decode_during_sampling = getattr(config, 'decode_during_sampling', False)
    if decode_during_sampling and VAE_AVAILABLE and hasattr(config, 'use_vae_decoder') and config.use_vae_decoder:
        vae_decoder = VAEDecoder(device=config.device)

    # Create data loaders
    train_ds, eval_ds = datasets.get_pytorch_dataset(config)

    # Build the sampling function when sampling is enabled
    if config.eval.enable_sampling:
        sampling_shape = (
            config.eval.batch_size,
            config.data.num_channels,
            config.data.image_size, 
            config.data.image_size
        )
        sampling_fn = sampling.get_sampling_fn(
            config, sde, sampling_shape, None, sampling_eps
        )

    # Use inceptionV3 for images with resolution higher than 256
    inceptionv3 = config.data.image_size >= 256
    inception_model = evaluation.get_inception_model(inceptionv3=inceptionv3)

    begin_ckpt = config.eval.begin_ckpt
    logging.info("begin checkpoint: %d" % (begin_ckpt,))
    
    for ckpt in range(begin_ckpt, config.eval.end_ckpt + 1):
        # Wait if the target checkpoint doesn't exist yet
        waiting_message_printed = False
        ckpt_filename = os.path.join(checkpoint_dir, "checkpoint_{}.pth".format(ckpt))
        while not tf.io.gfile.exists(ckpt_filename):
            if not waiting_message_printed:
                logging.warning("Waiting for the arrival of checkpoint_%d" % (ckpt,))
                waiting_message_printed = True
            time.sleep(60)

        # Wait for 2 additional mins in case the file exists but is not ready for reading
        ckpt_path = os.path.join(checkpoint_dir, f'checkpoint_{ckpt}.pth')
        try:
            state = restore_checkpoint(ckpt_path, state, device=config.device)
        except:
            time.sleep(60)
            try:
                state = restore_checkpoint(ckpt_path, state, device=config.device)
            except:
                time.sleep(120)
                state = restore_checkpoint(ckpt_path, state, device=config.device)
        
        ema.copy_to(score_model.parameters())

        # Generate samples and compute IS/FID/KID when enabled
        if config.eval.enable_sampling:
            num_sampling_rounds = config.eval.num_samples // config.eval.batch_size + 1
            for r in range(num_sampling_rounds):
                logging.info("sampling -- ckpt: %d, round: %d" % (ckpt, r))

                # Directory to save samples
                this_sample_dir = os.path.join(eval_dir, f"ckpt_{ckpt}")
                tf.io.gfile.makedirs(this_sample_dir)
                
                # Generate samples in latent space
                samples, n = sampling_fn(score_model)
                
                # Save latent samples
                latent_samples = samples.cpu().numpy()
                with tf.io.gfile.GFile(
                    os.path.join(this_sample_dir, f"latent_samples_{r}.npz"), "wb"
                ) as fout:
                    io_buffer = io.BytesIO()
                    np.savez_compressed(io_buffer, samples=latent_samples)
                    fout.write(io_buffer.getvalue())

                # 评估阶段默认不在线解码，直接保存latent；如需解码请设 config.decode_during_sampling=True
                if vae_decoder is not None:
                    decoded_samples = vae_decoder.decode_latents(samples)
                    decoded_path = os.path.join(this_sample_dir, f"decoded_samples_{r}.png")
                    save_image(decoded_samples, decoded_path, nrow=8, normalize=False)
                
                # 保存latent样本
                latent_samples = samples.cpu().numpy()
                with tf.io.gfile.GFile(
                    os.path.join(this_sample_dir, f"latent_samples_{r}.npz"), "wb"
                ) as fout:
                    io_buffer = io.BytesIO()
                    np.savez_compressed(io_buffer, samples=latent_samples)
                    fout.write(io_buffer.getvalue())

                # 如需要计算FID/IS等，则需要可视图像；默认关闭此路径
                samples_np = None

                # Force garbage collection before calling TensorFlow code for Inception network
                gc.collect()
                latents = evaluation.run_inception_distributed(
                    samples_np, inception_model, inceptionv3=inceptionv3
                )
                # Force garbage collection again before returning to JAX code
                gc.collect()
                
                # Save latent represents of the Inception network
                with tf.io.gfile.GFile(
                    os.path.join(this_sample_dir, f"statistics_{r}.npz"), "wb"
                ) as fout:
                    io_buffer = io.BytesIO()
                    np.savez_compressed(
                        io_buffer, pool_3=latents["pool_3"], logits=latents["logits"]
                    )
                    fout.write(io_buffer.getvalue())

            # Compute inception scores, FIDs and KIDs
            all_logits = []
            all_pools = []
            this_sample_dir = os.path.join(eval_dir, f"ckpt_{ckpt}")
            stats = tf.io.gfile.glob(os.path.join(this_sample_dir, "statistics_*.npz"))
            for stat_file in stats:
                with tf.io.gfile.GFile(stat_file, "rb") as fin:
                    stat = np.load(fin)
                    if not inceptionv3:
                        all_logits.append(stat["logits"])
                    all_pools.append(stat["pool_3"])

            if not inceptionv3:
                all_logits = np.concatenate(all_logits, axis=0)[:config.eval.num_samples]
            all_pools = np.concatenate(all_pools, axis=0)[:config.eval.num_samples]

            # Load pre-computed dataset statistics
            data_stats = evaluation.load_dataset_stats(config)
            data_pools = data_stats["pool_3"]

            # Compute FID/KID/IS on all samples together
            if not inceptionv3:
                inception_score = tfgan.eval.classifier_score_from_logits(all_logits)
            else:
                inception_score = -1

            fid = tfgan.eval.frechet_classifier_distance_from_activations(
                data_pools, all_pools
            )
            
            # Hack to get tfgan KID work for eager execution
            tf_data_pools = tf.convert_to_tensor(data_pools)
            tf_all_pools = tf.convert_to_tensor(all_pools)
            kid = tfgan.eval.kernel_classifier_distance_from_activations(
                tf_data_pools, tf_all_pools
            ).numpy()
            del tf_data_pools, tf_all_pools

            logging.info(
                "ckpt-%d --- inception_score: %.6e, FID: %.6e, KID: %.6e" % (
                    ckpt, inception_score, fid, kid
                )
            )

            with tf.io.gfile.GFile(
                os.path.join(eval_dir, f"report_{ckpt}.npz"), "wb"
            ) as f:
                io_buffer = io.BytesIO()
                np.savez_compressed(io_buffer, IS=inception_score, fid=fid, kid=kid)
                f.write(io_buffer.getvalue())
