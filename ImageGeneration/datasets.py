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
"""Return training and evaluation/test datasets from config files."""
import jax
import tensorflow as tf
import tensorflow_datasets as tfds
import os

def get_data_scaler(config):
  """Data normalizer. Assume data are always in [0, 1]."""
  if config.data.centered:
    # Rescale to [-1, 1]
    return lambda x: x * 2. - 1.
  else:
    return lambda x: x


def get_data_inverse_scaler(config):
  """Inverse data normalizer."""
  if config.data.centered:
    # Rescale [-1, 1] to [0, 1]
    return lambda x: (x + 1.) / 2.
  else:
    return lambda x: x


def crop_resize(image, resolution):
  """Crop and resize an image to the given resolution."""
  crop = tf.minimum(tf.shape(image)[0], tf.shape(image)[1])
  h, w = tf.shape(image)[0], tf.shape(image)[1]
  image = image[(h - crop) // 2:(h + crop) // 2,
          (w - crop) // 2:(w + crop) // 2]
  image = tf.image.resize(
    image,
    size=(resolution, resolution),
    antialias=True,
    method=tf.image.ResizeMethod.BICUBIC)
  return tf.cast(image, tf.uint8)


def resize_small(image, resolution):
  """Shrink an image to the given resolution."""
  h, w = image.shape[0], image.shape[1]
  ratio = resolution / min(h, w)
  h = tf.round(h * ratio, tf.int32)
  w = tf.round(w * ratio, tf.int32)
  return tf.image.resize(image, [h, w], antialias=True)


def central_crop(image, size):
  """Crop the center of an image to the given size."""
  top = (image.shape[0] - size) // 2
  left = (image.shape[1] - size) // 2
  return tf.image.crop_to_bounding_box(image, top, left, size, size)


def get_dataset(config, uniform_dequantization=False, evaluation=False):
  """Create data loaders for training and evaluation.

  Args:
    config: A ml_collection.ConfigDict parsed from config files.
    uniform_dequantization: If `True`, add uniform dequantization to images.
    evaluation: If `True`, fix number of epochs to 1.

  Returns:
    train_ds, eval_ds, dataset_builder.
  """

  if 'pytorch' in config.data.dataset.lower():
     train_ds, eval_ds = get_pytorch_dataset(config)
     return train_ds, eval_ds, None

  import resource
  low, high = resource.getrlimit(resource.RLIMIT_NOFILE)
  resource.setrlimit(resource.RLIMIT_NOFILE, (high, high))

  # Compute batch size for this worker.
  batch_size = config.training.batch_size if not evaluation else config.eval.batch_size
  if batch_size % jax.device_count() != 0:
    raise ValueError(f'Batch sizes ({batch_size} must be divided by'
                     f'the number of devices ({jax.device_count()})')

  # Reduce this when image resolution is too large and data pointer is stored
  shuffle_buffer_size = 10000 # org 10000
  prefetch_size = tf.data.experimental.AUTOTUNE
  num_epochs = None if not evaluation else 1

  # Create dataset builders for each dataset.
  if config.data.dataset == 'CIFAR10':
    dataset_builder = tfds.builder('cifar10')
    train_split_name = 'train'
    eval_split_name = 'test'

    def resize_op(img):
      img = tf.image.convert_image_dtype(img, tf.float32)
      return tf.image.resize(img, [config.data.image_size, config.data.image_size], antialias=True)

  elif config.data.dataset == 'SVHN':
    dataset_builder = tfds.builder('svhn_cropped')
    train_split_name = 'train'
    eval_split_name = 'test'

    def resize_op(img):
      img = tf.image.convert_image_dtype(img, tf.float32)
      return tf.image.resize(img, [config.data.image_size, config.data.image_size], antialias=True)

  elif config.data.dataset == 'CELEBA':
    dataset_builder = tfds.builder('celeb_a', data_dir=config.data.root_path)
    train_split_name = 'train'
    eval_split_name = 'validation'

    def resize_op(img):
      img = tf.image.convert_image_dtype(img, tf.float32)
      img = central_crop(img, 140)
      img = resize_small(img, config.data.image_size)
      return img

  elif config.data.dataset == 'LSUN':
    dataset_builder = tfds.builder(f'lsun/{config.data.category}', data_dir=config.data.root_path)
    train_split_name = 'train'
    eval_split_name = 'validation'
    #train_split_name = eval_split_name = 'train' ### NOTE: XC change for cats, horses, etc..

    if config.data.image_size == 128:
      def resize_op(img):
        img = tf.image.convert_image_dtype(img, tf.float32)
        img = resize_small(img, config.data.image_size)
        img = central_crop(img, config.data.image_size)
        return img

    else:
      def resize_op(img):
        img = crop_resize(img, config.data.image_size)
        img = tf.image.convert_image_dtype(img, tf.float32)
        return img

  elif config.data.dataset in ['FFHQ', 'CelebAHQ']:
    dataset_builder = tf.data.TFRecordDataset(config.data.tfrecords_path, data_dir=config.data.root_path)
    train_split_name = eval_split_name = 'train'

  else:
    # Add a simple TF pipeline for reading raw images from a directory
    if config.data.dataset == 'AFHQ-CAT-TF':
      # Expect images under config.data.root_path (e.g., /data/.../afhq_dataset/cat)
      image_dir = config.data.root_path

      def resize_op(img):
        img = tf.image.convert_image_dtype(img, tf.float32)
        return tf.image.resize(img, [config.data.image_size, config.data.image_size], antialias=True)

      def preprocess_fn(d):
        img = d
        if config.data.random_flip and not evaluation:
          img = tf.image.random_flip_left_right(img)
        if uniform_dequantization:
          img = (tf.random.uniform(img.shape, dtype=tf.float32) + img * 255.) / 256.
        return dict(image=img, label=None)

      def build_from_dir(dir_path, batch_size, num_epochs):
        # 先用glob收集所有文件，避免list_files对空pattern报错
        all_files = []
        for ext in ['jpg', 'jpeg', 'png', 'JPG', 'JPEG', 'PNG']:
          all_files.extend(tf.io.gfile.glob(f"{dir_path}/*.{ext}"))
        if len(all_files) == 0:
          raise ValueError(f"No image files found under {dir_path} (jpg/jpeg/png)")
        files = tf.data.Dataset.from_tensor_slices(sorted(all_files))
        ds = files.map(lambda fp: tf.io.read_file(fp), num_parallel_calls=tf.data.experimental.AUTOTUNE)
        ds = ds.map(lambda b: tf.image.decode_image(b, channels=3, expand_animations=False), num_parallel_calls=tf.data.experimental.AUTOTUNE)
        ds = ds.map(lambda img: resize_op(img), num_parallel_calls=tf.data.experimental.AUTOTUNE)
        ds = ds.repeat(count=num_epochs)
        ds = ds.shuffle(10000)
        ds = ds.map(preprocess_fn, num_parallel_calls=tf.data.experimental.AUTOTUNE)
        ds = ds.batch(batch_size, drop_remainder=True)
        return ds.prefetch(tf.data.experimental.AUTOTUNE)

      train_ds = build_from_dir(image_dir, config.training.batch_size, None)
      eval_ds = build_from_dir(image_dir, config.eval.batch_size, 1)
      return train_ds, eval_ds, None
    elif config.data.dataset == 'AFHQ-CAT-LATENT-TF':
      # Expect latent npy files under config.data.root_path (e.g., /data/.../afhq_latents/latents)
      latent_dir = config.data.root_path

      def load_npy_to_image(fp):
        import numpy as np
        path = fp.decode('utf-8')
        arr = np.load(path)  # shapes like (1,4,64,64) or (4,64,64)
        if arr.ndim == 4 and arr.shape[0] == 1:
          arr = arr[0]
        # (4, H, W) -> (H, W, 4)
        if arr.shape[0] == 4:
          arr = np.transpose(arr, (1, 2, 0))
        arr = arr.astype('float32')
        return arr

      def preprocess_latent(fp):
        img = tf.numpy_function(load_npy_to_image, [fp], tf.float32)
        img.set_shape([None, None, config.data.num_channels])
        # 统一到指定分辨率（通常已是64x64，这里冗余保障）
        img = tf.image.resize(img, [config.data.image_size, config.data.image_size], antialias=True)
        return dict(image=img, label=None)

      all_files = tf.io.gfile.glob(latent_dir + '/*.npy')
      if len(all_files) == 0:
        raise ValueError(f"No latent npy files found under {latent_dir}")
      files = tf.data.Dataset.from_tensor_slices(sorted(all_files))

      def build_latent_ds(file_ds, batch_size, num_epochs):
        ds = file_ds.repeat(count=num_epochs)
        ds = ds.shuffle(10000)
        ds = ds.map(preprocess_latent, num_parallel_calls=tf.data.experimental.AUTOTUNE)
        ds = ds.batch(batch_size, drop_remainder=True)
        return ds.prefetch(tf.data.experimental.AUTOTUNE)

      train_ds = build_latent_ds(files, config.training.batch_size, None)
      eval_ds = build_latent_ds(files, config.eval.batch_size, 1)
      return train_ds, eval_ds, None
    else:
      raise NotImplementedError(
        f'Dataset {config.data.dataset} not yet supported.')

  # Customize preprocess functions for each dataset.
  if config.data.dataset in ['FFHQ', 'CelebAHQ']:
    def preprocess_fn(d):
      sample = tf.io.parse_single_example(d, features={
        'shape': tf.io.FixedLenFeature([3], tf.int64),
        'data': tf.io.FixedLenFeature([], tf.string)})
      data = tf.io.decode_raw(sample['data'], tf.uint8)
      data = tf.reshape(data, sample['shape'])
      data = tf.transpose(data, (1, 2, 0))
      img = tf.image.convert_image_dtype(data, tf.float32)
      if config.data.random_flip and not evaluation:
        img = tf.image.random_flip_left_right(img)
      if uniform_dequantization:
        img = (tf.random.uniform(img.shape, dtype=tf.float32) + img * 255.) / 256.
      return dict(image=img, label=None)

  else:
    def preprocess_fn(d):
      """Basic preprocessing function scales data to [0, 1) and randomly flips."""
      img = resize_op(d['image'])
      if config.data.random_flip and not evaluation:
        img = tf.image.random_flip_left_right(img)
      if uniform_dequantization:
        img = (tf.random.uniform(img.shape, dtype=tf.float32) + img * 255.) / 256.

      return dict(image=img, label=d.get('label', None))

  def create_dataset(dataset_builder, split):
    dataset_options = tf.data.Options()
    dataset_options.experimental_optimization.map_parallelization = True
    dataset_options.experimental_threading.private_threadpool_size = 48
    dataset_options.experimental_threading.max_intra_op_parallelism = 1
    read_config = tfds.ReadConfig(options=dataset_options)
    if isinstance(dataset_builder, tfds.core.DatasetBuilder):
      dataset_builder.download_and_prepare()
      ds = dataset_builder.as_dataset(
        split=split, shuffle_files=True, read_config=read_config)
    else:
      ds = dataset_builder.with_options(dataset_options)
    ds = ds.repeat(count=num_epochs)
    ds = ds.shuffle(shuffle_buffer_size)
    ds = ds.map(preprocess_fn, num_parallel_calls=tf.data.experimental.AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=True)
    return ds.prefetch(prefetch_size)

  train_ds = create_dataset(dataset_builder, train_split_name)
  eval_ds = create_dataset(dataset_builder, eval_split_name)
  return train_ds, eval_ds, dataset_builder

def get_pytorch_dataset(config):
    import pytorch_datasets as tds
    import torchvision.transforms as tr
    
    # 检查是否为隐空间数据集
    if 'Latent' in config.data.dataset:
        try:
            import latent_datasets as lds
            return lds.get_latent_dataset(config)
        except ImportError:
            print("Warning: latent_datasets not found, falling back to pytorch_datasets")
    
    if config.data.dataset == 'CelebA-HQ-Pytorch':
        transform = tr.Resize(256)
        return tds.celeba_hq_dataset(config.training.data_dir, config.training.batch_size, transform), tds.celeba_hq_dataset(config.training.data_dir, config.training.batch_size, transform)
    elif config.data.dataset == 'AFHQ-CAT-Pytorch': 
        transform = tr.Resize(256)
        return tds.afhq_dataset(config.training.data_dir, config.training.batch_size, 'cat', transform), tds.afhq_dataset(config.training.data_dir, config.training.batch_size, 'cat', transform)
    else:
        assert False, 'Not implemented'
