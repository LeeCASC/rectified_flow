import torch
import tensorflow as tf
import os
import logging


def restore_checkpoint(ckpt_dir, state, device):
  if not tf.io.gfile.exists(ckpt_dir):
    tf.io.gfile.makedirs(os.path.dirname(ckpt_dir))
    logging.warning(f"No checkpoint found at {ckpt_dir}. "
                    f"Returned the same state as input")
    return state
  else:
    try:
      # PyTorch 2.6+ 默认 weights_only=True，会导致老checkpoint反序列化失败
      loaded_state = torch.load(ckpt_dir, map_location=device, weights_only=False)
    except TypeError:
      # 兼容早期torch版本不支持weights_only参数
      loaded_state = torch.load(ckpt_dir, map_location=device)
    except Exception as e:
      logging.warning(f"Failed to load checkpoint {ckpt_dir}: {e}. Returned the same state as input")
      return state

    if isinstance(loaded_state, dict) and all(k in loaded_state for k in ['optimizer','model','ema','step']):
      state['optimizer'].load_state_dict(loaded_state['optimizer'])
      state['model'].load_state_dict(loaded_state['model'], strict=False)
      state['ema'].load_state_dict(loaded_state['ema'])
      state['step'] = loaded_state['step']
      return state
    else:
      logging.warning(f"Checkpoint format not recognized: {ckpt_dir}. Returned the same state as input")
      return state


def save_checkpoint(ckpt_dir, state):
  saved_state = {
    'optimizer': state['optimizer'].state_dict(),
    'model': state['model'].state_dict(),
    'ema': state['ema'].state_dict(),
    'step': state['step']
  }
  torch.save(saved_state, ckpt_dir)