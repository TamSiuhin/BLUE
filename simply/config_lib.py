# Copyright 2024 The Simply Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Base experiment, sharding and model configs.

Trimmed copy of Simply's `config_lib.py`: it keeps the shared training defaults,
the sharding configs and the model architectures that BLUE builds on (Gemma 3,
Qwen 3). BLUE's own experiment configs live in `blue/configs.py`.
"""

from collections.abc import Iterable
import dataclasses
import functools
import math
import os
from typing import Any, ClassVar

import jax

from simply.utils import optimizers as opt_lib
from simply.utils import registry


SimplyConfig = Any


################################################################################
# Checkpoint directories.

MODELS_DIR = os.getenv(
    'SIMPLY_MODELS', os.path.expanduser('~/.cache/simply/models/')
)

GEMMA3_1B_PT_CKPT_DIR = os.path.join(MODELS_DIR, 'GEMMA-3.0-1B-PT-ORBAX')
GEMMA3_1B_IT_CKPT_DIR = os.path.join(MODELS_DIR, 'GEMMA-3.0-1B-IT-ORBAX')
GEMMA3_4B_PT_CKPT_DIR = os.path.join(MODELS_DIR, 'GEMMA-3.0-4B-PT-ORBAX')
GEMMA3_4B_IT_CKPT_DIR = os.path.join(MODELS_DIR, 'GEMMA-3.0-4B-IT-ORBAX')
DEEPSEEK_QWEN_1P5B_CKPT_DIR = os.path.join(
    MODELS_DIR, 'DeepSeek-R1-Distill-Qwen-1.5B/ORBAX'
)
QWEN3_0P6B_CKPT_DIR = os.path.join(MODELS_DIR, 'Qwen3-0.6B/ORBAX')
QWEN3_1P7B_CKPT_DIR = os.path.join(MODELS_DIR, 'Qwen3-1.7B/ORBAX')
QWEN3_0P6B_EMB_CKPT_DIR = os.path.join(MODELS_DIR, 'Qwen3-Embedding-0.6B/ORBAX')


################################################################################
# Config registries.


class ExperimentConfigRegistry(registry.RootRegistry):
  namespace: ClassVar[str] = 'Experiment'

  @classmethod
  def get_config(cls, name: str):
    return cls.get(name)()


class ShardingConfigRegistry(registry.RootRegistry):
  namespace: ClassVar[str] = 'Sharding'

  @classmethod
  def get_config(cls, name: str):
    return cls.get(name)()


################################################################################
# Utilities.


def newlines_from_counts(counts: Iterable[int]) -> tuple[str, ...]:
  return tuple('\n' * i for i in counts)


################################################################################
# Sharding configs.


@ShardingConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class GSPMDSharding:
  # Shape (model_dim, model_dim * expansion_factor)
  ffn0_partition: Any = ('data', 'model')

  # Shape (model_dim * expansion_factor, model_dim)
  ffn1_partition: Any = ('model', 'data')

  # Shape (model_dim, num_heads, per_head_size)
  attn_qkv_partition: Any = ('data', 'model', None)

  # Shape (model_dim, num_heads, per_head_size)
  attn_o_partition: Any = ('data', 'model', None)

  # Shape (vocab_size, model_dim)
  embed_partition: Any = ('model', 'data')

  # Shape (batch_size, seq_len, num_heads, per_head_size)
  attn_activation_partition: Any = (('replica', 'data'), None, 'model', None)

  # Shape (batch_size, seq_len, model_dim)
  activation_partition: Any = (('replica', 'data'), None, 'model')

  # Shape (batch_size, seq_len, model_dim * expansion_factor)
  ffn0_activation_partition: Any = (('replica', 'data'), None, 'model')

  # Shape (batch_size, seq_len, vocab_size)
  logits_partition: Any = (('replica', 'data'), None, 'model')

  # Shape (batch_size, seq_len)
  data_partition: Any = (('replica', 'data'), None)


@ShardingConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class DecodeGSPMDSharding(GSPMDSharding):
  # Shape (batch_size, seq_len, model_dim)
  activation_partition: Any = (('replica', 'data'), None, None)


@ShardingConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class DataParallelSharding:
  # Shape (model_dim, model_dim * expansion_factor)
  ffn0_partition: Any = (None, None)

  # Shape (model_dim * expansion_factor, model_dim)
  ffn1_partition: Any = (None, None)

  # Shape (model_dim, num_heads, per_head_size)
  attn_qkv_partition: Any = (None, None, None)

  # Shape (model_dim, num_heads, per_head_size)
  attn_o_partition: Any = (None, None, None)

  # Shape (vocab_size, model_dim)
  embed_partition: Any = (None, None)

  # Shape (b, l, num_heads, per_head_size)
  attn_activation_partition: Any = (
      ('replica', 'data', 'model'),
      None,
      None,
      None,
  )

  # Shape (batch_size, seq_len, model_dim)
  activation_partition: Any = (('replica', 'data', 'model'), None, None)

  # Shape (batch_size, seq_len, model_dim * expansion_factor)
  ffn0_activation_partition: Any = (('replica', 'data', 'model'), None, None)

  # Shape (batch_size, seq_len, vocab_size)
  logits_partition: Any = (('replica', 'data', 'model'), None, None)

  # Shape (batch_size, seq_len)
  data_partition: Any = (('replica', 'data', 'model'), None)


################################################################################
# Base experiment config for others to inherit.


@dataclasses.dataclass(frozen=True)
class ExperimentConfig:
  """Base experiment config for others to inherit."""
  advantage_estimator: str | None = None
  kl_penalty: str | None = None


@ExperimentConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class TFM1p7BLM1B(ExperimentConfig):
  # number of parameters: ~1700.790328 M
  # `_variant` is used when you need to create a series of configs based on
  # a base config, e.g., for different hparams search. Default to empty string.
  _variant: str = ''
  seq_len: int = 1024
  vocab_size: int = 32_000
  model_dim: int = 2048
  per_head_dim: int = 128
  n_heads: int = 16
  n_layers: int = 14
  expand_factor: int = 8
  use_scan: bool = True
  use_remat: bool = True
  # use dots_with_no_batch_dims_saveable for faster speed and more memory cost.
  remat_policy: str = 'nothing_saveable'
  model_seed: int = 42
  use_rmsnorm: bool = True
  use_pre_ln: bool = True
  use_post_ln: bool = True
  use_post_skip_ln: bool = False
  use_qk_norm: bool = False
  use_per_dim_scale: bool = True
  use_gated_activation_in_ffn: bool = True
  activation_dtype_name: str = 'bfloat16'
  use_flash_attention: bool = False
  # The block size should be smaller than the sequence length and it should be
  # tuned for different config for best performance, 512 and 1024 are
  # good starting points.
  flash_attention_block_size: int = 512
  window_size: int = 0
  use_window_chunk: bool = False
  use_combined_qkv: bool = True
  qkv_use_bias: bool = False
  n_kv_heads: int = 0
  block_attn_pattern: tuple[str, ...] = ('global',)
  output_layer_use_bias: bool = True
  use_tied_embedding: bool = True
  ffn_use_bias: bool = True
  # NOTE: When this is set to None, the expand_dim will be set to
  # expand_factor * model_dim. Otherwise, expand_dim will be set to this value.
  ffn_expand_dim: int | None = None
  ffn_activation: str = 'gelu'
  embedding_lookup_scale: float | None = 1.0
  norm_scale_plus_one: bool = True
  attn_soft_cap: float = 50.0  # If negative, no softcap.
  output_logits_soft_cap: float = 30.0  # If negative, no softcap.
  rms_norm_epsilon: float = 1e-6
  local_rope_max_timescale: int = 10_000
  global_rope_max_timescale: int = 10_000
  local_rope_scale_factor: float = 1.0
  global_rope_scale_factor: float = 1.0
  query_scale: float = -1.0

  # Data config
  batch_size: int = 64 * 16
  dataset_name: str = 'lm1b'
  dataset_seed: int = 42
  use_packing: bool = True
  use_validation_set: bool = False
  # How many steps / validation examples to evaluate on,
  # set to -1 to use whole set
  validation_num_eval_steps: int = -1
  # How often to run evaluation on validation set.
  validation_eval_interval: int = 1000
  # Batch size for evaluation on validation set,
  # set to -1 to use the same as `batch_size`.
  validation_eval_batch_size: int = -1
  # Number of epochs to run evaluation on validation set.
  validation_eval_epochs: int = 1
  # NOTE: This is only used when `use_validation_set` is True. If not set,
  # `dataset_name` will be used.
  validation_dataset_name: str | None = None
  feature_converter_name: str = 'LMFeatureConverter'

  # Training config
  train_loop_name: str = 'default'
  optimizer: opt_lib.Optimizer = opt_lib.Adam(
      beta1=0.9, beta2=0.95, epsilon=1e-6
  )
  weight_decay: float = 1e-3
  num_train_steps: int = 100_000
  lr: opt_lib.Schedule = opt_lib.LinearWarmupCosineDecay(
      value=1e-3,
      warmup_steps=1_000,
      steps_after_decay=0,
      end_decay=0.1,
  )
  # The following two fields are used for backward compatibility and will
  # be deprecated.
  lr_schedule_name: str = ''
  lr_schedule_config: tuple[tuple[str, Any], ...] = ()
  clip_grad_norm: float = 1.0
  clip_update_norm: float = -1.0
  clip_local_update_rms: float = 1.0
  grad_accum_steps: int = -1
  logprobs_microbatch_size: int | None = None

  # Checkpoint and tensorboard config
  ckpt_interval: int = 1000
  ckpt_max_to_keep: int = 3
  ckpt_keep_period: int | None = None
  tb_log_interval: int = 100
  log_additional_info: bool = True
  should_save_ckpt: bool = True
  save_ckpt_only_at_end: bool = False

  # Config for init from existing checkpoint.
  init_ckpt_dir: str = ''
  init_ckpt_step: int = -1
  init_ckpt_opt_state: bool = False
  init_ckpt_format: str = ''
  reset_steps: bool = False

  # Add masks to only calculate loss on assistant responses.
  add_chat_loss_mask: bool = False
  mask_start_token: str = ''
  mask_end_token: str = ''
  vocab_path: str = ''

  # Name for the model, i.e., the main module.
  model_name: str = 'TransformerLM'

  # TODO: The type should be model_lib.InputEncoderInterface, but we
  # need to resolve some cyclic dependency issue.
  input_encoders: list[Any] = dataclasses.field(default_factory=list)

  # Utilities for patching code snippets before running an experiment.
  code_patch: tuple[tuple[str, str], ...] = ()

  # Early stopping threshold.
  early_stop: opt_lib.EarlyStop | None = None


BaseExperimentConfig = TFM1p7BLM1B


################################################################################
# Gemma 3.


@ExperimentConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class Gemma1BV3(TFM1p7BLM1B):
  seq_len: int = 4096
  vocab_size: int = 262144
  model_dim: int = 1152
  per_head_dim: int = 256
  n_heads: int = 4
  n_layers: int = 26
  expand_factor: int = 6
  use_scan: bool = True
  use_remat: bool = True
  model_seed: int = 42
  use_rmsnorm: bool = True
  use_pre_ln: bool = True
  use_post_ln: bool = True
  use_post_skip_ln: bool = False
  use_qk_norm: bool = True
  use_per_dim_scale: bool = False
  use_gated_activation_in_ffn: bool = True
  activation_dtype_name: str = 'bfloat16'
  use_flash_attention: bool = False
  window_size: int = 512 - 1
  use_window_chunk: bool = False
  n_kv_heads: int = 1
  block_attn_pattern: tuple[str, ...] = (
      'local',
      'local',
      'local',
      'local',
      'local',
      'global',
  )
  output_layer_use_bias: bool = False
  ffn_use_bias: bool = False
  local_rope_max_timescale: int = 10_000
  global_rope_max_timescale: int = 1_000_000
  attn_soft_cap: float = -1.0
  output_logits_soft_cap: float = -1.0

  # NOTE: Data config is vocab dependent. We currently do not have dataset
  # prepared with Gemma3 vocab.
  vocab_name: str = 'vb262144_gemma3'

  # Config for init from existing checkpoint.
  init_ckpt_dir: str = GEMMA3_1B_PT_CKPT_DIR
  init_ckpt_step: int = -1
  init_ckpt_opt_state: bool = False
  init_ckpt_format: str = 'Gemma3pFormat'
  reset_steps: bool = True


@ExperimentConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class Gemma4BV3(Gemma1BV3):
  model_dim: int = 2560
  expand_factor: int = 4
  n_layers: int = 34
  n_heads: int = 8
  n_kv_heads: int = 4
  window_size: int = 1024 - 1
  global_rope_scale_factor: float = 8.0
  init_ckpt_dir: str = GEMMA3_4B_PT_CKPT_DIR


@ExperimentConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class Gemma1BV3IT(Gemma1BV3):
  init_ckpt_dir: str = GEMMA3_1B_IT_CKPT_DIR


@ExperimentConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class Gemma4BV3IT(Gemma4BV3):
  init_ckpt_dir: str = GEMMA3_4B_IT_CKPT_DIR


################################################################################
# Qwen.


@ExperimentConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class DeepSeekQwen1p5BV2(TFM1p7BLM1B):
  # number of parameters: ~1.5B
  seq_len: int = 4096
  vocab_size: int = 151936
  model_dim: int = 1536
  expand_factor: int = 0
  ffn_expand_dim: int = 8960
  per_head_dim: int = 128
  n_heads: int = 12
  n_layers: int = 28
  n_kv_heads: int = 2
  ffn_activation: str = 'silu'
  use_post_ln: bool = False
  use_per_dim_scale: bool = False
  ffn_use_bias: bool = False
  qkv_use_bias: bool = True
  output_layer_use_bias: bool = False
  use_tied_embedding: bool = False
  use_combined_qkv: bool = False
  embedding_lookup_scale: float | None = None
  norm_scale_plus_one: bool = False
  attn_soft_cap: float = -1.0
  output_logits_soft_cap: float = -1.0

  # NOTE: Data config is vocab dependent. We currently do not have dataset
  # prepared with qwen vocab.
  vocab_name: str = 'DeepSeek-R1-Distill-Qwen'

  # Config for init from existing checkpoint.
  init_ckpt_dir: str = DEEPSEEK_QWEN_1P5B_CKPT_DIR
  init_ckpt_step: int = -1
  init_ckpt_opt_state: bool = False
  reset_steps: bool = True


@ExperimentConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class Qwen0p6BV3(TFM1p7BLM1B):
  seq_len: int = 4096
  vocab_size: int = 151936
  model_dim: int = 1024
  expand_factor: int = 0
  ffn_expand_dim: int = 3072
  per_head_dim: int = 128
  n_heads: int = 16
  n_layers: int = 28
  n_kv_heads: int = 8
  ffn_activation: str = 'silu'
  use_post_ln: bool = False
  use_qk_norm: bool = True
  use_per_dim_scale: bool = False
  ffn_use_bias: bool = False
  qkv_use_bias: bool = False
  output_layer_use_bias: bool = False
  use_tied_embedding: bool = True
  use_combined_qkv: bool = False
  embedding_lookup_scale: float | None = None
  norm_scale_plus_one: bool = False
  attn_soft_cap: float = -1.0
  output_logits_soft_cap: float = -1.0
  global_rope_max_timescale: int = 1_000_000

  # NOTE: Data config is vocab dependent. We currently do not have dataset
  # prepared with qwen vocab.
  vocab_name: str = 'Qwen3'

  # Config for init from existing checkpoint.
  init_ckpt_dir: str = QWEN3_0P6B_CKPT_DIR
  init_ckpt_step: int = -1
  init_ckpt_opt_state: bool = False
  reset_steps: bool = True


@ExperimentConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class Qwen1p7BV3(Qwen0p6BV3):
  model_dim: int = 2048
  ffn_expand_dim: int = 6144
  init_ckpt_dir: str = QWEN3_1P7B_CKPT_DIR


@ExperimentConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class Qwen0p6BV3Emb(Qwen0p6BV3):
  """Qwen3-Embedding-0.6B."""

  vocab_size: int = 151669
  init_ckpt_dir: str = QWEN3_0P6B_EMB_CKPT_DIR


################################################################################
# Tiny configs for tests.


@ExperimentConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class TransformerLMTest(TFM1p7BLM1B):
  # Model config
  model_dim: int = 8
  per_head_dim: int = 4
  n_heads: int = 2
  n_layers: int = 2
  expand_factor: int = 2
  use_scan: bool = True
  use_flash_attention: bool = False
  activation_dtype_name: str = 'bfloat16'

  # Data config
  num_train_steps: int = 50
  batch_size: int = 4

  vocab_size: int = 32_000
  seq_len: int = 64
  dataset_name: str = 'imdb_reviews.vb32000_t5_cc'
  lr: opt_lib.Schedule = opt_lib.LinearWarmupCosineDecay(
      value=1e-3,
      warmup_steps=10,
      steps_after_decay=10,
      end_decay=0.1,
  )
  clip_grad_norm: float = -1.0
  clip_update_norm: float = -1.0
  use_validation_set: bool = True
  validation_num_eval_steps: int = 2
  validation_eval_interval: int = 5
  validation_eval_batch_size: int = -1

  # Checkpoint and tensorboard config
  ckpt_interval: int = 10
  ckpt_max_to_keep: int = 3
  tb_log_interval: int = 2


@ExperimentConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class TransformerLMTestNoScan(TransformerLMTest):
  use_scan: bool = False
  use_remat: bool = False


################################################################################
# Mesh helpers.


def get_default_mesh_shape(
    config: BaseExperimentConfig, mode: str = 'train',
    dcn_mesh_shape=None) -> list[int]:
  """Returns the default mesh shape."""
  if dcn_mesh_shape is None:
    num_slices = 1
  else:
    num_slices = math.prod(dcn_mesh_shape)
    # DCN mesh should only be used for replica parallelism.
    assert dcn_mesh_shape == [num_slices, 1, 1]
  device_count = jax.device_count()
  device_count //= num_slices
  if mode == 'train':
    # Do fully sharded data and replicaparallel for training.
    data_parallel = math.gcd(config.model_dim, device_count)
    replica_parallel = device_count // data_parallel
    # RL uses train_batch_size, while pretraining uses batch_size.
    train_batch_size = (
        getattr(config, 'train_batch_size', None) or config.batch_size
    )
    if config.grad_accum_steps > 0:
      if train_batch_size % config.grad_accum_steps != 0:
        raise ValueError(
            f'Training requires {train_batch_size=} to be divisible by '
            f'{config.grad_accum_steps=}.'
        )
      train_batch_size //= config.grad_accum_steps
    if train_batch_size % (data_parallel * replica_parallel) != 0:
      raise ValueError(
          f'Training requires {train_batch_size=} to be divisible by '
          f'{data_parallel=} * {replica_parallel=}.'
      )
    return [replica_parallel, data_parallel, 1]
  elif mode == 'decode':
    # Do model parallelism as much as possible and replica parallelism for the
    # rest.
    model_parallel = functools.reduce(
        math.gcd,
        [config.model_dim, config.n_kv_heads, config.n_heads, device_count])
    replica_parallel = device_count // model_parallel
    decode_batch_size = config.batch_size * getattr(
        config, 'num_samples_per_example', 1)
    if decode_batch_size % replica_parallel != 0:
      raise ValueError(
          f'Decoding requires {decode_batch_size=} to be divisible by '
          f'{replica_parallel=}.'
      )
    return [replica_parallel, 1, model_parallel]
  else:
    raise ValueError(f'Unsupported mode: {mode}')
