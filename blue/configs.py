# Copyright 2026 The BLUE Authors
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
"""Experiment configs. Hyperparameters follow Appendix E of the paper.

| Config                  | Experiment                                         |
| ----------------------- | -------------------------------------------------- |
| BlueGemma1B             | BLUE, Gemma3-1B-it profiler                        |
| BlueQwen1p7B            | BLUE, Qwen3-1.7B profiler (Appendix C)             |
| BlueGemma1BNoText       | Ablation without R_text                            |
| BlueGemma1BNoEmb        | Ablation without R_emb                             |
| BlueGemma1BReinforcePP  | Ablation: REINFORCE++ instead of GRPO              |
| LangPTuneGemma1B        | LangPTune baseline                                 |
| RLAIFGemma1B            | RLAIF baseline                                     |
| RLPFGemma1B             | RLPF baseline                                      |
| BlueSCL                 | Stage 2: {BLUE, RLAIF, RLPF, LangPTune}+SCL        |
| BaseSCL                 | Base+SCL baseline                                  |
| HistorySCL              | 10H+SCL baseline                                   |
| BlueToy, BlueToySCL     | Tiny random models on toy data, runs on a CPU      |
"""

import dataclasses
from typing import Any

from blue import data  # pylint: disable=unused-import
from blue import embedding
from blue import profiler_trainer  # pylint: disable=unused-import
from blue import retrieval_eval
from blue import reward_fns
from blue import scl_trainer
from blue import toy  # pylint: disable=unused-import
from simply import config_lib
from simply.utils import optimizers as opt_lib


register = config_lib.ExperimentConfigRegistry.register


################################################################################
# Stage 1: profiler.


@dataclasses.dataclass(frozen=True)
class ProfilerTraining:
  """GRPO settings, to be mixed into the config of a profiler model."""

  train_loop_name: str = 'blue_profiler'
  reward: Any = reward_fns.BlueRewardConfig()

  # Data.
  dataset_name: str = 'simply_json:blue_clothing_train'
  num_train_epochs: int | None = 1  # Overrides `num_train_steps`.
  batch_size: int = 64  # Users per step.
  num_samples_per_example: int = 8  # Profiles per user.

  # Profile sampling.
  lm_format_name: str = 'GemmaV2Chat'
  extra_eos_tokens: tuple[str, ...] = config_lib.newlines_from_counts(
      range(3, 6)
  )
  sampling_temperature: float = 1.0
  sampling_max_input_len: int = 2048
  sampling_prefill_size: int = 2048
  sampling_max_decode_steps: int = 2048
  sampling_intermediate_decode_steps: int = 256
  mcq_max_decode_steps: int = 16

  # Train batch.
  train_batch_size: int = 64 * 8  # Profiles per update.
  train_max_seq_len: int = 2048 + 2048
  num_train_steps_per_batch: int = 1
  max_num_samples_per_train_batch: int | None = None
  grad_accum_steps: int = 2
  logprobs_microbatch_size: int | None = 64
  filter_truncated: bool = True
  filter_zero_variance: bool = True

  # GRPO.
  use_grpo: bool = True
  normalize_reward_method: str = 'ByGroup'
  normalize_advantage: bool = False
  max_abs_advantage: float | None = 10.0
  gamma: float = 1.0
  kl_coeff: float = 0.01
  use_kl_correction: bool = True
  ppo_clip_eps_high: float = 0.28
  ppo_clip_eps_low: float = 0.20
  policy_ratio_cap: float | None = 10.0

  # Optimizer. `weight_decay` is decoupled, so this is AdamW.
  lr: opt_lib.Schedule = opt_lib.LinearWarmupConstant(
      value=1e-6, warmup_steps=1
  )
  optimizer: opt_lib.Optimizer = opt_lib.Adam(
      beta1=0.9, beta2=0.999, epsilon=1e-8
  )
  weight_decay: float = 0.01

  # Precision and memory.
  activation_dtype_name: str = 'bfloat16'
  decoding_quant_scheme: str = 'bfloat16'
  ref_params_dtype: str = 'bfloat16'
  decoding_sharding_config: Any = config_lib.DecodeGSPMDSharding()

  # Evaluation, with the embedding model of the paper whatever the reward is.
  use_validation_set: bool = True
  validation: retrieval_eval.RetrievalEvalConfig = (
      retrieval_eval.RetrievalEvalConfig()
  )
  validation_embedder: embedding.EmbedderConfig = embedding.EmbedderConfig()
  validation_eval_interval: int = 100

  # Logging and checkpoints.
  tb_log_interval: int = 10
  ckpt_interval: int = 100
  ckpt_max_to_keep: int = 1
  log_additional_info: bool = False


@register
@dataclasses.dataclass(frozen=True)
class BlueGemma1B(ProfilerTraining, config_lib.Gemma1BV3IT):
  """BLUE with a Gemma3-1B-it profiler."""

  # Splash attention kernels, which only run on TPU.
  use_flash_attention: bool = True


@register
@dataclasses.dataclass(frozen=True)
class BlueQwen1p7B(ProfilerTraining, config_lib.Qwen1p7BV3):
  """BLUE with a Qwen3-1.7B profiler."""

  lm_format_name: str = 'Qwen3NoThinkChat'
  extra_eos_tokens: tuple[str, ...] = ()
  use_flash_attention: bool = True


@register
@dataclasses.dataclass(frozen=True)
class BlueGemma1BNoText(BlueGemma1B):
  """Ablation: only the embedding-space reward."""

  reward: Any = reward_fns.BlueRewardConfig(text_weight=0.0)


@register
@dataclasses.dataclass(frozen=True)
class BlueGemma1BNoEmb(BlueGemma1B):
  """Ablation: only the text-space reward."""

  reward: Any = reward_fns.BlueRewardConfig(
      history_profile_weight=0.0, profile_weight=0.0
  )


@register
@dataclasses.dataclass(frozen=True)
class BlueGemma1BReinforcePP(BlueGemma1B):
  """Ablation: REINFORCE++ with a per-user baseline instead of GRPO.

  The estimator whitens the advantages, and the KL term is part of the reward.
  """

  use_grpo: bool = False
  advantage_estimator: str | None = 'reinforce_plus_plus_baseline'
  kl_penalty: str | None = 'k2'
  normalize_reward_method: str = ''


@register
@dataclasses.dataclass(frozen=True)
class LangPTuneGemma1B(BlueGemma1B):
  """LangPTune: NDCG@10 as reward."""

  reward: Any = reward_fns.LangPTuneRewardConfig()


@register
@dataclasses.dataclass(frozen=True)
class RLAIFGemma1B(BlueGemma1B):
  """RLAIF: profile quality, rated from 1 to 10 by Gemma3-4B-it."""

  reward: Any = reward_fns.JudgeRewardConfig(task='score')


@register
@dataclasses.dataclass(frozen=True)
class RLPFGemma1B(BlueGemma1B):
  """RLPF: whether Gemma3-4B-it predicts the next item from the profile."""

  reward: Any = reward_fns.JudgeRewardConfig(task='mcq')


################################################################################
# Stage 2: embedding model.


@dataclasses.dataclass(frozen=True)
class EmbeddingTraining:
  """SCL settings, to be mixed into the config of an embedding model."""

  train_loop_name: str = 'blue_scl'
  embedder: embedding.EmbedderConfig = embedding.EmbedderConfig()
  # Pass the checkpoint of stage 1 with
  # `--set profiler.init_ckpt_dir={experiment_dir}/checkpoints`.
  profiler: scl_trainer.FrozenProfilerConfig | None = (
      scl_trainer.FrozenProfilerConfig()
  )
  recent_interactions: int = 10
  # How often to leave out the history and train on the profile alone.
  profile_only_probability: float = 0.0

  dataset_name: str = 'simply_json:blue_clothing_train'
  num_train_epochs: int | None = 1
  batch_size: int = 512
  grad_accum_steps: int = 1

  temperature: float = 0.07
  item_to_user_weight: float = 1.0
  lr: opt_lib.Schedule = opt_lib.LinearWarmupConstant(
      value=1e-6, warmup_steps=1
  )
  optimizer: opt_lib.Optimizer = opt_lib.Adam(
      beta1=0.9, beta2=0.999, epsilon=1e-8
  )
  weight_decay: float = 0.01

  use_validation_set: bool = True
  validation: retrieval_eval.RetrievalEvalConfig = (
      retrieval_eval.RetrievalEvalConfig()
  )
  validation_eval_interval: int = 100
  tb_log_interval: int = 10
  ckpt_interval: int = 100
  ckpt_max_to_keep: int = 1
  log_additional_info: bool = False


@register
@dataclasses.dataclass(frozen=True)
class BlueSCL(EmbeddingTraining, config_lib.Qwen0p6BV3Emb):
  """SCL of Qwen3-Embedding-0.6B on history and the profiles of stage 1."""


@register
@dataclasses.dataclass(frozen=True)
class BaseSCL(BlueSCL):
  """SCL on the profiles of the pretrained profiler."""

  profiler: scl_trainer.FrozenProfilerConfig | None = (
      scl_trainer.FrozenProfilerConfig(use_pretrained=True)
  )


@register
@dataclasses.dataclass(frozen=True)
class HistorySCL(BlueSCL):
  """SCL of Qwen3-Embedding-0.6B on the recent history only."""

  profiler: scl_trainer.FrozenProfilerConfig | None = None
  embedder: embedding.EmbedderConfig = embedding.EmbedderConfig(
      user_max_len=1024
  )


################################################################################
# Toy configs, to check an installation.

_TOY_EMBEDDER = embedding.EmbedderConfig(
    model_config_name='ToyLM',
    allow_random_init=True,
    eos_token='',
    user_max_len=512,
    item_max_len=128,
    inference_batch_size=16,
    length_bucket=128,
)
_TOY_EVAL = retrieval_eval.RetrievalEvalConfig(
    dataset_names=('simply_json:blue_toy_test',), batch_size=8
)


@register
@dataclasses.dataclass(frozen=True)
class BlueToy(ProfilerTraining, toy.ToyLM):
  """Stage 1 on toy data. The rewards are meaningless."""

  reward: Any = reward_fns.BlueRewardConfig(
      embedder=_TOY_EMBEDDER, num_negatives=4
  )
  dataset_name: str = 'simply_json:blue_toy_train'
  num_train_epochs: int | None = None
  num_train_steps: int = 2
  batch_size: int = 4
  num_samples_per_example: int = 4
  train_batch_size: int = 16
  grad_accum_steps: int = 2
  logprobs_microbatch_size: int | None = 8
  lm_format_name: str = 'Pretrain'
  extra_eos_tokens: tuple[str, ...] = ()
  sampling_max_input_len: int = 1024
  sampling_prefill_size: int = 1024
  sampling_max_decode_steps: int = 32
  sampling_intermediate_decode_steps: int = 32
  train_max_seq_len: int = 1024 + 32
  mcq_max_decode_steps: int = 4
  # A random model hardly ever stops by itself.
  filter_truncated: bool = False
  validation: retrieval_eval.RetrievalEvalConfig = _TOY_EVAL
  validation_embedder: embedding.EmbedderConfig = _TOY_EMBEDDER
  validation_eval_interval: int = 2
  tb_log_interval: int = 1
  ckpt_interval: int = 1


@register
@dataclasses.dataclass(frozen=True)
class BlueToySCL(EmbeddingTraining, toy.ToyLM):
  """Stage 2 on toy data."""

  embedder: embedding.EmbedderConfig = _TOY_EMBEDDER
  profiler: scl_trainer.FrozenProfilerConfig | None = (
      scl_trainer.FrozenProfilerConfig(
          model_config_name='ToyLM',
          use_pretrained=True,
          lm_format_name='Pretrain',
          extra_eos_tokens=(),
          max_input_len=1024,
          max_decode_steps=32,
          prefill_size=1024,
          batch_size=8,
      )
  )
  dataset_name: str = 'simply_json:blue_toy_train'
  num_train_epochs: int | None = None
  num_train_steps: int = 2
  batch_size: int = 8
  validation: retrieval_eval.RetrievalEvalConfig = _TOY_EVAL
  validation_eval_interval: int = 2
  tb_log_interval: int = 1
  ckpt_interval: int = 1
