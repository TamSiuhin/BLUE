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
"""Components for RL training."""

import abc
import collections
from collections.abc import Callable, Mapping, Sequence
import contextlib
import dataclasses
import functools
from typing import Any

from absl import logging
import einops
import jax
import jax.numpy as jnp
import jax.sharding as js
import numpy as np
from simply import model_lib
from simply.utils import checkpoint_lib as ckpt_lib
from simply.utils import common
from simply.utils import distributions
from simply.utils import evaluation_lib as eval_lib
from simply.utils import experiment_helper as exp_helper
from simply.utils import lm_format as lm_format_lib
from simply.utils import masked
from simply.utils import registry
from simply.utils import replay_buffers
from simply.utils import sampling_lib
from simply.utils import sharding as sharding_lib
from simply.utils import tokenization


Array = jax.Array | np.ndarray
Batch = model_lib.Batch
PyTree = common.PyTree
TrainLoopRegistry = model_lib.TrainLoopRegistry
ExperimentHelper = exp_helper.ExperimentHelper


_DECODING_SHARDINGS_CACHE: dict[int, PyTree] = {}
_DECODING_RESHARD_FN_CACHE: dict[int, Callable[[PyTree], PyTree]] = {}


def _get_decoding_shardings(abstract_decoding_params: PyTree) -> PyTree:
  cache_key = id(abstract_decoding_params)
  shardings = _DECODING_SHARDINGS_CACHE.get(cache_key)
  if shardings is None:
    shardings = jax.tree_util.tree_map(
        lambda x: getattr(x, 'sharding', None), abstract_decoding_params
    )
    _DECODING_SHARDINGS_CACHE[cache_key] = shardings
  return shardings


def _get_decoding_reshard_fn(target_shardings: PyTree) -> Callable[[PyTree], PyTree]:
  cache_key = id(target_shardings)
  fn = _DECODING_RESHARD_FN_CACHE.get(cache_key)
  if fn is None:
    fn = jax.jit(lambda x: x, out_shardings=target_shardings)
    _DECODING_RESHARD_FN_CACHE[cache_key] = fn
  return fn


class RewardNormalizerRegistry(registry.RootRegistry):
  namespace: str = 'RewardNormalizer'


class RewardNormalizer:

  class Base(abc.ABC):

    @abc.abstractmethod
    def normalize(
        self, rewards: np.ndarray, example_ids: np.ndarray, masks: np.ndarray
    ) -> np.ndarray:
      """Normalizes the rewards given they are grouped by example_ids.

      Args:
        rewards: 1D array of rewards of the samples.
        example_ids: 1D array of example ids of the samples, same ids are next
          to each other.
        masks: The masks of the samples.

      Returns:
        The normalized 1D array of rewards.
      """
      raise NotImplementedError()

  @RewardNormalizerRegistry.register
  class Global(Base):

    def normalize(
        self, rewards: np.ndarray, example_ids: np.ndarray, masks: np.ndarray
    ) -> np.ndarray:
      mean_reward = np_safe_mean(rewards, where=masks)
      std_reward = np_safe_std(rewards, where=masks)
      return (rewards - mean_reward) / np.maximum(std_reward, 1e-5)

  @RewardNormalizerRegistry.register
  class ByGroup(Base):

    def normalize_by_group(
        self,
        rewards: np.ndarray,
        example_ids: np.ndarray,
        masks: np.ndarray,
        std: np.ndarray | None = None,
    ) -> np.ndarray:
      new_rewards = []
      # TODO: Explore more efficient ways to implement this instead of
      # this for loop.
      i = 0
      while i < rewards.shape[0]:
        j = i + 1
        while j < rewards.shape[0] and example_ids[j] == example_ids[i]:
          j += 1
        group_rewards = rewards[i:j]
        group_masks = masks[i:j]
        mean_reward = np_safe_mean(group_rewards, where=group_masks)
        if std is None:
          std_reward = np_safe_std(group_rewards, where=group_masks)
        else:
          std_reward = std
        for k in range(i, j):
          new_rewards.append(
              (rewards[k] - mean_reward) / np.maximum(std_reward, 1e-5)
          )
        i = j
      return np.array(new_rewards)

    def normalize(
        self, rewards: np.ndarray, example_ids: np.ndarray, masks: np.ndarray
    ) -> np.ndarray:
      return self.normalize_by_group(rewards, example_ids, masks)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class RLTrainingExampleBatch:
  """Batch of examples used in training step of RL.

  Fields are documented below, where ... indicates optional batch dimension (can
  also be single example with no batching).
  """

  input_tokens: Array  # int [..., seq_len]
  target_tokens: Array  # int [..., seq_len]
  logprobs: Array  # float [.., seq_len]
  # Mask of non-padding tokens in the sequence. TODO: There should be
  # a better name for this, maybe "sequence_mask".
  target_mask: Array  # bool [.., seq_len]
  # Mask of the trainable part of the sequence.
  answer_mask: Array  # bool [.., seq_len]
  in_batch_example_id: Array  # int [...]
  reward: Array  # float [...]
  is_correct: Array  # bool [...]
  is_valid_for_training: Array  # bool [...]
  ref_logprobs: Array | None = None  # float [..., seq_len]
  extra_inputs: PyTree | None = None

  def tree_structure(self):
    return jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(shape=x.shape, dtype=x.dtype), self
    )

  def assert_no_nan(self):
    path_vals, _ = jax.tree.flatten_with_path(self)
    for path, val in path_vals:
      if np.any(np.isnan(val)):
        raise ValueError(f'NaN detected in training example: {path} {val}')

  @property
  def batch_size(self):
    assert len(self.input_tokens.shape) == 2
    return self.input_tokens.shape[0]

  def pad_sequences(self, to_length):
    return dataclasses.replace(
        self,
        input_tokens=model_lib.pad_to_along_axis(
            self.input_tokens, to_length, axis=-1
        ),
        target_tokens=model_lib.pad_to_along_axis(
            self.target_tokens, to_length, axis=-1
        ),
        logprobs=model_lib.pad_to_along_axis(self.logprobs, to_length, axis=-1),
        target_mask=model_lib.pad_to_along_axis(
            self.target_mask, to_length, axis=-1
        ),
        answer_mask=model_lib.pad_to_along_axis(
            self.answer_mask, to_length, axis=-1
        ),
    )

  def normalize_reward(self, normalizer: RewardNormalizer.Base):
    return dataclasses.replace(
        self,
        reward=normalizer.normalize(
            self.reward, self.in_batch_example_id, self.is_valid_for_training
        ),
    )


def compute_logprobs(
    model,
    params: common.PyTree,
    batch: dict[str, Array],
    microbatch_size: int | None = None,
) -> Array:
  """Computes the logprobs of the decoder tokens."""

  def _compute_logprobs(microbatch: dict[str, Array]) -> Array:
    inputs = microbatch['input_tokens']
    targets = microbatch['target_tokens']
    segment_ids = microbatch.get('decoder_segment_ids', None)
    segment_positions = microbatch.get('decoder_positions', None)
    mask = microbatch['answer_masks']
    extra_inputs = microbatch.get('extra_inputs', None)
    logits, _ = model.apply(
        params,
        inputs,
        segment_ids=segment_ids,
        segment_positions=segment_positions,
        extra_inputs=extra_inputs,
    )
    logits = jnp.astype(logits, jnp.float32)
    m = distributions.Categorical(logits)
    logprobs = masked.masked(m.log_prob(targets), mask=mask)
    return logprobs

  batch_size = batch['input_tokens'].shape[0]

  num_microbatches = 1
  if microbatch_size is not None and microbatch_size > 0:
    assert batch_size % microbatch_size == 0
    num_microbatches = batch_size // microbatch_size

  if num_microbatches == 1:
    return _compute_logprobs(batch)

  microbatches = jax.tree.map(
      lambda x: einops.rearrange(x, '(g b) ... -> g b ...', g=num_microbatches),
      batch,
  )
  _, logprobs = jax.lax.scan(
      lambda _, microbatch: (None, _compute_logprobs(microbatch)),
      init=None,
      xs=microbatches,
      length=num_microbatches,
  )
  logprobs = einops.rearrange(
      logprobs, 'g b ... -> (g b) ...', g=num_microbatches
  )
  return logprobs


def np_safe_mean(x, where):
  return np.sum(x, where=where) / np.maximum(np.sum(where), 1e-5)


def np_safe_weighted_mean(x, w):
  normed_w = w / np.sum(w)
  return np.nansum(x * normed_w)


def np_safe_std(x, where):
  mean = np_safe_mean(x, where=where)
  d2 = (x - mean) ** 2
  var = np.sum(d2, where=where) / np.maximum(np.sum(where), 1e-5)
  return np.sqrt(var)


def compute_stats(
    rewarded_completed_batch: Mapping[int, Sequence[Mapping[str, Any]]],
    lm_interface: model_lib.LMInterface,
    evaluation: eval_lib.Evaluation,
) -> dict[str, np.ndarray]:
  stats_rows = []
  pass_at_k_corrects = []
  pass_at_k_eval_masks = []
  for rewarded_per_prompt_batch in rewarded_completed_batch.values():
    corrects = []
    eval_masks = []
    for rewarded_per_response in rewarded_per_prompt_batch:
      stats = {}
      so = rewarded_per_response['lm_sampling_output']
      stats['seq_len'] = len(so.output_token_ids) + len(so.input_token_ids) - 1
      stats['prompt_len'] = len(so.input_token_ids) - 1
      stats['response_len'] = len(so.output_token_ids)
      stats['truncated'] = so.output_token_ids[-1] not in lm_interface.eos_ids
      stats['reward'] = rewarded_per_response['reward']
      stats['correct'] = rewarded_per_response['correct']
      stats['eval_mask'] = not np.isnan(rewarded_per_response['reward'])
      stats['train_sample_mask'] = rewarded_per_response['train_sample_mask']
      for reward_type in getattr(evaluation, 'reward_types', ()):
        stats[f'is_reward_type/{reward_type}'] = (
            reward_type in rewarded_per_response.get('reward_types', [])
        )
      stats_rows.append(stats)
      corrects.append(stats['correct'])
      eval_masks.append(stats['eval_mask'])
    pass_at_k_corrects.append(np.any(corrects))
    pass_at_k_eval_masks.append(np.any(eval_masks))
  stats_columns = common.convert_rows_to_columns(stats_rows)
  logging.info('stats_columns: %s', jax.tree.map(np.shape, stats_columns))
  eval_mask = stats_columns['eval_mask']
  pass_at_k_corrects = np.array(pass_at_k_corrects)
  pass_at_k_eval_masks = np.array(pass_at_k_eval_masks)
  stats = {
      'seq_len/mean': np_safe_mean(stats_columns['seq_len'], where=eval_mask),
      'seq_len/max': np.max(
          stats_columns['seq_len'], where=eval_mask, initial=0
      ),
      'seq_len/min': np.min(
          stats_columns['seq_len'],
          where=eval_mask,
          initial=np.iinfo(np.int32).max,
      ),
      'prompt_len/mean': np_safe_mean(
          stats_columns['prompt_len'], where=eval_mask
      ),
      'prompt_len/max': np.max(
          stats_columns['prompt_len'], where=eval_mask, initial=0
      ),
      'prompt_len/min': np.min(
          stats_columns['prompt_len'],
          where=eval_mask,
          initial=np.iinfo(np.int32).max,
      ),
      'response_len/mean': np_safe_mean(
          stats_columns['response_len'], where=eval_mask
      ),
      'response_len/max': np.max(
          stats_columns['response_len'], where=eval_mask, initial=0
      ),
      'response_len/min': np.min(
          stats_columns['response_len'],
          where=eval_mask,
          initial=np.iinfo(np.int32).max,
      ),
      'truncated': np_safe_mean(stats_columns['truncated'], where=eval_mask),
      'reward': np_safe_mean(stats_columns['reward'], where=eval_mask),
      'accuracy': np_safe_mean(stats_columns['correct'], where=eval_mask),
      'pass_at_k': np_safe_mean(pass_at_k_corrects, where=pass_at_k_eval_masks),
      'pass_at_k_eval_count': np.sum(pass_at_k_eval_masks),
      'eval_count': np.sum(eval_mask),
      'train_count': np.sum(stats_columns['train_sample_mask']),
  }
  # TODO: Ideally we should implement reward_by_type.
  for reward_type in getattr(evaluation, 'reward_types', ()):
    is_reward_type = stats_columns[f'is_reward_type/{reward_type}']
    stats.update({
        f'reward/{reward_type}': np_safe_mean(
            stats_columns['reward'], where=is_reward_type & eval_mask
        ),
        f'accuracy/{reward_type}': np_safe_mean(
            stats_columns['correct'], where=is_reward_type & eval_mask
        ),
        f'eval_count/{reward_type}': np.sum(is_reward_type & eval_mask),
        f'train_count/{reward_type}': np.sum(
            is_reward_type & stats_columns['train_sample_mask']
        ),
    })
  logging.info('stats: %s', stats)
  stats = jax.experimental.multihost_utils.process_allgather(stats, tiled=True)

  eval_count = stats['eval_count']
  formatted_stats = {
      'seq_len/mean': np_safe_weighted_mean(stats['seq_len/mean'], eval_count),
      'seq_len/max': np.max(stats['seq_len/max']),
      'seq_len/min': np.min(stats['seq_len/min']),
      'prompt_len/mean': np_safe_weighted_mean(
          stats['prompt_len/mean'], eval_count
      ),
      'prompt_len/max': np.max(stats['prompt_len/max']),
      'prompt_len/min': np.min(stats['prompt_len/min']),
      'truncated': np_safe_weighted_mean(stats['truncated'], eval_count),
      'response_len/mean': np_safe_weighted_mean(
          stats['response_len/mean'], eval_count
      ),
      'response_len/max': np.max(stats['response_len/max']),
      'response_len/min': np.min(stats['response_len/min']),
      'reward': np_safe_weighted_mean(stats['reward'], eval_count),
      'accuracy': np_safe_weighted_mean(stats['accuracy'], eval_count),
      'pass_at_k': np_safe_weighted_mean(
          stats['pass_at_k'], stats['pass_at_k_eval_count']
      ),
      'eval_count': np.sum(eval_count),
      'train_sample_ratio': np.sum(stats['train_count']) / np.sum(eval_count),
  }
  for reward_type in getattr(evaluation, 'reward_types', ()):
    eval_count = stats[f'eval_count/{reward_type}']
    formatted_stats.update({
        f'reward/{reward_type}': np_safe_weighted_mean(
            stats[f'reward/{reward_type}'], eval_count
        ),
        f'accuracy/{reward_type}': np_safe_weighted_mean(
            stats[f'accuracy/{reward_type}'], eval_count
        ),
        f'eval_count/{reward_type}': np.sum(eval_count),
        f'train_count/{reward_type}': np.sum(
            stats[f'train_count/{reward_type}']
        ),
    })
  return formatted_stats


def create_train_batch(
    rewarded_batch: Mapping[int, Sequence[Mapping[str, Any]]],
    num_valid_samples: np.ndarray,
    train_batch_size: int,
    max_seq_len: int = 1024,
    normalize_reward_method: str = '',
    ref_params: PyTree | None = None,
    compute_logprobs_fn: Callable[..., Array] | None = None,
) -> RLTrainingExampleBatch:
  """Creates a batch of data for training.

  Args:
    rewarded_batch: A batch of per-prompt rewarded example batches.
    num_valid_samples: The number of valid samples in the batch across all
      hosts.
    train_batch_size: The size of the train batch.
    max_seq_len: The maximum length for each sequence.
    normalize_reward_method: How to normalize reward.
    ref_params: The params of the reference model.
    compute_logprobs_fn: A function to compute logprobs.

  Returns:
    RLTrainingExampleBatch with leading batch dimension of size
    `train_batch_size`.
  """
  local_train_rows = []
  pytree_shape = None

  for rewarded_batch_per_prompt in rewarded_batch.values():
    for rewarded_per_response in rewarded_batch_per_prompt:
      # Add everything to train_batch first.
      so = rewarded_per_response['lm_sampling_output']
      all_token_ids = so.input_token_ids + so.output_token_ids
      logging.info('all_token_ids_len=%s', len(all_token_ids))
      all_token_scores = so.input_token_scores + so.output_token_scores
      assert len(all_token_ids) == len(all_token_scores) + 1
      if hasattr(so, 'answer_mask'):
        answer_mask = np.array(so.answer_mask[1:], dtype=np.bool)
        assert len(all_token_ids) == len(answer_mask) + 1
      else:
        answer_mask = np.concatenate([
            np.zeros(len(so.input_token_ids) - 1, dtype=np.bool_),
            np.ones(len(so.output_token_ids), dtype=np.bool_),
        ])

      # A single example which will later be formed into an actual batch.
      example_per_response = RLTrainingExampleBatch(
          input_tokens=np.array(all_token_ids[:-1]),
          target_tokens=np.array(all_token_ids[1:]),
          logprobs=np.array(all_token_scores),
          target_mask=np.ones(len(all_token_ids) - 1, dtype=np.bool_),
          answer_mask=answer_mask,
          in_batch_example_id=np.array(
              # The index starts from 0. Plus 1 to distinguish padding.
              rewarded_per_response['in_batch_example_index']
              + 1
          ),
          reward=np.array(rewarded_per_response['reward']),
          is_correct=np.array(rewarded_per_response['correct'], dtype=np.bool),
          is_valid_for_training=np.array(
              rewarded_per_response['train_sample_mask'], dtype=np.bool
          ),
          extra_inputs=rewarded_per_response.get('extra_inputs', {}),
      )
      example_per_response = example_per_response.pad_sequences(max_seq_len)

      pytree_shape = pytree_shape or example_per_response.tree_structure()
      if example_per_response.is_valid_for_training:
        example_per_response.assert_no_nan()
        local_train_rows.append(example_per_response)

  # TODO: We are relying here on each process knowing the same pytree
  # structure for RLTrainingExampleBatch. This seems potentially brittle
  # (e.g. one process somehow has no examples, one example is missing some extra
  # inputs, etc.). Find a way to allgather that is more robust to missing data.
  global_train_batch = sharding_lib.pytree_ragged_stack_allgather(
      pytree_shape,
      local_train_rows,
      num_per_process=num_valid_samples,
      global_batch_size=train_batch_size,
  )
  logging.info(
      'Created global batch with structure %s',
      global_train_batch.tree_structure(),
  )

  if normalize_reward_method:
    global_train_batch = global_train_batch.normalize_reward(
        RewardNormalizerRegistry.get_instance(normalize_reward_method)
    )

  if ref_params is not None and compute_logprobs_fn is not None:
    ref_batch = {
        'input_tokens': global_train_batch.input_tokens,
        'target_tokens': global_train_batch.target_tokens,
        'answer_masks': global_train_batch.answer_mask,
    }
    if global_train_batch.extra_inputs is not None:
      ref_batch['extra_inputs'] = global_train_batch.extra_inputs
    ref_logprobs = compute_logprobs_fn(params=ref_params, batch=ref_batch)
    global_train_batch = dataclasses.replace(
        global_train_batch,
        ref_logprobs=jax.experimental.multihost_utils.process_allgather(
            ref_logprobs, tiled=True
        ),
    )

  return global_train_batch


def compute_return(reward: Array, mask: Array, gamma: float = 1.0) -> Array:
  """Computes the discounted return."""

  if gamma == 1.0:
    ret = jnp.flip(jnp.cumsum(jnp.flip(reward, axis=-1), axis=-1), axis=-1)
    return masked.masked(ret, mask=mask)

  def _update_fn(g: Array, r: Array) -> tuple[Array, Array]:
    g = r + gamma * g
    return g, g

  batch_size, seq_len = reward.shape
  _, ret = jax.lax.scan(
      _update_fn,
      init=jnp.zeros(batch_size),
      xs=reward.T,
      length=seq_len,
      reverse=True,
  )
  return masked.masked(ret.T, mask=mask)


def compute_reinforce_plus_plus_baseline_outcome_advantage(
    token_level_rewards: Array,
    response_mask: Array,
    index: Array,
    epsilon: float = 1e-6,
    config: Mapping[str, Any] | None = None,
    **unused_kwargs,
) -> tuple[Array, Array]:
  """Computes RF++-baseline advantages for outcome-only rewards.

  Mirrors GRACE's RF++-baseline advantage estimator by subtracting a
  per-prompt baseline (0 if only one sample) and then whitening across all
  masked tokens.
  """
  del config, unused_kwargs
  token_level_rewards = jnp.asarray(token_level_rewards)
  response_mask = jnp.asarray(response_mask)
  index = jnp.asarray(index).astype(jnp.int32)

  scores = jnp.sum(token_level_rewards, axis=-1)
  sample_mask = jnp.any(response_mask, axis=-1)
  sample_mask = sample_mask.astype(scores.dtype)

  num_segments = scores.shape[0] + 1
  segment_sum = jnp.bincount(
      index, weights=scores * sample_mask, length=num_segments
  )
  segment_count = jnp.bincount(
      index, weights=sample_mask, length=num_segments
  )
  segment_mean = jnp.where(
      segment_count > 1, segment_sum / segment_count, 0.0
  )
  scores = scores - segment_mean[index]

  response_length = token_level_rewards.shape[-1]
  scores = jnp.broadcast_to(scores[:, None], (scores.shape[0], response_length))
  scores = scores * response_mask

  mean, std = masked.masked_mean_std(scores, mask=response_mask, ddof=1)
  scores = masked.masked((scores - mean) / (std + epsilon), mask=response_mask)
  scores = jax.lax.stop_gradient(scores)
  return scores, scores


def compute_reinforce_plus_plus_outcome_advantage(
    token_level_rewards: Array,
    response_mask: Array,
    gamma: float = 1.0,
    epsilon: float = 1e-6,
    config: Mapping[str, Any] | None = None,
    **unused_kwargs,
) -> tuple[Array, Array]:
  """Computes RF++ advantages for outcome-only rewards.

  Mirrors GRACE's RF++ advantage estimator by computing discounted returns
  (reset at EOS) and then whitening across all masked tokens.
  """
  del unused_kwargs
  if config is not None:
    if isinstance(config, Mapping) and "gamma" in config:
      gamma = config["gamma"]
    elif hasattr(config, "gamma"):
      gamma = config.gamma

  token_level_rewards = jnp.asarray(token_level_rewards)
  response_mask = jnp.asarray(response_mask)

  def _update_fn(carry: Array, inputs: tuple[Array, Array]) -> tuple[Array, Array]:
    reward_t, mask_t = inputs
    carry = reward_t + gamma * carry
    out = carry
    carry = carry * mask_t
    return carry, out

  batch_size, seq_len = token_level_rewards.shape
  _, returns_t = jax.lax.scan(
      _update_fn,
      init=jnp.zeros(batch_size, dtype=token_level_rewards.dtype),
      xs=(token_level_rewards.T, response_mask.T),
      length=seq_len,
      reverse=True,
  )
  returns = returns_t.T

  mean, std = masked.masked_mean_std(returns, mask=response_mask, ddof=1)
  advantages = masked.masked(
      (returns - mean) / (std + epsilon), mask=response_mask
  )
  advantages = jax.lax.stop_gradient(advantages)
  returns = jax.lax.stop_gradient(returns)
  return advantages, returns


def _compute_kl_penalty(
    logprob: Array, ref_logprob: Array, kl_penalty: str
) -> Array:
  """Computes KL penalty approximations on log-probabilities."""
  kl_penalty = kl_penalty.lower()
  if kl_penalty in ('kl', 'k1'):
    return logprob - ref_logprob
  if kl_penalty in ('mse', 'k2'):
    return 0.5 * jnp.square(logprob - ref_logprob)
  if kl_penalty in ('low_var_kl', 'k3'):
    # K3 estimator from http://joschu.net/blog/kl-approx.html.
    logr = ref_logprob - logprob
    return jnp.expm1(logr) - logr
  raise ValueError(f'Unsupported kl_penalty: {kl_penalty}.')


def compute_ppo_loss(
    model,
    params: common.PyTree,
    batch: RLTrainingExampleBatch,
    gamma: float = 1.0,
    kl_coeff: float = 0.001,
    use_grpo: bool = False,
    kl_penalty: str | None = None,
    advantage_estimator: str | None = None,
    ppo_clip_eps_high: float = 0.2,
    ppo_clip_eps_low: float = 0.2,
    policy_ratio_cap: float | None = 10.0,
    normalize_advantage: bool = True,
    use_kl_correction: bool = False,
    max_abs_advantage: float | None = 10.0,
    use_policy_logp_as_sampler_logp: bool = False,
) -> tuple[float, dict[str, Any]]:
  """Compute PPO loss."""
  # TODO: Consider unified field names.
  inputs = batch.input_tokens
  targets = batch.target_tokens

  target_mask = batch.target_mask
  answer_mask = batch.answer_mask  # (batch_size, max_seq_len)
  sample_mask = jnp.expand_dims(
      batch.is_valid_for_training, axis=-1
  )  # (batch_size, 1)
  reward = jnp.expand_dims(batch.reward, axis=-1)  # (batch_size, 1)
  assert sample_mask.ndim == 2
  assert reward.ndim == 2

  answer_mask = answer_mask * sample_mask

  seq_len = jnp.sum(target_mask, axis=-1)

  logits, _ = model.apply(
      params,
      inputs,
      segment_ids=None,
      segment_positions=None,
      extra_inputs=batch.extra_inputs,
  )
  logits = jnp.astype(logits, jnp.float32)
  m = distributions.Categorical(logits)

  logpi = masked.masked(m.log_prob(targets), mask=answer_mask)
  logpi_old = masked.masked(batch.logprobs, mask=answer_mask)
  logpi_ref = masked.masked(batch.ref_logprobs, mask=answer_mask)

  adv_estimator = advantage_estimator
  if not adv_estimator:
    adv_estimator = 'grpo' if use_grpo else 'ppo'
  adv_estimator = adv_estimator.lower()
  if adv_estimator not in (
      'ppo',
      'grpo',
      'reinforce_plus_plus',
      'reinforce_plus_plus_baseline',
  ):
    raise ValueError(
        f'Unsupported advantage_estimator: {adv_estimator}.'
        ' Supported: ppo, grpo, reinforce_plus_plus, reinforce_plus_plus_baseline.'
    )
  use_grpo_estimator = adv_estimator == 'grpo'
  use_rfpp_estimator = adv_estimator == 'reinforce_plus_plus'
  use_rfpp_baseline = adv_estimator == 'reinforce_plus_plus_baseline'

  if kl_penalty is None:
    kl_penalty = 'k3' if use_grpo_estimator else 'k1'
  kl = _compute_kl_penalty(logpi, logpi_ref, kl_penalty)
  kl = masked.masked(kl, mask=answer_mask)

  index = jnp.arange(kl.shape[0])
  if use_rfpp_baseline:
    step_reward = jax.lax.stop_gradient(-kl_coeff * kl)
    step_reward = step_reward.at[index, seq_len - 1].add(jnp.squeeze(reward))
    adv, _ = compute_reinforce_plus_plus_baseline_outcome_advantage(
        token_level_rewards=step_reward,
        response_mask=answer_mask,
        index=batch.in_batch_example_id,
    )
  elif use_rfpp_estimator:
    step_reward = jax.lax.stop_gradient(-kl_coeff * kl)
    step_reward = step_reward.at[index, seq_len - 1].add(jnp.squeeze(reward))
    adv, _ = compute_reinforce_plus_plus_outcome_advantage(
        token_level_rewards=step_reward,
        response_mask=answer_mask,
        gamma=gamma,
    )
  elif use_grpo_estimator:
    if gamma == 1.0:
      adv = reward * jnp.astype(answer_mask, reward.dtype)
    else:
      step_reward = jnp.zeros_like(logpi)
      step_reward = step_reward.at[index, seq_len - 1].add(jnp.squeeze(reward))
      adv = compute_return(step_reward, mask=answer_mask, gamma=gamma)
  else:
    step_reward = jax.lax.stop_gradient(-kl_coeff * kl)
    step_reward = step_reward.at[index, seq_len - 1].add(jnp.squeeze(reward))
    adv = compute_return(step_reward, mask=answer_mask, gamma=gamma)

  if normalize_advantage:
    mean, std = masked.masked_mean_std(adv, mask=answer_mask)
    adv = masked.masked((adv - mean) / (std + 1e-5), mask=answer_mask)

  if max_abs_advantage is not None:
    adv = jnp.clip(adv, -max_abs_advantage, max_abs_advantage)

  adv = jax.lax.stop_gradient(masked.masked(adv, mask=answer_mask))

  if use_policy_logp_as_sampler_logp:
    # In pure on-policy learning, we may take logpi as logpi_old to avoid logp
    # diff that may be caused by sharding diff.
    logpi_old = jax.lax.stop_gradient(logpi)

  logp_diff = masked.masked(logpi - logpi_old, mask=answer_mask)
  abs_logp_diff = jnp.abs(logp_diff)

  ratio = masked.masked(jnp.exp(logp_diff), mask=answer_mask)
  if policy_ratio_cap is not None:
    # Applies dual-clip PPO. https://arxiv.org/abs/1912.09729.
    assert policy_ratio_cap > 1.0 + ppo_clip_eps_high
    ratio = jnp.minimum(ratio, policy_ratio_cap)
  clipped_ratio = masked.masked(
      jnp.clip(ratio, 1.0 - ppo_clip_eps_low, 1.0 + ppo_clip_eps_high),
      mask=answer_mask,
  )

  surr1 = masked.masked(ratio * adv, mask=answer_mask)
  surr2 = masked.masked(clipped_ratio * adv, mask=answer_mask)
  per_token_ppo_loss = masked.masked(
      -jnp.minimum(surr1, surr2), mask=answer_mask
  )

  loss = masked.masked_mean(per_token_ppo_loss, mask=answer_mask)
  if use_grpo_estimator:
    kl_loss = masked.masked_mean(kl, mask=answer_mask)
    if use_kl_correction:
      # Importance-weight the KL term, since samples come from the old policy.
      kl_loss = masked.masked_mean(
          jax.lax.stop_gradient(ratio) * kl, mask=answer_mask
      )
    loss += kl_coeff * kl_loss

  loss = sharding_lib.with_sharding_constraint(loss, None)

  entropy = jax.lax.stop_gradient(
      masked.masked_mean(m.entropy(), mask=answer_mask)
  )
  entropy = sharding_lib.with_sharding_constraint(entropy, None)

  kl_divergence = jax.lax.stop_gradient(
      masked.masked_mean(kl, mask=answer_mask)
  )
  kl_divergence = sharding_lib.with_sharding_constraint(kl_divergence, None)

  policy_ratio = jax.lax.stop_gradient(
      masked.masked_mean(ratio, mask=answer_mask)
  )
  policy_ratio = sharding_lib.with_sharding_constraint(policy_ratio, None)
  policy_ratio_max = sharding_lib.with_sharding_constraint(
      jax.lax.stop_gradient(masked.masked_max(ratio, mask=answer_mask)), None
  )
  policy_ratio_min = sharding_lib.with_sharding_constraint(
      jax.lax.stop_gradient(masked.masked_min(ratio, mask=answer_mask)), None
  )

  return loss, {
      'entropy': entropy,
      'kl_divergence': kl_divergence,
      'policy_ratio/mean': policy_ratio,
      'policy_ratio/max': policy_ratio_max,
      'policy_ratio/min': policy_ratio_min,
      'loss_weight': jnp.sum(answer_mask),
      'logp_diff_abs/mean': masked.masked_mean(abs_logp_diff, mask=answer_mask),
      'logp_diff_abs/max': masked.masked_max(abs_logp_diff, mask=answer_mask),
  }


def decoding_mesh_context(
    decoding_mesh_shape: Sequence[int] | None = None,
    dcn_mesh_shape: Sequence[int] | None = None,
):
  if decoding_mesh_shape is None:
    return contextlib.nullcontext()
  return sharding_lib.mesh_context(
      mesh_shape=decoding_mesh_shape, dcn_mesh_shape=dcn_mesh_shape
  )


def mesh_in_params(params: common.PyTree) -> js.Mesh | None:
  """Returns the mesh in params."""
  leaves = jax.tree_util.tree_leaves(params)
  if leaves and hasattr(leaves[0].sharding, 'mesh'):
    return leaves[0].sharding.mesh
  return None


@functools.partial(jax.jit, static_argnames=['dtype'])
def tree_convert_dtype(x: PyTree, dtype: jax.typing.DTypeLike):
  return jax.tree_util.tree_map(lambda x: x.astype(dtype), x)


# TODO: Move this to serving_lib.py.
def prepare_params_for_decoding(
    params: common.PyTree,
    abstract_decoding_params: common.PyTree = None,
    quant_scheme: str = 'bfloat16',
):
  """Quantizes params and then reshards them to the current mesh."""
  # Convert to bfloat16 to reduce allgather cost.
  if quant_scheme in ['bfloat16', 'float32']:
    params = tree_convert_dtype(params, quant_scheme)
  if abstract_decoding_params:
    target_shardings = _get_decoding_shardings(abstract_decoding_params)
    params = _get_decoding_reshard_fn(target_shardings)(params)
  return params
