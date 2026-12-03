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
"""Stage 1: GRPO training of the profiler, with any of the reward functions.

One step samples G profiles for each user of the batch, scores them with
`config.reward` (BLUE, LangPTune, RLAIF or RLPF), and updates the profiler.
"""

import collections
from collections.abc import Mapping, Sequence
import dataclasses
import functools
import math
import time
from typing import Any

from absl import logging
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import numpy as np

from blue import embedding
from blue import generation
from blue import profiles as profiles_lib
from blue import retrieval_eval
from blue import reward_fns
from simply import data_lib
from simply import model_lib
from simply import rl_lib
from simply.utils import checkpoint_lib as ckpt_lib
from simply.utils import common
from simply.utils import experiment_helper as exp_helper
from simply.utils import replay_buffers
from simply.utils import sharding as sharding_lib


def create_helper(config: Any, experiment_dir: str):
  return exp_helper.ExperimentHelper(
      experiment_dir,
      ckpt_interval=config.ckpt_interval,
      ckpt_max_to_keep=config.ckpt_max_to_keep,
      ckpt_keep_period=config.ckpt_keep_period,
      num_train_steps=config.num_train_steps,
      metric_log_interval=config.tb_log_interval,
      log_additional_info=config.log_additional_info,
      should_save_ckpt=config.should_save_ckpt,
  )


def resolve_num_train_steps(config: Any, num_examples: int) -> Any:
  """Derives `num_train_steps` from `num_train_epochs`, if that is set."""
  if config.num_train_epochs is None:
    return config
  steps = math.ceil(config.num_train_epochs * num_examples / config.batch_size)
  logging.info('%s epochs are %d steps.', config.num_train_epochs, steps)
  return dataclasses.replace(config, num_train_steps=steps)


def restore_data_state(helper: exp_helper.ExperimentHelper, train_set: Any):
  """Continues the data iteration of the latest checkpoint, if there is one."""
  if helper.ckpt_mngr is None or helper.ckpt_mngr.latest_step() is None:
    return
  state = ckpt_lib.load_data_state_from_dir(
      helper.ckpt_dir, helper.ckpt_mngr.latest_step()
  )
  if isinstance(state, Mapping) and state.get('train_iter_state'):
    train_set.set_state(state['train_iter_state'])


def save_checkpoint(
    helper: exp_helper.ExperimentHelper,
    state: common.PyTree,
    steps: int,
    train_set: Any,
    *,
    force: bool = False,
) -> None:
  """Saves at the configured interval, or always with `force`."""
  if helper.ckpt_mngr is None or helper.ckpt_mngr.latest_step() == steps:
    return
  helper.save_ckpt(
      state,
      steps,
      data={'train_iter_state': train_set.get_state()},
      force=force,
  )


def current_steps(state: common.PyTree) -> int:
  return int(common.get_raw_arrays(state['steps']).addressable_data(0))


@functools.partial(jax.jit, static_argnames=['dtype'])
def _copy_params(params: common.PyTree, dtype: str) -> common.PyTree:
  # A real copy: the train step donates the buffers of the original.
  return jax.tree.map(lambda x: jnp.copy(x.astype(dtype)), params)


def _load_ref_params(
    config: Any,
    model: Any,
    state: common.PyTree,
    resumed: bool,
) -> common.PyTree:
  """The frozen initial profiler, which the KL penalty refers to."""
  params = embedding.load_params(model, config) if resumed else state['params']
  return _copy_params(params, config.ref_params_dtype)


def make_train_step(config: Any, model: Any):
  """Returns the jitted update of the profiler."""

  @functools.partial(jax.jit, donate_argnames=['state'])
  def train_step(state, batch, lr):
    return model_lib.train_one_step(
        state=state,
        batch=batch,
        lr=lr,
        model=model,
        opt=config.optimizer,
        custom_loss_fn=functools.partial(
            rl_lib.compute_ppo_loss,
            gamma=config.gamma,
            kl_coeff=config.kl_coeff,
            use_grpo=config.use_grpo,
            kl_penalty=config.kl_penalty,
            advantage_estimator=config.advantage_estimator,
            ppo_clip_eps_high=config.ppo_clip_eps_high,
            ppo_clip_eps_low=config.ppo_clip_eps_low,
            policy_ratio_cap=config.policy_ratio_cap,
            normalize_advantage=config.normalize_advantage,
            max_abs_advantage=config.max_abs_advantage,
            use_kl_correction=config.use_kl_correction,
        ),
        grad_accum_steps=config.grad_accum_steps,
        clip_grad_norm=config.clip_grad_norm,
        clip_update_norm=config.clip_update_norm,
        clip_local_update_rms=config.clip_local_update_rms,
        weight_decay=config.weight_decay,
    )

  return train_step


def filter_samples(
    rewards: np.ndarray,
    user_index: np.ndarray,
    valid: np.ndarray,
    *,
    filter_zero_variance: bool,
) -> np.ndarray:
  """Selects the samples to train on.

  Args:
    rewards: Reward of each sample. NaN means no reward.
    user_index: User of each sample.
    valid: Samples that are usable regardless of their reward.
    filter_zero_variance: Whether to drop users whose usable samples all have
      the same reward, because their advantages are all zero.

  Returns:
    The mask of selected samples.
  """
  keep = valid & np.isfinite(rewards)
  if filter_zero_variance:
    for user in np.unique(user_index):
      group = keep & (user_index == user)
      if np.any(group) and np.ptp(rewards[group]) == 0:
        keep[group] = False
  return keep


class ProfileSampler:
  """Samples groups of profiles and scores them."""

  def __init__(
      self,
      config: Any,
      generator: generation.Generator,
      reward_fn: reward_fns.RewardFn,
      train_mesh_context: Any,
  ):
    self._config = config
    self._generator = generator
    self._reward_fn = reward_fn
    self._train_mesh_context = train_mesh_context
    self._sampling_params = model_lib.SamplingParams(
        temperature=config.sampling_temperature,
        max_decode_steps=config.sampling_max_decode_steps,
        intermediate_decode_steps=config.sampling_intermediate_decode_steps,
        prefill_size=config.sampling_prefill_size,
        max_seq_len=config.train_max_seq_len + 1,
        max_input_len=config.sampling_max_input_len,
        num_samples=config.num_samples_per_example,
    )
    self._mcq_sampling_params = model_lib.SamplingParams(
        temperature=0.0,
        max_decode_steps=config.mcq_max_decode_steps,
        max_input_len=config.sampling_max_decode_steps + 512,
    )

  def sample(
      self,
      examples: Sequence[Mapping[str, Any]],
      *,
      decoding_params: common.PyTree,
      prng_key: jax.Array,
      seed: tuple[int, ...],
  ) -> tuple[dict[int, list[dict[str, Any]]], Mapping[str, float]]:
    """Samples and scores profiles for a batch of users.

    Args:
      examples: The users, the same ones on all hosts.
      decoding_params: Current params of the profiler.
      prng_key: The random key.
      seed: Identifies this batch, for numpy generators.

    Returns:
      For each user in `examples`, its samples in the format of
      `rl_lib.create_train_batch`; and metrics.
    """
    sampling_key, reward_key = jax.random.split(prng_key)
    outputs = self._generator.generate(
        [
            profiles_lib.profile_prompt(
                self._generator, example, self._config.sampling_max_input_len
            )
            for example in examples
        ],
        params=decoding_params,
        prng_key=sampling_key,
        sampling_params=self._sampling_params,
        batch_size=len(examples),
    )
    samples = [output for group in outputs for output in group]
    user_index = np.repeat(
        np.arange(len(examples)), self._config.num_samples_per_example
    )
    profiles = [output.output_text.strip() for output in samples]
    truncated = np.array([self._generator.is_truncated(o) for o in samples])
    valid = np.array([bool(profile) for profile in profiles])
    if self._config.filter_truncated:
      valid &= ~truncated

    def _ask_profiler(
        user_messages: Sequence[str], key: jax.Array
    ) -> list[str]:
      answers = self._generator.generate(
          user_messages,
          params=decoding_params,
          prng_key=key,
          sampling_params=self._mcq_sampling_params,
          batch_size=len(samples),
      )
      return [group[0].output_text for group in answers]

    # The reward models live on the training mesh.
    with self._train_mesh_context():
      result = self._reward_fn(
          reward_fns.ProfileBatch(
              examples=examples,
              user_index=user_index,
              profiles=profiles,
              valid=valid,
              response_lengths=np.array(
                  [len(output.output_token_ids) for output in samples]
              ),
              prng_key=reward_key,
              seed=seed,
              ask_profiler=_ask_profiler,
          )
      )
    keep = filter_samples(
        result.reward,
        user_index,
        valid,
        filter_zero_variance=self._config.filter_zero_variance,
    )
    groups = collections.defaultdict(list)
    for n, output in enumerate(samples):
      groups[int(user_index[n])].append(
          dict(
              lm_sampling_output=output,
              reward=float(result.reward[n]),
              correct=float(result.correct[n]),
              train_sample_mask=bool(keep[n]),
          )
      )
    return dict(groups), dict(result.metrics)


@functools.partial(model_lib.TrainLoopRegistry.register, name='blue_profiler')
def run_experiment(
    config,
    sharding_config,
    mesh_shape,
    create_dataset=data_lib.create_dataset,
    # Leave `experiment_dir` as empty string to skip saving experiment data.
    experiment_dir='',
    dcn_mesh_shape=None,
    decoding_mesh_shape=None,
):
  """Trains the profiler."""
  if config.batch_size % jax.process_count() != 0:
    raise ValueError(
        f'{config.batch_size=} must be divisible by {jax.process_count()=}.'
    )
  sharding_lib.set_default_mesh_shape(
      mesh_shape=mesh_shape, dcn_mesh_shape=dcn_mesh_shape
  )
  train_mesh_context = functools.partial(
      sharding_lib.mesh_context,
      mesh_shape=mesh_shape,
      dcn_mesh_shape=dcn_mesh_shape,
  )
  train_set, _ = create_dataset(config)
  config = resolve_num_train_steps(config, len(train_set.datasource))

  # The profiler, as a training and as a decoding model.
  helper = create_helper(config, experiment_dir)
  resumed = bool(helper.ckpt_mngr and helper.ckpt_mngr.latest_step() is not None)
  model, _ = model_lib.create_model(config, sharding_config)
  helper.save_config_info(config, sharding_config, model)
  state = model_lib.get_init_state(
      config, sharding_config, helper.ckpt_mngr, helper.ckpt_dir
  )
  helper.save_state_info(state)
  restore_data_state(helper, train_set)
  ref_params = _load_ref_params(config, model, state, resumed)
  generator = generation.Generator(
      config,
      config.decoding_sharding_config or sharding_config,
      lm_format_name=config.lm_format_name,
      extra_eos_tokens=config.extra_eos_tokens,
      quant_scheme=config.decoding_quant_scheme,
      decoding_mesh_shape=decoding_mesh_shape,
      dcn_mesh_shape=dcn_mesh_shape,
      always_reshard=bool(config.decoding_sharding_config),
  )

  embedders = embedding.FrozenEmbedders(sharding_config)
  reward_fn = reward_fns.create_reward_fn(
      config.reward,
      sharding_config,
      embedders,
      max_decode_steps=config.sampling_max_decode_steps,
  )
  sampler = ProfileSampler(config, generator, reward_fn, train_mesh_context)

  evaluate = None
  if config.use_validation_set:
    evaluate = _make_validation(config, embedders, generator)

  train_step = make_train_step(config, model)
  compute_logprobs_fn = common.named_jit(
      rl_lib.compute_logprobs,
      'compute_logprobs_fn',
      model=model,
      microbatch_size=config.logprobs_microbatch_size,
  )
  lr_fn = common.named_jit(model_lib.create_lr_schedule(config), 'lr_fn')

  replay_buffer_size = config.train_batch_size * config.num_train_steps_per_batch
  replay_buffer = replay_buffers.ReplayBuffer(
      replay_buffer_size, seed=config.model_seed
  )
  max_samples = (
      config.max_num_samples_per_train_batch or config.train_batch_size
  )
  samples_per_batch = config.batch_size * config.num_samples_per_example
  train_iter = iter(train_set)
  prng_key = jax.random.key(config.model_seed)
  final_result = {}
  steps = current_steps(state)
  prng_key = jax.random.fold_in(prng_key, steps)

  if evaluate is not None and steps == 0:
    final_result = evaluate(helper, state['params'], steps)

  def _is_done() -> bool:
    if steps >= config.num_train_steps:
      return True
    return config.num_train_epochs is not None and (
        train_set.num_past_examples
        >= config.num_train_epochs * len(train_set.datasource)
    )

  while not _is_done():
    step_start_time = time.time()
    # Sample until there are enough usable profiles.
    decoding_params = generator.prepare_params(state['params'])
    rewarded = {}
    num_valid = np.zeros(jax.process_count(), dtype=np.int32)
    num_sampled = 0
    reward_metrics = collections.defaultdict(list)
    while np.sum(num_valid) < config.train_batch_size and (
        num_sampled + samples_per_batch <= max_samples
    ):
      examples = next(train_iter)
      prng_key, subkey = jax.random.split(prng_key)
      groups, metrics = sampler.sample(
          examples,
          decoding_params=decoding_params,
          prng_key=subkey,
          seed=(config.model_seed, steps, num_sampled),
      )
      for name, value in metrics.items():
        reward_metrics[name].append(value)
      # Every host contributes its share of the users to the train batch.
      offset = num_sampled // config.num_samples_per_example
      for user in sharding_lib.multihost_sharded(range(len(examples))):
        rewarded[offset + user] = [
            sample | dict(in_batch_example_index=offset + user)
            for sample in groups[user]
        ]
      num_sampled += samples_per_batch
      num_valid = np.atleast_1d(
          multihost_utils.process_allgather(
              np.array(
                  sum(
                      sample['train_sample_mask']
                      for group in rewarded.values()
                      for sample in group
                  ),
                  dtype=np.int32,
              )
          )
      )
    del decoding_params
    helper.add_metric('time/sampling', time.time() - step_start_time)
    for name, values in reward_metrics.items():
      helper.add_metric(name, float(np.mean(values)))
    for name, value in rl_lib.compute_stats(
        rewarded, generator.lm_interface, evaluation=None
    ).items():
      helper.add_metric(name, value)

    if np.sum(num_valid) == 0:
      logging.warning('Step %d: no usable samples, skipping the batch.', steps)
      continue

    train_batch = rl_lib.create_train_batch(
        rewarded,
        num_valid_samples=num_valid,
        train_batch_size=config.train_batch_size,
        max_seq_len=config.train_max_seq_len,
        normalize_reward_method=config.normalize_reward_method,
        ref_params=ref_params,
        compute_logprobs_fn=compute_logprobs_fn,
    )
    replay_buffer.extend(train_batch)
    if len(replay_buffer) < replay_buffer_size:
      continue

    for batch in replay_buffer.iterator(config.train_batch_size, shuffle=True):
      train_start_time = time.time()
      lr = lr_fn(state['steps'])
      loss, state, log_dict = train_step(state, batch, lr=lr)
      helper.add_metric('loss', float(loss.addressable_data(0)))
      helper.add_metric('time/train_step', time.time() - train_start_time)
      if helper.should_log_metrics(steps):
        helper.write_scalars(
            steps,
            dict(lr=lr)
            | model_lib.flatten_dict(log_dict)
            | dict(helper.get_aggregated_metrics()),
        )
        helper.flush()
      steps = current_steps(state)
      save_checkpoint(helper, state, steps, train_set)
      if evaluate is not None and (
          steps % config.validation_eval_interval == 0
          or steps == config.num_train_steps
      ):
        final_result = evaluate(helper, state['params'], steps)
      if steps >= config.num_train_steps:
        break
    logging.info(
        'Step %d/%d, %.1f s, %d usable samples.',
        steps,
        config.num_train_steps,
        time.time() - step_start_time,
        np.sum(num_valid),
    )

  save_checkpoint(helper, state, steps, train_set, force=True)
  final_result = dict(final_result) | dict(
      num_train_steps=steps,
      train_metrics={
          k: float(v) for k, v in helper.get_aggregated_metrics().items()
      },
  )
  helper.close(final_result)
  return final_result


def _make_validation(
    config: Any,
    embedders: embedding.FrozenEmbedders,
    generator: generation.Generator,
):
  """Returns a function that runs the retrieval evaluation during training."""
  eval_config = config.validation
  embedder, embedder_params = embedders.get(config.validation_embedder)
  evaluator = retrieval_eval.RetrievalEvaluator(
      eval_config, embedder, cache_items=True
  )
  writer = profiles_lib.ProfileWriter(
      generator,
      max_input_len=config.sampling_max_input_len,
      max_decode_steps=config.sampling_max_decode_steps,
      batch_size=eval_config.batch_size,
      temperature=eval_config.temperature,
      top_p=eval_config.top_p,
      prefill_size=config.sampling_prefill_size,
      intermediate_decode_steps=config.sampling_intermediate_decode_steps,
  )

  def _evaluate(
      helper: exp_helper.ExperimentHelper, params: common.PyTree, steps: int
  ) -> dict[str, float]:
    start_time = time.time()
    decoding_params = generator.prepare_params(params)
    metrics, _ = evaluator.evaluate(
        embedder_params,
        lambda examples: writer.write(
            examples,
            params=decoding_params,
            prng_key=jax.random.key(config.model_seed),
        ),
    )
    metrics = {f'eval/{k}': v for k, v in metrics.items()}
    helper.write_scalars(steps, metrics)
    helper.flush()
    logging.info('Step %d: eval took %.0f s.', steps, time.time() - start_time)
    return metrics

  return _evaluate
