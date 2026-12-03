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
"""Stage 2 (optional): supervised contrastive training of the embedding model.

The profiler is frozen. The user embedding encodes the recent history followed
by the profile that it writes. Without profiles, this is the 10H+SCL baseline.
"""

from collections.abc import Mapping
import dataclasses
import functools
import time
from typing import Any

from absl import logging
import jax
import jax.numpy as jnp
import numpy as np

from blue import data
from blue import embedding
from blue import generation
from blue import profiler_trainer
from blue import profiles as profiles_lib
from blue import retrieval_eval
from simply import config_lib
from simply import data_lib
from simply import model_lib
from simply.utils import common
from simply.utils import sharding as sharding_lib


@embedding.BlueConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class FrozenProfilerConfig:
  """The profiler that writes the profiles for stage 2."""

  model_config_name: str = 'Gemma1BV3IT'
  # Checkpoint directory of stage 1, i.e. `{experiment_dir}/checkpoints`.
  init_ckpt_dir: str = ''
  init_ckpt_step: int = -1
  # Use the pretrained model, without the RL training of stage 1.
  use_pretrained: bool = False
  lm_format_name: str = 'GemmaV2Chat'
  extra_eos_tokens: tuple[str, ...] = config_lib.newlines_from_counts(
      range(3, 6)
  )
  max_input_len: int = 2048
  max_decode_steps: int = 2048
  prefill_size: int = 2048
  temperature: float = 0.7
  top_p: float = 0.95
  batch_size: int = 512


def compute_scl_loss(
    model: Any,
    params: common.PyTree,
    batch: Mapping[str, jax.Array],
    *,
    temperature: float,
    pooling: str,
    item_to_user_weight: float = 1.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
  """L_emb = L_{U->I} + L_{I->U}, with in-batch negatives."""
  users = embedding.encode(
      model, params, batch['user_tokens'], batch['user_mask'], pooling
  )
  items = embedding.encode(
      model, params, batch['item_tokens'], batch['item_mask'], pooling
  )
  similarity = users @ items.T
  logits = similarity / temperature
  user_to_item = -jnp.mean(jnp.diagonal(jax.nn.log_softmax(logits, axis=1)))
  item_to_user = -jnp.mean(jnp.diagonal(jax.nn.log_softmax(logits, axis=0)))
  loss = user_to_item + item_to_user_weight * item_to_user
  labels = jnp.arange(logits.shape[0])
  metrics = {
      'loss_user_to_item': user_to_item,
      'loss_item_to_user': item_to_user,
      'accuracy': jnp.mean(jnp.argmax(logits, axis=1) == labels),
      'positive_similarity': jnp.mean(jnp.diagonal(similarity)),
      'loss_weight': jnp.asarray(logits.shape[0], dtype=jnp.float32),
  }
  return jax.tree.map(
      lambda x: sharding_lib.with_sharding_constraint(x, None), (loss, metrics)
  )


class FrozenProfiler:
  """Writes profiles with a fixed profiler."""

  def __init__(
      self,
      config: FrozenProfilerConfig,
      sharding_config: Any,
      *,
      decoding_mesh_shape=None,
      dcn_mesh_shape=None,
  ):
    model_config = config_lib.ExperimentConfigRegistry.get_config(
        config.model_config_name
    )
    if config.init_ckpt_dir:
      model_config = dataclasses.replace(
          model_config,
          init_ckpt_dir=config.init_ckpt_dir,
          init_ckpt_step=config.init_ckpt_step,
          init_ckpt_format='',  # The format of our own checkpoints.
      )
    elif not config.use_pretrained:
      raise ValueError(
          'Set profiler.init_ckpt_dir to the checkpoints of stage 1, or'
          ' profiler.use_pretrained=True.'
      )
    generator = generation.Generator(
        model_config,
        sharding_config,
        lm_format_name=config.lm_format_name,
        extra_eos_tokens=config.extra_eos_tokens,
        decoding_mesh_shape=decoding_mesh_shape,
        dcn_mesh_shape=dcn_mesh_shape,
    )
    model, _ = model_lib.create_model(model_config, sharding_config)
    self._params = generator.prepare_params(
        embedding.load_params(model, model_config)
    )
    self._writer = profiles_lib.ProfileWriter(
        generator,
        max_input_len=config.max_input_len,
        max_decode_steps=config.max_decode_steps,
        prefill_size=config.prefill_size,
        batch_size=config.batch_size,
        temperature=config.temperature,
        top_p=config.top_p,
    )

  def write(self, examples, prng_key: jax.Array) -> list[str]:
    return self._writer.write(
        examples, params=self._params, prng_key=prng_key
    )


@functools.partial(model_lib.TrainLoopRegistry.register, name='blue_scl')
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
  """Trains the embedding model on (user context, next item) pairs."""
  if config.grad_accum_steps > 1:
    raise ValueError('Gradient accumulation would shrink the negative set.')
  sharding_lib.set_default_mesh_shape(
      mesh_shape=mesh_shape, dcn_mesh_shape=dcn_mesh_shape
  )
  train_set, _ = create_dataset(config)
  config = profiler_trainer.resolve_num_train_steps(
      config, len(train_set.datasource)
  )
  helper = profiler_trainer.create_helper(config, experiment_dir)
  model, _ = model_lib.create_model(config, sharding_config)
  helper.save_config_info(config, sharding_config, model)
  state = model_lib.get_init_state(
      config, sharding_config, helper.ckpt_mngr, helper.ckpt_dir
  )
  helper.save_state_info(state)
  profiler_trainer.restore_data_state(helper, train_set)
  embedder = embedding.TextEmbedder(config.embedder, model, config.vocab_name)

  profiler = None
  if config.profiler is not None:
    profiler = FrozenProfiler(
        config.profiler,
        sharding_config,
        decoding_mesh_shape=decoding_mesh_shape,
        dcn_mesh_shape=dcn_mesh_shape,
    )

  @functools.partial(jax.jit, donate_argnames=['state'])
  def train_step(state, batch, lr):
    return model_lib.train_one_step(
        state=state,
        batch=batch,
        lr=lr,
        model=model,
        opt=config.optimizer,
        custom_loss_fn=functools.partial(
            compute_scl_loss,
            temperature=config.temperature,
            pooling=config.embedder.pooling,
            item_to_user_weight=config.item_to_user_weight,
        ),
        clip_grad_norm=config.clip_grad_norm,
        clip_update_norm=config.clip_update_norm,
        clip_local_update_rms=config.clip_local_update_rms,
        weight_decay=config.weight_decay,
    )

  def _make_batch(examples, prng_key, rng) -> dict[str, np.ndarray]:
    profiles = [''] * len(examples)
    if profiler is not None:
      profiles = profiler.write(examples, prng_key)
    user_tokens = []
    for example, profile in zip(examples, profiles, strict=True):
      history = data.history_text(example, config.recent_interactions)
      if profile and rng.random() < config.profile_only_probability:
        history = ''
      user_tokens.append(
          embedder.tokenize_user(
              history=history, profile=profile, source=data.source(example)
          )
      )
    item_tokens = [embedder.tokenize_item(e['positive']) for e in examples]
    users = embedding.pad_batch(
        user_tokens, config.embedder.user_max_len, embedder.pad_id
    )
    items = embedding.pad_batch(
        item_tokens, config.embedder.item_max_len, embedder.pad_id
    )
    return dict(
        user_tokens=users[0],
        user_mask=users[1],
        item_tokens=items[0],
        item_mask=items[1],
    )

  evaluator = None
  if config.use_validation_set:
    evaluator = retrieval_eval.RetrievalEvaluator(
        dataclasses.replace(
            config.validation, use_profile=profiler is not None
        ),
        embedder,
        cache_items=False,
    )
  # The profiler is frozen, so the profiles for evaluation never change.
  eval_profiles = {}

  def _eval_profiles(examples) -> list[str]:
    key = examples[0][data_lib.DATASET_NAME_KEY]
    if key not in eval_profiles:
      eval_profiles[key] = profiler.write(
          examples, jax.random.key(config.model_seed)
      )
    return eval_profiles[key]

  def _evaluate(params, steps) -> dict[str, float]:
    metrics, _ = evaluator.evaluate(params, _eval_profiles)
    metrics = {f'eval/{k}': v for k, v in metrics.items()}
    helper.write_scalars(steps, metrics)
    helper.flush()
    return metrics

  lr_fn = common.named_jit(model_lib.create_lr_schedule(config), 'lr_fn')
  train_iter = iter(train_set)
  steps = profiler_trainer.current_steps(state)
  base_key = jax.random.key(config.model_seed)
  final_result = {}
  if evaluator is not None and steps == 0:
    final_result = _evaluate(state['params'], steps)

  while steps < config.num_train_steps:
    start_time = time.time()
    batch = _make_batch(
        next(train_iter),
        jax.random.fold_in(base_key, steps),
        np.random.default_rng([config.model_seed, steps]),
    )
    helper.add_metric('time/make_batch', time.time() - start_time)
    lr = lr_fn(state['steps'])
    loss, state, log_dict = train_step(state, batch, lr=lr)
    helper.add_metric('loss', float(loss.addressable_data(0)))
    if helper.should_log_metrics(steps):
      helper.write_scalars(
          steps,
          dict(lr=lr)
          | model_lib.flatten_dict(log_dict)
          | dict(helper.get_aggregated_metrics()),
      )
      helper.flush()
    steps = profiler_trainer.current_steps(state)
    logging.info(
        'Step %d/%d, %.1f s.',
        steps,
        config.num_train_steps,
        time.time() - start_time,
    )
    profiler_trainer.save_checkpoint(helper, state, steps, train_set)
    if evaluator is not None and (
        steps % config.validation_eval_interval == 0
        or steps == config.num_train_steps
    ):
      final_result = _evaluate(state['params'], steps)

  profiler_trainer.save_checkpoint(helper, state, steps, train_set, force=True)
  final_result = dict(final_result) | dict(
      num_train_steps=steps,
      train_metrics={
          k: float(v) for k, v in helper.get_aggregated_metrics().items()
      },
  )
  helper.close(final_result)
  return final_result
