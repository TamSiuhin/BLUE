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
"""Text embeddings with a Simply transformer (Qwen3-Embedding-0.6B in the paper)."""

from collections.abc import Sequence
import dataclasses
import functools
from typing import Any

from absl import logging
import jax
from jax.experimental import multihost_utils
import jax.numpy as jnp
import numpy as np

from blue import prompts
from simply import config_lib
from simply import model_lib
from simply.utils import checkpoint_lib as ckpt_lib
from simply.utils import common
from simply.utils import registry
from simply.utils import tokenization


class BlueConfigRegistry(registry.RootRegistry):
  """Nested config dataclasses have to be registered to be serializable."""

  namespace = 'Blue'


@BlueConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class EmbedderConfig:
  """Config of the embedding model."""

  # Name in `config_lib.ExperimentConfigRegistry`.
  model_config_name: str = 'Qwen0p6BV3Emb'
  # Empty string: use the one of the model config.
  init_ckpt_dir: str = ''
  init_ckpt_step: int = -1
  # For tests and the toy config: allow a model without checkpoint.
  allow_random_init: bool = False
  # Task instruction in front of a user. None: the one of its data source.
  instruction: str | None = None
  pooling: str = 'last_token'  # Or 'mean'.
  # Appended to every sequence. Qwen3-Embedding was trained to pool the state at
  # this token, which is not the `eos_token` of its tokenizer config. Empty
  # string: use the EOS of the vocab.
  eos_token: str = '<|endoftext|>'
  user_max_len: int = 4096
  item_max_len: int = 512
  # Number of sequences per forward pass. Must be divisible by the number of
  # devices over which activations are sharded.
  inference_batch_size: int = 256
  # Sequences are padded to a multiple of this, to limit recompilation.
  length_bucket: int = 256


def create_embedding_model_config(config: EmbedderConfig) -> Any:
  """The model config, with the overrides of `config` applied."""
  model_config = config_lib.ExperimentConfigRegistry.get_config(
      config.model_config_name
  )
  overrides = dict(
      seq_len=max(config.user_max_len, config.item_max_len),
      init_ckpt_step=config.init_ckpt_step,
  )
  if config.init_ckpt_dir:
    overrides['init_ckpt_dir'] = config.init_ckpt_dir
  model_config = dataclasses.replace(model_config, **overrides)
  if not model_config.init_ckpt_dir and not config.allow_random_init:
    raise ValueError(f'{config.model_config_name} has no init_ckpt_dir.')
  return model_config


def load_params(model: Any, model_config: Any) -> common.PyTree:
  """Loads params from `init_ckpt_dir`, or initializes them if it is empty."""
  if not model_config.init_ckpt_dir:
    logging.warning('No init_ckpt_dir: using randomly initialized params.')
    return jax.jit(model.init)(jax.random.key(model_config.model_seed))
  return ckpt_lib.load_checkpoint_from_dir(
      model_config.init_ckpt_dir,
      {'params': ckpt_lib.get_abstract_params(model)},
      model_config.init_ckpt_step,
      ckpt_format=model_config.init_ckpt_format,
  )['params']


def pool(hidden: jax.Array, mask: jax.Array, method: str) -> jax.Array:
  """Pools [batch, seq_len, dim] states and L2-normalizes the result."""
  hidden = hidden.astype(jnp.float32)
  if method == 'last_token':
    # Sequences are right-padded and end with EOS.
    last = jnp.maximum(jnp.sum(mask.astype(jnp.int32), axis=-1) - 1, 0)
    pooled = jnp.take_along_axis(hidden, last[:, None, None], axis=1)[:, 0]
  elif method == 'mean':
    weights = mask.astype(jnp.float32)[..., None]
    pooled = jnp.sum(hidden * weights, axis=1) / jnp.maximum(
        jnp.sum(weights, axis=1), 1.0
    )
  else:
    raise ValueError(f'Unknown pooling: {method}')
  norm = jnp.linalg.norm(pooled, axis=-1, keepdims=True)
  return pooled / jnp.maximum(norm, 1e-6)


def encode(
    model: Any,
    params: common.PyTree,
    tokens: jax.Array,
    mask: jax.Array,
    pooling: str,
) -> jax.Array:
  """Embeds right-padded token sequences. Returns float32 [batch, dim]."""
  _, extra = model.apply(
      params,
      tokens,
      segment_ids=mask.astype(jnp.int32),
      return_hidden_states=True,
  )
  return pool(extra['hidden_states'], mask, pooling)


def pad_batch(
    sequences: Sequence[Sequence[int]], length: int, pad_id: int
) -> tuple[np.ndarray, np.ndarray]:
  """Right-pads to `length`. Returns int32 tokens and int32 mask."""
  tokens = np.full((len(sequences), length), pad_id, dtype=np.int32)
  mask = np.zeros((len(sequences), length), dtype=np.int32)
  for i, sequence in enumerate(sequences):
    tokens[i, : len(sequence)] = sequence
    mask[i, : len(sequence)] = 1
  return tokens, mask


class TextEmbedder:
  """Turns user contexts and items into normalized embeddings.

  Every host passes the same inputs and gets all the outputs.
  """

  def __init__(self, config: EmbedderConfig, model: Any, vocab_name: str):
    self.config = config
    self.model = model
    self.vocab = tokenization.TokenizerRegistry.get_instance(vocab_name)
    self.pad_id = self.vocab.pad_id if self.vocab.pad_id is not None else 0
    self.eos_id = self.vocab.eos_id
    if config.eos_token:
      (self.eos_id,) = self.vocab.encode(config.eos_token)
    self._encode_fn = jax.jit(
        functools.partial(encode, model, pooling=config.pooling)
    )

  def tokenize(self, text: str, max_len: int) -> list[int]:
    """Tokenizes to at most `max_len` tokens, EOS included."""
    tokens = list(self.vocab.encode(text))
    if self.vocab.bos_id is not None:
      tokens = [self.vocab.bos_id] + tokens
    return tokens[: max_len - 1] + [self.eos_id]

  def tokenize_user(
      self, *, history: str = '', profile: str = '', source: str = 'amazon'
  ) -> list[int]:
    """Tokenizes a user context, which starts with the task instruction."""
    instruction = self.config.instruction
    if instruction is None:
      instruction = prompts.EMBEDDING_INSTRUCTIONS[source]
    text = prompts.build_user_context(
        history=history, profile=profile, instruction=instruction
    )
    return self.tokenize(text, self.config.user_max_len)

  def tokenize_item(self, item: str) -> list[int]:
    return self.tokenize(item, self.config.item_max_len)

  def embed(
      self, params: common.PyTree, sequences: Sequence[Sequence[int]]
  ) -> np.ndarray:
    """Embeds token sequences. Returns float32 [len(sequences), dim]."""
    batch_size = self.config.inference_batch_size
    bucket = self.config.length_bucket
    # Similar lengths go together, to pad less.
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    chunks = []
    for start in range(0, len(order), batch_size):
      indices = order[start : start + batch_size]
      batch = [sequences[i] for i in indices]
      length = -(-max(len(s) for s in batch) // bucket) * bucket
      # Fill up the batch with dummy sequences, so that its shape is constant.
      batch += [[self.eos_id]] * (batch_size - len(batch))
      tokens, mask = pad_batch(batch, length, self.pad_id)
      embeddings = multihost_utils.process_allgather(
          self._encode_fn(params, tokens=tokens, mask=mask), tiled=True
      )
      chunks.append(np.asarray(embeddings)[: len(indices)])
    if not chunks:
      return np.zeros((0, 0), dtype=np.float32)
    embeddings = np.concatenate(chunks)
    if not np.all(np.isfinite(embeddings)):
      raise ValueError('The embedding model returned NaN or inf.')
    result = np.empty_like(embeddings)
    result[order] = embeddings
    return result

  def embed_users(
      self,
      params: common.PyTree,
      *,
      profiles: Sequence[str],
      histories: Sequence[str] | None = None,
      sources: Sequence[str] | None = None,
  ) -> np.ndarray:
    """Embeds profiles, each optionally preceded by its history."""
    histories = histories if histories is not None else [''] * len(profiles)
    sources = sources if sources is not None else ['amazon'] * len(profiles)
    return self.embed(
        params,
        [
            self.tokenize_user(history=history, profile=profile, source=source)
            for history, profile, source in zip(
                histories, profiles, sources, strict=True
            )
        ],
    )

  def embed_items(
      self, params: common.PyTree, items: Sequence[str]
  ) -> np.ndarray:
    """Embeds item documents; repeated documents are only embedded once."""
    unique = list(dict.fromkeys(items))
    position = {item: i for i, item in enumerate(unique)}
    embeddings = self.embed(params, [self.tokenize_item(i) for i in unique])
    return embeddings[[position[item] for item in items]]

  def embed_candidates(
      self,
      params: common.PyTree,
      positives: Sequence[str],
      negatives: Sequence[Sequence[str]],
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Embeds the candidate items of some users.

    Args:
      params: Params of the embedding model.
      positives: The next item of each of the B users.
      negatives: The negative items of each user; may differ in number.

    Returns:
      Positive embeddings [B, dim], negative embeddings [B, K, dim], and the mask
      [B, K] of existing negatives.
    """
    num_users = len(positives)
    flat = self.embed_items(
        params, list(positives) + [item for items in negatives for item in items]
    )
    max_negatives = max((len(items) for items in negatives), default=0)
    padded = np.zeros(
        (num_users, max_negatives, flat.shape[-1]), dtype=flat.dtype
    )
    mask = np.zeros((num_users, max_negatives), dtype=np.bool_)
    offset = num_users
    for i, items in enumerate(negatives):
      padded[i, : len(items)] = flat[offset : offset + len(items)]
      mask[i, : len(items)] = True
      offset += len(items)
    return flat[:num_users], padded, mask


class FrozenEmbedders:
  """Loads frozen embedding models, each of them only once."""

  def __init__(self, sharding_config: Any):
    self._sharding_config = sharding_config
    self._embedders = {}

  def get(
      self, config: EmbedderConfig
  ) -> tuple[TextEmbedder, common.PyTree]:
    """Returns the embedder and its params."""
    if config not in self._embedders:
      model_config = create_embedding_model_config(config)
      model, _ = model_lib.create_model(model_config, self._sharding_config)
      self._embedders[config] = (
          TextEmbedder(config, model, model_config.vocab_name),
          load_params(model, model_config),
      )
    return self._embedders[config]
