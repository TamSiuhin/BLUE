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
"""Next-item retrieval evaluation, shared by training and `evaluate.py`."""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
from typing import Any

from absl import logging
import numpy as np

from blue import data
from blue import embedding
from blue import rewards
from simply import data_lib
from simply.utils import common


BlueConfigRegistry = embedding.BlueConfigRegistry


@BlueConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class RetrievalEvalConfig:
  """Config of the retrieval evaluation."""

  dataset_names: tuple[str, ...] = tuple(
      f'simply_json:blue_{domain}_test' for domain in data.DOMAINS
  )
  topk: tuple[int, ...] = (1, 5, 10)
  # What the user embedding encodes.
  use_profile: bool = True
  recent_interactions: int = 10  # 0: no history.
  # Evaluate on the first users only. None: on all of them.
  max_users: int | None = None
  # Profile sampling.
  temperature: float = 0.7
  top_p: float = 0.95
  batch_size: int = 256


class RetrievalEvaluator:
  """Ranks the next item of every test user among its negatives."""

  def __init__(
      self,
      config: RetrievalEvalConfig,
      embedder: embedding.TextEmbedder,
      *,
      cache_items: bool,
  ):
    """Initializes the evaluator.

    Args:
      config: The evaluation config.
      embedder: The embedding model.
      cache_items: Keep the item embeddings in host memory between evaluations.
        Only correct if the embedding model is frozen.
    """
    self._config = config
    self._embedder = embedder
    self._cache_items = cache_items
    self._item_cache = {}
    self._examples = {
        name: data_lib.load_examples(name)[: config.max_users]
        for name in config.dataset_names
    }

  def _embed_items(
      self, name: str, params: common.PyTree
  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if name in self._item_cache:
      return self._item_cache[name]
    examples = self._examples[name]
    candidates = self._embedder.embed_candidates(
        params,
        [example['positive'] for example in examples],
        [example['negative'] for example in examples],
    )
    if self._cache_items:
      self._item_cache[name] = candidates
    return candidates

  def evaluate(
      self,
      embedder_params: common.PyTree,
      write_profiles: Callable[[Sequence[Mapping[str, Any]]], Sequence[str]],
  ) -> tuple[dict[str, float], dict[str, list[dict[str, Any]]]]:
    """Evaluates on all the datasets.

    Args:
      embedder_params: Params of the embedding model.
      write_profiles: Returns the profile of each user.

    Returns:
      Metrics named `{dataset}/{metric}`, and for each dataset the records with
      the profile and the rank of the next item for every user.
    """
    config = self._config
    metrics, records = {}, {}
    for name, examples in self._examples.items():
      profiles = [''] * len(examples)
      if config.use_profile:
        profiles = write_profiles(examples)
      histories = None
      if config.recent_interactions > 0:
        histories = [
            data.history_text(example, config.recent_interactions)
            for example in examples
        ]
      users = self._embedder.embed_users(
          embedder_params,
          profiles=profiles,
          histories=histories,
          sources=[data.source(example) for example in examples],
      )
      ranks = rewards.retrieval_ranks(
          users, *self._embed_items(name, embedder_params)
      )
      label = name.removeprefix('simply_json:')
      dataset_metrics = rewards.retrieval_metrics(ranks, config.topk)
      logging.info('%s: %s', label, dataset_metrics)
      metrics.update({f'{label}/{k}': v for k, v in dataset_metrics.items()})
      records[label] = [
          dict(uid=example['uid'], profile=profile, rank=int(rank))
          for example, profile, rank in zip(
              examples, profiles, ranks, strict=True
          )
      ]
    return metrics, records
