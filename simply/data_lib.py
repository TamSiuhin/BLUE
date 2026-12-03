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
"""Vocabularies, data sources and data loading.

Trimmed copy of Simply's `data_lib.py`. Only JSON data sources are supported
(`simply_json:*`); BLUE registers its datasets in `blue/data.py`.
"""

import functools
import os
import random
from typing import Any, ClassVar, Mapping, Protocol, Sequence

from simply.utils import registry
from simply.utils import tokenization


DATASETS_DIR = os.getenv(
    'SIMPLY_DATASETS', os.path.expanduser('~/.cache/simply/datasets/')
)
VOCABS_DIR = os.getenv(
    'SIMPLY_VOCABS', os.path.expanduser('~/.cache/simply/vocabs/')
)
# Added to every example so that mixtures know which dataset it comes from.
DATASET_NAME_KEY = '__dataset_name__'

################################################################################
# Tokenizers / vocabularies.

GEMMA3_VOCAB = os.path.join(VOCABS_DIR, 'gemma3_cleaned_262144_v2.spiece.model')
# A local directory or a HuggingFace repo id.
QWEN3_VOCAB = os.getenv('SIMPLY_QWEN3_VOCAB', 'Qwen/Qwen3-Embedding-0.6B')

# Vocabularies are created (and their files read) on first use.
tokenization.TokenizerRegistry.register(
    functools.cache(
        lambda: tokenization.SimplySentencePieceVocab(GEMMA3_VOCAB)
    ),
    name='vb262144_gemma3',
)
tokenization.TokenizerRegistry.register(
    functools.cache(lambda: tokenization.HuggingFaceVocab(QWEN3_VOCAB)),
    name='Qwen3',
)

################################################################################
# Data sources.


class DataSourceRegistry(registry.RootRegistry):
  """Data source registry."""
  namespace: ClassVar[str] = 'datasource'


class SimpleDataSource(Protocol):

  def __len__(self):
    ...

  def __getitem__(self, index: int):
    ...


class Dataloader:
  """Dataloader."""

  def __iter__(self):
    ...


class SimpleDataloader(Dataloader):
  """Simple dataloader."""

  def __init__(
      self, datasource: SimpleDataSource, batch_size: int, shuffle: bool = True,
      num_epochs: int | None = None, seed: int | None = None,
      num_past_examples: int = 0,
      drop_remainder: bool = True):
    assert batch_size > 0
    self.datasource = datasource
    self.batch_size = batch_size
    self.shuffle = shuffle
    self.seed = seed
    self.num_past_examples = num_past_examples
    self.num_epochs = num_epochs
    self.drop_remainder = drop_remainder
    self._start_new_epoch()

  @property
  def _cursor(self):
    return self.num_past_examples % len(self.datasource)

  @property
  def current_epoch(self):
    return self.num_past_examples // len(self.datasource)

  def get_state(self) -> Mapping[str, Any]:
    return dict(num_past_examples=self.num_past_examples)

  def set_state(self, state: Mapping[str, Any]) -> None:
    self.num_past_examples = state['num_past_examples']
    self._start_new_epoch()

  def _start_new_epoch(self):
    self.indices = list(range(len(self.datasource)))
    if self.shuffle:
      # Hacky way to create a deterministic shuffle for each epoch that is also
      # quick to recover from `num_past_examples`.
      rng = random.Random(self.seed + self.current_epoch)
      rng.shuffle(self.indices)

  def __iter__(self):
    while self.num_epochs is None or self.current_epoch < self.num_epochs:
      batch = []
      # Stop if the remaining examples in the current epoch are less than the
      # batch size when `drop_remainder` is True, otherwise the batch will be
      # filled with some examples coming from the next epoch.
      if (self.num_epochs and
          (self.num_past_examples + self.batch_size >
           len(self.datasource) * self.num_epochs) and
          self.drop_remainder):
        break
      for _ in range(self.batch_size):
        batch.append(self.datasource[self.indices[self._cursor]])
        self.num_past_examples += 1
        if self._cursor == 0: self._start_new_epoch()
      yield batch

  def repeat(self, num_repeat=1):
    if self.num_epochs is None:
      num_epochs = None
    else:
      num_epochs = self.num_epochs * num_repeat
    return SimpleDataloader(
        datasource=self.datasource, batch_size=self.batch_size,
        shuffle=self.shuffle, num_epochs=num_epochs, seed=self.seed,
        num_past_examples=self.num_past_examples,
        drop_remainder=self.drop_remainder)


def coerce_dataset_names(value: str | Sequence[str] | None) -> list[str]:
  """Normalizes a dataset name or a sequence of names into a list."""
  if not value:
    return []
  if isinstance(value, str):
    return [value]
  return [str(v) for v in value if v]


def load_examples(name: str) -> list[Mapping[str, Any]]:
  """Loads all examples of a data source, tagged with the dataset name."""
  if not name.startswith('simply_json:'):
    raise ValueError(f'Only simply_json:* datasets are supported, got {name!r}.')
  examples = DataSourceRegistry.get_instance(name).load()
  return [{DATASET_NAME_KEY: name} | dict(example) for example in examples]


def create_dataset_split(config, training: bool = True) -> SimpleDataloader:
  """Creates the train or validation split. Multiple datasets are concatenated."""
  dataset_name = config.dataset_name
  batch_size = config.batch_size
  num_epochs = None
  if not training:
    dataset_name = config.validation_dataset_name or dataset_name
    num_epochs = config.validation_eval_epochs
    if config.validation_eval_batch_size > 0:
      batch_size = config.validation_eval_batch_size
  names = coerce_dataset_names(dataset_name)
  if not names:
    raise ValueError('dataset_name must be set.')
  return SimpleDataloader(
      datasource=[e for name in names for e in load_examples(name)],
      batch_size=batch_size,
      shuffle=training,
      num_epochs=num_epochs,
      seed=config.dataset_seed,
      drop_remainder=False,
  )


def create_dataset(config):
  train_set = create_dataset_split(config, training=True)
  validation_set = None
  if config.use_validation_set:
    validation_set = create_dataset_split(config, training=False)
  return train_set, validation_set
