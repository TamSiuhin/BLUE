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
"""Datasets for BLUE.

Every split is a JSON list of users, next to an `id2doc.json` that maps item ids
to item documents (see `prompts.AMAZON_ITEM_TEMPLATE`):

  {
    "uid": "...",                                  # optional
    "history": ["[Trail shoes | 5.0]", ...],       # oldest interaction first
    "positive": "item_id",                         # the next item
    "negative": ["item_id", ...]                   # sampled negatives
  }

`history` may be replaced by `query`, a single pre-formatted string. Such a
string cannot be cut into interactions, so it is then used as is for both the
profiler and the history part of the user embedding.
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
import json
import os
from typing import Any

from etils import epath
import numpy as np

from blue import prompts
from simply import data_lib


DOMAINS = ('clothing', 'books', 'electronics', 'sports', 'google')
BLUE_DATA_DIR = os.path.join(data_lib.DATASETS_DIR, 'blue')
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOY_DATA_DIR = os.path.join(_REPO_ROOT, 'examples', 'toy')


@dataclasses.dataclass(frozen=True)
class NextItemJSON(data_lib.SimpleDataSource):
  """A split of next-item examples, with item ids resolved to documents."""

  path: str
  id2doc_path: str | None = None

  def load(self) -> list[dict[str, Any]]:
    path = epath.Path(self.path)
    id2doc_path = epath.Path(self.id2doc_path or path.parent / 'id2doc.json')
    raw_examples = json.loads(path.read_text())
    id2doc = json.loads(id2doc_path.read_text())
    return [
        resolve_example(example, id2doc, uid=f'{path.parent.name}-{i}')
        for i, example in enumerate(raw_examples)
    ]


def resolve_example(
    example: Mapping[str, Any], id2doc: Mapping[str, str], uid: str
) -> dict[str, Any]:
  """Validates a raw example and replaces item ids with their documents."""
  if not example.get('history') and not example.get('query'):
    raise ValueError(f'{uid}: an example needs a `history` or a `query`.')

  def _doc(item_id: Any) -> str:
    if (doc := id2doc.get(str(item_id))) is None:
      raise KeyError(f'{uid}: item {item_id!r} is missing from id2doc.')
    return doc

  negative = example.get('negative') or []
  if isinstance(negative, str):
    negative = [negative]
  return {'uid': uid} | dict(example) | {
      'positive': _doc(example['positive']),
      'negative': [_doc(item_id) for item_id in negative],
  }


def register_dataset(name: str, path: str) -> None:
  """Makes the JSON split at `path` available as `simply_json:{name}`."""
  data_lib.DataSourceRegistry.register(
      functools.partial(NextItemJSON, path=path), name=f'simply_json:{name}'
  )


for _split in ('train', 'test'):
  for _domain in DOMAINS:
    register_dataset(
        f'blue_{_domain}_{_split}',
        os.path.join(BLUE_DATA_DIR, _domain, f'{_split}.json'),
    )
  register_dataset(
      f'blue_toy_{_split}', os.path.join(TOY_DATA_DIR, f'{_split}.json')
  )


################################################################################
# User histories.


def history_text(
    example: Mapping[str, Any], max_interactions: int | None = None
) -> str:
  """The history as text, optionally only its most recent interactions."""
  history = example.get('history')
  if not history:
    return example['query']
  if max_interactions is not None:
    history = history[-max_interactions:] if max_interactions > 0 else []
  return prompts.format_history(history)


def fit_history(
    example: Mapping[str, Any], fits: Callable[[str], bool]
) -> str:
  """The longest recent history for which `fits` holds.

  Without this, left-truncation of a long prompt would cut off the instructions
  at its start.

  Args:
    example: The user.
    fits: Whether a history is short enough. Must be monotonic in its length.

  Returns:
    The history text. Falls back to the last interaction if nothing fits.
  """
  full = history_text(example)
  if not example.get('history') or fits(full):
    return full
  low, high = 1, len(example['history'])  # `low` is kept, `high` is too long.
  while high - low > 1:
    middle = (low + high) // 2
    if fits(history_text(example, middle)):
      low = middle
    else:
      high = middle
  return history_text(example, low)


def sample_negatives(
    example: Mapping[str, Any], max_negatives: int, seed: Sequence[int]
) -> list[str]:
  """Up to `max_negatives` negative documents, sampled without replacement."""
  negatives = example['negative']
  if len(negatives) <= max_negatives:
    return list(negatives)
  rng = np.random.default_rng(list(seed))
  indices = rng.choice(len(negatives), size=max_negatives, replace=False)
  return [negatives[i] for i in sorted(indices)]
