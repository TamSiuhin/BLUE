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

The data of the paper is on Hugging Face, in `Zhaoxuan/ProfileOpt`. Download it
into `$SIMPLY_DATASETS/ProfileOpt` (see the README); every split is then
available as `simply_json:blue_{domain}_{train,test}`.

A split is a JSON list of users, read together with an `id2doc` file that maps
item ids to item documents (see `prompts.AMAZON_ITEM_TEMPLATE`). A user is
either in the format of ProfileOpt:

  {
    "extra_info": {"user_id": "..."},
    "multi_input": {
      "query": "[Trail shoes | 5.0], [Running belt | 4.0]",  # oldest first
      "positive_document": "item_id",                        # the next item
      "negative_document": ["item_id", ...]                  # negatives
    }
  }

or in a simpler format, as in `examples/toy`:

  {
    "uid": "...",                                            # optional
    "history": ["[Trail shoes | 5.0]", "[Running belt | 4.0]"],
    "positive": "item_id",
    "negative": ["item_id", ...]
  }

A `query` is cut into interactions, so that the user embedding can use the most
recent ones. A query that cannot be cut exactly is used as is.

The `source` of a split selects its prompts: Google Local Reviews have their own
(see `prompts.SOURCES`).
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
import functools
import json
import os
import re
from typing import Any

from etils import epath
import numpy as np

from blue import prompts
from simply import data_lib


DOMAINS = ('clothing', 'books', 'electronics', 'sports', 'google')
HF_DATASET = 'Zhaoxuan/ProfileOpt'
PROFILEOPT_DIR = os.path.join(data_lib.DATASETS_DIR, 'ProfileOpt', 'processed')
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOY_DATA_DIR = os.path.join(_REPO_ROOT, 'examples', 'toy')

# File names in ProfileOpt.
_PROFILEOPT_STEMS = {
    'clothing': '5core_Clothing_Shoes_and_Jewelry',
    'books': '5core_Books',
    'electronics': '5core_Electronics',
    'sports': '5core_Sports_and_Outdoors',
    'google': '10core_New_York',
}
# The training sets of the paper (Table 1) are random subsets of these files.
_PAPER_TRAIN_EXAMPLES = {
    'clothing': 106_946,
    'books': 44_420,
    'electronics': 58_422,
    'sports': None,  # The whole file.
    'google': 100_000,
}


@dataclasses.dataclass(frozen=True)
class NextItemJSON(data_lib.SimpleDataSource):
  """A split of next-item examples, with item ids resolved to documents."""

  path: str
  # Default: `id2doc.json` next to `path`.
  id2doc_path: str | None = None
  # If set, a random subset of this many examples, the same on every host.
  num_examples: int | None = None
  subset_seed: int = 0
  # Selects the prompts, see `prompts.SOURCES`.
  source: str = 'amazon'

  def load(self) -> list[dict[str, Any]]:
    path = epath.Path(self.path)
    id2doc_path = epath.Path(self.id2doc_path or path.parent / 'id2doc.json')
    raw_examples = json.loads(path.read_text())
    indices = range(len(raw_examples))
    if self.num_examples is not None and self.num_examples < len(raw_examples):
      rng = np.random.default_rng(self.subset_seed)
      indices = sorted(
          rng.choice(len(raw_examples), self.num_examples, replace=False)
      )
    id2doc = json.loads(id2doc_path.read_text())
    return [
        {'source': self.source}
        | resolve_example(raw_examples[i], id2doc, uid=f'{path.stem}-{i}')
        for i in indices
    ]


def resolve_example(
    example: Mapping[str, Any], id2doc: Mapping[str, str], uid: str
) -> dict[str, Any]:
  """Validates a raw example and replaces item ids with their documents."""
  example = _normalize(example)
  if not example.get('history') and not example.get('query'):
    raise ValueError(f'{uid}: an example needs a `history` or a `query`.')

  def _doc(item_id: Any) -> str:
    if (doc := id2doc.get(str(item_id))) is None:
      raise KeyError(f'{uid}: item {item_id!r} is missing from id2doc.')
    return doc

  negative = example.get('negative') or []
  if isinstance(negative, str):
    negative = [negative]
  return {'uid': uid} | example | {
      'positive': _doc(example['positive']),
      'negative': [_doc(item_id) for item_id in negative],
  }


def _normalize(example: Mapping[str, Any]) -> dict[str, Any]:
  """Converts the ProfileOpt format, and cuts a `query` into interactions."""
  example = dict(example)
  if 'multi_input' in example:
    inputs = example['multi_input']
    example = {
        'user_id': (example.get('extra_info') or {}).get('user_id'),
        'query': inputs.get('query'),
        'positive': inputs.get('positive_document'),
        'negative': inputs.get('negative_document'),
    }
  if not example.get('history') and example.get('query'):
    if (history := split_history(example['query'])) is not None:
      del example['query']
      example['history'] = history
  return example


# One interaction ends with ` | rating]` and is followed by `, [` or the end.
_INTERACTION = re.compile(
    r'\[.*?\|\s*-?\d+(?:\.\d+)?\](?=, \[|\Z)', re.DOTALL
)


def split_history(query: str) -> list[str] | None:
  """Cuts `[a | 5.0], [b | 4.0]` into interactions; None if it is not exact."""
  interactions = _INTERACTION.findall(query)
  if interactions and prompts.format_history(interactions) == query:
    return interactions
  return None


def register_dataset(name: str, path: str, **kwargs: Any) -> None:
  """Makes the JSON split at `path` available as `simply_json:{name}`."""
  data_lib.DataSourceRegistry.register(
      functools.partial(NextItemJSON, path=path, **kwargs),
      name=f'simply_json:{name}',
  )


for _domain, _stem in _PROFILEOPT_STEMS.items():
  # The paper uses the shorter item documents, without empty fields and with
  # descriptions cut to about 500 words.
  _id2doc = os.path.join(PROFILEOPT_DIR, f'{_stem}_short_id2doc.json')
  _source = 'google' if _domain == 'google' else 'amazon'
  register_dataset(
      f'blue_{_domain}_train',
      os.path.join(
          PROFILEOPT_DIR, f'train_{_stem}_500neg_multipossplit_ids.json'
      ),
      id2doc_path=_id2doc,
      num_examples=_PAPER_TRAIN_EXAMPLES[_domain],
      source=_source,
  )
  register_dataset(
      f'blue_{_domain}_test',
      os.path.join(PROFILEOPT_DIR, f'test_{_stem}_99neg_multipossplit_ids.json'),
      id2doc_path=_id2doc,
      source=_source,
  )
for _split in ('train', 'test'):
  register_dataset(
      f'blue_toy_{_split}', os.path.join(TOY_DATA_DIR, f'{_split}.json')
  )


################################################################################
# User histories.


def source(example: Mapping[str, Any]) -> str:
  """Which prompts fit the user, see `prompts.SOURCES`."""
  return example.get('source', 'amazon')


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
