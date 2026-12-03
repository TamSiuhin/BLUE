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
"""Next-item multiple choice questions.

They give the text-space reward of BLUE (answered by the profiler) and the
reward of the RLPF baseline (answered by an external judge).
"""

from collections.abc import Mapping, Sequence
import dataclasses
import re
from typing import Any

import numpy as np

from blue import prompts


LABELS = ('A', 'B', 'C', 'D')


@dataclasses.dataclass(frozen=True)
class MCQ:
  """One question; all the profiles of a user are tested on the same one."""

  options: tuple[str, ...]
  answer: int  # Index of the ground-truth next item in `options`.

  def prompt(self, template: str, profile: str) -> str:
    return prompts.format_mcq(
        template, profile=profile, options=self.options, labels=LABELS
    )

  def is_correct(self, response: str) -> bool:
    return parse_answer(response, self.options) == self.answer


def build_mcq(example: Mapping[str, Any], seed: Sequence[int]) -> MCQ | None:
  """Mixes the next item with random negatives, in random order.

  Args:
    example: The user, with resolved item documents.
    seed: Seed that identifies this question.

  Returns:
    The question, or None if the user has fewer than 3 distinct negatives.
  """
  rng = np.random.default_rng(list(seed))
  options = [prompts.get_title(example['positive'])]
  for i in rng.permutation(len(example['negative'])):
    title = prompts.get_title(example['negative'][i])
    if title and title not in options:
      options.append(title)
    if len(options) == len(LABELS):
      break
  if len(options) < len(LABELS) or not options[0]:
    return None
  order = rng.permutation(len(options))
  return MCQ(
      options=tuple(options[i] for i in order),
      answer=int(np.flatnonzero(order == 0)[0]),
  )


def parse_answer(response: str, options: Sequence[str]) -> int | None:
  """Extracts the index of the chosen option, or None if there is no answer."""
  text = response.strip()
  letters = ''.join(LABELS[: len(options)])
  # The requested format: the answer is just a label, e.g. "B", "[b]", "(B).",
  # or starts with one, e.g. "B. Trail shoes".
  if match := re.match(rf'^\W*([{letters}])(?:\W*$|[.):\]])', text, re.I):
    return letters.index(match.group(1).upper())
  # An upper case label inside a sentence. "A" does not count if a lower case
  # word follows, because it is then most likely the article.
  rest = letters.replace('A', '')
  if match := re.search(rf'\b(A(?!\s+[a-z])|[{rest}])\b', text):
    return letters.index(match.group(1))
  # The title of exactly one option.
  hits = [i for i, o in enumerate(options) if o.lower() in text.lower()]
  return hits[0] if len(hits) == 1 else None
