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
"""Base class for evaluations (trimmed copy of Simply's `evaluation_lib.py`)."""

import abc
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from simply.utils import registry


class EvaluationRegistry(registry.RootRegistry):
  """Evaluation registry."""

  namespace: ClassVar[str] = 'evaluation'


class Evaluation(abc.ABC):
  """Base class for evaluation."""

  @abc.abstractmethod
  def evaluate(
      self, example: Mapping[str, Any], response: Any
  ) -> Mapping[str, Any]:
    """Evaluates the response in for the given example."""

  def get_messages(
      self, example: Mapping[str, Any]
  ) -> Sequence[Mapping[str, Any]]:
    """API that is compatible with HuggingFace apply_chat_template.

    Args:
      example: The example to be evaluated.

    Returns:
      A list of messages. Each message looks like
      {"role": "user", "content": prompt}.
    """
    raise NotImplementedError()
