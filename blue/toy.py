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
"""A byte-level vocabulary and a tiny model, for smoke tests without downloads."""

import dataclasses

from simply import config_lib
from simply.utils import tokenization


class ByteVocab(tokenization.SimplyVocab[str]):
  """Every byte is a token."""

  pad_id = 0
  eos_id = 1
  bos_id = 2
  _OFFSET = 3
  size = 256 + _OFFSET

  def encode(self, text: str) -> list[int]:
    return [byte + self._OFFSET for byte in text.encode('utf-8')]

  def decode(self, token_ids: list[int]) -> str:
    return bytes(
        int(i) - self._OFFSET
        for i in token_ids
        if self._OFFSET <= i < self.size
    ).decode('utf-8', errors='replace')


tokenization.TokenizerRegistry.register(ByteVocab, name='blue_toy')


@config_lib.ExperimentConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class ToyLM(config_lib.TransformerLMTest):
  """A transformer with random weights."""

  vocab_size: int = ByteVocab.size
  vocab_name: str = 'blue_toy'
  model_dim: int = 16
  per_head_dim: int = 8
  n_heads: int = 2
  n_layers: int = 2
  seq_len: int = 1280
