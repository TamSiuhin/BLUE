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
"""Writing textual user profiles."""

from collections.abc import Mapping, Sequence
import functools
from typing import Any

import jax

from blue import data
from blue import generation
from blue import prompts
from simply import model_lib
from simply.utils import common


def profile_prompt(
    generator: generation.Generator,
    example: Mapping[str, Any],
    max_input_len: int,
) -> str:
  """The profile prompt with as much recent history as fits."""
  build_prompt = functools.partial(
      prompts.build_profile_prompt, source=data.source(example)
  )
  fits = generator.fits(build_prompt, max_input_len)
  return build_prompt(data.fit_history(example, fits))


class ProfileWriter:
  """Writes textual profiles for users, with a fixed generator."""

  def __init__(
      self,
      generator: generation.Generator,
      *,
      max_input_len: int,
      max_decode_steps: int,
      batch_size: int,
      temperature: float,
      top_p: float = 1.0,
      prefill_size: int | None = None,
      intermediate_decode_steps: int | None = 256,
  ):
    self._generator = generator
    self._batch_size = batch_size
    self._sampling_params = model_lib.SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_decode_steps=max_decode_steps,
        max_input_len=max_input_len,
        prefill_size=prefill_size,
        intermediate_decode_steps=intermediate_decode_steps,
    )

  def write(
      self,
      examples: Sequence[Mapping[str, Any]],
      *,
      params: common.PyTree,
      prng_key: jax.Array,
  ) -> list[str]:
    """Writes one profile per user, with decoding-ready params."""
    outputs = self._generator.generate(
        [
            profile_prompt(
                self._generator, example, self._sampling_params.max_input_len
            )
            for example in examples
        ],
        params=params,
        prng_key=prng_key,
        sampling_params=self._sampling_params,
        batch_size=self._batch_size,
    )
    return [samples[0].output_text.strip() for samples in outputs]
