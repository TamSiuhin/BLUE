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
"""Batched text generation, for the profiler and for LLM judges."""

from collections.abc import Callable, Sequence
import dataclasses
from typing import Any

import jax

from simply import model_lib
from simply import rl_lib
from simply.utils import checkpoint_lib as ckpt_lib
from simply.utils import common
from simply.utils import lm_format as lm_format_lib
from simply.utils import sampling_lib
from simply.utils import tokenization


class Generator:
  """A model in decoding mode, together with its chat format.

  Every host passes the same prompts and gets all the outputs.
  """

  def __init__(
      self,
      config: Any,
      sharding_config: Any,
      *,
      lm_format_name: str,
      extra_eos_tokens: Sequence[str] = (),
      quant_scheme: str = 'bfloat16',
      decoding_mesh_shape: Sequence[int] | None = None,
      dcn_mesh_shape: Sequence[int] | None = None,
      always_reshard: bool = False,
  ):
    self._quant_scheme = quant_scheme
    self._mesh_shapes = (decoding_mesh_shape, dcn_mesh_shape)
    self._vocab = tokenization.TokenizerRegistry.get_instance(config.vocab_name)
    self._lm_format = lm_format_lib.LMFormatRegistry.get(lm_format_name)()
    model, _ = model_lib.create_model(
        dataclasses.replace(config, use_scan=False, use_remat=False),
        sharding_config,
    )
    eos_tokens = sorted(
        set(extra_eos_tokens) | set(self._lm_format.extra_eos_tokens)
    )
    with self.mesh_context():
      self.lm_interface = model_lib.LMInterface(
          model,
          params=None,
          input_processor=sampling_lib.create_input_processor(
              config,
              vocab=self._vocab,
              bos_id_override=self._lm_format.bos_id,
              pad_id_override=self._lm_format.pad_id,
              extra_eos_tokens=eos_tokens,
          ),
      )
      self._abstract_params = None
      if decoding_mesh_shape or always_reshard:
        self._abstract_params = ckpt_lib.get_abstract_params(model)

  def mesh_context(self):
    return rl_lib.decoding_mesh_context(*self._mesh_shapes)

  def prepare_params(self, params: common.PyTree) -> common.PyTree:
    """Casts params for decoding and moves them to the decoding mesh."""
    with self.mesh_context():
      return rl_lib.prepare_params_for_decoding(
          params,
          abstract_decoding_params=self._abstract_params,
          quant_scheme=self._quant_scheme,
      )

  def format(self, user_message: str) -> str:
    """Wraps a user message in the chat format of the model."""
    return self._lm_format.format([{'role': 'user', 'content': user_message}])

  def fits(
      self, build_prompt: Callable[[str], str], max_input_len: int
  ) -> Callable[[str], bool]:
    """A check of whether the prompt built from some text is short enough."""

    def _fits(text: str) -> bool:
      prompt = self.format(build_prompt(text))
      return len(self._vocab.encode(prompt)) + 1 <= max_input_len  # +1 for BOS.

    return _fits

  def is_truncated(self, output: model_lib.SamplingOutput) -> bool:
    """Whether the output stopped at the length limit, without an EOS."""
    tokens = output.output_token_ids
    return not tokens or tokens[-1] not in self.lm_interface.eos_ids

  def generate(
      self,
      user_messages: Sequence[str],
      *,
      params: common.PyTree,
      prng_key: jax.Array,
      sampling_params: model_lib.SamplingParams,
      batch_size: int,
  ) -> list[list[model_lib.SamplingOutput]]:
    """Samples responses.

    Args:
      user_messages: The prompts, without chat format.
      params: From `prepare_params`.
      prng_key: The random key.
      sampling_params: The sampling params.
      batch_size: Prompts per call; the last call is padded up to it.

    Returns:
      For each prompt, `sampling_params.num_samples` outputs.
    """
    outputs = []
    with self.mesh_context():
      for start in range(0, len(user_messages), batch_size):
        prng_key, subkey = jax.random.split(prng_key)
        chunk = user_messages[start : start + batch_size]
        chunk_outputs = self.lm_interface.generate(
            [self.format(message) for message in chunk],
            prng_key=subkey,
            params=params,
            sampling_params=sampling_params,
            scoring_inputs=False,
            batch_size=batch_size,
        )
        outputs.extend(chunk_outputs[: len(chunk)])
    return outputs
