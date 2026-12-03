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
"""Compares converted tiny models with their Hugging Face implementation."""

import dataclasses
import importlib.util
import pathlib

from absl.testing import absltest
import jax.numpy as jnp
import numpy as np
import pytest

from simply import config_lib
from simply import model_lib
from simply.utils import checkpoint_lib as ckpt_lib


torch = pytest.importorskip('torch')
transformers = pytest.importorskip('transformers')
pytest.importorskip('safetensors')

_SCRIPT = (
    pathlib.Path(__file__).parent.parent / 'scripts' / 'convert_hf_checkpoint.py'
)
_spec = importlib.util.spec_from_file_location('convert_hf_checkpoint', _SCRIPT)
converter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(converter)

TINY = dict(
    vocab_size=100,
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    max_position_embeddings=64,
)
TINY_SIMPLY = dict(
    vocab_size=100,
    model_dim=32,
    ffn_expand_dim=48,
    n_layers=3,
    n_heads=4,
    n_kv_heads=2,
    per_head_dim=8,
    seq_len=64,
    activation_dtype_name='float32',
)


class ConvertTest(absltest.TestCase):

  def _compare(self, hf_model, config):
    hf_model = hf_model.eval()
    source = self.create_tempdir().full_path
    output_dir = f'{self.create_tempdir().full_path}/orbax'
    hf_model.save_pretrained(source)
    converter.convert(source, config, output_dir)

    model, _ = model_lib.create_model(config, config_lib.GSPMDSharding())
    params = ckpt_lib.load_checkpoint_from_dir(
        output_dir,
        {'params': ckpt_lib.get_abstract_params(model)},
        ckpt_format=config.init_ckpt_format,
    )['params']
    tokens = np.random.default_rng(0).integers(0, 100, size=(2, 40))
    logits, extra = model.apply(
        params, jnp.asarray(tokens), return_hidden_states=True
    )
    with torch.no_grad():
      expected = hf_model(torch.tensor(tokens), output_hidden_states=True)
    np.testing.assert_allclose(
        extra['hidden_states'], expected.hidden_states[-1], atol=1e-3
    )
    np.testing.assert_allclose(logits, expected.logits, atol=1e-3)

  def test_qwen3(self):
    torch.manual_seed(0)
    hf_config = transformers.Qwen3Config(
        **TINY,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
        rope_parameters=dict(rope_type='default', rope_theta=1_000_000.0),
    )
    self._compare(
        transformers.Qwen3ForCausalLM(hf_config),
        dataclasses.replace(config_lib.Qwen0p6BV3(), **TINY_SIMPLY),
    )

  def test_gemma3(self):
    torch.manual_seed(0)
    hf_config = transformers.Gemma3TextConfig(
        **TINY,
        query_pre_attn_scalar=8,
        sliding_window=16,
        layer_types=['sliding_attention', 'sliding_attention', 'full_attention'],
    )
    self._compare(
        transformers.Gemma3ForCausalLM(hf_config),
        dataclasses.replace(
            config_lib.Gemma1BV3(),
            **TINY_SIMPLY,
            # Simply counts the tokens before the current one.
            window_size=16 - 1,
            block_attn_pattern=('local', 'local', 'global'),
        ),
    )

  def test_canonical_name(self):
    for name, expected in [
        ('layers.0.x', 'model.layers.0.x'),
        ('model.layers.0.x', 'model.layers.0.x'),
        ('language_model.model.layers.0.x', 'model.layers.0.x'),
        ('model.language_model.layers.0.x', 'model.layers.0.x'),
        ('lm_head.weight', 'lm_head.weight'),
        ('language_model.lm_head.weight', 'lm_head.weight'),
        ('vision_tower.x', None),
    ]:
      self.assertEqual(converter.canonical_name(name), expected)


if __name__ == '__main__':
  absltest.main()
