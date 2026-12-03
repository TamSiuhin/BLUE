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
"""Converts Qwen3 and Gemma 3 checkpoints from Hugging Face to Orbax.

python scripts/convert_hf_checkpoint.py Qwen/Qwen3-Embedding-0.6B Qwen0p6BV3Emb
python scripts/convert_hf_checkpoint.py google/gemma-3-1b-it Gemma1BV3IT

The first argument is a Hugging Face model id or a local directory. The second
one is the model config, whose `init_ckpt_dir` is the default output directory.
Gemma 3 is gated: accept its license on the model page and run `hf auth login`.
"""

import argparse
from collections.abc import Iterator, Mapping
import os
import pathlib
import re
import sys

import jax
import numpy as np
import orbax.checkpoint as ocp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

# pylint: disable=g-import-not-at-top,wrong-import-position
from blue import configs  # pylint: disable=unused-import
from simply import config_lib
from simply import model_lib
from simply.utils import checkpoint_lib as ckpt_lib


def load_safetensors(directory: pathlib.Path) -> Iterator[tuple[str, jax.Array]]:
  """Yields the tensors of a checkpoint, with names that start with `model.`."""
  from safetensors import flax  # pylint: disable=g-import-not-at-top

  files = sorted(directory.glob('*.safetensors'))
  if not files:
    raise FileNotFoundError(f'No safetensors in {directory}.')
  for file in files:
    for name, value in flax.load_file(file).items():
      if (name := canonical_name(name)) is not None:
        yield name, value


def canonical_name(name: str) -> str | None:
  """Unifies the prefixes of the models. None for the vision part of Gemma 3."""
  if 'vision_tower' in name or 'multi_modal_projector' in name:
    return None
  name = name.replace('language_model.', '')
  name = re.sub(r'^(model\.)+', '', name)
  return name if name.startswith('lm_head.') else f'model.{name}'


def qwen3_to_simply(
    tensors: Mapping[str, jax.Array], model: model_lib.TransformerLM
) -> dict[str, object]:
  """Native Simply params."""
  if model.config.use_tied_embedding:
    tensors = {k: v for k, v in tensors.items() if k != 'lm_head.weight'}
  return ckpt_lib.Qwen2Format().transforms(
      dict(tensors), {'params': ckpt_lib.get_abstract_params(model)}
  )


def gemma3_to_flax(
    tensors: Mapping[str, jax.Array], model: model_lib.TransformerLM
) -> dict[str, object]:
  """The layout of the official Flax checkpoints, i.e. `Gemma3pFormat`."""
  head_dim = model.config.per_head_dim
  norms = {
      'input_layernorm': 'pre_attention_norm',
      'post_attention_layernorm': 'post_attention_norm',
      'pre_feedforward_layernorm': 'pre_ffw_norm',
      'post_feedforward_layernorm': 'post_ffw_norm',
  }
  flat = {
      'embedder/input_embedding': tensors['model.embed_tokens.weight'],
      'final_norm/scale': tensors['model.norm.weight'],
  }
  for i in range(model.config.n_layers):
    get = lambda name, i=i: np.asarray(
        tensors[f'model.layers.{i}.{name}.weight'].astype(np.float32)
    )
    # Hugging Face stores [out, in] matrices with merged heads.
    heads = lambda name, get=get: get(f'self_attn.{name}_proj').reshape(
        -1, head_dim, model.config.model_dim
    )
    output = get('self_attn.o_proj')
    flat |= {
        f'layer_{i}/attn/q_einsum/w': heads('q').transpose(0, 2, 1),
        f'layer_{i}/attn/kv_einsum/w': np.stack(
            [heads('k').transpose(0, 2, 1), heads('v').transpose(0, 2, 1)]
        ),
        f'layer_{i}/attn/attn_vec_einsum/w': output.reshape(
            output.shape[0], -1, head_dim
        ).transpose(1, 2, 0),
        f'layer_{i}/attn/_query_norm/scale': get('self_attn.q_norm'),
        f'layer_{i}/attn/_key_norm/scale': get('self_attn.k_norm'),
        f'layer_{i}/mlp/gating_einsum/w': np.stack(
            [get('mlp.gate_proj'), get('mlp.up_proj')]
        ),
        f'layer_{i}/mlp/linear/w': get('mlp.down_proj').T,
    }
    flat |= {f'layer_{i}/{new}/scale': get(old) for old, new in norms.items()}
  return ocp.tree.from_flat_dict(
      {f'transformer/{k}': v for k, v in flat.items()}, sep='/'
  )


def convert(source: str, model_config: object, output_dir: str) -> None:
  """Converts one checkpoint and checks that it can be restored."""
  directory = pathlib.Path(source).expanduser()
  if not directory.is_dir():
    import huggingface_hub  # pylint: disable=g-import-not-at-top

    directory = pathlib.Path(
        huggingface_hub.snapshot_download(
            source, allow_patterns=['*.safetensors', '*.json']
        )
    )
  tensors = dict(load_safetensors(directory))
  model, _ = model_lib.create_model(model_config, config_lib.GSPMDSharding())
  if model_config.init_ckpt_format == 'Gemma3pFormat':
    state = gemma3_to_flax(tensors, model)
    ckpt_format = ckpt_lib.Gemma3pFormat()
  else:
    state = qwen3_to_simply(tensors, model)
    ckpt_format = ckpt_lib.LegacyFormat()
  with ocp.CheckpointManager(output_dir) as manager:
    ckpt_lib.save_checkpoint(manager, state, 0, ckpt_format=ckpt_format)

  restored = ckpt_lib.load_checkpoint_from_dir(
      output_dir,
      {'params': ckpt_lib.get_abstract_params(model)},
      ckpt_format=model_config.init_ckpt_format,
  )
  leaves = jax.tree_util.tree_leaves_with_path(restored['params'])
  missing = [path for path, x in leaves if not isinstance(x, jax.Array)]
  if missing:
    raise ValueError(f'Params without a value: {missing}')
  num_params = sum(x.size for _, x in leaves)
  print(f'Wrote {num_params / 1e6:.1f}M params to {output_dir}')


def main() -> None:
  parser = argparse.ArgumentParser(
      description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  parser.add_argument('source')
  parser.add_argument('config')
  parser.add_argument('--output_dir')
  args = parser.parse_args()
  model_config = config_lib.ExperimentConfigRegistry.get_config(args.config)
  convert(
      args.source,
      model_config,
      os.path.abspath(
          os.path.expanduser(args.output_dir or model_config.init_ckpt_dir)
      ),
  )


if __name__ == '__main__':
  main()
