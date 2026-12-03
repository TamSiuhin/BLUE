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
"""Trains a BLUE config.

python -m blue.main --experiment_config BlueGemma1B --experiment_dir ~/exp/blue
"""

# TensorFlow is only used to write TensorBoard logs. Hide the GPUs from it, or it
# would take the memory that JAX needs.
import tensorflow as tf

tf.config.set_visible_devices([], 'GPU')

# pylint: disable=g-import-not-at-top,g-bad-import-order
import ast
from collections.abc import Sequence
import dataclasses
import os
from typing import Any

from absl import app
from absl import flags
from absl import logging
import jax

from blue import configs  # pylint: disable=unused-import
from simply import config_lib
from simply import data_lib
from simply import model_lib


_EXPERIMENT_CONFIG = flags.DEFINE_string(
    'experiment_config', None, 'Name of the config, see blue/configs.py.',
    required=True,
)
_SHARDING_CONFIG = flags.DEFINE_string(
    'sharding_config', 'GSPMDSharding', 'Name of the sharding config.'
)
_EXPERIMENT_DIR = flags.DEFINE_string(
    'experiment_dir', '', 'Where to save checkpoints and logs. Empty: nowhere.'
)
_SET = flags.DEFINE_multi_string(
    'set', [], 'Config override, e.g. --set batch_size=32'
    ' --set reward.temperature=0.1. Can be repeated.'
)
_MESH_SHAPE = flags.DEFINE_list(
    'mesh_shape', None, 'Training mesh (replica,data,model), e.g. 1,64,1.'
)
_DCN_MESH_SHAPE = flags.DEFINE_list(
    'dcn_mesh_shape', None, 'Mesh over TPU slices, e.g. 2,1,1.'
)
_DECODING_MESH_SHAPE = flags.DEFINE_list(
    'decoding_mesh_shape', None, 'Decoding mesh. Default: the training mesh.'
)
_MULTI_HOST = flags.DEFINE_bool(
    'multi_host', False, 'Whether to call jax.distributed.initialize().'
)


def apply_override(config: Any, override: str) -> Any:
  """Applies `field=value` or `field.subfield=value` to a frozen dataclass."""
  path, separator, text = override.partition('=')
  if not separator:
    raise ValueError(f'Expected field=value, got {override!r}.')
  try:
    value = ast.literal_eval(text)
  except (ValueError, SyntaxError):
    value = text  # A string without quotes.
  return _replace_path(config, path.split('.'), value)


def _replace_path(config: Any, path: Sequence[str], value: Any) -> Any:
  name, *rest = path
  if name not in {field.name for field in dataclasses.fields(config)}:
    raise ValueError(f'{type(config).__name__} has no field {name!r}.')
  if rest:
    value = _replace_path(getattr(config, name), rest, value)
  return dataclasses.replace(config, **{name: value})


def _mesh_shape(values: Sequence[str] | None) -> list[int] | None:
  return [int(v) for v in values] if values else None


def main(argv: Sequence[str]) -> None:
  del argv
  if _MULTI_HOST.value:
    jax.distributed.initialize()
  logging.info('%d devices: %s', jax.device_count(), jax.devices())

  config = config_lib.ExperimentConfigRegistry.get_config(
      _EXPERIMENT_CONFIG.value
  )
  for override in _SET.value:
    config = apply_override(config, override)
  logging.info('config: %s', config)
  sharding_config = config_lib.ShardingConfigRegistry.get_config(
      _SHARDING_CONFIG.value
  )
  dcn_mesh_shape = _mesh_shape(_DCN_MESH_SHAPE.value)
  mesh_shape = _mesh_shape(_MESH_SHAPE.value)
  if mesh_shape is None:
    mesh_shape = config_lib.get_default_mesh_shape(
        config, mode='train', dcn_mesh_shape=dcn_mesh_shape
    )
  logging.info('mesh_shape: %s, dcn: %s', mesh_shape, dcn_mesh_shape)

  experiment_dir = _EXPERIMENT_DIR.value
  if experiment_dir and '://' not in experiment_dir:
    # Orbax needs absolute paths.
    experiment_dir = os.path.abspath(os.path.expanduser(experiment_dir))
  run_experiment = model_lib.TrainLoopRegistry.get(config.train_loop_name)
  run_experiment(
      config=config,
      sharding_config=sharding_config,
      mesh_shape=mesh_shape,
      create_dataset=data_lib.create_dataset,
      experiment_dir=experiment_dir,
      dcn_mesh_shape=dcn_mesh_shape,
      decoding_mesh_shape=_mesh_shape(_DECODING_MESH_SHAPE.value),
  )


if __name__ == '__main__':
  app.run(main)
