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
"""Evaluates next-item retrieval, and optionally saves the generated profiles.

python -m blue.evaluate \
  --profiler_ckpt_dir ~/exp/blue/checkpoints \
  --output_dir ~/exp/blue/eval
"""

# TensorFlow must not take the GPU memory, see main.py.
import tensorflow as tf

tf.config.set_visible_devices([], 'GPU')

# pylint: disable=g-import-not-at-top,g-bad-import-order
from collections.abc import Sequence
import dataclasses
import json
import math
import os

from absl import app
from absl import flags
from etils import epath
import jax

from blue import configs  # pylint: disable=unused-import
from blue import embedding
from blue import retrieval_eval
from blue import scl_trainer
from simply import config_lib
from simply.utils import sharding as sharding_lib


_DATASETS = flags.DEFINE_list(
    'datasets',
    list(retrieval_eval.RetrievalEvalConfig().dataset_names),
    'Names of the test sets.',
)
_PROFILER = flags.DEFINE_string(
    'profiler', 'Gemma1BV3IT', 'Model config of the profiler. Empty: no profiles.'
)
_PROFILER_CKPT_DIR = flags.DEFINE_string(
    'profiler_ckpt_dir', '',
    'Checkpoint directory of the profiler, from stage 1. Empty: the pretrained'
    ' one.',
)
_LM_FORMAT = flags.DEFINE_string(
    'lm_format', 'GemmaV2Chat', 'Chat format of the profiler.'
)
_EMBEDDER = flags.DEFINE_string(
    'embedder', 'Qwen0p6BV3Emb', 'Model config of the embedding model.'
)
_EMBEDDER_CKPT_DIR = flags.DEFINE_string(
    'embedder_ckpt_dir', '',
    'Checkpoint directory of the embedding model, e.g. from stage 2. Empty: the'
    ' pretrained one.',
)
_RECENT_INTERACTIONS = flags.DEFINE_integer(
    'recent_interactions', 10,
    'Interactions in front of the profile. 0: only the profile.',
)
_MAX_USERS = flags.DEFINE_integer('max_users', None, 'Users per test set.')
_BATCH_SIZE = flags.DEFINE_integer('batch_size', 256, 'Inference batch size.')
_SEED = flags.DEFINE_integer('seed', 42, 'Seed of the profile sampling.')
_OUTPUT_DIR = flags.DEFINE_string(
    'output_dir', '', 'Where to write metrics and profiles. Empty: nowhere.'
)
_TOY = flags.DEFINE_bool(
    'toy', False, 'Evaluate random toy models on the toy test set instead.'
)


def _toy_configs(
    batch_size: int,
) -> tuple[
    retrieval_eval.RetrievalEvalConfig,
    embedding.EmbedderConfig,
    scl_trainer.FrozenProfilerConfig,
]:
  toy = configs.BlueToySCL()
  return (
      toy.validation,
      toy.embedder,
      dataclasses.replace(toy.profiler, batch_size=batch_size),
  )


def main(argv: Sequence[str]) -> None:
  del argv
  if _TOY.value:
    eval_config, embedder_config, profiler_config = _toy_configs(batch_size=8)
  else:
    embedder_config = embedding.EmbedderConfig(
        model_config_name=_EMBEDDER.value,
        init_ckpt_dir=_EMBEDDER_CKPT_DIR.value,
        inference_batch_size=_BATCH_SIZE.value,
    )
    eval_config = retrieval_eval.RetrievalEvalConfig(
        dataset_names=tuple(_DATASETS.value),
        use_profile=bool(_PROFILER.value),
        recent_interactions=_RECENT_INTERACTIONS.value,
        max_users=_MAX_USERS.value,
    )
    profiler_config = None
    if _PROFILER.value:
      profiler_config = scl_trainer.FrozenProfilerConfig(
          model_config_name=_PROFILER.value,
          init_ckpt_dir=_PROFILER_CKPT_DIR.value,
          use_pretrained=not _PROFILER_CKPT_DIR.value,
          lm_format_name=_LM_FORMAT.value,
          batch_size=_BATCH_SIZE.value,
      )

  # Params are sharded over the data axis, so it has to divide the model dims.
  model_dims = [
      config_lib.ExperimentConfigRegistry.get_config(
          config.model_config_name
      ).model_dim
      for config in (embedder_config, profiler_config)
      if config is not None
  ]
  data_parallel = math.gcd(jax.device_count(), *model_dims)
  sharding_lib.set_default_mesh_shape(
      mesh_shape=[jax.device_count() // data_parallel, data_parallel, 1]
  )
  sharding_config = config_lib.GSPMDSharding()

  embedder, embedder_params = embedding.FrozenEmbedders(sharding_config).get(
      embedder_config
  )
  profiler = None
  if profiler_config is not None:
    profiler = scl_trainer.FrozenProfiler(profiler_config, sharding_config)
  metrics, records = retrieval_eval.RetrievalEvaluator(
      eval_config, embedder, cache_items=False
  ).evaluate(
      embedder_params,
      lambda examples: profiler.write(examples, jax.random.key(_SEED.value)),
  )

  if jax.process_index() == 0:
    print(json.dumps(metrics, indent=2))
    if _OUTPUT_DIR.value:
      output_dir = epath.Path(os.path.expanduser(_OUTPUT_DIR.value))
      output_dir.mkdir(parents=True, exist_ok=True)
      (output_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))
      for label, rows in records.items():
        (output_dir / f'{label}.jsonl').write_text(
            ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
        )


if __name__ == '__main__':
  app.run(main)
