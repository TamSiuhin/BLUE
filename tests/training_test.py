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
"""Runs the training loops with tiny random models."""

import dataclasses
import json
import pathlib

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np

from blue import configs
from blue import embedding
from blue import main
from blue import profiler_trainer
from blue import prompts
from blue import reward_fns
from blue import scl_trainer
from simply import config_lib
from simply import model_lib


TOY = configs.BlueToy()
TOY_JUDGE = reward_fns.JudgeRewardConfig(
    model_config_name='ToyLM',
    lm_format_name='Pretrain',
    max_input_len=4096,
    max_decode_steps=4,
    batch_size=8,
)


def _run(config, experiment_dir=''):
  return model_lib.TrainLoopRegistry.get(config.train_loop_name)(
      config=config,
      sharding_config=config_lib.GSPMDSharding(),
      mesh_shape=config_lib.get_default_mesh_shape(config),
      experiment_dir=experiment_dir,
  )


class ProfilerTrainingTest(parameterized.TestCase):

  def test_blue_and_resume(self):
    experiment_dir = self.create_tempdir().full_path
    result = _run(TOY, experiment_dir)
    self.assertEqual(result['num_train_steps'], 2)
    metrics = result['train_metrics']
    for name in ('history_profile', 'profile'):
      self.assertLess(metrics[f'reward/{name}'], 0.0)
      self.assertAlmostEqual(
          metrics[f'reward/{name}'],
          0.5 * metrics[f'reward/{name}/user_to_item']
          + 0.5 * metrics[f'reward/{name}/item_to_user'],
          places=6,
      )
    self.assertIn('eval/blue_toy_test/ndcg@10', result)
    saved = json.loads(
        (pathlib.Path(experiment_dir) / 'final_result.json').read_text()
    )
    self.assertEqual(saved['num_train_steps'], 2)

    result = _run(dataclasses.replace(TOY, num_train_steps=3), experiment_dir)
    self.assertEqual(result['num_train_steps'], 3)
    self.assertTrue(
        (pathlib.Path(experiment_dir) / 'checkpoints' / '3').exists()
    )

    # Stage 2 can read the checkpoint of stage 1.
    scl = configs.BlueToySCL()
    scl = dataclasses.replace(
        scl,
        profiler=dataclasses.replace(
            scl.profiler,
            use_pretrained=False,
            init_ckpt_dir=f'{experiment_dir}/checkpoints',
        ),
    )
    self.assertEqual(_run(scl)['num_train_steps'], 2)

  @parameterized.named_parameters(
      dict(
          testcase_name='langptune',
          reward=reward_fns.LangPTuneRewardConfig(
              embedder=TOY.reward.embedder, num_negatives=4
          ),
          metric='reward/ndcg@10',
      ),
      dict(
          testcase_name='rlaif', reward=TOY_JUDGE, metric='reward/judge_parsed'
      ),
      dict(
          testcase_name='rlpf',
          reward=dataclasses.replace(TOY_JUDGE, task='mcq'),
          metric='reward/judge_accuracy',
      ),
      dict(
          testcase_name='no_text',
          reward=dataclasses.replace(TOY.reward, text_weight=0.0),
          metric='reward/profile',
      ),
      dict(
          testcase_name='no_emb',
          reward=dataclasses.replace(
              TOY.reward, history_profile_weight=0.0, profile_weight=0.0
          ),
          metric='reward/text',
      ),
  )
  def test_other_rewards(self, reward, metric):
    config = dataclasses.replace(
        TOY,
        reward=reward,
        # One step even if all the profiles get the same reward.
        filter_zero_variance=False,
        num_train_steps=1,
        num_train_epochs=1,
        use_validation_set=False,
    )
    self.assertIn(metric, _run(config)['train_metrics'])

  def test_epochs(self):
    config = dataclasses.replace(TOY, num_train_epochs=2, batch_size=5)
    self.assertEqual(
        profiler_trainer.resolve_num_train_steps(config, 32).num_train_steps, 13
    )

  def test_filter_samples(self):
    keep = profiler_trainer.filter_samples(
        np.array([1.0, 1.0, 1.0, 2.0, np.nan, 3.0, 4.0, 5.0]),
        np.array([0, 0, 1, 1, 2, 2, 2, 3]),
        np.array([True, True, True, True, True, True, True, False]),
        filter_zero_variance=True,
    )
    np.testing.assert_array_equal(keep, [0, 0, 1, 1, 0, 1, 1, 0])


class EmbeddingTest(absltest.TestCase):

  def setUp(self):
    super().setUp()
    embedders = embedding.FrozenEmbedders(config_lib.GSPMDSharding())
    config = TOY.reward.embedder
    self.embedder, self.params = embedders.get(config)
    self.assertIs(embedders.get(config)[0], self.embedder)

  def test_order_batching_and_norm(self):
    items = [f'item {i} ' * (i % 5 + 1) for i in range(20)] + ['item 0 ']
    together = self.embedder.embed_items(self.params, items)
    np.testing.assert_allclose(np.linalg.norm(together, axis=-1), 1, atol=1e-5)
    np.testing.assert_array_equal(together[0], together[-1])
    for i in (0, 7, 19):
      alone = self.embedder.embed_items(self.params, [items[i]])
      np.testing.assert_allclose(together[i], alone[0], atol=2e-2)

  def test_tokenize(self):
    tokens = self.embedder.tokenize('abc', 100)
    self.assertLen(tokens, 5)
    truncated = self.embedder.tokenize('abc' * 100, 10)
    self.assertLen(truncated, 10)
    self.assertEqual(truncated[-1], self.embedder.eos_id)

  def test_instruction_of_the_source(self):
    for source in prompts.SOURCES:
      text = prompts.build_user_context(
          history='h',
          profile='p',
          instruction=prompts.EMBEDDING_INSTRUCTIONS[source],
      )
      self.assertEqual(
          self.embedder.tokenize_user(history='h', profile='p', source=source),
          self.embedder.tokenize(text, self.embedder.config.user_max_len),
      )

  def test_candidates(self):
    positives, negatives, mask = self.embedder.embed_candidates(
        self.params, ['a', 'b'], [['c', 'd'], ['a']]
    )
    self.assertEqual(negatives.shape, (2, 2, 16))
    np.testing.assert_array_equal(mask, [[True, True], [True, False]])
    np.testing.assert_array_equal(negatives[1, 0], positives[0])

  def test_scl_loss(self):
    batch = {}
    for name in ('user', 'item'):
      tokens = [self.embedder.tokenize(f'{name} {i}', 32) for i in range(4)]
      batch[f'{name}_tokens'], batch[f'{name}_mask'] = embedding.pad_batch(
          tokens, 32, self.embedder.pad_id
      )
    encode = lambda name: np.asarray(
        embedding.encode(
            self.embedder.model,
            self.params,
            jnp.asarray(batch[f'{name}_tokens']),
            jnp.asarray(batch[f'{name}_mask']),
            'last_token',
        )
    )
    logits = np.exp(encode('user') @ encode('item').T / 0.07)
    expected = -np.mean(
        np.log(np.diag(logits) / logits.sum(axis=1))
        + np.log(np.diag(logits) / logits.sum(axis=0))
    )
    loss, _ = jax.jit(
        lambda params, batch: scl_trainer.compute_scl_loss(
            self.embedder.model,
            params,
            batch,
            temperature=0.07,
            pooling='last_token',
        )
    )(self.params, batch)
    np.testing.assert_allclose(loss, expected, rtol=0.05)


class ConfigTest(absltest.TestCase):

  def test_overrides(self):
    config = main.apply_override(configs.BlueGemma1B(), 'reward.temperature=0.1')
    config = main.apply_override(config, 'dataset_name=simply_json:x')
    config = main.apply_override(config, 'num_train_epochs=None')
    self.assertEqual(config.reward.temperature, 0.1)
    self.assertEqual(config.dataset_name, 'simply_json:x')
    self.assertIsNone(config.num_train_epochs)
    with self.assertRaises(ValueError):
      main.apply_override(config, 'reward.typo=1')

  def test_paper_hyperparameters(self):
    config = configs.BlueGemma1B()
    self.assertEqual(config.batch_size, 64)
    self.assertEqual(config.num_samples_per_example, 8)
    self.assertEqual(config.lr.value, 1e-6)
    self.assertEqual(config.kl_coeff, 0.01)
    self.assertEqual(config.reward.num_negatives, 128)
    self.assertEqual(config.reward.temperature, 0.07)
    self.assertEqual(config.init_ckpt_dir, config_lib.GEMMA3_1B_IT_CKPT_DIR)
    self.assertEqual(config.init_ckpt_format, 'Gemma3pFormat')
    self.assertEqual(configs.BlueSCL().batch_size, 512)


if __name__ == '__main__':
  absltest.main()
