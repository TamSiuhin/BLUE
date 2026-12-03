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
"""Checks the vectorized rewards against direct implementations."""

from absl.testing import absltest
from absl.testing import parameterized
import numpy as np

from blue import rewards


NUM_USERS, NUM_PROFILES, NUM_NEGATIVES, DIM = 3, 2, 5, 8
TEMPERATURE = 0.07


def _unit(rng, *shape):
  x = rng.normal(size=shape)
  return x / np.linalg.norm(x, axis=-1, keepdims=True)


class RewardsTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    rng = np.random.default_rng(0)
    self.user_index = np.repeat(np.arange(NUM_USERS), NUM_PROFILES)
    self.users = _unit(rng, NUM_USERS * NUM_PROFILES, DIM)
    self.positives = _unit(rng, NUM_USERS, DIM)
    self.negatives = _unit(rng, NUM_USERS, NUM_NEGATIVES, DIM)
    self.mask = rng.random((NUM_USERS, NUM_NEGATIVES)) < 0.7
    self.same_item = np.eye(NUM_USERS, dtype=bool)

  @parameterized.parameters(False, True)
  def test_user_to_item(self, in_batch):
    same_item = self.same_item.copy()
    same_item[0, 1] = same_item[1, 0] = True  # Not negatives of each other.
    actual = rewards.user_to_item_reward(
        self.users,
        self.user_index,
        self.positives,
        self.negatives,
        self.mask,
        temperature=TEMPERATURE,
        same_item=same_item if in_batch else None,
    )
    for n, u in enumerate(self.user_index):
      items = list(self.negatives[u][self.mask[u]])
      if in_batch:
        items += [self.positives[v] for v in range(3) if not same_item[u, v]]
      pos = np.exp(self.users[n] @ self.positives[u] / TEMPERATURE)
      neg = sum(np.exp(self.users[n] @ item / TEMPERATURE) for item in items)
      self.assertAlmostEqual(actual[n], np.log(pos / (pos + neg)), places=6)

  def test_item_to_user(self):
    valid = np.array([True, True, False, True, True, True])
    actual = rewards.item_to_user_reward(
        self.users,
        self.user_index,
        self.positives,
        valid,
        temperature=TEMPERATURE,
        same_item=self.same_item,
    )
    margin = rewards.item_to_user_reward(
        self.users,
        self.user_index,
        self.positives,
        valid,
        temperature=TEMPERATURE,
        same_item=self.same_item,
        formulation='margin',
    )
    for n, u in enumerate(self.user_index):
      others = [
          self.positives[u] @ self.users[m]
          for m, v in enumerate(self.user_index)
          if v != u and valid[m]
      ]
      positive = self.positives[u] @ self.users[n]
      pos = np.exp(positive / TEMPERATURE)
      neg = np.sum(np.exp(np.array(others) / TEMPERATURE))
      self.assertAlmostEqual(actual[n], np.log(pos / (pos + neg)), places=6)
      self.assertAlmostEqual(margin[n], positive - np.mean(others), places=6)

  def test_no_negatives_gives_zero(self):
    reward = rewards.user_to_item_reward(
        self.users,
        self.user_index,
        self.positives,
        self.negatives,
        np.zeros_like(self.mask),
        temperature=TEMPERATURE,
    )
    np.testing.assert_allclose(reward, 0.0, atol=1e-12)

  def test_info_nce_is_stable_at_low_temperature(self):
    reward = rewards.info_nce(
        np.array([-1.0]), np.array([[1.0]]), np.array([[True]]), 1e-4
    )
    np.testing.assert_allclose(reward, [-2e4])

  def test_retrieval_metrics(self):
    users = np.array([[1.0, 0.0], [0.0, 1.0]])
    positives = np.array([[0.5, 0.0], [0.0, 0.5]])
    negatives = np.array(
        [[[0.9, 0.0], [0.8, 0.0], [0.1, 0.0]], [[0.0, 0.4]] * 2 + [[0.0, 9.0]]]
    )
    mask = np.array([[True, True, True], [True, True, False]])
    ranks = rewards.retrieval_ranks(users, positives, negatives, mask)
    np.testing.assert_array_equal(ranks, [3, 1])
    metrics = rewards.retrieval_metrics(ranks, topk=(1, 5))
    self.assertAlmostEqual(metrics['recall@1'], 0.5)
    self.assertAlmostEqual(metrics['recall@5'], 1.0)
    self.assertAlmostEqual(metrics['ndcg@5'], (0.5 + 1.0) / 2)
    self.assertAlmostEqual(metrics['mrr'], (1 / 3 + 1.0) / 2)

  def test_overlong_penalty(self):
    penalty = rewards.overlong_penalty(
        np.array([10, 60, 80, 100]), max_length=100, buffer=40, factor=0.3
    )
    np.testing.assert_allclose(penalty, [0.0, 0.0, 0.15, 0.3])


if __name__ == '__main__':
  absltest.main()
