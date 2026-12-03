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
"""Tests of prompts, histories, multiple choice questions and judge scores."""

import json

from absl.testing import absltest
from absl.testing import parameterized

from blue import data
from blue import judge
from blue import mcq
from blue import prompts


OPTIONS = ('Trail Shoes', 'Desk Mat', 'Cold Brew Jar', 'Pruning Shears')


class PromptsTest(absltest.TestCase):

  def test_get_title(self):
    amazon = prompts.AMAZON_ITEM_TEMPLATE.format(
        title='Desk Mat', description='d', features='f'
    )
    google = prompts.GOOGLE_ITEM_TEMPLATE.format(
        name='Cafe', address='a', description='d', category='c'
    )
    self.assertEqual(prompts.get_title(amazon), 'Desk Mat')
    self.assertEqual(prompts.get_title(google), 'Cafe')
    self.assertEqual(prompts.get_title('Just a title\nmore'), 'Just a title')

  def test_braces_survive(self):
    prompt = prompts.build_profile_prompt('[{odd} title | 5.0]')
    self.assertIn('\n[{odd} title | 5.0]\n', prompt)

  def test_user_context(self):
    self.assertEqual(
        prompts.build_user_context(history='h', profile='p', instruction='i'),
        'i\nh\n\np',
    )
    self.assertEqual(prompts.build_user_context(profile='p'), 'p')


class DataTest(absltest.TestCase):

  def test_history(self):
    example = dict(history=[f'[item{i} | 5.0]' for i in range(20)])
    self.assertLen(data.history_text(example).splitlines(), 20)
    recent = data.history_text(example, 10).splitlines()
    self.assertEqual(recent, example['history'][-10:])
    self.assertEqual(data.history_text(dict(query='raw'), 10), 'raw')

  def test_fit_history_drops_the_oldest(self):
    example = dict(history=['x' * 9] * 20)  # 10 characters with the newline.
    for limit, expected in [(1000, 20), (99, 10), (98, 9), (1, 1)]:
      fitted = data.fit_history(example, lambda text: len(text) <= limit)  # pylint: disable=cell-var-from-loop
      self.assertLen(fitted.splitlines(), expected)

  def test_dataset(self):
    path = self.create_tempdir()
    path.create_file('id2doc.json', json.dumps({'1': 'one', '2': 'two'}))
    path.create_file(
        'train.json',
        json.dumps([dict(history=['h'], positive=1, negative=['2'])]),
    )
    file = f'{path.full_path}/train.json'
    (example,) = data.NextItemJSON(file).load()
    self.assertEqual(example['positive'], 'one')
    self.assertEqual(example['negative'], ['two'])
    with self.assertRaises(KeyError):
      data.resolve_example(dict(history=['h'], positive=3), {}, uid='u')

  def test_sample_negatives(self):
    example = dict(negative=[str(i) for i in range(50)])
    sampled = data.sample_negatives(example, 10, seed=(1, 2))
    self.assertLen(set(sampled), 10)
    self.assertEqual(sampled, data.sample_negatives(example, 10, seed=(1, 2)))
    self.assertLen(data.sample_negatives(example, 100, seed=(1,)), 50)


class MCQTest(parameterized.TestCase):

  def test_build(self):
    example = dict(
        positive=OPTIONS[0], negative=[OPTIONS[0], *OPTIONS[1:], OPTIONS[1]]
    )
    answers = set()
    for seed in range(20):
      question = mcq.build_mcq(example, seed=(seed,))
      self.assertCountEqual(question.options, OPTIONS)
      self.assertEqual(question.options[question.answer], OPTIONS[0])
      self.assertTrue(question.is_correct(mcq.LABELS[question.answer]))
      answers.add(question.answer)
    self.assertLen(answers, 4)
    self.assertIsNone(mcq.build_mcq(dict(positive='a', negative=['b']), (0,)))

  @parameterized.parameters(
      ('B', 1),
      ('[c]', 2),
      (' (D).', 3),
      ('B. Desk Mat', 1),
      ('A', 0),
      ('The answer is C because of the coffee.', 2),
      ('A good option is B', 1),
      ('I would pick the cold brew jar', 2),
      ('A user like this could buy anything', None),
      ('', None),
      ('E', None),
  )
  def test_parse_answer(self, response, expected):
    self.assertEqual(mcq.parse_answer(response, OPTIONS), expected)


class JudgeTest(parameterized.TestCase):

  @parameterized.parameters(
      ('1', 0.0), ('10', 1.0), ('Score: 5.5', 0.5), ('99', 1.0), ('none', None)
  )
  def test_parse_score(self, response, expected):
    self.assertEqual(judge.parse_score(response), expected)


if __name__ == '__main__':
  absltest.main()
