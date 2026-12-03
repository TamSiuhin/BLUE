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
"""Reward functions for profile generation: BLUE and the RL baselines.

A reward function scores all the sampled profiles of a batch of users at once,
because the in-batch negatives come from the other users. Every host computes
the same rewards for the global batch.
"""

import abc
from collections.abc import Callable, Mapping, Sequence
import dataclasses
from typing import Any

import jax
import numpy as np

from blue import data
from blue import embedding
from blue import generation
from blue import judge
from blue import mcq
from blue import prompts
from blue import rewards
from simply import config_lib
from simply import model_lib
from simply.utils import common


BlueConfigRegistry = embedding.BlueConfigRegistry


@dataclasses.dataclass(frozen=True)
class ProfileBatch:
  """N profiles sampled for B users."""

  examples: Sequence[Mapping[str, Any]]  # B users.
  user_index: np.ndarray  # [N] The user of each profile.
  profiles: Sequence[str]  # N texts.
  valid: np.ndarray  # [N] Whether the profile is complete and not empty.
  response_lengths: np.ndarray  # [N] In tokens.
  prng_key: jax.Array
  seed: tuple[int, ...]  # Identifies this batch, for numpy generators.
  # Samples one greedy response of the current profiler for each prompt.
  ask_profiler: Callable[[Sequence[str], jax.Array], Sequence[str]]


@dataclasses.dataclass(frozen=True)
class RewardResult:
  reward: np.ndarray  # [N] NaN means that the sample cannot be used.
  correct: np.ndarray  # [N] In [0, 1], only for logging.
  metrics: Mapping[str, float]


class RewardFn(abc.ABC):
  """Scores a batch of profiles."""

  @abc.abstractmethod
  def __call__(self, batch: ProfileBatch) -> RewardResult:
    """Returns the rewards of the batch."""


################################################################################
# Configs.


@BlueConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class BlueRewardConfig:
  """R_final = text_weight * R_text + sum of embedding view rewards (Eq. 8)."""

  embedder: embedding.EmbedderConfig = embedding.EmbedderConfig()
  temperature: float = 0.07
  # Number of sampled negative items per user.
  num_negatives: int = 128
  # Whether the next items of the other users are negative items as well.
  in_batch_item_negatives: bool = True
  # e^(1) encodes the recent history and the profile, e^(2) only the profile.
  history_profile_weight: float = 1.0
  profile_weight: float = 1.0
  recent_interactions: int = 10
  # Each view is the mean of the enabled directions.
  use_user_to_item: bool = True
  use_item_to_user: bool = True
  item_to_user_formulation: str = 'info_nce'  # Or 'margin'.
  # Weight of 1[profiler answers the next-item question correctly].
  text_weight: float = 1.0
  # Optional penalty on profiles that get close to the length limit; not part of
  # the paper's objective. 0 disables it.
  overlong_buffer: int = 0
  overlong_penalty: float = 0.3


@BlueConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class LangPTuneRewardConfig:
  """NDCG@k of the next item under the same embedding model."""

  embedder: embedding.EmbedderConfig = embedding.EmbedderConfig()
  topk: int = 10
  num_negatives: int = 128


@BlueConfigRegistry.register
@dataclasses.dataclass(frozen=True)
class JudgeRewardConfig:
  """An external LLM judges the profile."""

  # 'score': rate its quality from 1 to 10 (RLAIF).
  # 'mcq': predict the next item from it (RLPF).
  task: str = 'score'
  model_config_name: str = 'Gemma4BV3IT'
  lm_format_name: str = 'GemmaV2Chat'
  max_input_len: int = 4096
  max_decode_steps: int = 16
  batch_size: int = 128


RewardConfig = BlueRewardConfig | LangPTuneRewardConfig | JudgeRewardConfig


################################################################################
# Reward functions.


def _ask_next_item(
    batch: ProfileBatch,
    template: str,
    ask: Callable[[Sequence[str], jax.Array], Sequence[str]],
) -> tuple[np.ndarray, np.ndarray]:
  """Asks one next-item question per profile.

  Args:
    batch: The profiles.
    template: The question template.
    ask: Returns a response for each prompt.

  Returns:
    Whether each answer is correct [N], and whether there was a question [N].
  """
  questions = [
      mcq.build_mcq(example, seed=(*batch.seed, i))
      for i, example in enumerate(batch.examples)
  ]
  asked = np.array([questions[u] is not None for u in batch.user_index])
  indices = np.flatnonzero(asked & batch.valid)
  question_prompts = [
      questions[batch.user_index[n]].prompt(template, batch.profiles[n])
      for n in indices
  ]
  correct = np.zeros(len(batch.profiles), dtype=np.float64)
  if question_prompts:
    responses = ask(question_prompts, batch.prng_key)
    for n, response in zip(indices, responses, strict=True):
      correct[n] = questions[batch.user_index[n]].is_correct(response)
  return correct, asked


def _sources(batch: ProfileBatch) -> list[str]:
  """The data source of the user of each profile."""
  return [data.source(batch.examples[u]) for u in batch.user_index]


def _masked_mean(x: np.ndarray, mask: np.ndarray) -> float:
  return float(np.mean(x[mask])) if np.any(mask) else 0.0


class BlueReward(RewardFn):
  """The embedding-space and text-space rewards of BLUE."""

  def __init__(
      self,
      config: BlueRewardConfig,
      embedder: embedding.TextEmbedder | None,
      embedder_params: common.PyTree | None,
      *,
      max_decode_steps: int,
  ):
    self._config = config
    self._embedder = embedder
    self._params = embedder_params
    self._max_decode_steps = max_decode_steps

  def _view_reward(
      self,
      users: np.ndarray,
      batch: ProfileBatch,
      candidates: tuple[np.ndarray, np.ndarray, np.ndarray],
      same_item: np.ndarray,
  ) -> tuple[np.ndarray, dict[str, float]]:
    """R_avg for one kind of user embedding."""
    config = self._config
    positives, negatives, negative_mask = candidates
    terms = {}
    if config.use_user_to_item:
      terms['user_to_item'] = rewards.user_to_item_reward(
          users,
          batch.user_index,
          positives,
          negatives,
          negative_mask,
          temperature=config.temperature,
          same_item=same_item if config.in_batch_item_negatives else None,
      )
    if config.use_item_to_user:
      terms['item_to_user'] = rewards.item_to_user_reward(
          users,
          batch.user_index,
          positives,
          batch.valid,
          temperature=config.temperature,
          same_item=same_item,
          formulation=config.item_to_user_formulation,
      )
    if not terms:
      raise ValueError('Enable at least one direction of the embedding reward.')
    metrics = {k: _masked_mean(v, batch.valid) for k, v in terms.items()}
    return np.mean(list(terms.values()), axis=0), metrics

  def __call__(self, batch: ProfileBatch) -> RewardResult:
    config = self._config
    reward = np.zeros(len(batch.profiles), dtype=np.float64)
    correct = np.zeros_like(reward)
    metrics = {}

    views = {
        'history_profile': config.history_profile_weight,
        'profile': config.profile_weight,
    }
    if any(views.values()):
      positives = [example['positive'] for example in batch.examples]
      candidates = self._embedder.embed_candidates(
          self._params,
          positives,
          [
              data.sample_negatives(
                  example, config.num_negatives, seed=(*batch.seed, i)
              )
              for i, example in enumerate(batch.examples)
          ],
      )
      same_item = np.array([[a == b for b in positives] for a in positives])
      for name, weight in views.items():
        if not weight:
          continue
        histories = None
        if name == 'history_profile':
          histories = [
              data.history_text(batch.examples[u], config.recent_interactions)
              for u in batch.user_index
          ]
        users = self._embedder.embed_users(
            self._params,
            profiles=batch.profiles,
            histories=histories,
            sources=_sources(batch),
        )
        view_reward, view_metrics = self._view_reward(
            users, batch, candidates, same_item
        )
        reward += weight * view_reward
        metrics[f'reward/{name}'] = _masked_mean(view_reward, batch.valid)
        for term, value in view_metrics.items():
          metrics[f'reward/{name}/{term}'] = value

    if config.text_weight:
      correct, _ = _ask_next_item(
          batch, prompts.PROFILER_MCQ_PROMPT, batch.ask_profiler
      )
      reward += config.text_weight * correct
      metrics['reward/text'] = _masked_mean(correct, batch.valid)

    reward -= rewards.overlong_penalty(
        batch.response_lengths,
        max_length=self._max_decode_steps,
        buffer=config.overlong_buffer,
        factor=config.overlong_penalty,
    )
    return RewardResult(reward, correct, metrics)


class LangPTuneReward(RewardFn):
  """NDCG@k of the next item, retrieved with the profile."""

  def __init__(
      self,
      config: LangPTuneRewardConfig,
      embedder: embedding.TextEmbedder,
      embedder_params: common.PyTree,
  ):
    self._config = config
    self._embedder = embedder
    self._params = embedder_params

  def __call__(self, batch: ProfileBatch) -> RewardResult:
    positives, negatives, negative_mask = self._embedder.embed_candidates(
        self._params,
        [example['positive'] for example in batch.examples],
        [
            data.sample_negatives(
                example, self._config.num_negatives, seed=(*batch.seed, i)
            )
            for i, example in enumerate(batch.examples)
        ],
    )
    users = self._embedder.embed_users(
        self._params, profiles=batch.profiles, sources=_sources(batch)
    )
    ranks = rewards.retrieval_ranks(
        users,
        positives[batch.user_index],
        negatives[batch.user_index],
        negative_mask[batch.user_index],
    )
    ndcg = rewards.ndcg_at_k(ranks, self._config.topk)
    metrics = {
        f'reward/ndcg@{self._config.topk}': _masked_mean(ndcg, batch.valid)
    }
    return RewardResult(ndcg, (ranks == 1).astype(np.float64), metrics)


class JudgeReward(RewardFn):
  """Reward of an external LLM judge (RLAIF and RLPF)."""

  def __init__(
      self,
      config: JudgeRewardConfig,
      generator: generation.Generator,
      params: common.PyTree,
  ):
    if config.task not in ('score', 'mcq'):
      raise ValueError(f'Unknown judge task: {config.task}')
    self._config = config
    self._generator = generator
    self._params = params

  def _ask(
      self, user_messages: Sequence[str], prng_key: jax.Array
  ) -> list[str]:
    outputs = self._generator.generate(
        user_messages,
        params=self._params,
        prng_key=prng_key,
        sampling_params=model_lib.SamplingParams(
            temperature=0.0,
            max_decode_steps=self._config.max_decode_steps,
            max_input_len=self._config.max_input_len,
        ),
        batch_size=self._config.batch_size,
    )
    return [samples[0].output_text for samples in outputs]

  def _score_prompt(self, example: Mapping[str, Any], profile: str) -> str:
    def _prompt(history: str) -> str:
      return prompts.JUDGE_SCORE_PROMPT.format(history=history, profile=profile)

    fits = self._generator.fits(_prompt, self._config.max_input_len)
    return _prompt(data.fit_history(example, fits))

  def __call__(self, batch: ProfileBatch) -> RewardResult:
    if self._config.task == 'mcq':
      correct, asked = _ask_next_item(
          batch, prompts.JUDGE_MCQ_PROMPT, self._ask
      )
      reward = np.where(asked, correct, np.nan)
      metrics = {
          'reward/judge_accuracy': _masked_mean(correct, batch.valid & asked)
      }
      return RewardResult(reward, correct, metrics)

    responses = self._ask(
        [
            self._score_prompt(batch.examples[u], profile)
            for u, profile in zip(batch.user_index, batch.profiles, strict=True)
        ],
        batch.prng_key,
    )
    scores = [judge.parse_score(response) for response in responses]
    reward = np.array([np.nan if s is None else s for s in scores])
    parsed = np.isfinite(reward)
    metrics = {
        'reward/judge_score': _masked_mean(reward, batch.valid & parsed),
        'reward/judge_parsed': float(np.mean(parsed)),
    }
    return RewardResult(reward, np.nan_to_num(reward), metrics)


def create_reward_fn(
    config: RewardConfig,
    sharding_config: Any,
    embedders: embedding.FrozenEmbedders,
    *,
    max_decode_steps: int,
) -> RewardFn:
  """Builds the reward function, and loads the models that it needs."""
  if isinstance(config, BlueRewardConfig):
    embedder = params = None
    if config.history_profile_weight or config.profile_weight:
      embedder, params = embedders.get(config.embedder)
    return BlueReward(
        config, embedder, params, max_decode_steps=max_decode_steps
    )
  if isinstance(config, LangPTuneRewardConfig):
    return LangPTuneReward(config, *embedders.get(config.embedder))
  if isinstance(config, JudgeRewardConfig):
    model_config = config_lib.ExperimentConfigRegistry.get_config(
        config.model_config_name
    )
    generator = generation.Generator(
        model_config, sharding_config, lm_format_name=config.lm_format_name
    )
    model, _ = model_lib.create_model(
        dataclasses.replace(model_config, use_scan=False, use_remat=False),
        sharding_config,
    )
    params = embedding.load_params(model, model_config)
    return JudgeReward(config, generator, generator.prepare_params(params))
  raise ValueError(f'Unknown reward config: {config}')
